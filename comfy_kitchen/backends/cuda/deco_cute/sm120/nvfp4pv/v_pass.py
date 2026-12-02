# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

"""V pass of the sm_120 NVFP4-PV kernel: V' = V minus its BF16 means of every 16 keys, in NVFP4 along the keys.

* V' is in V's own 128 channels: E2M1 codes with one UE4M3 scale per channel and 16 keys, under the power-of-two
  tensor scale v4_scale of max|v - vbar| / 2688; v_mean = vbar / v4_scale. All three go to the tile images.
* The pass shares the basis launch (prep/basis.py): the launch's spare CTAs scan V for max|v - vbar| (the tensor
  scale is needed before any code is formed) and, when the launch has room for it, run the pass on the tiles a
  counter hands out (_vpass); v_kernel is the pass as its own launch otherwise.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.cute.typing import Float8E4M3FN
from cutlass.utils import SmemAllocator

from cutlass.experimental.primitives import FPRoundingMode, SaturationMode, cvt_f32x2_to_f8x2
from ...common.expmath import RN, bf16_f32, bf16x2, pow2_ceil, u2f
from ...common.mem import gptr, load_vector, sptr, store_vector
from comfy_kitchen.backends.cuda.cute.ptx import f32x8_to_e2m1x8
from ...constants import E2M1_MAX, E4M3_MAX, V_MEAN_HEADROOM
from ..prep.basis import (
    EIG_THREADS,
    SM_VSTG,
    basis_cta,
    group16,
    key_count,
    scan_max,
    scan_max_word,
    store_slot,
    tok_addr,
    vpass_tiles,
    vscan_tiles,
)
from ..ptx import e4m3_to_f32
from ..ptx import ld_global_nc_b32_hint_pred
from ..geometry import STAGE, SVM_OFF, SVSF_OFF, SV_OFF
from ...constants import key_tiles


def v_scale_off(ch):
    u = ch >> 5
    r = ch & 31
    return SVSF_OFF + 512 * (u >> 1) + 16 * (4 * (r & 7) + (r >> 3)) + 8 * (u & 1)


def mean_off(row, chunk):
    return SVM_OFF + row * 256 + ((chunk ^ (row & 7)) << 4)


@cute.jit
def store_means(img, tt, last, off, words):
    odd = tt & 1
    pair = Int32(cutlass.select_((odd == 0) & (tt < last), Int32(STAGE), Int32(0)))
    dst = img + (off + odd * (8 * 256) + pair)
    store_vector(gptr(Uint32, dst, 4 * len(words)), words, cop="cs")
    if (odd == 0) & (tt == last):
        zeros = [Uint32(0)] * len(words)
        store_vector(gptr(Uint32, dst + 8 * 256, 4 * len(words)), zeros, cop="cs")


V_THREADS = 128


def tensor_scale(c):
    return pow2_ceil(cute.math.div(c, Float32(E2M1_MAX * E4M3_MAX), rounding=RN))


def group_mean(sums, cnt):
    fc = Float32(cutlass.max(cnt, 1))
    mbw = [
        bf16x2(
            cute.math.div(sums[2 * e], fc, rounding=RN),
            cute.math.div(sums[2 * e + 1], fc, rounding=RN),
        )
        for e in range(len(sums) // 2)
    ]
    return [bf16_f32(w, j) for w in mbw for j in range(2)]


def channel_codes(val, m, cnt, i4):
    am = Float32(0.0)
    for kk in range(16):
        vv = val(kk)
        am = cute.arch.fmax(
            am, Float32(cutlass.select_(kk < cnt, cute.math.abs(vv - m), Float32(0.0)))
        )
    sf = cute.math.div(am * i4, Float32(E2M1_MAX), rounding=RN)
    sfw = Uint32(
        Uint16(
            cvt_f32x2_to_f8x2(
                Float32(0.0),
                sf,
                Float8E4M3FN,
                rnd=FPRoundingMode.RN,
                sat=SaturationMode.SATFINITE,
            )
        )
    )
    sff = e4m3_to_f32(sfw)
    rs = Float32(cutlass.select_(sff > Float32(0.0), cute.math.rcp(sff), Float32(1.0))) * i4
    ys = []
    for kk in range(16):
        vv = val(kk)
        ys.append(Float32(cutlass.select_(kk < cnt, (vv - m) * rs, Float32(0.0))))
    return sfw, f32x8_to_e2m1x8(ys[0:8]), f32x8_to_e2m1x8(ys[8:16])


def stage_codes(stg, sfs, wv, mf, cnt, i4, chunk, grp, NC):
    for c in range(NC):
        sfw, cw0, cw1 = channel_codes(
            lambda kk: bf16_f32(wv[kk * (NC // 2) + c // 2], c % 2), mf[c], cnt, i4
        )
        store_vector(sptr(Uint32, stg + (c * (128 // NC) + chunk) * 64 + grp * 8, 8), (cw0, cw1))
        cute.arch.store(sptr(Uint8, sfs + (chunk * NC + c) * 8 + grp), sfw.to(Uint8))


def store_codes(stg, img, thread, NT, NC):
    for m in range(512 // NT):
        ci = thread + NT * m
        ch = ci >> 2
        part = ci & 3
        row = (ch % NC) * (128 // NC) + ch // NC
        w4 = load_vector(sptr(Uint32, stg + row * 64 + part * 16, 16), 4)
        store_vector(gptr(Uint32, img + (SV_OFF + part * 2048 + ch * 16), 16), w4, cop="cs")


def _fold(sums, vmx, vmn, fc, any_, mx):
    for c in range(8):
        mb = u2f(bf16x2(cute.math.div(sums[c], fc, rounding=RN), Float32(0.0)) << Uint32(16))
        # the deviation, or |mean| times the headroom that keeps the scaled mean finite
        d = cute.arch.fmax(
            cute.arch.fmax(vmx[c] - mb, mb - vmn[c]),
            cute.arch.fmax(mb, -mb) * Float32(V_MEAN_HEADROOM),
        )
        mx = cute.arch.fmax(
            mx, d if any_ is None else Float32(cutlass.select_(any_ != 0, d, Float32(0.0)))
        )
    return mx


@cute.jit
def _vscan_gs(
    v_p: Int64,
    vmax_p: Int64,
    B: Int32,
    S: Int32,
    H: Int32,
    VP: Int32,
    cta: Int32,
    ncta: Int32,
    tid: Int32,
    sb: Int32,
):
    NG = (S + 15) >> 4
    nitems = B * NG * H * 16
    mx = Float32(0.0)
    for it in cutlass.range(cta * EIG_THREADS + tid, nitems, ncta * EIG_THREADS, unroll=1):
        cc = it & 15
        rest = it >> 4
        hh = rest % H
        rest = rest // H
        gg = rest % NG
        bb = rest // NG
        k0 = gg * 16
        nk = S
        cnt = cutlass.min(nk - k0, 16)
        base = tok_addr(v_p, bb, k0, hh, S, H, VP) + Int64(cc * 16)
        sums, vmx, vmn = group16(base, Int64(VP), cnt)
        mx = _fold(sums, vmx, vmn, Float32(cnt), None, mx)
    store_slot(mx, tid, sb, vmax_p, cta)


@cute.jit
def _encode_tile(img_p, i4, stg, sfs, half, wv, sv, tile, tt, cnt, nk, tid_h):
    """Encode one tile of the V pass in the basis launch (vpass_tiles) for the thread (group tid_h % 8, quad tid_h / 8):
    the means of its 16-key group, then V' codes and scales transposed through smem ([c&3][quad][64 B] / [c][8 B])
    into the image of the tile. The keys from cnt on, those past the valid keys nk of the batch element, get zero
    codes."""
    grp = tid_h & 7
    cq = tid_h >> 3
    img = img_p + Int64(tile) * STAGE
    # the mean of the 16-key group; v_mean = vbar / v4_scale (exact)
    mf = group_mean([sv[e] for e in range(4)], cnt)
    mean_words = [bf16x2(mf[2 * e] * i4, mf[2 * e + 1] * i4) for e in range(2)]
    mean_at = mean_off(grp, cq >> 1) + (cq & 1) * 8
    store_means(img, tt, key_tiles(nk) - 1, mean_at, mean_words)
    stage_codes(stg, sfs, wv, mf, cnt, i4, cq, grp, NC=4)
    cute.arch.barrier(barrier_id=1 + half, number_of_threads=256)
    store_codes(stg, img, tid_h, NT=256, NC=4)
    if tid_h < 128:
        s2 = load_vector(sptr(Uint32, sfs + tid_h * 8, 8), 2)
        store_vector(gptr(Uint32, img + v_scale_off(tid_h), 8), s2, cop="cs")


@cute.jit
def _vpass(
    v_p: Int64,
    img_p: Int64,
    v4s_p: Int64,
    done_p: Int64,
    S: Int32,
    H: Int32,
    VP: Int32,
    T: Int32,
    ntiles: Int32,
    pid: Int32,
    tid: Int32,
    sb: Int32,
):
    v4s = tensor_scale(scan_max_word(done_p))
    if pid == 0 and tid == 0:
        cute.arch.store(gptr(Float32, v4s_p), v4s)
    i4 = cute.math.rcp(v4s)
    half = tid >> 8
    stg = sb + SM_VSTG + half * 9216
    sfs = stg + 8192
    vpass_tiles(
        v_p,
        done_p,
        S,
        H,
        VP,
        T,
        ntiles,
        tid,
        sb,
        lambda wv, sv, tile, bh, tt, k0, cnt, nk, tid_h: _encode_tile(
            img_p, i4, stg, sfs, half, wv, sv, tile, tt, cnt, nk, tid_h
        ),
    )


@cute.kernel
def basis_kernel(
    q_p: Int64,
    k_p: Int64,
    v_p: Int64,
    rows_p: Int64,
    had_p: Int64,
    ut_p: Int64,
    vmax_p: Int64,
    done_p: Int64,
    img_p: Int64,
    v4s_p: Int64,
    B: Int32,
    S: Int32,
    H: Int32,
    QP: Int32,
    KP: Int32,
    VP: Int32,
    T: Int32,
    NQK: Int32,
    BH: Int32,
    nspare: Int32,
    FUSED: cutlass.Constexpr,
):
    basis_cta(
        q_p,
        k_p,
        rows_p,
        had_p,
        ut_p,
        done_p,
        S,
        H,
        QP,
        KP,
        T,
        NQK,
        BH,
        nspare,
        FUSED,
        lambda cta, tid, sb: _vscan_gs(v_p, vmax_p, B, S, H, VP, cta, nspare, tid, sb),
        # thread = (16-key group, 8-channel chunk); the mean of a lane's group is over its own keys
        lambda ntiles, tid, sb: vscan_tiles(
            v_p,
            done_p,
            S,
            H,
            VP,
            T,
            ntiles,
            tid,
            sb,
            lambda u: (u >> 4, u & 15),
            lambda sums, vmx, vmn, cnt, mx: _fold(
                sums, vmx, vmn, Float32(cutlass.max(cnt, 1)), Int32(cnt > 0), mx
            ),
        ),
        lambda ntiles, pid, tid, sb: _vpass(
            v_p, img_p, v4s_p, done_p, S, H, VP, T, ntiles, pid, tid, sb
        ),
    )


@cute.kernel
def v_kernel(
    v_p: Int64,
    vmax_p: Int64,
    img_p: Int64,
    v4s_p: Int64,
    S: Int32,
    H: Int32,
    VP: Int32,
    T: Int32,
    nspare: Int32,
    nitems: Int32,
    ncta: Int32,
):
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    smem = SmemAllocator()
    buf = smem.allocate_array(Uint32, (64 + 2048 + 256), byte_alignment=128)
    red = Int32(buf.toint())
    stg = red + 256
    sfs = stg + 8192
    v4s = tensor_scale(scan_max(vmax_p, nspare, tid, red, None, V_THREADS, False))
    if cta == 0 and tid == 0:
        cute.arch.store(gptr(Float32, v4s_p), v4s)
    i4 = cute.math.rcp(v4s)
    lane = tid & 31
    warp = tid >> 5
    grp = lane & 7
    cc = (lane >> 3) + 4 * warp
    rstride = Int64(VP)
    item_lo = (cta * nitems) // ncta
    item_hi = ((cta + 1) * nitems) // ncta
    for item in cutlass.range(item_lo, item_hi, unroll=1):
        bh = item // T
        tile = item - bh * T
        bb = bh // H
        hh = bh - bb * H
        k0 = tile * 128 + 16 * grp
        nk = S
        cnt = key_count(k0, nk)
        base = tok_addr(v_p, bb, cutlass.min(k0, S - 1), hh, S, H, VP) + Int64(cc * 16)
        img = img_p + Int64(item) * STAGE
        wv = cute.make_rmem_tensor((64,), Uint32)
        sums = [Float32(0.0)] * 8
        for kk in cutlass.range_constexpr(16):
            w = ld_global_nc_b32_hint_pred(
                base + rstride * kk, Int32(kk < cnt), "evict_first", 4
            )
            for e in cutlass.range_constexpr(4):
                wv[kk * 4 + e] = w[e]
                sums[2 * e] = sums[2 * e] + bf16_f32(w[e], 0)
                sums[2 * e + 1] = sums[2 * e + 1] + bf16_f32(w[e], 1)
        mf = group_mean(sums, cnt)
        # v_mean = vbar / v4_scale (exact), 8 channels = 16 bytes
        mean_words = [bf16x2(mf[2 * e] * i4, mf[2 * e + 1] * i4) for e in range(4)]
        store_means(img, tile, key_tiles(nk) - 1, mean_off(grp, cc), mean_words)
        # per channel: amax of y = (v - vbar) / v4_scale over the valid keys, UE4M3 block scale, codes
        stage_codes(stg, sfs, wv, mf, cnt, i4, cc, grp, NC=8)
        cute.arch.sync_threads()
        store_codes(stg, img, tid, NT=V_THREADS, NC=8)
        s2 = load_vector(sptr(Uint32, sfs + tid * 8, 8), 2)
        store_vector(gptr(Uint32, img + v_scale_off(tid), 8), s2, cop="cs")
        cute.arch.sync_threads()
