# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# O is the output accumulator and l the row sum of P.
# ruff: noqa: E741
"""Online softmax of the sm_120 attention kernel, in log2 units: from the raw scores of a 128-key tile to its NVFP4 P."""

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32

from ...common.expmath import RN, bf16x2, scale_bf16x2, u2f
from ..ptx import (
    anchor_update,
    block_scales2,
    land32_sum,
    need_vote,
    prepare_land64_flag,
    rescale64_loop,
)

# The score-scale floor of this family: the preparation raises the score scale to a power of two of at least
# 2^MIN_SCORE_LOG2 (its encode launch grows the Q group scales up to it), inside the range of the folded landing
MIN_SCORE_LOG2 = -6


# Straight-line emitters (plain Python, unrolled at trace time) on a thread's scores Sacc (layout: module docstring).
def emit_block_max(Sacc, floor):
    bm = [[None, None], [None, None]]
    for s_ in range(2):
        for h_ in range(2):
            pr = []
            for rr in range(2):
                vals = []
                for i_ in range(4):
                    vals.append(Sacc[8 * s_ + 4 * h_ + i_][2 * rr])
                    vals.append(Sacc[8 * s_ + 4 * h_ + i_][2 * rr + 1])
                m01 = cute.arch.fmax(
                    cute.arch.fmax(vals[0], vals[1]), cute.arch.fmax(vals[2], vals[3])
                )
                m23 = cute.arch.fmax(
                    cute.arch.fmax(vals[4], vals[5]), cute.arch.fmax(vals[6], vals[7])
                )
                mm = cute.arch.fmax(m01, m23)
                mm = cute.arch.fmax(mm, cute.arch.shuffle_sync_bfly(mm, offset=1))
                if floor is not None:
                    mm = cute.arch.fmax(mm, floor)
                pr.append(mm)
            bm[s_][h_] = pr
    return bm


def emit_p(st, Sacc, bm, ma_dst, ma_off):
    par = st.par
    P = st.Pst
    lsum = st.lsum
    sch = [None, None]
    e4 = [None, None]
    # dsh[s][h][rr]: the log2 of block (s, h, rr)'s unrounded scale over its decoded one, this lane's for s = par and
    # the XOR-1 lane's for the other
    dsh = [[None, None], [None, None]]
    # The XOR-1 lanes share their block maxima. Each lane owns the blocks s = par for the block sums: it computes
    # their two scales (rows g and g + 8) per h, and the lanes exchange the shifts and the UE4M3 bytes.
    for h_ in range(2):
        b0 = Float32(cutlass.select_(par != 0, bm[1][h_][0], bm[0][h_][0]))
        b1 = Float32(cutlass.select_(par != 0, bm[1][h_][1], bm[0][h_][1]))
        sch[h_], e4[h_], d0, d1 = block_scales2(b0, b1, st.c, st.anchor[0], st.anchor[1])
        own = [d0, d1]
        peer = [
            cute.arch.shuffle_sync_bfly(d0, offset=1),
            cute.arch.shuffle_sync_bfly(d1, offset=1),
        ]
        dsh[0][h_] = [Float32(cutlass.select_(par != 0, peer[rr], own[rr])) for rr in range(2)]
        dsh[1][h_] = [Float32(cutlass.select_(par != 0, own[rr], peer[rr])) for rr in range(2)]
    all_scores = []
    all_maxima = []
    for s_ in range(2):
        for h_ in range(2):
            for rr in range(2):
                all_maxima.append(bm[s_][h_][rr])
                for i_ in range(4):
                    all_scores.append(Sacc[8 * s_ + 4 * h_ + i_][2 * rr])
                    all_scores.append(Sacc[8 * s_ + 4 * h_ + i_][2 * rr + 1])
    prepared = prepare_land64_flag(all_scores, all_maxima, st.M, st.safe[0])
    xs = []
    for h_ in range(2):
        vals = []
        offsets = []
        for s_ in range(2):
            for rr in range(2):
                gi = 4 * s_ + 2 * h_ + rr
                vals.extend(prepared[8 * gi : 8 * gi + 8])
                # the scale's shift, on the grid of the folded offset (K0 - bm M, or K0 after the subtraction)
                offsets.append(
                    cute.math.fma(dsh[s_][h_][rr], u2f(0x400), prepared[64 + gi], rounding=RN)
                )
        words, sums = land32_sum(vals, offsets, st.M, sch[h_], par)
        for s_ in range(2):
            for rr in range(2):
                P[4 * s_ + 2 * h_ + rr] = words[2 * s_ + rr]
        xs.append(sums)
    lsum[0] = lsum[0] + (xs[0][0] + xs[1][0])
    lsum[1] = lsum[1] + (xs[0][1] + xs[1][1])
    ma_dst[ma_off] = Int32(bf16x2(xs[0][0], xs[1][0]))
    ma_dst[ma_off + 1] = Int32(bf16x2(xs[0][1], xs[1][1]))
    # P scale words (lanes 4g: row g, 4g + 1: row g + 8): blocks 4s + 2h from this pair, 4s + 2h + 1 from t ^ 2
    wa = e4[0] | (e4[1] << 16)
    wb = cute.arch.shuffle_sync_bfly(wa, offset=1)
    dsel = Int32(cutlass.select_(par != 0, Int32(0x3175), Int32(0x6420)))
    dw = Int32(cute.arch.prmt(wa, wb, dsel))
    rw = cute.arch.shuffle_sync_bfly(dw, offset=2)
    P[8] = Int32(cute.arch.prmt(dw, rw, Int32(0x5140)))
    P[9] = Int32(cute.arch.prmt(dw, rw, Int32(0x7362)))


@cute.jit
def softmax_phase(st, Sacc, masked: cutlass.Constexpr, cur_odd: cutlass.Constexpr):
    floor = st.mask[1] if masked else None
    bm = emit_block_max(Sacc, floor)
    bml = [bm[s_][h_][rr] for s_ in range(2) for h_ in range(2) for rr in range(2)]
    anchor, thr, safe, lsum = st.anchor, st.thr, st.safe, st.lsum
    # Full row reductions, correction exp2s and guard votes run only on a possible move (need_vote, anchor_update).
    vneed = need_vote(bml, thr[0], thr[1])
    a0, a1, f0, f1, t0, t1, s0, s1, sf = anchor_update(
        vneed, bml, anchor[0], anchor[1], thr[0], thr[1], lsum[0], lsum[1], safe[0], st.c
    )
    anchor[0] = a0
    anchor[1] = a1
    thr[0] = t0
    thr[1] = t1
    lsum[0] = s0
    lsum[1] = s1
    safe[0] = sf
    O = st.O
    vals = rescale64_loop([O[i] for i in range(64)], f0, f1, vneed)
    for i in cutlass.range_constexpr(64):
        O[i] = vals[i]
    Mlo = st.Mlo
    if cutlass.const_expr(cur_odd is None):
        if (vneed & st.odd) != 0:
            Mlo[0] = scale_bf16x2(Mlo[0], f0)
            Mlo[1] = scale_bf16x2(Mlo[1], f1)
        # the means operand of the tile, then into the place of its parity
        ma = cute.make_rmem_tensor((2,), Int32)
        emit_p(st, Sacc, bm, ma, 0)
        for i in cutlass.range_constexpr(2):
            st.Pst[10 + i] = Int32(cutlass.select_(st.odd != 0, ma[i], st.Pst[10 + i]))
            Mlo[i] = Int32(cutlass.select_(st.odd != 0, Mlo[i], ma[i]))
    else:
        if cutlass.const_expr(cur_odd):
            if vneed != 0:
                # the even tile's means operand waits for its partner: bring it to the new anchor
                Mlo[0] = scale_bf16x2(Mlo[0], f0)
                Mlo[1] = scale_bf16x2(Mlo[1], f1)
            emit_p(st, Sacc, bm, st.Pst, 10)
        else:
            emit_p(st, Sacc, bm, Mlo, 0)
