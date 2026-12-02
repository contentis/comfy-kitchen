# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32

from .geometry import NTHREADS, SK_OFF, SKSF_OFF, STAGE
from .nvfp4pv.kernel import SMEM_BYTES, attn_kernel
from .nvfp4pv.softmax import MIN_SCORE_LOG2
from .nvfp4pv.v_pass import V_THREADS, basis_kernel, v_kernel
from .prep.basis import EIG_THREADS
from .prep.encode import ENCODE_THREADS, encode_kernel
from .prep.qk_pass import QK_THREADS, qk_kernel


@cute.jit
def _prepare(
    q,
    k,
    v,
    rows,
    rotation,
    q4,
    image,
    q_sf,
    score,
    v_scale,
    basis,
    vmax,
    gmax,
    provisional,
    done,
    spare,
    qk_ctas,
    v_ctas,
    encode_ctas,
    stream,
    fused: cutlass.Constexpr,
):
    b, s, h, _ = q.shape
    tiles = cute.ceil_div(s, 128)
    bh = b * h
    units = bh * tiles
    pitch = h * 256
    img = image.iterator.toint()
    basis_kernel(
        q.iterator.toint(),
        k.iterator.toint(),
        v.iterator.toint(),
        rows.iterator.toint(),
        rotation.iterator.toint(),
        basis.iterator.toint(),
        vmax.iterator.toint(),
        done.iterator.toint(),
        img,
        v_scale.iterator.toint(),
        b,
        s,
        h,
        pitch,
        pitch,
        pitch,
        tiles,
        rows.shape[0],
        bh,
        spare,
        fused,
        None,
        None,
    ).launch(grid=(bh + spare, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream)
    if cutlass.const_expr(not fused):
        v_kernel(
            v.iterator.toint(),
            vmax.iterator.toint(),
            img,
            v_scale.iterator.toint(),
            s,
            h,
            pitch,
            tiles,
            spare,
            units,
            v_ctas,
            None,
        ).launch(grid=(v_ctas, 1, 1), block=(V_THREADS, 1, 1), stream=stream)
    qk_kernel(
        q.iterator.toint(),
        k.iterator.toint(),
        rotation.iterator.toint(),
        basis.iterator.toint(),
        q4.iterator.toint(),
        img + SK_OFF,
        provisional.iterator.toint(),
        gmax.iterator.toint(),
        b,
        s,
        h,
        pitch,
        pitch,
        tiles,
        2 * units,
        qk_ctas,
        None,
        tile_pitch=STAGE,
    ).launch(grid=(qk_ctas, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)
    encode_kernel(
        provisional.iterator.toint(),
        gmax.iterator.toint(),
        q_sf.iterator.toint(),
        img + SKSF_OFF,
        score.iterator.toint(),
        b,
        h,
        tiles,
        qk_ctas,
        Int32(MIN_SCORE_LOG2),
        encode_ctas,
        tile_pitch=STAGE,
    ).launch(grid=(encode_ctas, 1, 1), block=(ENCODE_THREADS, 1, 1), stream=stream)


@cute.jit
def deco(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    rows: cute.Tensor,
    rotation: cute.Tensor,
    q4: cute.Tensor,
    q_sf: cute.Tensor,
    image: cute.Tensor,
    score: cute.Tensor,
    v_scale: cute.Tensor,
    basis: cute.Tensor,
    vmax: cute.Tensor,
    gmax: cute.Tensor,
    provisional: cute.Tensor,
    done: cute.Tensor,
    split_scratch: cute.Tensor,
    out: cute.Tensor,
    spare: Int32,
    qk_ctas: Int32,
    v_ctas: Int32,
    encode_ctas: Int32,
    full: Int32,
    split: Int32,
    middle: Int32,
    fused: Int32,
    stream: cuda.CUstream,
):
    b, s, h, _ = q.shape
    args = (
        q,
        k,
        v,
        rows,
        rotation,
        q4,
        image,
        q_sf,
        score,
        v_scale,
        basis,
        vmax,
        gmax,
        provisional,
        done,
        spare,
        qk_ctas,
        v_ctas,
        encode_ctas,
        stream,
    )
    if fused != 0:
        _prepare(*args, True)
    else:
        _prepare(*args, False)

    attn_kernel(
        q4.iterator,
        q_sf.iterator,
        score.iterator,
        v_scale.iterator,
        image.iterator,
        out.iterator,
        split_scratch.iterator,
        s,
        h,
        full,
        split,
        middle,
        None,
    ).launch(grid=(full + 2 * split, 1, 1), block=(NTHREADS, 1, 1), smem=SMEM_BYTES, stream=stream)
