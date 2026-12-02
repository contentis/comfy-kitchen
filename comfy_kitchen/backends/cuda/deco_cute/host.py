# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

import cuda.bindings.driver as cuda

from .constants import HEAD_DIM
from .tcgen05.fp8pv.kernel import PingPongAttention
from .tcgen05.fp8pv.softmax import MIN_SCORE_LOG2
from .tcgen05.fp8pv.v_pass import V_CTAS_PER_SM, V_THREADS, v_encode_kernel, v_scan_kernel
from .tcgen05.prep.basis import EIG_THREADS, clear_kernel, eig_kernel
from .tcgen05.prep.encode import encode_kernel, encode_threads
from .tcgen05.prep.qk_pass import QK_THREADS, X_STAGES, qk_kernel


def _gemm_view(t: cute.Tensor) -> cute.Tensor:
    """Return the view (S, D, (H, B)) of a tensor [B, S, H, D]."""
    return cute.make_tensor(
        t.iterator, cute.group_modes(cute.select(t.layout, mode=[1, 3, 2, 0]), 2, 4)
    )


def make_host(sms):
    attention = PingPongAttention(sms, 32, cluster_m=1, split=False, pdl=False)

    paired = PingPongAttention(sms, 32, cluster_m=2, split=False, pdl=False)
    split = PingPongAttention(sms, 32, cluster_m=1, split=True, pdl=False)

    @cute.jit
    def deco(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        rows: cute.Tensor,
        rot: cute.Tensor,
        q4: cute.Tensor,
        k4: cute.Tensor,
        qs: cute.Tensor,
        ks: cute.Tensor,
        score: cute.Tensor,
        v8: cute.Tensor,
        mean: cute.Tensor,
        vs: cute.Tensor,
        maxima: cute.Tensor,
        basis: cute.Tensor,
        qt: cute.Tensor,
        kt: cute.Tensor,
        out: cute.Tensor,
        scratch: cute.Tensor,
        full: Int32,
        parts: Int32,
        slots: Int32,
        stream: cuda.CUstream,
    ):
        b, s, h, _ = q.shape
        tiles = cute.ceil_div(s, 128)
        bh = b * h
        units = b * tiles
        pitch = h * 256
        count = rows.shape[0]
        v_grid = cutlass.min(4 * sms, units)
        qgrid = cutlass.min(sms, 2 * bh * tiles)
        egrid = cutlass.min(4 * sms, bh * tiles)
        ntiles = bh * tiles * 2
        min_prod = HEAD_DIM * 2.0**MIN_SCORE_LOG2
        clear_kernel(maxima).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
        eig = eig_kernel(
            q,
            k,
            rows,
            rot,
            basis,
            s,
            h,
            pitch,
            pitch,
            count,
            cute.ceil_div(count, 256),
            Int64(0),
            32,
            None,
        )
        scan = v_scan_kernel(v, mean, maxima, s, h, pitch, tiles, units, Int64(0), False)
        ve = v_encode_kernel(v, v8, mean, maxima, s, h, pitch, tiles, units, Int64(0), False)
        eig.launch(grid=(bh, 1, 1), block=(EIG_THREADS, 1, 1), use_pdl=True, stream=stream)
        scan.launch(
            grid=(v_grid, 1, 1),
            block=(V_THREADS, 1, 1),
            min_blocks_per_mp=V_CTAS_PER_SM,
            use_pdl=True,
            stream=stream,
        )
        ve.launch(
            grid=(v_grid, 1, 1),
            block=(V_THREADS, 1, 1),
            min_blocks_per_mp=V_CTAS_PER_SM,
            stream=stream,
        )
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (128, 128),
            tcgen05.OperandSource.SMEM,
        )
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (128, 128, 128), BFloat16, X_STAGES)
        op = cpasync.CopyBulkTensorTileG2SOp()
        tma_q = cute.nvgpu.make_tiled_tma_atom_A(
            op, _gemm_view(q), a_layout, (128, 128, 128), tiled_mma
        )
        tma_k = cute.nvgpu.make_tiled_tma_atom_A(
            op, _gemm_view(k), a_layout, (128, 128, 128), tiled_mma
        )
        qk_args = (tiled_mma, tma_q, tma_k, rot, basis, q4, k4, qt, kt, maxima)
        qkp = qk_kernel(*qk_args, s, h, tiles, ntiles, 32)
        qkp.launch(grid=(qgrid, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)
        encode_kernel(qt, kt, qs, ks, maxima, score, bh * tiles, vs, min_prod, 32).launch(
            grid=(egrid, 1, 1), block=(encode_threads(32), 1, 1), stream=stream
        )
        # The output buffer and all intermediates are freshly allocated and 256-byte aligned.
        ptrs = (
            cute.recast_ptr(q4.iterator, dtype=cutlass.Float4E2M1FN),
            cute.recast_ptr(k4.iterator, dtype=cutlass.Float4E2M1FN),
            cute.recast_ptr(qs.iterator, dtype=cutlass.Float8E4M3FN),
            cute.recast_ptr(ks.iterator, dtype=cutlass.Float8E4M3FN),
        )
        args = (
            ptrs,
            v8.iterator,
            mean.iterator,
            out.iterator,
            s,
            h,
            b,
            score.iterator.toint(),
            vs.iterator.toint(),
            full,
        )
        whole = (Int32(1), Int64(0), Int64(0), Int64(0), stream)
        if full > 0:
            if (
                (cute.ceil_div(s, 256) % 2 == 0)
                & (full % 2 == 0)
                & (cutlass.min(sms, full) % 2 == 0)
            ):
                paired(*args, *whole)
            else:
                attention(*args, *whole)
        if slots > 0:
            base = scratch.iterator.toint()
            ml = base + Int64(slots) * (128 * 128 * 4)
            flags = ml + Int64(slots) * (256 * 4)
            split(*args, parts, base, ml, flags, stream)

    return deco
