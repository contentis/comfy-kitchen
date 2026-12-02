# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by Comfy Kitchen.

"""Host side that the preparation chains of the sm_120 kernels share: compile, launch sizes, scratch and the call.

The chain of a kernel package is its host function (<kernel package>/prep.py): basis launch, V pass, Q'/K' pass, encode.
"""

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from .basis import EIG_THREADS
from .encode import ENCODE_THREADS, encode_kernel
from .qk_pass import QK_THREADS, qk_kernel


def make_host(
    basis_kernel, v_kernel, v_threads: int, n_vout: int, k_image=(0, 0, None), v_options=()
) -> Callable:
    """Return the host function of the chain of a kernel package; every launch takes the shape at run time, so each of
    its two forms (FUSED: the V pass in the basis launch) compiles once per device and presence of lengths.

    * Basis launch (basis_kernel): per (batch, head) the Gram matrices of the sampled q and k tokens and their top-32
      eigenvectors; the other CTAs scan V for max|v - vbar| and, when the launch has room for it, run the V pass.
    * V pass (v_kernel, v_threads threads), otherwise.
    * Q'/K' pass: rotation, body and compensation channels in NVFP4, provisional block scales, group maxima.
    * Encode launch: group scales, the score-scale floor, score_scale, UE4M3 block scales.
    * The host takes four output addresses of the V pass after score_scale_p; the first n_vout go to the kernels.
      k_image = (codes offset, scales offset, pitch): K' goes to tile images, at these offsets from k4_p and ksf_p
      and that many bytes apart; without a pitch to k4 and k_sf.
    """

    @cute.jit
    def _host(
        q_p: Int64,
        k_p: Int64,
        v_p: Int64,
        rows_p: Int64,
        had_p: Int64,
        q4_p: Int64,
        k4_p: Int64,
        qsf_p: Int64,
        ksf_p: Int64,
        score_scale_p: Int64,
        vo0_p: Int64,
        vo1_p: Int64,
        vo2_p: Int64,
        vo3_p: Int64,
        ut_p: Int64,
        vmax_p: Int64,
        gmax_p: Int64,
        prov_p: Int64,
        done_p: Int64,
        lens_p: Int64,
        B: Int32,
        S: Int32,
        H: Int32,
        QP: Int32,
        KP: Int32,
        VP: Int32,
        NQK: Int32,
        T: Int32,
        msl: Int32,
        nspare: Int32,
        nqk_items: Int32,
        nqk_cta: Int32,
        nv_items: Int32,
        nv_cta: Int32,
        nenc_cta: Int32,
        rows_mode: Int32,
        stream: cuda.CUstream,
        FUSED: cutlass.Constexpr,
        LENS: cutlass.Constexpr,
    ):
        # LENS: the kernels read the lengths at lens_p in place and take the rows mode; otherwise both are None
        lens_p = lens_p if cutlass.const_expr(LENS) else None
        rows_mode = rows_mode if cutlass.const_expr(LENS) else None
        BH = B * H
        vout = (vo0_p, vo1_p, vo2_p, vo3_p)[:n_vout]
        k_codes, k_scales, k_pitch = k_image
        basis_kernel(
            q_p,
            k_p,
            v_p,
            rows_p,
            had_p,
            ut_p,
            vmax_p,
            done_p,
            *vout,
            B,
            S,
            H,
            QP,
            KP,
            VP,
            T,
            NQK,
            BH,
            nspare,
            FUSED,
            lens_p,
            rows_mode,
            *v_options,
        ).launch(grid=(BH + nspare, 1, 1), block=(EIG_THREADS, 1, 1), stream=stream)
        if cutlass.const_expr(not FUSED):
            v_kernel(
                v_p, vmax_p, *vout, S, H, VP, T, nspare, nv_items, nv_cta, lens_p, *v_options
            ).launch(grid=(nv_cta, 1, 1), block=(v_threads, 1, 1), stream=stream)
        qk_kernel(
            q_p,
            k_p,
            had_p,
            ut_p,
            q4_p,
            k4_p + k_codes,
            prov_p,
            gmax_p,
            B,
            S,
            H,
            QP,
            KP,
            T,
            nqk_items,
            nqk_cta,
            lens_p,
            tile_pitch=k_pitch,
        ).launch(grid=(nqk_cta, 1, 1), block=(QK_THREADS, 1, 1), stream=stream)
        encode_kernel(
            prov_p,
            gmax_p,
            qsf_p,
            ksf_p + k_scales,
            score_scale_p,
            B,
            H,
            T,
            nqk_cta,
            msl,
            nenc_cta,
            tile_pitch=k_pitch,
        ).launch(grid=(nenc_cta, 1, 1), block=(ENCODE_THREADS, 1, 1), stream=stream)

    return _host
