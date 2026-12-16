// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_bf16.h>

namespace comfy {

// Apply after normalization and before the quantizer computes any scale.
struct Bf16Modulation {
    const __nv_bfloat16* scale;

    __device__ __forceinline__ float operator()(float value, int col) const {
        const auto factor = __float2bfloat16_rn(1.f + __bfloat162float(scale[col]));
        const auto x = __float2bfloat16_rn(value);
        return __bfloat162float(__float2bfloat16_rn(__bfloat162float(x) * __bfloat162float(factor)));
    }
};

// Merge 128 partial sums in the order used by PyTorch vectorized RMSNorm.
__device__ __forceinline__ float rms_rstd_from_squares(float sigma2, int K, float eps, float* buf) {
    const int tid = threadIdx.x;
    if (tid < 128) {
        for (int offset = 32 / 2; offset > 0; offset >>= 1) {
            sigma2 = sigma2 + __shfl_down_sync(0xffffffffu, sigma2, offset);
        }
    }
    const int lane = tid & (32 - 1);
    const int wid = tid >> 5;
    // inter-warp merge over warps 0..3 in torch's order
    for (int offset = 2; offset > 0; offset /= 2) {
        if (lane == 0 && wid >= offset && wid < 2 * offset) buf[wid - offset] = sigma2;
        __syncthreads();
        if (lane == 0 && wid < offset) sigma2 = sigma2 + buf[wid];
        __syncthreads();
    }
    // IEEE divide like torch's; --use_fast_math would make it approximate
    if (tid == 0) buf[4] = __fdiv_rn(sigma2, static_cast<float>(K));
    __syncthreads();
    return rsqrtf(buf[4] + eps);
}

}  // namespace comfy
