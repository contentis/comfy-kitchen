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

}  // namespace comfy
