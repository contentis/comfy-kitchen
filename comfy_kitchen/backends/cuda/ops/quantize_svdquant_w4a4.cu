// SPDX-License-Identifier: Apache-2.0
#include "svdquant_utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {
template<class T>
__global__ void quantize(const T* x, const T* smooth, int8_t* packed, T* scales,
                         int rows, int padded, int width, int limit, int lower) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= padded)
        return;

    for (int group = 0; group < width / 64; ++group) {
        const int col = group * 64 + 2 * lane;
        float value[2]{};
        if (row < rows) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float s = float(smooth[col + i]);
                value[i] = float(x[int64_t(row) * width + col + i]) *
                           (fabsf(s) > 1e-10f ? 1.f / s : 0.f);
            }
        }
        float peak = comfy::svdquant::warp_absmax(fmaxf(fabsf(value[0]), fabsf(value[1])));
        float scale = fmaxf(peak / limit, 1e-10f);
        float inverse = 1.f / scale;
        int a = max(lower, min(limit, __float2int_rn(value[0] * inverse)));
        int b = max(lower, min(limit, __float2int_rn(value[1] * inverse)));
        packed[int64_t(row) * (width / 2) + col / 2] = comfy::svdquant::pack_int4_pair(a, b);
        if (!lane)
            scales[int64_t(group) * padded + row] = T(row < rows ? scale : 0.f);
    }
}
}

extern "C" void launch_svdquant_quantize_w4a4_kernel(
    const void* x, const void* smooth, const void*, void* packed, void* scales, void*,
    int rows, int padded, int width, int, int dtype, int unsigned_activation, cudaStream_t stream) {
    if (width % 64 || padded <= 0)
        return;
    auto run = [&](auto type) {
        using T = decltype(type);
        quantize<<<(padded + 3) / 4, 128, 0, stream>>>(
            static_cast<const T*>(x), static_cast<const T*>(smooth), static_cast<int8_t*>(packed),
            static_cast<T*>(scales), rows, padded, width, unsigned_activation ? 15 : 7,
            unsigned_activation ? 0 : -7);
    };
    if (dtype == 1) run(half{});
    if (dtype == 2) run(nv_bfloat16{});
}
