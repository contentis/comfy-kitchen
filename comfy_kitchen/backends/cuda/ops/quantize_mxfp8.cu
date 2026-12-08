// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include "utils.cuh"

namespace {
template<class T, bool Pad>
__global__ void encode_mx(const T* in, uint8_t* out, uint8_t* exponents, int64_t cols,
                          int64_t raw_rows, int64_t raw_cols) {
    const uint64_t chunk = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    auto v = comfy::quantization::load_group<T, 16, Pad>(in, chunk, cols, raw_rows, raw_cols);
    float peak = comfy::quantization::group_absmax(v);
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
    const auto exponent = __nv_cvt_float_to_e8m0(__fdividef(peak, 448.f), __NV_SATFINITE, cudaRoundPosInf);
    const auto group = chunk / 2, groups_per_row = uint64_t(cols / 32);
    if (!(chunk & 1))
        exponents[comfy::scale_factor_swizzled_offset(group / groups_per_row, group % groups_per_row, groups_per_row)] = exponent;
    const float reciprocal = __uint_as_float(uint32_t(254 - exponent) << 23);
    union { uint4 bytes; uint16_t pair[8]; } result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float a = fminf(448.f, fmaxf(-448.f, float(v.values[2*i]) * reciprocal));
        float b = fminf(448.f, fmaxf(-448.f, float(v.values[2*i+1]) * reciprocal));
        result.pair[i] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    }
    reinterpret_cast<uint4*>(out)[chunk] = result.bytes;
}
}

extern "C" void launch_quantize_mxfp8_kernel(const void* input, void* output, void* scales,
        int64_t rows, int64_t cols, int64_t raw_rows, int64_t raw_cols, int dtype, cudaStream_t stream) {
    if (!rows || !cols) return;
    if (rows % 32 || cols % 32)
        throw std::runtime_error("num_rows and num_cols must be divisible by 32 for MXFP8 block quantization");
    const int64_t chunks = rows * cols / 16;
    int threads = comfy::quantization::block_size(chunks, rows * cols <= 67108864 ? 128 : 256);
    DISPATCH_HALF_DTYPE(dtype, T, [&] {
        bool pad = rows != raw_rows || cols != raw_cols || !comfy::optimized::aligned_to(input, 16);
        auto kernel = pad ? encode_mx<T, true> : encode_mx<T, false>;
        kernel<<<chunks / threads, threads, 0, stream>>>(static_cast<const T*>(input),
            static_cast<uint8_t*>(output), static_cast<uint8_t*>(scales), cols, raw_rows, raw_cols);
    });
    CUDA_CHECK(cudaGetLastError());
}
