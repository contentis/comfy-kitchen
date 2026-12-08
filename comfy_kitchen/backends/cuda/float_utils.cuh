// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "utils.cuh"

namespace comfy {
__device__ __forceinline__ float warp_reduce_fmax(float value) {
#pragma unroll
    for (int bit = 4; bit >= 0; --bit)
        value = fmaxf(__shfl_xor_sync(~0u, value, 1 << bit), value);
    return value;
}

__device__ __forceinline__ int8_t float_to_int8_rn(float value) {
    int result;
    asm("cvt.rni.sat.s8.f32 %0,%1;" : "=r"(result) : "f"(value));
    return int8_t(result);
}

__device__ __forceinline__ int8_t quant_int8_rcp(float value, float inverse) {
    return float_to_int8_rn(value * inverse);
}

__device__ __forceinline__ int8_t quant_int8(float value, float scale) {
    return quant_int8_rcp(value, 1.0f / scale);
}

__device__ __forceinline__ void store4_i8(int8_t* output, int8_t a, int8_t b, int8_t c, int8_t d) {
    auto bytes = make_uchar4(a, b, c, d);
    *reinterpret_cast<uchar4*>(output) = bytes;
}

template<class T> __device__ __forceinline__ T from_float(float v) {
    return T(v);
}

template<int Magnitude> struct QuantLimit {
    static constexpr float max = Magnitude;
    static constexpr float max_inverse = 1.f / Magnitude;
};

template<class T> struct FP8LimitsTrait;
template<> struct FP8LimitsTrait<__nv_fp8_e4m3> : QuantLimit<448> {};
template<> struct FP8LimitsTrait<__nv_fp8_e5m2> : QuantLimit<57344> {};

#if CUDA_VERSION >= 12080
template<class T> struct FP4LimitsTrait;
template<> struct FP4LimitsTrait<__nv_fp4x2_storage_t> : QuantLimit<6> {};

template<class T> __device__ __forceinline__ const T* load_f16x2(const T* p) { return p; }
template<class T> __device__ __forceinline__ const T* load_f16x4(const T* p) { return p; }
template<class T> __device__ __forceinline__ const T* load_f16x8(const T* p) { return p; }
template<class T> __device__ __forceinline__ const T* load_f8x4(const T* p) { return p; }
template<class T> __device__ __forceinline__ const T* load_f8x8(const T* p) { return p; }

template<bool HighFirst>
__device__ __forceinline__ uint8_t fp4_pair(float a, float b) {
    if constexpr (HighFirst) {
        const float temp = a;
        a = b;
        b = temp;
    }
    return __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}

template<class T, bool HighFirst = true>
__device__ __forceinline__ void store_fp4x2(T* output, size_t index, float a, float b) {
    reinterpret_cast<uint8_t*>(output + index)[0] = fp4_pair<HighFirst>(a, b);
}

template<class T, bool HighFirst = true>
__device__ __forceinline__ void store_fp4x4(T* output, size_t index, float a, float b, float c, float d) {
    auto bits = unsigned(fp4_pair<HighFirst>(a, b)) + (unsigned(fp4_pair<HighFirst>(c, d)) << 8);
    *reinterpret_cast<uint16_t*>(output + 2 * index) = bits;
}

__device__ __forceinline__ size_t scale_factor_swizzled_offset(size_t row, size_t col, uint32_t cols) {
    const size_t block = row / 128 * ((size_t(cols) + 3) / 4) + col / 4;
    return block * 512 + (row & 31) * 16 + (row / 32 & 3) * 4 + (col & 3);
}
#endif

namespace quantization {
template<class T, int N> union Group {
    uint4 vectors[(N * sizeof(T) + 15) / 16];
    uint64_t words[(N * sizeof(T) + 7) / 8];
    T values[N];
    __device__ Group() {}
};

template<class T, int N, bool Masked>
__device__ __forceinline__ Group<T, N> load_group(
    const T* input, uint64_t group, uint64_t cols, uint64_t rows, uint64_t source_cols) {
    Group<T, N> result;
    if constexpr (!Masked) {
        auto row = input + group * N;
        if constexpr (N * sizeof(T) == 8) {
            result.words[0] = *reinterpret_cast<const uint64_t*>(row);
        } else {
            auto source = reinterpret_cast<const uint4*>(row);
#pragma unroll
            for (int i = 0; i < N * sizeof(T) / 16; ++i)
                result.vectors[i] = source[i];
        }
    } else {
        // The padded row width is a multiple of N.
        const uint64_t start = group * N;
        const uint64_t row = start / cols;
        const uint64_t col = start % cols;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const uint64_t c = col + i;
            result.values[i] = row < rows && c < source_cols ? input[row * source_cols + c] : T(0.f);
        }
    }
    return result;
}

template<class T, int N>
__device__ __forceinline__ float group_absmax(const Group<T, N>& group) {
    using Pair = std::conditional_t<std::is_same_v<T, __half>, __half2, __nv_bfloat162>;
    auto source = reinterpret_cast<const Pair*>(group.values);
    Pair high = __habs2(source[0]);
#pragma unroll
    for (int i = 1; i < N / 2; ++i)
        high = __hmax2(__habs2(source[i]), high);
    return static_cast<float>(__hmax(high.x, high.y));
}

inline int block_size(int64_t chunks, int preferred) {
    const auto count = static_cast<uint64_t>(chunks);
    if (!count)
        return preferred;
    while ((count % preferred) != 0)
        preferred >>= 1;
    return preferred;
}
}
}
