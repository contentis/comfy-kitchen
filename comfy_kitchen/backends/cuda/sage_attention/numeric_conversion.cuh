// SPDX-FileCopyrightText: Copyright (c) 2024 by SageAttention team.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cuda_fp8.h>
#include "../float_utils.cuh"
#include "math.cuh"

using comfy::float_to_int8_rn;

__device__ __forceinline__ void unpack_half2_from_uint32_to_float(float* dest, uint32_t bits) {
    auto values = __half22float2(math::uint32_as_half2(bits));
    dest[0] = values.x;
    dest[1] = values.y;
}

template<__nv_fp8_interpretation_t Format, class T>
__device__ __forceinline__ uint16_t encode_fp8x2(const T* in) {
#if CUDA_VERSION >= 12040 && __CUDA_ARCH__ >= 890
    if constexpr (std::is_same_v<T, float>)
        return __nv_cvt_float2_to_fp8x2(make_float2(in[0], in[1]), __NV_SATFINITE, Format);
    else {
        const __half2_raw raw = math::uint32_as_half2(*in);
        return __nv_cvt_halfraw2_to_fp8x2(raw, __NV_SATFINITE, Format);
    }
#else
    __brkpt();
    return 0;
#endif
}

template<__nv_fp8_interpretation_t Format, class T>
__device__ __forceinline__ void encode_fp8x4(uint32_t* dest, const T* lo, const T* hi) {
    *dest = uint32_t(encode_fp8x2<Format>(lo)) | (uint32_t(encode_fp8x2<Format>(hi)) << 16);
}

template<__nv_fp8_interpretation_t Format>
__device__ __forceinline__ void decode_fp8x4(uint32_t* lo, uint32_t* hi, const uint32_t* in) {
#if CUDA_VERSION >= 12040 && __CUDA_ARCH__ >= 890
    *lo = math::half2_as_uint32(half2(__nv_cvt_fp8x2_to_halfraw2(*in, Format)));
    *hi = math::half2_as_uint32(half2(__nv_cvt_fp8x2_to_halfraw2(*in >> 16, Format)));
#else
    __brkpt();
#endif
}

#define COMFY_SAGE_FP8_CONVERSIONS(suffix, flavor) \
    __device__ __forceinline__ void floatx4_to_##suffix##x4(uint32_t* dest, float* a, float* b) { \
        encode_fp8x4<flavor>(dest, a, b); \
    } \
    __device__ __forceinline__ void halfx4_to_##suffix##x4(uint32_t* dest, uint32_t* a, uint32_t* b) { \
        encode_fp8x4<flavor>(dest, a, b); \
    } \
    __device__ __forceinline__ void suffix##x4_to_halfx4(uint32_t* a, uint32_t* b, uint32_t* src) { \
        decode_fp8x4<flavor>(a, b, src); \
    }
COMFY_SAGE_FP8_CONVERSIONS(e4m3, __NV_E4M3)
COMFY_SAGE_FP8_CONVERSIONS(e5m2, __NV_E5M2)
#undef COMFY_SAGE_FP8_CONVERSIONS
