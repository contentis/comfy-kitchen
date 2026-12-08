// SPDX-FileCopyrightText: Copyright (c) 2023 by FlashInfer team.
// SPDX-FileCopyrightText: Copyright (c) 2024 by SageAttention team.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace math {
constexpr float log2e = 0x1.715476p+0f;
constexpr float log2e_recp = 1.f / log2e;

__device__ __forceinline__ float i2f_exact(int32_t value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    constexpr int bias = 0x4b400000;
    return __int_as_float(bias + value) - __int_as_float(bias);
#else
    return __int2float_rn(value);
#endif
}

#define COMFY_SAGE_UNARY(name, instruction, type, reg) \
    __device__ __forceinline__ type name(type x) { \
        type result; \
        asm(instruction " %0,%1;" : "=" reg(result) : reg(x)); \
        return result; \
    }
COMFY_SAGE_UNARY(ptx_exp2, "ex2.approx.ftz.f32", float, "f")
COMFY_SAGE_UNARY(ptx_log2, "lg2.approx.ftz.f32", float, "f")
COMFY_SAGE_UNARY(ptx_rcp, "rcp.approx.ftz.f32", float, "f")
COMFY_SAGE_UNARY(rsqrt, "rsqrt.approx.ftz.f32", float, "f")
COMFY_SAGE_UNARY(tanh, "tanh.approx.f32", float, "f")
COMFY_SAGE_UNARY(exp_half_bits, "ex2.approx.f16", uint16_t, "h")
COMFY_SAGE_UNARY(exp_half2_bits, "ex2.approx.f16x2", uint32_t, "r")
COMFY_SAGE_UNARY(tanh_half_bits, "tanh.approx.f16", uint16_t, "h")
COMFY_SAGE_UNARY(tanh_half2_bits, "tanh.approx.f16x2", uint32_t, "r")
#undef COMFY_SAGE_UNARY

__device__ __forceinline__ half2 uint32_as_half2(uint32_t bits) {
    return __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
}

__device__ __forceinline__ uint32_t half2_as_uint32(half2 pair) {
    const __half2_raw raw = pair;
    return uint32_t(raw.x) | (uint32_t(raw.y) << 16);
}

__device__ __forceinline__ half ptx_exp2(half x) {
    return __ushort_as_half(exp_half_bits(__half_as_ushort(x)));
}

__device__ __forceinline__ half2 ptx_exp2(half2 x) {
    return uint32_as_half2(exp_half2_bits(half2_as_uint32(x)));
}

__device__ __forceinline__ half tanh(half x) {
    return __ushort_as_half(tanh_half_bits(__half_as_ushort(x)));
}

__device__ __forceinline__ half2 tanh(half2 x) {
    return uint32_as_half2(tanh_half2_bits(half2_as_uint32(x)));
}

template<class T>
__device__ __forceinline__ T shfl_xor_sync(T x, int delta) {
    return __shfl_xor_sync(~0u, x, delta);
}
}
