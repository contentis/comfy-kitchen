// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if CUDA_VERSION >= 12080
#include <cuda_fp4.h>
#endif
#include <cstdint>
#include <type_traits>
#include <mutex>
#include <stdexcept>
#include <string>

#ifdef _MSC_VER
#include <intrin.h>
#ifndef __builtin_assume
#define __builtin_assume(x) __assume(x)
#endif
#ifndef __builtin_clz
inline int __builtin_clz(unsigned value) {
    unsigned long highest;
    return _BitScanReverse(&highest, value) ? 31 - int(highest) : 32;
}
#endif
#endif

namespace comfy {
constexpr int kThreadsPerWarp = 32;

inline void check_cuda_status(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(status));
}
#define CUDA_CHECK(call) ::comfy::check_cuda_status(call)

__device__ __forceinline__ int modulation_row(int row, int group, int n_rows) {
    if (group == n_rows)
        return 0;
    return (group & (group - 1)) == 0 ? row >> (__ffs(group) - 1) : row / group;
}

static __device__ __constant__ float gemm_coefficients[]{0.f, 1.f};
static inline float* gemm_coefficient(int index) {
    void* address;
    CUDA_CHECK(cudaGetSymbolAddress(&address, gemm_coefficients));
    return static_cast<float*>(address) + index;
}

static inline float* GetScalarOne() { return gemm_coefficient(1); }
static inline float* GetScalarZero() { return gemm_coefficient(0); }

namespace optimized {
inline bool aligned_to(const void* ptr, uintptr_t alignment) {
    return !(reinterpret_cast<uintptr_t>(ptr) % alignment);
}
}
}
