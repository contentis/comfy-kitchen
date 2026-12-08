// SPDX-FileCopyrightText: Copyright (c) 2023 by FlashInfer team.
// SPDX-FileCopyrightText: Copyright (c) 2024 by SageAttention team.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace cp_async {
enum class PrefetchMode { kNoPrefetch, kPrefetch };
enum class SharedMemFillMode { kFillZero, kNoFill };

__device__ __forceinline__ void commit_group() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template<size_t Remaining>
__device__ __forceinline__ void wait_group() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(Remaining) : "memory");
#endif
}

template<PrefetchMode Prefetch, SharedMemFillMode Fill, class T>
__device__ __forceinline__ void pred_load_128b(T* dst, const T* src, bool active) {
    if constexpr (Fill == SharedMemFillMode::kNoFill) {
        if (!active)
            return;
    }
#if __CUDA_ARCH__ >= 800
    const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int count = active ? 16 : 0;
    if constexpr (Prefetch == PrefetchMode::kPrefetch)
        asm volatile("cp.async.cg.shared.global.L2::128B [%0],[%1],16,%2;"
                     :: "r"(address), "l"(src), "r"(count) : "memory");
    else
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                     :: "r"(address), "l"(src), "r"(count) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = active ? *reinterpret_cast<const uint4*>(src) : uint4{};
#endif
}

template<PrefetchMode Prefetch, class T>
__device__ __forceinline__ void load_128b(T* dst, const T* src) {
    pred_load_128b<Prefetch, SharedMemFillMode::kNoFill>(dst, src, true);
}
}
