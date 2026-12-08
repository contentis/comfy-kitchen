// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>

namespace {
constexpr int threads = 256, vectors = 16;
constexpr int page = threads * vectors;
constexpr int bytes_per_page = page * sizeof(uint4);
using Flag = cuda::atomic_ref<int, cuda::thread_scope_device>;

__global__ void move_overlap(uint4* dest, const uint4* src, int64_t count,
                             int* flags, int pages, int64_t displacement) {
    __shared__ int index;
    if (!threadIdx.x) {
        int ticket = Flag(flags[pages]).fetch_add(1, cuda::memory_order_relaxed);
        index = displacement > 0 ? pages - 1 - ticket : ticket;
    }
    __syncthreads();
    int64_t first = int64_t(index) * page;
    uint4 data[vectors];
#pragma unroll
    for (int j = 0; j < vectors; ++j) {
        int64_t i = first + threadIdx.x + j * threads;
        if (i < count) data[j] = src[i];
    }
    __syncthreads();
    if (!threadIdx.x) {
        Flag(flags[index]).store(1, cuda::memory_order_release);
        int64_t begin = max(int64_t(0), first + displacement);
        int64_t end = min(count, min(first + page, count) + displacement);
        // Only wait for pages intersecting this write's destination in source coordinates.
        for (int64_t p = begin / page; begin < end && p <= (end - 1) / page; ++p)
            if (p != index)
                while (!Flag(flags[p]).load(cuda::memory_order_acquire)) {}
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < vectors; ++j) {
        int64_t i = first + threadIdx.x + j * threads;
        if (i < count) dest[i] = data[j];
    }
}
}

extern "C" int64_t memmove_flag_count(int64_t bytes) {
    return 1 + (bytes + bytes_per_page - 1) / bytes_per_page;
}

extern "C" void launch_memmove(void* dst, const void* src, int64_t bytes,
                               void* flags, cudaStream_t stream) {
    if (bytes == 0 || dst == src) return;
    auto delta = int64_t(reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(src));
    int pages = memmove_flag_count(bytes) - 1;
    move_overlap<<<pages, threads, 0, stream>>>(
        static_cast<uint4*>(dst), static_cast<const uint4*>(src), bytes / sizeof(uint4),
        static_cast<int*>(flags), pages, delta / int64_t(sizeof(uint4)));
}
