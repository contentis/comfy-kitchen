// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace comfy::rope {
template<class T> struct alignas(2 * sizeof(T)) Pair { T x, y; };

template<bool Split, bool Contiguous>
__device__ __forceinline__ int64_t head_step(int64_t stride) {
    if constexpr (!Split && Contiguous)
        return 1;
    return stride;
}

template<class T, bool Split, bool Contiguous>
__device__ __forceinline__ void load_head_pair(
    const T* row, int i, int pairs, int64_t stride, T& a, T& b) {
    const int64_t step = head_step<Split, Contiguous>(stride);
    row += int64_t(i) * step * (Split ? 1 : 2);
    if constexpr (Contiguous && !Split) {
        const auto values = *reinterpret_cast<const Pair<T>*>(row);
        a = values.x;
        b = values.y;
    } else {
        a = *row;
        b = row[step * (Split ? pairs : 1)];
    }
}

template<class T, bool Split, bool Contiguous>
__device__ __forceinline__ void store_head_pair(
    T* row, int i, int pairs, int64_t stride, T a, T b) {
    const int64_t step = head_step<Split, Contiguous>(stride);
    row += int64_t(i) * step * (Split ? 1 : 2);
    if constexpr (Contiguous && !Split)
        *reinterpret_cast<Pair<T>*>(row) = Pair<T>{a, b};
    else {
        *row = a;
        row[step * (Split ? pairs : 1)] = b;
    }
}

template<class T, bool Contiguous>
__device__ __forceinline__ float rms_sum(const T* row, int width, int64_t stride, int lane) {
    float square_sum = 0;
    for (int d = lane; d < width; d += warpSize) {
        float x = float(row[d * (Contiguous ? 1 : stride)]);
        square_sum = fmaf(x, x, square_sum);
    }
#pragma unroll
    for (int bit = 4; bit >= 0; --bit)
        square_sum += __shfl_down_sync(~0u, square_sum, 1 << bit);
    return __shfl_sync(~0u, square_sum, 0);
}

template<class T>
__device__ __forceinline__ void load_rotation(
    const T* freq, int64_t offset, int64_t row_stride, int64_t col_stride,
    T& aa, T& ab, T& ba, T& bb) {
    auto first = freq + offset;
    auto second = first + row_stride;
    aa = *first;
    ab = first[col_stride];
    ba = *second;
    bb = second[col_stride];
}

template<class T>
__device__ __forceinline__ void rotate(T a, T b, T aa, T ab, T ba, T bb, T& x, T& y) {
    x = aa * a + ab * b;
    y = ba * a + bb * b;
}
}
