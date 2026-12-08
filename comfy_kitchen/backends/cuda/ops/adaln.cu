// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "utils.cuh"
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include <climits>

namespace {
template<class T, int Width>
struct alignas(sizeof(T) * Width) Vector { T v[Width]; };

template<class T, bool Center, bool Warp, int Width>
__global__ void normalize(const Vector<T, Width>* x, const Vector<T, Width>* scale,
    const Vector<T, Width>* shift, Vector<T, Width>* out, int rows, int width,
    int scale_group, int shift_group, float eps) {
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = Warp ? blockIdx.x * 8 + warp : blockIdx.x;
    if (row >= rows) return;
    x += int64_t(row) * width;
    out += int64_t(row) * width;
    scale += int64_t(comfy::modulation_row(row, scale_group, rows)) * width;
    shift += int64_t(comfy::modulation_row(row, shift_group, rows)) * width;
    unsigned start = Warp ? lane : threadIdx.x;
    constexpr int step = Warp ? 32 : 256;
    float sum = 0, square = 0;
    for (int i = start; i < width; i += step) {
        auto values = x[i];
#pragma unroll
        for (int j = 0; j < Width; ++j) {
            float value = float(values.v[j]);
            if constexpr (Center) sum += value;
            square += value * value;
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        if constexpr (Center) sum += __shfl_down_sync(0xffffffff, sum, delta);
        square += __shfl_down_sync(0xffffffff, square, delta);
    }
    if constexpr (Warp) {
        sum = __shfl_sync(0xffffffff, sum, 0);
        square = __shfl_sync(0xffffffff, square, 0);
    } else {
        __shared__ float2 partial[8];
        if (!lane) partial[warp] = make_float2(sum, square);
        __syncthreads();
        sum = square = 0;
        for (auto v : partial) {
            sum += v.x;
            square += v.y;
        }
    }
    const float inverse_size = 1.f / (width * Width);
    const float mean = Center ? sum * inverse_size : 0.f;
    float variance = square * inverse_size;
    if constexpr (Center) variance = fmaxf(variance - mean * mean, 0.f);
    float rstd = rsqrtf(variance + eps);
    for (int i = start; i < width; i += step) {
        auto a = x[i], b = scale[i], c = shift[i];
#pragma unroll
        for (int j = 0; j < Width; ++j)
            a.v[j] = comfy::from_float<T>((float(a.v[j]) - mean) * rstd * (1.f + float(b.v[j])) + float(c.v[j]));
        out[i] = a;
    }
}

template<class T, bool Center, bool Warp, int Width>
void launch(const void* x, const void* scale, const void* shift, void* out,
            int rows, int cols, int sg, int hg, float eps, cudaStream_t stream) {
    using V = Vector<T, Width>;
    normalize<T, Center, Warp, Width><<<Warp ? (int64_t(rows)+7)/8 : rows, 256, 0, stream>>>(
        static_cast<const V*>(x), static_cast<const V*>(scale), static_cast<const V*>(shift),
        static_cast<V*>(out), rows, cols / Width, sg, hg, eps);
}
}

extern "C" void launch_adaln_kernel(const void* x, const void* scale, const void* shift, void* out,
    int64_t rows, int64_t cols, int64_t sg, int64_t hg, float eps,
    int dtype, bool center, cudaStream_t stream) {
    if (rows > INT_MAX || cols > INT_MAX || sg > INT_MAX || hg > INT_MAX)
        throw std::runtime_error("adaln dimensions exceed CUDA kernel int32 indexing limits");
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        DISPATCH_BOOL(center, Center, [&] {
            auto aligned = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scale) |
                            reinterpret_cast<uintptr_t>(shift) | reinterpret_cast<uintptr_t>(out)) % 16 == 0;
            auto run = rows <= 1024 ? launch<T, Center, true, 1> :
                aligned && cols % (16 / sizeof(T)) == 0 ? launch<T, Center, false, 16 / sizeof(T)> :
                launch<T, Center, false, 1>;
            run(x, scale, shift, out, rows, cols, sg, hg, eps, stream);
        });
    });
    if (auto error = cudaGetLastError(); error != cudaSuccess)
        throw std::runtime_error(std::string("adaln kernel launch failed: ") + cudaGetErrorString(error));
}
