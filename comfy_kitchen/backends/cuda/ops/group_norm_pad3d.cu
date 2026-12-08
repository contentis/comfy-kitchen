// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"

namespace {
constexpr int chunk_pixels = 1024;
constexpr int block_size = 256;
constexpr int vector_size = 8;

template<class T>
union PixelVector {
    uint4 bits;
    T values[vector_size];
    __device__ PixelVector() {}
};

template<class T>
__global__ void sum_pixels(const T* x, float2* scratch, int channels, int height, int width,
                           int64_t pitch) {
    int vectors = channels / vector_size;
    int lane = threadIdx.x % vectors;
    int pixel_lane = threadIdx.x / vectors;
    int pixel_lanes = blockDim.x / vectors;
    int64_t begin = int64_t(blockIdx.x) * chunk_pixels;
    int64_t end = min(begin + chunk_pixels, int64_t(height) * width);
    const T* frame = x + blockIdx.y * int64_t(height) * pitch + lane * vector_size;
    float sum[vector_size]{}, squares[vector_size]{};
    for (int64_t pixel = begin + pixel_lane; pixel < end; pixel += pixel_lanes) {
        PixelVector<T> raw;
        raw.bits = *reinterpret_cast<const uint4*>(frame + (pixel / width) * pitch + (pixel % width) * channels);
#pragma unroll
        for (int i = 0; i < vector_size; ++i) {
            float v = float(raw.values[i]);
            sum[i] += v;
            squares[i] += v * v;
        }
    }
    __shared__ float2 sums[vector_size][block_size];
#pragma unroll
    for (int i = 0; i < vector_size; ++i)
        sums[i][threadIdx.x] = make_float2(sum[i], squares[i]);
    __syncthreads();
    if (pixel_lane == 0) {
        auto slot = scratch + (int64_t(blockIdx.y) * gridDim.x + blockIdx.x) * channels + lane * vector_size;
#pragma unroll
        for (int i = 0; i < vector_size; ++i) {
            float2 result{};
            for (int j = lane; j < blockDim.x; j += vectors) {
                result.x += sums[i][j].x;
                result.y += sums[i][j].y;
            }
            slot[i] = result;
        }
    }
}

__global__ void group_stats(const float2* scratch, float2* stats, int channels_per_group,
                            int chunks, double pixels, float eps) {
    int groups = blockDim.x;
    int channels = channels_per_group * groups;
    const float2* group = scratch + int64_t(blockIdx.x) * chunks * channels +
                          threadIdx.x * channels_per_group;
    double sum = 0, squares = 0;
    for (int j = 0; j < chunks; ++j) {
        for (int c = 0; c < channels_per_group; ++c) {
            float2 pair = group[c];
            sum += pair.x;
            squares += pair.y;
        }
        group += channels;
    }
    double count = pixels * channels_per_group, mean = sum / count;
    float variance = float(fmax(0., squares / count - mean * mean));
    stats[blockIdx.x * groups + threadIdx.x] = make_float2(float(mean), rsqrtf(variance + eps));
}

template<class T>
void collect(const T* x, float2* scratch, float2* stats, int frames, int c, int h, int w,
             int g, float eps, int64_t pitch, cudaStream_t stream) {
    int chunks = (int64_t(h) * w + chunk_pixels - 1) / chunk_pixels;
    int vectors = c / vector_size;
    sum_pixels<<<dim3(chunks, frames), block_size / vectors * vectors, 0, stream>>>(x, scratch, c, h, w, pitch);
    group_stats<<<frames, g, 0, stream>>>(scratch, stats, c / g, chunks, double(h) * w, eps);
}

__device__ int reflect(int index, int size) {
    return index >= size ? 2 * size - 2 - index : abs(index);
}

template<class T>
__global__ void pad(const T* x, const T* gamma, const T* beta, T* out, const float2* stats,
                    int channels, int frames, int height, int width, int groups,
                    int padded_h, int padded_w, int left, int top, int front, bool silu,
                    bool zero_pad, int64_t pitch) {
    int output_frames = frames + front;
    int t = blockIdx.y % output_frames - front;
    int source_frame = blockIdx.y / output_frames * frames + t;
    int64_t vectors_per_frame = int64_t(padded_h) * padded_w * channels / vector_size;
    int64_t vector = int64_t(blockIdx.x) * block_size + threadIdx.x;
    extern __shared__ float affine[];

    if (t >= 0 && gamma) {
        for (int c = threadIdx.x; c < channels; c += block_size) {
            float2 st = stats[source_frame * groups + c / (channels / groups)];
            float a = float(gamma[c]) * st.y;
            affine[c] = a;
            affine[c + channels] = float(beta[c]) - st.x * a;
        }
        __syncthreads();
    }
    if (vector >= vectors_per_frame)
        return;
    int64_t offset = vector * vector_size;
    int64_t pixel = offset / channels;
    int c = offset % channels;
    int y = pixel / padded_w - top, col = pixel % padded_w - left;
    PixelVector<T> result;
    result.bits = make_uint4(0, 0, 0, 0);
    if (t >= 0 && (!zero_pad || (unsigned(y) < unsigned(height) && unsigned(col) < unsigned(width)))) {
        int64_t source = (int64_t(source_frame) * height + reflect(y, height)) * pitch +
                         int64_t(reflect(col, width)) * channels + c;
        result.bits = *reinterpret_cast<const uint4*>(x + source);
        if (gamma || silu) {
#pragma unroll
            for (int i = 0; i < vector_size; ++i) {
                float value = float(result.values[i]);
                if (gamma)
                    value = float(T(affine[c + i] * value + affine[channels + c + i]));
                if (silu)
                    value /= 1.f + expf(-value);
                result.values[i] = T(value);
            }
        }
    }
    reinterpret_cast<uint4*>(out)[blockIdx.y * vectors_per_frame + vector] = result.bits;
}

bool channels_ok(int c, int g) {
    return c > 0 && c <= 2048 && c % vector_size == 0 && g > 0 && g <= 1024 && c % g == 0;
}
}

extern "C" void launch_group_norm_stats3d(
    const void* x, void* scratch, void* stats, int b, int c, int t, int h, int w, int g,
    float eps, int64_t pitch, int dtype, cudaStream_t stream) {
    if (!channels_ok(c, g))
        throw std::runtime_error("group_norm_stats3d: unsupported channel/group count");
    if (int64_t(b) * t > 65535)
        throw std::runtime_error("group_norm_stats3d: batch * frames must be <= 65535");
    DISPATCH_HALF_DTYPE(dtype, T, [&] {
        collect(static_cast<const T*>(x), static_cast<float2*>(scratch), static_cast<float2*>(stats),
                b * t, c, h, w, g, eps, pitch, stream);
    });
}

extern "C" void launch_group_norm_silu_pad3d(
    const void* x, const void* gamma, const void* beta, void* out, void* scratch, const void* supplied_stats,
    int b, int c, int t, int h, int w, int g, float eps, int left, int right, int top, int bottom, int front,
    bool silu, bool zero_pad, int64_t pitch, int dtype, cudaStream_t stream) {
    if (!channels_ok(c, gamma ? g : 1))
        throw std::runtime_error("group_norm_silu_pad3d: unsupported channel/group count");
    if (min(min(left, right), min(top, bottom)) < 0 || front < 0)
        throw std::runtime_error("group_norm_silu_pad3d: padding must be non-negative");
    if (!zero_pad && (left >= w || right >= w || top >= h || bottom >= h))
        throw std::runtime_error("group_norm_silu_pad3d: reflect padding must be smaller than the input");
    if (int64_t(b) * (t + front) > 65535)
        throw std::runtime_error("group_norm_silu_pad3d: batch * frames must be <= 65535");
    if (dtype != 1 && dtype != 2)
        throw std::runtime_error("group_norm_silu_pad3d: only float16 and bfloat16 are supported");

    int ph = h + top + bottom, pw = w + left + right;
    int64_t vectors = int64_t(ph) * pw * c / vector_size;
    dim3 grid((vectors + block_size - 1) / block_size, b * (t + front));
    DISPATCH_HALF_DTYPE(dtype, T, [&] {
        auto stats = static_cast<const float2*>(supplied_stats);
        if (gamma && !stats) {
            int64_t chunks = (int64_t(h) * w + chunk_pixels - 1) / chunk_pixels;
            auto partial = static_cast<float2*>(scratch);
            auto computed = partial + int64_t(b) * t * chunks * c;
            collect(static_cast<const T*>(x), partial, computed, b * t, c, h, w, g, eps, pitch, stream);
            stats = computed;
        }
        pad<<<grid, block_size, gamma ? 2 * c * sizeof(float) : 0, stream>>>(
            static_cast<const T*>(x), static_cast<const T*>(gamma), static_cast<const T*>(beta),
            static_cast<T*>(out), stats, c, t, h, w, g, ph, pw, left, top, front, silu, zero_pad, pitch);
    });
}
