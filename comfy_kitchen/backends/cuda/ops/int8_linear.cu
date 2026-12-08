// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include "input_act_codes.h"
#include <cooperative_groups.h>
#include <algorithm>
#include <cfloat>
#include <climits>

namespace {
using namespace comfy;
constexpr int rotation = 256, threads = 256;

template<class T>
__host__ __device__ const T* read(const void* ptr) { return static_cast<const T*>(ptr); }

template<class T>
__device__ float scale_for(float peak) {
    constexpr float cap = std::is_same_v<T, float> ? FLT_MAX :
                          std::is_same_v<T, half> ? 65504.f : 3.38953139e38f;
    return fmaxf(fminf(cap, peak) * (1.f / 127.f), 1e-30f);
}

template<class T>
__device__ int8_t quantize(float value, float scale, bool stochastic, uint64_t counter) {
    float q = float(T(float(T(value)) / float(T(scale))));
    if (stochastic) {
        uint32_t key = uint32_t(counter) ^ uint32_t(counter >> 32);
        uint32_t state = 2891336453u + 747796405u * key;
        uint32_t word = 277803737u * (state ^ (state >> (4 + (state >> 28))));
        float noise = float(T(float((word ^ (word >> 22)) >> 8) * 0x1p-24f));
        q = floorf(float(T(q + noise)));
    } else {
        q = nearbyintf(q);
    }
    return int8_t(fminf(127.f, fmaxf(-128.f, q)));
}

template<class T, bool Max>
__device__ T warp_reduce(T value) {
#pragma unroll
    for (int step = 16; step; step /= 2) {
        T peer = __shfl_down_sync(~0u, value, step);
        if constexpr (Max) value = fmaxf(value, peer);
        else value += peer;
    }
    return value;
}

template<bool Maximum>
__device__ float reduce(float value, float* buffer) {
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    value = warp_reduce<float, Maximum>(value);
    if (!lane) buffer[warp] = value;
    __syncthreads();
    if (warp == 0) {
        float total = warp_reduce<float, Maximum>(lane < blockDim.x / 32 ? buffer[lane] : 0.f);
        if (!lane) buffer[32] = total;
    }
    __syncthreads();
    float result = buffer[32];
    __syncthreads();
    return result;
}

template<class T>
__global__ void quantize_rows(const T* x, const float* peaks, int8_t* out, float* scales,
                              int width, bool stochastic, uint64_t seed) {
    __shared__ float buffer[33];
    int64_t base = int64_t(blockIdx.x) * width;
    int count = peaks ? width / rotation : width;
    float peak = 0;
    for (int c = threadIdx.x; c < count; c += blockDim.x)
        peak = fmaxf(peak, peaks ? peaks[int64_t(blockIdx.x) * count + c] : fabsf(float(x[base + c])));
    float scale = scale_for<T>(reduce<true>(peak, buffer));
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        out[base + c] = quantize<T>(float(x[base + c]), scale, stochastic, seed + base + c);
}

__device__ float radix4(float a, float b, float c, float d, int digit) {
    float first = (digit == 3 ? -a : a) + (digit == 2 ? -b : b);
    return 0.5f * ((first + (digit == 1 ? -c : c)) + (digit == 0 ? -d : d));
}

template<int Step, int Width, int N>
__device__ void butterfly(float (&values)[N], int lane) {
    float next[N];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        int position = r * Width + lane;
        int digit = position / Step % 4;
        float input[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Step < Width) {
                constexpr int span = 4 * Step;
                int source = (position / span) * span + position % Step + j * Step;
                input[j] = __shfl_sync(~0u, values[(r * Width / span * span + j * Step) / Width],
                                       source % Width, Width);
            } else {
                constexpr int stride = Step / Width;
                input[j] = values[r / (4 * stride) * (4 * stride) + r % stride + j * stride];
            }
        }
        next[r] = radix4(input[0], input[1], input[2], input[3], digit);
    }
#pragma unroll
    for (int r = 0; r < N; ++r) values[r] = next[r];
}

template<int Width, int N>
__device__ void rotate(float (&values)[N], int lane) {
    butterfly<1, Width>(values, lane);
    butterfly<4, Width>(values, lane);
    butterfly<16, Width>(values, lane);
    if constexpr (Width * N == 256) butterfly<64, Width>(values, lane);
}

template<int Group, class In, class Out>
__global__ void rotate_groups(const In* x, const float* scales, Out* out, float* partial,
                              int64_t groups, int cols, bool scalar_scale) {
    constexpr int width = Group == 64 ? 16 : 32, elements = Group / width;
    int64_t group = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / width;
    int lane = threadIdx.x % width;
    bool valid = group < groups;
    float factor = valid && scales ? scales[scalar_scale ? 0 : (group * Group) / cols] : 1.f;
    float values[elements];
#pragma unroll
    for (int j = 0; j < elements; ++j)
        values[j] = valid ? float(x[group * Group + j * width + lane]) * factor : 0.f;
    rotate<width>(values, lane);
    if (valid) {
        float peak = 0;
#pragma unroll
        for (int j = 0; j < elements; ++j) {
            out[group * Group + j * width + lane] = Out(values[j]);
            peak = fmaxf(peak, fabsf(values[j]));
        }
        if (partial) {
            peak = warp_reduce<float, true>(peak);
            if (!lane) partial[group] = peak;
        }
    }
}

__device__ float stable_tanh(float x) {
    float t = expm1f(-2.f * fabsf(x));
    return copysignf(-t / (2.f + t), x);
}

__device__ float precise_silu(float x) {
    float neg = -x;
    float bucket = __fmaf_rd(__saturatef(__fmaf_rn(neg, __uint_as_float(0x3bbb989d), 0.5f)),
                            252.f, 12582913.f);
    float exponent = __fadd_rn(bucket, -12583039.f);
    float fraction = __fmaf_rn(neg, 1.4426950216293335f, -exponent);
    fraction = __fmaf_rn(neg, 1.925963033500011e-8f, fraction);
    float power;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(power) : "f"(fraction));
    float denominator = __fmaf_rn(__uint_as_float(__float_as_uint(bucket) << 23), power, 1.f);
    float result;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(x), "f"(denominator));
    return result;
}

template<class T, bool Precise>
__device__ float activation(const T* x, const T* weight, int c, int k, float inv, int act) {
    float v = float(x[c]);
    if (act == kActNone) return v;
    if (act == kActGeluTanh)
        return (0.5f * v) * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    if (act == kActRmsNorm) {
        float result = v * inv * float(weight[c]);
        return Precise ? float(T(result)) : result;
    }
    float u = float(x[k + c]);
    if (act == kActSwiGLU) {
        if constexpr (Precise) return float(T(float(T(precise_silu(v))) * u));
        return (v / (1.f + expf(-v))) * u;
    }
    return (4.f * stable_tanh(u / 4.f)) / (1.f + expf(-u)) * (25.f * stable_tanh(v / 25.f));
}

template<class T, bool Precise>
__device__ float rms(const T* x, int k, float eps, float* scratch) {
    int t = threadIdx.x;
    float sum = 0;
    if constexpr (Precise) {
        if (t < 128) {
            for (int i = 4 * t; i < k; i += 512)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v = float(x[i + j]);
                    sum = __fmaf_rn(v, v, sum);
                }
            sum = warp_reduce<float, false>(sum);
            if (t % 32 == 0) scratch[t / 32] = sum;
        }
        __syncthreads();
        sum = (scratch[0] + scratch[2]) + (scratch[1] + scratch[3]);
        return rsqrtf(__fdiv_rn(sum, float(k)) + eps);
    } else {
        for (int i = t; i < k; i += blockDim.x) {
            float v = float(x[i]);
            sum += v * v;
        }
        return rsqrtf(reduce<false>(sum, scratch) / float(k) + eps);
    }
}

template<class T, bool Precise>
__device__ void activation_group(const T* x, const T* weight, int cols, int group, int act,
                                 float inv, float (&values)[8]) {
    int lane = threadIdx.x % 32, offset = group * rotation + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = offset + 32 * j;
        values[j] = c < cols ? activation<T, Precise>(x, weight, c, cols, inv, act) : 0.f;
    }
    rotate<32>(values, lane);
}

__device__ float absmax(const float (&values)[8]) {
    float peak = 0;
#pragma unroll
    for (float v : values) peak = fmaxf(peak, fabsf(v));
    return peak;
}

template<class T>
__device__ void store_quantized(int8_t* out, const float (&values)[8], int group, float scale,
                                bool stochastic, uint64_t seed) {
    int c = group * rotation + threadIdx.x % 32;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = c + 32 * j;
        out[col] = quantize<T>(values[j], scale, stochastic, seed + col);
    }
}

template<class T>
__device__ float quantize_rotated_row(const T* x, const T* weight, int8_t* out, float* temp,
                                      int k, int act, float eps, bool stochastic, uint64_t seed) {
    __shared__ float scratch[33];
    float inv = act == kActRmsNorm ? rms<T, false>(x, k, eps, scratch) : 1.f;
    int lane = threadIdx.x % 32;
    float peak = 0;
    for (int g = threadIdx.x / 32; g < k / rotation; g += blockDim.x / 32) {
        float v[8];
        activation_group<T, false>(x, weight, k, g, act, inv, v);
        peak = fmaxf(peak, absmax(v));
#pragma unroll
        for (int j = 0; j < 8; ++j) temp[g * rotation + lane + 32 * j] = v[j];
    }
    float scale = scale_for<T>(reduce<true>(peak, scratch));
    for (int c = threadIdx.x; c < k; c += blockDim.x)
        out[c] = quantize<T>(temp[c], scale, stochastic, seed + c);
    return scale;
}

template<class T, int Passes = 0>
__global__ void __launch_bounds__(Passes ? 256 : 1024) rotate_and_quantize(const T* x, const T* weight, int8_t* out, float* scales,
                                    int k, int act, float eps, bool stochastic, uint64_t seed) {
    int64_t base = int64_t(blockIdx.x) * k;
    const T* row = x + base * (1 + (act == kActSwiGLU || act == kActSiTU));
    float scale;
    if constexpr (!Passes) {
        extern __shared__ float temp[];
        scale = quantize_rotated_row(row, weight, out + base, temp, k, act, eps, stochastic, seed + base);
    } else {
        __shared__ float scratch[33];
        float values[Passes][8], peak = 0;
        int g = threadIdx.x / 32, stride = blockDim.x / 32;
        int count = (k / rotation + stride - 1) / stride;
#pragma unroll
        for (int p = 0; p < Passes; ++p) {
            if (p >= count) break;
            activation_group<T, false>(row, nullptr, k, g + p * stride, kActNone, 1.f, values[p]);
            peak = fmaxf(peak, absmax(values[p]));
        }
        scale = scale_for<T>(reduce<true>(peak, scratch));
#pragma unroll
        for (int p = 0; p < Passes; ++p)
            if (p < count && (g + p * stride) * rotation < k)
                store_quantized<T>(out + base, values[p], g + p * stride, scale, false, 0);
    }
    if (!threadIdx.x) scales[blockIdx.x] = scale;
}

template<class T>
__global__ void cluster_rotate(const T* x, const T* weight, int8_t* out,
                                           float* scales, int k, int act, float eps, int blocks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    auto cluster = cooperative_groups::this_cluster();
    int row = blockIdx.x / blocks, rank = cluster.block_rank();
    int64_t base = int64_t(row) * k;
    const T* input = x + base * (1 + (act == kActSwiGLU || act == kActSiTU));
    __shared__ float scratch[33];
    __shared__ float shared_max;
    float inv = act == kActRmsNorm ? rms<T, true>(input, k, eps, scratch) : 1.f;
    __syncthreads();
    int start = rank * 8 + threadIdx.x / 32, stride = blocks * 8;
    int count = (k / rotation + stride - 1) / stride;
    float values[4][8], peak = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (p >= count) break;
        activation_group<T, true>(input, weight, k, start + p * stride, act, inv, values[p]);
        peak = fmaxf(peak, absmax(values[p]));
    }
    peak = reduce<true>(peak, scratch);
    if (!threadIdx.x) shared_max = peak;
    cluster.sync();
    float max_value = 0;
    for (int i = 0; i < blocks; ++i)
        max_value = fmaxf(max_value, *cluster.map_shared_rank(&shared_max, i));
    cluster.sync();
    float scale = scale_for<T>(max_value);
    if (rank == 0 && !threadIdx.x) scales[row] = scale;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        if (p < count && (start + p * stride) * rotation < k)
            store_quantized<T>(out + base, values[p], start + p * stride, scale, false, 0);
#endif
}

template<class T>
struct alignas(4 * sizeof(T)) Four {
    T values[4];
};

template<class T, class Bias, bool Vector>
__global__ void linear_epilogue(const int32_t* input, const float* xs, const float* ws,
                                const Bias* bias, T* out, int64_t count, int width, bool scalar) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if constexpr (Vector) {
        auto sums = reinterpret_cast<const Four<int32_t>*>(input)[i];
        int row = i / (width / 4), col = (i % (width / 4)) * 4;
        Four<T> result;
        float xscale = xs[row], combined = scalar ? xscale * ws[0] : 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            result.values[j] = T(scalar ? float(sums.values[j]) * combined :
                                         float(sums.values[j]) * xscale * ws[col + j]);
        reinterpret_cast<Four<T>*>(out)[i] = result;
    } else {
        int col = i % width;
        float value = float(input[i]) * xs[i / width] * ws[scalar ? 0 : col];
        if (bias) value += float(bias[col]);
        out[i] = T(value);
    }
}

template<class T, bool Vector, bool Rows = false>
__global__ void expand(const int8_t* input, const float* scale, T* out, int64_t count, int inner, int mode) {
    int64_t i, scale_at;
    if constexpr (Rows) {
        int col = blockIdx.y * blockDim.x + threadIdx.x;
        if (col >= inner) return;
        i = int64_t(blockIdx.x) * inner + col;
        scale_at = blockIdx.x;
    } else {
        i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= count) return;
        scale_at = mode == 0 ? 0 : mode == 1 ? i : i / inner;
    }
    float factor = scale[scale_at];
    if constexpr (Vector) {
        auto bytes = reinterpret_cast<const Four<int8_t>*>(input)[i];
        Four<T> result;
#pragma unroll
        for (int j = 0; j < 4; ++j) result.values[j] = T(float(bytes.values[j]) * factor);
        reinterpret_cast<Four<T>*>(out)[i] = result;
    } else {
        out[i] = T(float(input[i]) * factor);
    }
}

template<int Rows>
__device__ void dot(const int8_t* x, const int8_t* w, int width, int alignment, int (&acc)[Rows]) {
    int lane = threadIdx.x % 32;
    if (alignment == 16) {
        for (int i = lane; i < width / 16; i += 32) {
            int4 weight = reinterpret_cast<const int4*>(w)[i];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                int4 value = reinterpret_cast<const int4*>(x + r * int64_t(width))[i];
                acc[r] = __dp4a(value.x, weight.x, acc[r]);
                acc[r] = __dp4a(value.y, weight.y, acc[r]);
                acc[r] = __dp4a(value.z, weight.z, acc[r]);
                acc[r] = __dp4a(value.w, weight.w, acc[r]);
            }
        }
    } else if (alignment == 4) {
        for (int i = lane; i < width / 4; i += 32) {
            int weight = reinterpret_cast<const int*>(w)[i];
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                acc[r] = __dp4a(reinterpret_cast<const int*>(x + r * int64_t(width))[i], weight, acc[r]);
        }
    } else {
        for (int i = lane; i < width; i += 32)
#pragma unroll
            for (int r = 0; r < Rows; ++r) acc[r] += int(x[r * int64_t(width) + i]) * int(w[i]);
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) acc[r] = warp_reduce<int, false>(acc[r]);
}

template<class Out>
__device__ void gemv_store(Out* out, int64_t i, int acc, float xs, float ws, float bias,
                           const Out* residual, const Out* gate) {
    float value = float(acc) * xs * ws + bias;
    if (residual) value = float(residual[i]) + float(gate[i]) * float(Out(value));
    out[i] = Out(value);
}

template<int Rows, class T, class B>
__global__ void gemv(const int8_t* x, const int8_t* weights, const float* xs, const float* ws,
                     const B* bias, T* out, int n, int k, bool scalar, int alignment,
                     const T* residual, const T* gate) {
    int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (col >= n) return;
    int values[Rows]{};
    dot(x, weights + int64_t(col) * k, k, alignment, values);
    if (threadIdx.x % 32 == 0) {
        float offset = bias ? float(bias[col]) : 0.f, scale = ws[scalar ? 0 : col];
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            gemv_store(out, int64_t(r) * n + col, values[r], xs[r], scale, offset, residual, gate);
    }
}

template<class I, class O>
__global__ void __launch_bounds__(512) fused_gemv(const I* x, const I* act_weight, const int8_t* weights, const float* ws,
                            const O* bias, O* out, int n, int k, int act, float eps, bool scalar,
                            const O* residual, const O* gate) {
    extern __shared__ float memory[];
    int8_t* q = reinterpret_cast<int8_t*>(memory + k);
    float scale = quantize_rotated_row(x, act_weight, q, memory, k, act, eps, false, 0);
    __syncthreads();
    for (int col = blockIdx.x * 16 + threadIdx.x / 32; col < n; col += gridDim.x * 16) {
        int value[1]{};
        dot(q, weights + int64_t(col) * k, k, 16, value);
        if (threadIdx.x % 32 == 0)
            gemv_store(out, col, value[0], scale, ws[scalar ? 0 : col], bias ? float(bias[col]) : 0.f, residual, gate);
    }
}

void throw_error(cudaError_t error, const std::string& context) {
    if (error != cudaSuccess)
        throw std::runtime_error(context + ": " + cudaGetErrorString(error));
}
void check(const char* operation) { throw_error(cudaGetLastError(), operation); }

void require_rotation(int group, int64_t k, const char* name) {
    if (group != rotation)
        throw std::runtime_error(std::string(name) + " only supports group_size 256");
    if (k % rotation)
        throw std::runtime_error(std::string(name) + " requires K divisible by 256");
    if (k > INT_MAX)
        throw std::runtime_error(std::string(name) + " only supports K <= INT_MAX");
}

void require_activation(int act, const void* weight, const char* name) {
    if (act < kActNone || act > kActSiTU)
        throw std::runtime_error(std::string(name) + ": unsupported input activation code");
    if (act == kActRmsNorm && !weight)
        throw std::runtime_error(std::string(name) + ": rms_norm activation requires a weight");
}

template<class Kernel>
void set_shared(Kernel fn, size_t bytes, const char* name) {
    throw_error(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
                std::string(name) + " shared memory request (" + std::to_string(bytes) + " bytes) failed");
}

template<class F>
void with_bias(bool present, int dtype, const void* bias, F launch) {
    if (present)
        DISPATCH_FP_DTYPE(dtype, B, [&] { launch(read<B>(bias)); });
    else
        launch(static_cast<const float*>(nullptr));
}

template<class T>
void start_quantize(const void* x, const float* peaks, void* out, void* scales, int64_t rows, int k,
                    bool stochastic, uint64_t seed, int block, cudaStream_t stream) {
    quantize_rows<<<rows, block, 0, stream>>>(read<T>(x), peaks, static_cast<int8_t*>(out),
                                             static_cast<float*>(scales), k, stochastic, seed);
}

void start_rotate(const void* x, void* out, float* peaks, int64_t rows, int k, int in, int to, cudaStream_t stream) {
    int64_t groups = rows * (k / rotation);
    DISPATCH_FP_DTYPE(in, I, [&] {
        DISPATCH_FP_DTYPE(to, O, [&] {
            rotate_groups<rotation><<<(groups + 7) / 8, 256, 0, stream>>>(
                read<I>(x), nullptr, static_cast<O*>(out), peaks, groups, k, false);
        });
    });
}

void start_fused_rotate(const void* x, void* out, void* scales, int64_t rows, int k, int dtype,
                        bool stochastic, uint64_t seed, int act, const void* weight, float eps,
                        bool legacy, cudaStream_t stream) {
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        auto data = read<T>(x);
        auto q = static_cast<int8_t*>(out);
        auto s = static_cast<float*>(scales);
        if (legacy && !stochastic && rows <= 8 && k <= 24576) {
            if (k <= 8192)
                rotate_and_quantize<T, 4><<<rows, 256, 0, stream>>>(data, nullptr, q, s, k, act, eps, false, 0);
            else
                rotate_and_quantize<T, 12><<<rows, 256, 0, stream>>>(data, nullptr, q, s, k, act, eps, false, 0);
        } else {
            int block = legacy ? (k > 5120 ? 1024 : 256) :
                        rows == 1 ? 512 : k == rotation ? 64 : k <= 3072 ? 128 :
                        k <= 6144 ? 256 : k < 12288 ? 512 : 1024;
            size_t bytes = (size_t(k) + (block / (legacy ? 256 : 64)) * 2 * rotation) * sizeof(float);
            set_shared(rotate_and_quantize<T>, bytes, legacy ? "convrot fused kernel" : "convrot64 fused kernel");
            rotate_and_quantize<T><<<rows, block, bytes, stream>>>(
                data, read<T>(weight), q, s, k, act, eps, stochastic, seed);
        }
    });
    check(legacy ? (!stochastic && rows <= 8 && k <= 24576 ? "CUDA INT8 rowwise convrot warp quantization failed"
                                                          : "CUDA INT8 rowwise convrot quantization failed")
                 : "CUDA INT8 rowwise convrot64 quantization failed");
}
}

extern "C" void launch_quantize_int8_rowwise_kernel(
    const void* input, void* out, void* scales, int64_t rows, int64_t k, int dtype,
    bool stochastic, uint64_t seed, cudaStream_t stream) {
    if (!rows || !k) return;
    if (k > INT_MAX) throw std::runtime_error("quantize_int8_rowwise only supports K <= INT_MAX");
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        start_quantize<T>(input, nullptr, out, scales, rows, k, stochastic, seed,
                           k >= 4096 && rows != 1 ? 512 : threads, stream);
    });
    check("CUDA INT8 rowwise quantization failed");
}

extern "C" void launch_quantize_int8_rowwise_convrot_kernel(
    const void* input, void* out, void* scales, int64_t rows, int64_t k, int group, int dtype,
    bool stochastic, uint64_t seed, cudaStream_t stream) {
    if (!rows || !k) return;
    require_rotation(group, k, "convrot fused kernel");
    start_fused_rotate(input, out, scales, rows, k, dtype, stochastic, seed, kActNone, nullptr, 0.f, true, stream);
}

extern "C" void launch_rotate_int8_convrot_weight_kernel(
    const void* input, void* out, int64_t rows, int64_t k, int group, int dtype, int to, cudaStream_t stream) {
    if (!rows || !k) return;
    require_rotation(group, k, "convrot rotate kernel");
    start_rotate(input, out, nullptr, rows, k, dtype, to, stream);
    check("CUDA INT8 convrot rotation failed");
}

extern "C" void launch_quantize_int8_convrot_staged_kernel(
    const void* input, void* rotated, void* partial, void* out, void* scales,
    int64_t rows, int64_t k, int group, int dtype, int to, bool stochastic, uint64_t seed, cudaStream_t stream) {
    if (!rows || !k) return;
    require_rotation(group, k, "convrot staged quantize");
    start_rotate(input, rotated, static_cast<float*>(partial), rows, k, dtype, to, stream);
    check("CUDA INT8 staged convrot rotation failed");
    DISPATCH_FP_DTYPE(to, T, [&] {
        start_quantize<T>(rotated, read<float>(partial), out, scales, rows, k, stochastic, seed,
                           k >= 4096 ? 512 : threads, stream);
    });
    check("CUDA INT8 staged convrot quantization failed");
}

extern "C" bool launch_quantize_int8_convrot_cluster_kernel(
    const void* input, const void* weight, float eps, int act, void* out, void* scales,
    int64_t rows, int64_t k, int dtype, cudaStream_t stream) {
    if (rows <= 0 || rows > 16 || k <= 0 || k % rotation || unsigned(dtype) > 2 ||
        (act != kActNone && act != kActSwiGLU && act != kActRmsNorm) ||
        (act == kActRmsNorm && !weight) || k > rotation * 8 * 8 * 4) return false;

    int dev, cc;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || cc < 9)
        return false;
    int cluster = 1;
    while (cluster < 8 && k > cluster * 8 * rotation) cluster *= 2;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim = {unsigned(cluster), 1, 1};
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(rows * cluster);
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    cfg.attrs = &attribute;
    cfg.numAttrs = 1;
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        throw_error(cudaLaunchKernelEx(&cfg, cluster_rotate<T>, read<T>(input), read<T>(weight),
                                       static_cast<int8_t*>(out), static_cast<float*>(scales), int(k), act, eps,
                                       cluster), "CUDA INT8 cluster convrot quantization failed");
    });
    check("CUDA INT8 cluster convrot quantization failed");
    return true;
}

extern "C" void launch_quantize_int8_rowwise_convrot64_kernel(
    const void* input, void* out, void* scales, int64_t rows, int64_t k, int group, int dtype,
    bool stochastic, int act, uint64_t seed, const void* weight, float eps, cudaStream_t stream) {
    if (!rows || !k) return;
    require_rotation(group, k, "convrot64 fused kernel");
    require_activation(act, weight, "convrot64 fused kernel");
    start_fused_rotate(input, out, scales, rows, k, dtype, stochastic, seed, act, weight, eps, false, stream);
}

extern "C" void launch_dequantize_int8_linear_kernel(
    const void* input, const void* xs, const void* ws, const void* bias, void* out, int64_t rows, int64_t n,
    int64_t scale_count, bool has_bias, int dtype, int bias_dtype, cudaStream_t stream) {
    if (!rows || !n) return;
    if (n > INT_MAX) throw std::runtime_error("dequantize_int8_linear only supports N <= INT_MAX");
    if (scale_count != 1 && scale_count != n)
        throw std::runtime_error("INT8 weight scale must be scalar or per-output-channel");
    int64_t total = rows * n;
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        if (!has_bias && n % 4 == 0) {
            int64_t count = total / 4;
            linear_epilogue<T, float, true><<<(count + threads - 1) / threads, threads, 0, stream>>>(
                read<int32_t>(input), read<float>(xs), read<float>(ws), nullptr, static_cast<T*>(out), count, n, scale_count == 1);
        } else {
            with_bias(has_bias, bias_dtype, bias, [&](auto b) {
                using B = std::remove_const_t<std::remove_pointer_t<decltype(b)>>;
                linear_epilogue<T, B, false><<<(total + threads - 1) / threads, threads, 0, stream>>>(
                    read<int32_t>(input), read<float>(xs), read<float>(ws), b, static_cast<T*>(out), total, n, scale_count == 1);
            });
        }
    });
    check("CUDA INT8 linear dequantization failed");
}

extern "C" void launch_int8_gemv_dequant_kernel(
    const void* input, const void* weight, const void* xs, const void* ws, const void* bias, void* out,
    int64_t rows, int64_t n, int64_t k, int64_t scale_count, bool has_bias, int dtype, int bias_dtype,
    const void* residual, const void* gate, cudaStream_t stream) {
    if (!n || !k) return;
    if (n > INT_MAX || k > INT_MAX)
        throw std::runtime_error("int8_gemv_dequant only supports N,K <= INT_MAX");
    if (scale_count != 1 && scale_count != n)
        throw std::runtime_error("INT8 GEMV weight scale must be scalar or per-output-channel");
    if (residual && (rows != 1 || k % 4))
        throw std::runtime_error("INT8 GEMV fused residual requires M == 1 and K divisible by 4");
    if (rows == 2 && k % 16)
        throw std::runtime_error("INT8 two-row GEMV requires K divisible by 16");
    auto bits = uintptr_t(input) | uintptr_t(weight) | uintptr_t(k);
    int alignment = !(bits & 15) ? 16 : !(bits & 3) ? 4 : 1;
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        with_bias(has_bias, bias_dtype, bias, [&](auto b) {
            using B = std::remove_const_t<std::remove_pointer_t<decltype(b)>>;
            auto run = rows == 2 ? gemv<2, T, B> : gemv<1, T, B>;
            run<<<(n + 7) / 8, 256, 0, stream>>>(
                read<int8_t>(input), read<int8_t>(weight), read<float>(xs), read<float>(ws), b,
                static_cast<T*>(out), n, k, scale_count == 1, alignment, read<T>(residual), read<T>(gate));
        });
    });
    check(rows == 2 ? "CUDA INT8 two-row GEMV failed" : "CUDA INT8 GEMV dequantization failed");
}

extern "C" void launch_int8_gemv_convrot_fused_kernel(
    const void* input, int in, int act, const void* act_weight, float eps, const void* weight,
    const void* ws, const void* bias, bool has_bias, int bias_dtype, void* out, int to,
    int64_t n, int64_t k, int64_t scale_count, const void* residual, const void* gate, cudaStream_t stream) {
    if (!n || !k) return;
    if (n > INT_MAX || k > INT_MAX)
        throw std::runtime_error("int8 fused convrot GEMV only supports N,K <= INT_MAX");
    if (k % rotation)
        throw std::runtime_error("int8 fused convrot GEMV requires K divisible by 256");
    if (uintptr_t(weight) & 15)
        throw std::runtime_error("int8 fused convrot GEMV requires a 16-byte aligned weight");
    if (scale_count != 1 && scale_count != n)
        throw std::runtime_error("INT8 GEMV weight scale must be scalar or per-output-channel");
    require_activation(act, act_weight, "int8 fused convrot GEMV");
    if (has_bias && bias_dtype != to)
        throw std::runtime_error("int8 fused convrot GEMV expects the bias in the output dtype");
    int dev, sms;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        throw std::runtime_error("int8 fused convrot GEMV: failed to query SM count");

    int blocks = std::min<int64_t>((n + 15) / 16, 2 * sms);
    size_t bytes = (k + 16 * rotation) * sizeof(float) + k;
    DISPATCH_FP_DTYPE(in, I, [&] {
        DISPATCH_FP_DTYPE(to, T, [&] {
            auto kernel = fused_gemv<I, T>;
            set_shared(kernel, bytes, "int8 fused convrot GEMV");
            kernel<<<blocks, 512, bytes, stream>>>(
                read<I>(input), read<I>(act_weight), read<int8_t>(weight), read<float>(ws),
                has_bias ? read<T>(bias) : nullptr, static_cast<T*>(out), n, k, act, eps,
                scale_count == 1, read<T>(residual), read<T>(gate));
        });
    });
    check("CUDA INT8 fused convrot GEMV failed");
}

extern "C" void launch_dequantize_int8_simple_kernel(
    const void* input, const void* scale, void* out, int64_t total, int64_t inner, int mode, int dtype,
    cudaStream_t stream) {
    if (!total) return;
    if (inner <= 0 || inner > INT_MAX)
        throw std::runtime_error("dequantize_int8_simple inner dimension is invalid");
    if (mode < 0 || mode > 2)
        throw std::runtime_error("dequantize_int8_simple scale mode is invalid");
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        bool vector = total % 4 == 0 && (mode == 0 || (mode == 2 && inner % 4 == 0));
        int64_t count = vector ? total / 4 : total;
        if (vector && mode == 2 && inner >= 1024 && total % inner == 0 && total / inner <= INT_MAX) {
            int block = inner >= 4096 ? 512 : threads;
            int width = inner / 4, columns = (width + block - 1) / block;
            if (columns <= 65535) {
                dim3 grid(total / inner, columns);
                expand<T, true, true><<<grid, block, 0, stream>>>(
                    read<int8_t>(input), read<float>(scale), static_cast<T*>(out), count, width, mode);
                return;
            }
        }
        int block = vector && mode == 0 && count >= 8000000 && count <= 16000000 ? 512 : threads;
        auto kernel = vector ? expand<T, true> : expand<T, false>;
        kernel<<<(count + block - 1) / block, block, 0, stream>>>(
            read<int8_t>(input), read<float>(scale), static_cast<T*>(out), count,
            vector ? (mode == 0 ? 1 : inner / 4) : inner, mode);
    });
    check("CUDA INT8 simple dequantization failed");
}

extern "C" void launch_dequantize_int8_convrot_kernel(
    const void* input, const void* scales, void* out, int64_t rows, int64_t k, int64_t scale_count,
    int group, int dtype, cudaStream_t stream) {
    if (!rows || !k) return;
    if (group != rotation && group != 64)
        throw std::runtime_error("convrot dequant kernel only supports group_size 64 or 256");
    if (k % group)
        throw std::runtime_error("convrot dequant kernel requires K divisible by group_size");
    if (k > INT_MAX)
        throw std::runtime_error("convrot dequant kernel only supports K <= INT_MAX");
    if (scale_count != 1 && scale_count != rows)
        throw std::runtime_error("convrot dequant scale must be scalar or per-row");
    int64_t groups = rows * (k / group);
    DISPATCH_FP_DTYPE(dtype, T, [&] {
        auto kernel = group == 64 ? rotate_groups<64, int8_t, T> : rotate_groups<256, int8_t, T>;
        int per_block = group == 64 ? 16 : 8;
        kernel<<<(groups + per_block - 1) / per_block, threads, 0, stream>>>(
            read<int8_t>(input), read<float>(scales), static_cast<T*>(out), nullptr, groups, k, scale_count == 1);
    });
    check("CUDA INT8 convrot dequantization failed");
}
