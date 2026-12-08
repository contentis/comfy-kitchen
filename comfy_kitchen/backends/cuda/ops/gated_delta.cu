// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include <cooperative_groups.h>
#include <atomic>

namespace {
constexpr int keys = 128, slots = 8;

template<class T> __device__ float rounded(float v) { return float(T(v)); }
__device__ float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
__device__ float silu(float v) { return v / (1.f + expf(-v)); }

__device__ float warp_sum(float v) {
#pragma unroll
    for (int step = 16; step; step /= 2)
        v += __shfl_xor_sync(~0u, v, step);
    return v;
}

__device__ float block_sum(float value, float* scratch) {
    value = warp_sum(value);
    if (!(threadIdx.x % 32)) scratch[threadIdx.x / 32] = value;
    __syncthreads();
    float result = 0;
    for (int i = 0; i < blockDim.x / 32; ++i) result += scratch[i];
    __syncthreads();
    return result;
}

template<class T>
__device__ float2 gates(float a, float b, float bias, float decay) {
    a = rounded<T>(a) + bias;
    return make_float2(expf(decay * (a > 20.f ? a : log1pf(expf(a)))), rounded<T>(sigmoid(rounded<T>(b))));
}

template<class T>
__device__ T normalize_output(float value, float squared_sum, int width, float eps, T weight, T gate) {
    float normed = rounded<T>(value * rsqrtf(squared_sum / width + eps) * float(weight));
    return T(normed * rounded<T>(silu(float(gate))));
}

template<class T>
__global__ void direct(const T* qkv, const T* x, const T* wa, const T* wb, const float* bias, const float* decay,
                        float* state, T* out, float* snapshots, const T* z, const T* norm, float eps,
                        int batches, int heads, int groups, int steps, int values, int channels, int hidden,
                        int key_dim, float scale) {
    extern __shared__ __align__(16) float shared[];
    float* matrix = shared;
    float* q = matrix + keys * values;
    float* k = q + slots * keys;
    auto* sums = reinterpret_cast<float4*>(k + slots * keys);
    int col = threadIdx.x, head = blockIdx.x, b = head / heads, h = head % heads;
    int kh = h / (heads / groups);
    int elements = keys * values;
    int warp_count = blockDim.x / 32;
    float* memory = state + int64_t(head) * elements;
    const T* input = qkv + int64_t(b) * channels * steps;
    const T* a_weight = wa + int64_t(h) * hidden;
    const T* b_weight = wb + int64_t(h) * hidden;
    float a[slots]{}, bv[slots]{};
    for (int i = col; i < hidden; i += blockDim.x) {
        float wa_i = float(a_weight[i]), wb_i = float(b_weight[i]);
        for (int s = 0; s < steps; ++s) {
            float v = float(x[(int64_t(b) * steps + s) * hidden + i]);
            a[s] = fmaf(v, wa_i, a[s]);
            bv[s] = fmaf(v, wb_i, bv[s]);
        }
    }

    for (int i = col; i < elements; i += blockDim.x) matrix[i] = memory[i];
    for (int s = 0; s < steps; ++s) {
        float q0 = 0, k0 = 0;
        if (col < keys) {
            int qi = kh * keys + col;
            q0 = float(input[qi * steps + s]);
            k0 = float(input[(qi + key_dim) * steps + s]);
            q[s * keys + col] = q0;
            k[s * keys + col] = k0;
        }
        auto partial = make_float4(warp_sum(a[s]), warp_sum(bv[s]), warp_sum(q0 * q0), warp_sum(k0 * k0));
        if (col % 32 == 0) sums[s * warp_count + col / 32] = partial;
    }
    __syncthreads();
    float2 gate[slots];
    for (int s = 0; s < steps; ++s) {
        float4 total{};
        for (int w = 0; w < warp_count; ++w) {
            auto part = sums[s * warp_count + w];
            total.x += part.x;
            total.y += part.y;
            total.z += part.z;
            total.w += part.w;
        }
        if (col < keys) {
            int pos = s * keys + col;
            q[pos] = q[pos] / fmaxf(sqrtf(total.z), 1e-12f) * scale;
            k[pos] = k[pos] / fmaxf(sqrtf(total.w), 1e-12f);
        }
        gate[s] = gates<T>(total.x, total.y, bias[h], decay[h]);
    }
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const float* query = q + step * keys;
        const float* key = k + step * keys;
        float result = 0;
        if (col < values) {
            float predicted = 0;
#pragma unroll 4
            for (int i = 0; i < keys; ++i) {
                int j = i * values + col;
                matrix[j] *= gate[step].x;
                predicted = fmaf(key[i], matrix[j], predicted);
            }
            float v = float(input[(2 * key_dim + h * values + col) * steps + step]);
            float update = (v - predicted) * gate[step].y;
#pragma unroll 4
            for (int i = 0; i < keys; ++i) {
                int j = i * values + col;
                matrix[j] = fmaf(key[i], update, matrix[j]);
                result = fmaf(query[i], matrix[j], result);
            }
            result = rounded<T>(result);
            if (snapshots && step + 1 < steps) {
                auto dest = snapshots + (int64_t(step) * batches * heads + head) * elements;
                for (int i = col; i < elements; i += values) dest[i] = matrix[i];
            }
        }
        float total = block_sum(result * result, reinterpret_cast<float*>(sums));
        if (col < values) {
            int64_t pos = ((int64_t(b) * steps + step) * heads + h) * values + col;
            out[pos] = normalize_output(result, total, values, eps, norm[col], z[pos]);
        }
        __syncthreads();
    }
    for (int i = col; i < elements; i += blockDim.x) memory[i] = matrix[i];
}

template<class T, bool Deferred>
__global__ void depthwise(const T* proj, T* proj_buf, T* state, const T* weight, const T* bias,
                          T* qkv, T* snaps, const int* ctl, int batches, int channels,
                          int steps, int taps, int64_t pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= batches * channels) return;
    int b = i / channels, c = i % channels, history = taps - 1;
    auto window = state + int64_t(i) * history;
    auto row = proj + int64_t(b) * steps * pitch + c;
    int parity = Deferred ? ctl[1] : 0;
    auto dst = qkv + (int64_t(parity) * batches * channels + i) * (Deferred ? slots : steps);
    float old[7], current[8], w[8];
    if constexpr (Deferred) {
        auto prev = proj_buf + ((int64_t(1 - parity) * batches + b) * slots) * channels + c;
        auto next = proj_buf + ((int64_t(parity) * batches + b) * slots) * channels + c;
        for (int j = 0; j < history; ++j) {
            int at = ctl[0] + j;
            old[j] = float(at < history ? window[at] : prev[int64_t(ctl[2 + at - history]) * channels]);
        }
        for (int j = 0; j < history; ++j) window[j] = T(old[j]);
        for (int s = 0; s < steps; ++s) {
            T v = row[s * pitch];
            current[s] = float(v);
            next[s * int64_t(channels)] = v;
        }
    } else {
        for (int j = 0; j < history; ++j) old[j] = float(window[j]);
        for (int s = 0; s < steps; ++s) current[s] = float(row[s * pitch]);
    }
    for (int j = 0; j < taps; ++j) w[j] = float(weight[c * taps + j]);
    float offset = bias ? float(bias[c]) : 0;
    for (int s = 0; s < steps; ++s) {
        float samples[8];
        if constexpr (Deferred) {
            int parent = s, prev = history - 1;
            for (int j = history; j >= 0; --j) {
                samples[j] = parent >= 0 ? current[parent] : old[prev--];
                if (parent >= 0) parent = ctl[2 + slots + parent];
            }
        } else {
            for (int j = 0; j < taps; ++j)
                samples[j] = s + j < history ? old[s + j] : current[s + j - history];
        }
        float sum = 0;
        for (int j = 0; j < taps; ++j) sum = fmaf(w[j], samples[j], sum);
        dst[s] = T(silu(rounded<T>(sum + offset)));
        if constexpr (!Deferred) {
            auto dest = s + 1 == steps ? window : snaps ? snaps + (int64_t(s) * batches * channels + i) * history : nullptr;
            if (dest)
                for (int j = 0; j < history; ++j)
                    dest[j] = T(s + j + 1 < history ? old[s + j + 1] : current[s + j + 1 - history]);
        }
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#define DELTA_CLUSTER __cluster_dims__(4, 1, 1)
#else
#define DELTA_CLUSTER
#endif

struct DeferredShape {
    int batches, heads, groups, steps, channels, hidden, key_dim;
    int64_t z_pitch;
    float scale, eps;
};

template<class T>
struct DeferredData {
    const T *x, *wa, *wb, *qkv, *z, *norm;
    const float *bias, *decay;
    float2 *gate_cache, *norm_cache;
    const int* ctl;
    float* state;
    T* out;
};

template<class T, int Steps, bool Cluster>
__device__ void deferred_update(DeferredData<T> data, DeferredShape shape) {
    constexpr int columns = 32, slice = 16;
    int rank = blockIdx.x % 4, head = blockIdx.x / 4;
    int b = head / shape.heads, h = head % shape.heads, ratio = shape.heads / shape.groups, kh = h / ratio;
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    int col = warp * 4 + lane % 4, key_start = lane / 4 * slice;
    int pending = data.ctl[0], parity = data.ctl[1];
    const int* replay = data.ctl + 2;
    const int* plan = data.ctl + 2 + 2 * slots;
    auto cache_index = [&](int side, int token) -> int64_t {
        return (int64_t(side) * shape.batches + b) * slots + token;
    };
    auto token_ptr = [&](int side, int token) {
        return data.qkv + (int64_t(side) * shape.batches + b) * shape.channels * slots + token;
    };

    __shared__ float4 reductions[Steps][4];
    __shared__ float4 stats[slots + Steps];
    __shared__ float query[slots + Steps][keys], key[slots + Steps][keys];
    __shared__ float output[Steps][columns];
    float* memory = data.state + int64_t(head) * keys * keys + key_start * keys + rank * columns + col;
    float column[slice];
#pragma unroll
    for (int i = 0; i < slice; ++i) column[i] = memory[i * keys];

    if (t < 128) {
        const auto* wa = data.wa + int64_t(h) * shape.hidden;
        const auto* wb = data.wb + int64_t(h) * shape.hidden;
        int krow = kh * keys + t;
        const auto* current = token_ptr(parity, 0);
#pragma unroll
        for (int s = 0; s < Steps; ++s) {
            const T* row = data.x + (int64_t(b) * Steps + s) * shape.hidden;
            float a = 0, g = 0;
            for (int i = 2 * t; i < shape.hidden; i += 256) {
                a = fmaf(float(row[i]), float(wa[i]), a);
                g = fmaf(float(row[i]), float(wb[i]), g);
                a = fmaf(float(row[i + 1]), float(wa[i + 1]), a);
                g = fmaf(float(row[i + 1]), float(wb[i + 1]), g);
            }
            float q = float(current[krow * slots + s]);
            float k = float(current[(krow + shape.key_dim) * slots + s]);
            auto sums = make_float4(warp_sum(a), warp_sum(g), warp_sum(q * q), warp_sum(k * k));
            if (!lane) reductions[s][warp] = sums;
        }
    }
    if (t >= Steps && t < Steps + pending) {
        int i = t - Steps;
        int64_t source = cache_index(1 - parity, replay[i]);
        float2 gates = data.gate_cache[source * shape.heads + h];
        float2 norm = data.norm_cache[source * shape.groups + kh];
        stats[i] = make_float4(gates.x, gates.y, norm.x, norm.y);
    }
    __syncthreads();
    if (t < Steps) {
        float4 v{};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto w = reductions[t][i];
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        float2 gate = gates<T>(v.x, v.y, data.bias[h], data.decay[h]);
        stats[pending + t] = make_float4(gate.x, gate.y, v.z, v.w);
        int64_t dest = cache_index(parity, t);
        if (rank == 0) {
            data.gate_cache[dest * shape.heads + h] = gate;
            if (h % ratio == 0)
                data.norm_cache[dest * shape.groups + kh] = make_float2(v.z, v.w);
        }
    }
    __syncthreads();
    for (int i = 0; i < pending + Steps; ++i) {
        const T* row = i < pending ? token_ptr(1 - parity, replay[i]) : token_ptr(parity, i - pending);
        int key_row = (t % keys) + kh * keys;
        if (t < keys)
            query[i][t] = float(row[key_row * slots]) / fmaxf(sqrtf(stats[i].z), 1e-12f) * shape.scale;
        else
            key[i][t - keys] = float(row[(key_row + shape.key_dim) * slots]) / fmaxf(sqrtf(stats[i].w), 1e-12f);
    }
    __syncthreads();

    auto apply = [&](int index, const T* token, bool commit) {
        auto stat = stats[index];
        float predicted = 0, decayed[slice];
#pragma unroll
        for (int i = 0; i < slice; ++i) {
            decayed[i] = column[i] * stat.x;
            predicted = fmaf(key[index][key_start + i], decayed[i], predicted);
        }
#pragma unroll
        for (int step = 4; step <= 16; step *= 2)
            predicted += __shfl_xor_sync(~0u, predicted, step);
        int vrow = 2 * shape.key_dim + h * keys + rank * columns + col;
        float dv = (float(token[vrow * slots]) - predicted) * stat.y;
        float result = 0;
#pragma unroll
        for (int i = 0; i < slice; ++i) {
            float next = fmaf(key[index][key_start + i], dv, decayed[i]);
            if (commit) column[i] = next;
            result = fmaf(query[index][key_start + i], next, result);
        }
#pragma unroll
        for (int step = 4; step <= 16; step *= 2)
            result += __shfl_xor_sync(~0u, result, step);
        return rounded<T>(result);
    };
    for (int i = 0; i < pending; ++i)
        apply(i, token_ptr(1 - parity, replay[i]), true);
#pragma unroll
    for (int i = 0; i < slice; ++i) memory[i * keys] = column[i];

#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        int encoded = plan[i], row = encoded & 15;
        float value = apply(pending + row, token_ptr(parity, row), encoded & 32);
        if (lane < 4) output[row][col] = value;
    }
    __syncthreads();
    if constexpr (Cluster) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        __shared__ float square_sum[Steps];
        auto cluster = cooperative_groups::this_cluster();
        if (warp < Steps) {
            float value = output[warp][lane];
            float total = warp_sum(value * value);
            if (lane == 0) square_sum[warp] = total;
        }
        cluster.sync();
        if (warp < Steps) {
            float total = 0;
            for (int block = 0; block < 4; ++block)
                total += *cluster.map_shared_rank(square_sum + warp, block);
            int ch = rank * columns + lane;
            int64_t token = int64_t(b) * Steps + warp, dst = (token * shape.heads + h) * keys + ch;
            data.out[dst] = normalize_output(output[warp][lane], total, keys, shape.eps, data.norm[ch],
                                              data.z[token * shape.z_pitch + h * keys + ch]);
        }
        cluster.sync();
#endif
    } else if (warp < Steps) {
        int64_t dst = ((int64_t(b) * Steps + warp) * shape.heads + h) * keys + rank * columns + lane;
        data.out[dst] = T(output[warp][lane]);
    }
}

template<class T, int Steps>
__global__ void deferred_flat(DeferredData<T> data, DeferredShape shape) {
    deferred_update<T, Steps, false>(data, shape);
}
template<class T, int Steps>
__global__ void DELTA_CLUSTER deferred_cluster(DeferredData<T> data, DeferredShape shape) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    deferred_update<T, Steps, true>(data, shape);
#endif
}

template<class T>
__global__ void deferred_normalize(T* out, const T* z, const T* norm, DeferredShape shape) {
    int col = threadIdx.x, h = blockIdx.x % shape.heads, token = blockIdx.x / shape.heads;
    int64_t dst = int64_t(blockIdx.x) * keys + col;
    float value = float(out[dst]);
    __shared__ float sums[4];
    float total = block_sum(value * value, sums);
    out[dst] = normalize_output(value, total, keys, shape.eps, norm[col],
                                z[token * shape.z_pitch + h * keys + col]);
}

template<class T>
bool direct_shared_memory(size_t bytes) {
    static std::atomic<int> block_limit[16]{};
    int device;
    if (cudaGetDevice(&device) != cudaSuccess || unsigned(device) >= 16)
        return false;
    auto& cached = block_limit[device];
    int limit = cached.load(std::memory_order_relaxed);
    if (!limit) {
        if (cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess ||
            bytes > size_t(limit) ||
            cudaFuncSetAttribute(direct<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, limit) != cudaSuccess)
            return false;
        cached.store(limit, std::memory_order_relaxed);
    }
    return bytes <= size_t(limit);
}

template<class T, class U>
auto ptr(U* value) { return static_cast<std::conditional_t<std::is_const_v<U>, const T, T>*>(value); }
}

extern "C" bool launch_gated_delta_decode_fused(
    const void* qkv, const void* x, const void* wa, const void* wb, const void* dt_bias, const void* decay,
    void* state, void* out, void* snapshots, const void* z, const void* norm, float eps,
    int64_t b, int64_t heads, int64_t groups, int64_t steps, int64_t dk, int64_t dv, int64_t c,
    int64_t hidden, int64_t key_dim, float scale, int dtype, cudaStream_t stream) {
    if (dk != keys || dv <= 0 || dv > 512 || dv % 32 || steps < 1 || steps > slots ||
        groups <= 0 || heads % groups || unsigned(dtype) > 2)
        return false;
    int threads = dv > keys ? int(dv) : keys;
    size_t smem = (dk * dv + 2 * slots * dk + 4 * slots * (threads / 32)) * sizeof(float);
    return DISPATCH_FP_DTYPE(dtype, T, [&] {
        if (!direct_shared_memory<T>(smem))
            return false;
        direct<T><<<b * heads, threads, smem, stream>>>(
            ptr<T>(qkv), ptr<T>(x), ptr<T>(wa), ptr<T>(wb), ptr<float>(dt_bias), ptr<float>(decay),
            ptr<float>(state), ptr<T>(out), ptr<float>(snapshots), ptr<T>(z), ptr<T>(norm), eps,
            b, heads, groups, steps, dv, c, hidden, key_dim, scale);
        return cudaGetLastError() == cudaSuccess;
    });
}

extern "C" bool launch_deltanet_conv_step(
    const void* proj, void* state, const void* weight, const void* bias, void* out, void* snapshots,
    int64_t b, int64_t c, int64_t steps, int64_t taps, int dtype, cudaStream_t stream) {
    if (steps < 1 || steps > slots || taps < 2 || taps > 8 || unsigned(dtype) > 2) return false;
    return DISPATCH_FP_DTYPE(dtype, T, [&] {
        depthwise<T, false><<<(b * c + 255) / 256, 256, 0, stream>>>(
            ptr<T>(proj), nullptr, ptr<T>(state), ptr<T>(weight), ptr<T>(bias), ptr<T>(out), ptr<T>(snapshots),
            nullptr, b, c, steps, taps, c);
        return cudaGetLastError() == cudaSuccess;
    });
}

extern "C" bool launch_deltanet_conv_deferred(
    const void* proj, void* proj_buf, void* state, const void* weight, const void* bias, void* qkv,
    const void* ctl, int64_t b, int64_t c, int64_t steps, int64_t taps, int64_t pitch,
    int dtype, cudaStream_t stream) {
    if (steps < 1 || steps > slots || taps < 2 || taps > 8 || unsigned(dtype) > 2) return false;
    return DISPATCH_FP_DTYPE(dtype, T, [&] {
        depthwise<T, true><<<(b * c + 255) / 256, 256, 0, stream>>>(
            ptr<T>(proj), ptr<T>(proj_buf), ptr<T>(state), ptr<T>(weight), ptr<T>(bias), ptr<T>(qkv),
            nullptr, ptr<int>(ctl), b, c, steps, taps, pitch);
        return cudaGetLastError() == cudaSuccess;
    });
}

extern "C" bool launch_gated_delta_decode_deferred(
    const void* x, const void* wa, const void* wb, const void* bias, const void* decay, const void* qkv,
    void* gate_cache, void* norm_cache, const void* ctl, void* state, void* out, const void* z, const void* norm,
    float eps, int64_t b, int64_t heads, int64_t groups, int64_t steps, int64_t dk, int64_t dv, int64_t c,
    int64_t hidden, int64_t key_dim, float scale, int64_t z_pitch, int dtype, cudaStream_t stream) {
    if (dk != keys || dv != keys || (steps != 1 && steps != 4 && steps != 8) ||
        groups <= 0 || heads % groups || hidden % 8 || unsigned(dtype) > 2) return false;
    int dev, arch;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&arch, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || arch < 8)
        return false;
    DeferredShape shape{int(b), int(heads), int(groups), int(steps), int(c), int(hidden), int(key_dim), z_pitch, scale, eps};
    return DISPATCH_FP_DTYPE(dtype, T, [&] {
        DeferredData<T> data{ptr<T>(x), ptr<T>(wa), ptr<T>(wb), ptr<T>(qkv), ptr<T>(z), ptr<T>(norm),
                             ptr<float>(bias), ptr<float>(decay), ptr<float2>(gate_cache), ptr<float2>(norm_cache),
                             ptr<int>(ctl), ptr<float>(state), ptr<T>(out)};
        auto launch = [&]<int N>() {
            int grid = b * heads * 4;
            if (arch >= 9)
                deferred_cluster<T, N><<<grid, 256, 0, stream>>>(data, shape);
            else
                deferred_flat<T, N><<<grid, 256, 0, stream>>>(data, shape);
        };
        if (steps == 1) launch.template operator()<1>();
        else if (steps == 4) launch.template operator()<4>();
        else launch.template operator()<8>();
        if (cudaGetLastError() != cudaSuccess) return false;
        if (arch < 9)
            deferred_normalize<<<b * heads * steps, 128, 0, stream>>>(ptr<T>(out), ptr<T>(z), ptr<T>(norm), shape);
        return cudaGetLastError() == cudaSuccess;
    });
}
