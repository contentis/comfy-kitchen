// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include <cfloat>
#include <stdexcept>
#include <string>

namespace {
struct Rows {
    int length, heads, dim;
    int64_t batch, head, token;
    __device__ int64_t offset(int b, int h) const { return b * batch + h * head; }
};

void check(const char* label) {
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(label) + " kernel launch failed: " + cudaGetErrorString(error));
}

__device__ float warp_sum(float x) {
    for (int step = 16; step; step /= 2)
        x += __shfl_down_sync(0xffffffff, x, step);
    return x;
}

template<class T>
__global__ void select_anchor(const T* keys, Rows layout, int* anchors) {
    constexpr int samples = 9;
    __shared__ float sample[samples][256], sum[2][4], peak[2][4], distances[samples][4];
    __shared__ int winner;
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    keys += layout.offset(blockIdx.y, blockIdx.x);
    for (int i = t; i < samples * layout.dim; i += blockDim.x)
        sample[i / layout.dim][i % layout.dim] =
            float(keys[int64_t((i / layout.dim) * (layout.length - 1) / 8) * layout.token + i % layout.dim]);
    __syncthreads();
    float energy = 0, maximum = 0, distance[samples]{};
    for (int d = t; d < layout.dim; d += blockDim.x) {
        float total = 0;
        for (int j = 0; j < samples; ++j) {
            float x = sample[j][d];
            total += x;
            energy = fmaf(x, x, energy);
            maximum = fmaxf(maximum, fabsf(x));
        }
        for (int j = 0; j < samples; ++j) {
            float x = samples * sample[j][d] - total;
            distance[j] = fmaf(x, x, distance[j]);
        }
    }
    energy = warp_sum(energy);
    maximum = comfy::warp_reduce_fmax(maximum);
    for (int j = 0; j < samples; ++j) {
        float x = warp_sum(distance[j]);
        if (!lane) distances[j][warp] = x;
    }
    __syncthreads();
    if (!t) {
        float best = FLT_MAX;
        winner = 0;
        for (int j = 0; j < samples; ++j) {
            float x = 0;
            for (float partial : distances[j]) x += partial;
            if (x < best) { best = x; winner = j; }
        }
    }
    __syncthreads();
    float residual_energy = 0, residual_max = 0;
    for (int d = t; d < layout.dim; d += blockDim.x)
        for (int j = 0; j < samples; ++j) {
            float x = sample[j][d] - sample[winner][d];
            residual_energy = fmaf(x, x, residual_energy);
            residual_max = fmaxf(residual_max, fabsf(x));
        }
    residual_energy = warp_sum(residual_energy);
    residual_max = comfy::warp_reduce_fmax(residual_max);
    if (!lane) {
        sum[0][warp] = energy;
        sum[1][warp] = residual_energy;
        peak[0][warp] = maximum;
        peak[1][warp] = residual_max;
    }
    __syncthreads();
    if (!t) {
        float old_energy = 0, new_energy = 0, old_max = 0, new_max = 0;
        for (int w = 0; w < 4; ++w) {
            old_energy += sum[0][w];
            new_energy += sum[1][w];
            old_max = fmaxf(old_max, peak[0][w]);
            new_max = fmaxf(new_max, peak[1][w]);
        }
        anchors[blockIdx.y * layout.heads + blockIdx.x] =
            new_energy < old_energy && new_max <= old_max * 1.125f ? winner * (layout.length - 1) / 8 : -1;
    }
}

template<int Dim, bool Long>
__device__ __forceinline__ void rotate(float (&x)[4], int lane) {
    if constexpr (Long && Dim == 128) {
        constexpr uint32_t signs[]{0x1035997b, 0x8087f5ee, 0xee2e4e1a, 0x71132418};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (!(signs[lane / 8] >> (4 * (lane % 8) + i) & 1)) x[i] = -x[i];
    }
#pragma unroll
    for (int step = 1; step <= 2; step *= 2)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (!(i & step)) {
                float a = x[i], b = x[i + step];
                x[i] = a + b;
                x[i + step] = a - b;
            }
    for (float& a : x) a *= 0.5f;
    if constexpr (Long) {
        constexpr int width = Dim == 64 ? 16 : 32;
        constexpr unsigned active = Dim == 64 ? 0xffffu : 0xffffffffu;
#pragma unroll
        for (int step = 1; step < width; step *= 2)
#pragma unroll
            for (float& a : x) {
                float b = __shfl_xor_sync(active, a, step, width);
                a = lane & step ? b - a : a + b;
            }
        for (float& a : x) a *= Dim == 64 ? 0.25f : 0.1767766952966369f;
    }
}

template<class T>
__device__ __forceinline__ void load4(const T* input, float (&values)[4]) {
    using Vector = std::conditional_t<sizeof(T) == 2, uint2, uint4>;
    Vector packed = __ldg(reinterpret_cast<const Vector*>(input));
    auto components = reinterpret_cast<const T*>(&packed);
#pragma unroll
    for (int i = 0; i < 4; ++i) values[i] = float(components[i]);
}

template<class T, int Dim, int Span, bool Query, bool Long>
__device__ __forceinline__ void pack(const T* input, int8_t* output, float* scale, int tile,
                     int rows, int64_t stride, int anchor) {
    constexpr int groups = Query ? 8 : 4;
    // The widest K tile shares one scale across two channel warps.
    constexpr bool split = !Query && Dim == 256 && Span == 128;
    constexpr int channels = split ? 1 : (Dim + 127) / 128;
    constexpr int count = Span / groups;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int channel_tile = split ? warp / 4 : 0;
    for (int g = warp % 4; g < groups; g += 4) {
        float data[channels][count][4];
        float peak = 0;
#pragma unroll
        for (int c = 0; c < channels; ++c) {
            int d = (c + channel_tile) * 128 + lane * 4;
            if (Dim == 64 && lane >= 16) {
                for (auto& row : data[c])
                    for (float& x : row) x = 0;
                continue;
            }
            float bias[4]{};
            if (anchor >= 0) load4(input+anchor*stride+d,bias);
#pragma unroll
            for (int j = 0; j < count; ++j) {
                int row = tile * Span + (Query ? j * 8 + g : j / 2 * 8 + 2 * g + j % 2);
                auto& v = data[c][j];
                if (row < rows) {
                    load4(input+row*stride+d,v);
                    for (int i = 0; i < 4; ++i) v[i] -= bias[i];
                } else {
                    for (float& x : v) x = 0.f;
                }
                rotate<Dim, Long>(v, lane);
                for (float x : v) peak = fmaxf(peak, fabsf(x));
            }
        }
        peak = comfy::warp_reduce_fmax(peak);
        if constexpr (split) {
            __shared__ float halves[2][4];
            if (!lane) halves[channel_tile][g] = peak;
            __syncthreads();
            peak = fmaxf(halves[0][g],halves[1][g]);
        }
        float s = peak / 127.f + 1e-7f;
        if (!lane && !channel_tile) scale[tile * groups + g] = s;
        float inv = 1.f / s;
#pragma unroll
        for (int c = 0; c < channels; ++c) {
            int d = (c + channel_tile) * 128 + lane * 4;
            if (d >= Dim) continue;
#pragma unroll
            for (int j = 0; j < count; ++j) {
                int row = tile * Span + (Query ? j * 8 + g : j / 2 * 8 + 2 * g + j % 2);
                if (row < rows) {
                    auto& x = data[c][j];
                    comfy::store4_i8(output + int64_t(row) * Dim + d,
                        comfy::quant_int8_rcp(x[0], inv), comfy::quant_int8_rcp(x[1], inv),
                        comfy::quant_int8_rcp(x[2], inv), comfy::quant_int8_rcp(x[3], inv));
                }
            }
        }
    }
}

struct Packed {
    const void* input;
    int8_t* values;
    float* scales;
    Rows layout;
    int tiles;
};

template<class T, int D, int K, bool Long, bool QueryOnly = false, bool KeyOnly = false>
__global__ void pack_heads(Packed q, Packed k, const int* anchors) {
    int h = blockIdx.y, b = blockIdx.z, tile = blockIdx.x;
    constexpr int Q = D == 256 ? 16 : 32;
    if (!KeyOnly && tile < q.tiles) {
        if (h >= q.layout.heads) return;
        int bh = b * q.layout.heads + h;
        pack<T,D,Q,true,Long>(static_cast<const T*>(q.input) + q.layout.offset(b,h),
            q.values + int64_t(bh) * q.layout.length * D, q.scales + bh * q.tiles * 8,
            tile, q.layout.length, q.layout.token, -1);
    } else if (!QueryOnly && h < k.layout.heads) {
        int bh = b * k.layout.heads + h;
        pack<T,D,K,false,Long>(static_cast<const T*>(k.input) + k.layout.offset(b,h),
            k.values + int64_t(bh) * k.layout.length * D, k.scales + bh * k.tiles * 4,
            tile - q.tiles, k.layout.length, k.layout.token, anchors[bh]);
    }
}

template<class T, int D, int K, bool Long>
void launch_pack(Packed q, Packed k, int batch, const int* anchor, cudaStream_t stream) {
    if constexpr (D == 256) {
        pack_heads<T,D,K,Long,true><<<dim3(q.tiles,q.layout.heads,batch),128,0,stream>>>(q,{},anchor);
        check("quant_q");
        pack_heads<T,D,K,Long,false,true><<<dim3(k.tiles,k.layout.heads,batch),K == 128 ? 256 : 128,0,stream>>>({},k,anchor);
        check("quant_k");
    } else {
        pack_heads<T,D,K,Long><<<dim3(q.tiles+k.tiles,max(q.layout.heads,k.layout.heads),batch),128,0,stream>>>(q,k,anchor);
        check("quant_qk fused");
    }
}

template<class T, bool Long>
void dispatch_pack(Packed q, Packed k, int batch, int tile, const int* anchor, cudaStream_t stream) {
    if (q.layout.dim == 64) launch_pack<T,64,64,Long>(q,k,batch,anchor,stream);
    else if (q.layout.dim == 128 && tile == 64) launch_pack<T,128,64,Long>(q,k,batch,anchor,stream);
    else if (q.layout.dim == 128) launch_pack<T,128,128,Long>(q,k,batch,anchor,stream);
    else if (tile == 64) launch_pack<T,256,64,Long>(q,k,batch,anchor,stream);
    else launch_pack<T,256,128,Long>(q,k,batch,anchor,stream);
}

__global__ void pack_cache(const nv_bfloat16* input, int8_t* output, float* scales,
                           const int64_t* position, int heads, int capacity, int pages,
                           int page_size, bool initialize) {
    int length = int(*position), b = blockIdx.z / heads, h = blockIdx.z % heads;
    int page = blockIdx.y + (initialize ? 0 : max(0, (length - 1) / page_size - 1));
    int start = page * page_size;
    if (page >= pages || start >= length) return;
    int64_t dest = (int64_t(b) * pages + page) * heads + h;
    int source = initialize ? start : start % capacity;
    pack<nv_bfloat16,256,64,false,true>(input + (int64_t(blockIdx.z) * capacity + source) * 256,
        output + dest * page_size * 256, scales + dest * (page_size / 16),
        blockIdx.x, min(page_size,length-start), 256, -1);
}
}

extern "C" void launch_quant_qk_per_thread_int8(
    const void* q, void* qi, void* qs, const void* k, void* ki, void* ks,
    int B, int Hq, int Lq, int Hk, int Lk, int C, int BQ, int WQ, int BK, int WK,
    int64_t qb, int64_t qh, int64_t qn, int64_t kb, int64_t kh, int64_t kn,
    int dtype, void* scratch, cudaStream_t stream) {
    if (C != 64 && C != 128 && C != 256)
        throw std::runtime_error("quant_qk_per_thread_int8: padded head_dim must be 64, 128, or 256");
    if (BQ != 128 || WQ != (C == 256 ? 16 : 32) || (BK != 64 && BK != 128) || WK != BK || (C == 64 && BK != 64))
        throw std::runtime_error("quant_qk_per_thread_int8: unsupported block/warp configuration");
    if (!scratch) throw std::runtime_error("quant_qk_per_thread_int8: anchor_indices scratch is required");
    auto aligned = [](int64_t stride, int length) { return length < 2 || (stride > 0 && stride % 4 == 0); };
    int alignment = dtype == 0 ? 16 : 8;
    if (uintptr_t(q) % alignment || uintptr_t(k) % alignment ||
        !aligned(qb,B) || !aligned(qh,Hq) || !aligned(qn,Lq) ||
        !aligned(kb,B) || !aligned(kh,Hk) || !aligned(kn,Lk))
        throw std::runtime_error("quant_qk_per_thread_int8: Q/K base pointers and B/H/N strides must preserve 4-element alignment");
    Packed pq{q,static_cast<int8_t*>(qi),static_cast<float*>(qs),{Lq,Hq,C,qb,qh,qn},((Lq+127)/128)*(128/WQ)};
    Packed pk{k,static_cast<int8_t*>(ki),static_cast<float*>(ks),{Lk,Hk,C,kb,kh,kn},(Lk+BK-1)/BK};
    auto* anchors = static_cast<int*>(scratch);
    DISPATCH_FP_DTYPE(dtype,T,[&] {
        select_anchor<<<dim3(Hk,B),128,0,stream>>>(static_cast<const T*>(k),pk.layout,anchors);
        check("detect_k_anchor");
        if (Lk <= 256) dispatch_pack<T,false>(pq,pk,B,BK,anchors,stream);
        else dispatch_pack<T,true>(pq,pk,B,BK,anchors,stream);
    });
}

extern "C" void launch_int8_decode_quant_q(
    const void* q, int8_t* out, float* scales, int B, int H, int rows, cudaStream_t stream) {
    Packed input{q,out,scales,{rows,H,256,int64_t(H)*rows*256,int64_t(rows)*256,256},8};
    pack_heads<nv_bfloat16,256,64,true,true><<<dim3(8,H,B),128,0,stream>>>(input,{},nullptr);
}

extern "C" void launch_int8_decode_quant_k(
    const void* k, int8_t* out, float* scales, const int64_t* position,
    int B, int H, int capacity, int pages, int page_size, bool initialize, cudaStream_t stream) {
    pack_cache<<<dim3(page_size/64,initialize ? pages : 2,B*H),128,0,stream>>>(
        static_cast<const nv_bfloat16*>(k),out,scales,position,H,capacity,pages,page_size,initialize);
}
