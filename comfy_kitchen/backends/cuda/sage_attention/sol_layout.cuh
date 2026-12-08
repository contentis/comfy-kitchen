// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "math.cuh"
#include "mma.cuh"

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define SOL_SM80 1
#else
#define SOL_SM80 0
#endif

namespace sol {
constexpr int HEAD_DIM = 128, BLOCK = 64, LD_TILE = HEAD_DIM + 8;
constexpr int NTOK_MAX = 256, TOK_HIST_BINS = 128, TOK_GROUP = 2;
constexpr float NEG = -3e38f, TILE_MASKED = -1e37f;
constexpr int TILE_KC = HEAD_DIM / 32, TILE_NKT = BLOCK / 8, TILE_NT = HEAD_DIM / 8;
constexpr int TILE_PKC = BLOCK / 32, TILE_LDK = HEAD_DIM, TILE_LDV = BLOCK;

__host__ __device__ __forceinline__ int perm_d(int d) {
    return (d & ~31) | ((d & 12) << 1) | ((d & 16) >> 2) | (d & 3);
}
__host__ __device__ __forceinline__ int perm_key(int i) {
    return (i & ~14) | ((i & 6) << 1) | ((i & 8) >> 2);
}
__host__ __device__ __forceinline__ int perm_key_inv(int i) {
    return (i & ~14) | ((i & 12) >> 1) | ((i & 2) << 2);
}
__device__ __forceinline__ int swz_k(int row) { return (row & 3) << 1; }
__device__ __forceinline__ int swz_v(int col) { return (col ^ (col >> 2)) & 3; }
__device__ __forceinline__ int block_len_of(const int32_t* lengths, int block, int tokens) {
    int available = min(BLOCK, tokens - BLOCK * block);
    return lengths ? min(max(lengths[block],1),available) : available;
}
__device__ __forceinline__ int8_t q8(float x, float inverse) {
    return static_cast<int8_t>(min(127,max(-127,__float2int_rn(x*inverse))));
}

template<bool Maximum>
__device__ __forceinline__ float reduce128(float value, float* scratch) {
    int i = threadIdx.x;
    scratch[i] = value;
    __syncthreads();
#pragma unroll
    for (int stride = 64; stride > 0; stride /= 2) {
        if (i < stride) {
            value = Maximum ? fmaxf(value,scratch[i+stride]) : value + scratch[i+stride];
            scratch[i] = value;
        }
        __syncthreads();
    }
    value = scratch[0];
    __syncthreads();
    return value;
}
__device__ __forceinline__ float block_max128(float x, float* s) { return reduce128<true>(x,s); }
__device__ __forceinline__ float block_sum128(float x, float* s) { return reduce128<false>(x,s); }

enum SolElem : int { SOL_BF16, SOL_FP16 };
template<class T> __device__ __forceinline__ float to_f32(T x) { return float(x); }
template<class T> __device__ __forceinline__ T from_f32(float x) { return T(x); }

template<class T>
__device__ __forceinline__ void stage_tile64(T* tile, const T* src, int64_t stride, int length) {
    int lane = threadIdx.x % 16;
    for (int row = threadIdx.x / 16; row < BLOCK; row += HEAD_DIM / 16) {
        auto dst = reinterpret_cast<uint4*>(tile + row*LD_TILE + lane*8);
        *dst = row < length ? *reinterpret_cast<const uint4*>(src + row*stride + lane*8)
                            : make_uint4(0,0,0,0);
    }
}

template<class T, bool Center>
__device__ __forceinline__ float row_scale(const T* row, const float* mean) {
    float peak = 0.f;
#pragma unroll 8
    for (int d = 0; d < HEAD_DIM; ++d)
        peak = fmaxf(peak, fabsf(float(row[d]) - (Center ? mean[d] : 0.f)));
    return fmaxf(peak / 127.f, 1e-8f);
}

template<class T, bool Center>
__device__ __forceinline__ void store_row(const T* row, const float* mean, float scale, int8_t* output) {
    alignas(16) int8_t bytes[HEAD_DIM];
    float inverse = scale ? 1.f / scale : 0.f;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        bytes[perm_d(d)] = scale ? q8(float(row[d]) - (Center ? mean[d] : 0.f), inverse) : 0;
#pragma unroll
    for (int i = 0; i < HEAD_DIM/16; ++i)
        reinterpret_cast<uint4*>(output)[i] = reinterpret_cast<const uint4*>(bytes)[i];
}

template<class T>
__device__ __forceinline__ void quant_q_rows(const T* tile, int len, int rows, int8_t* q, float* scales, int heads) {
    int t = threadIdx.x;
    if (t >= rows) return;
    auto row = tile + t*LD_TILE;
    float scale = t < len ? row_scale<T,false>(row,nullptr) : 0.f;
    scales[t*heads] = scale;
    store_row<T,false>(row,nullptr,scale,q+int64_t(t)*heads*HEAD_DIM);
}

template<class T>
__device__ __forceinline__ float centroid_quant(const T* tile, int len, float* scratch, int8_t* center, float* scale) {
    int d = threadIdx.x;
    float mean = 0;
    for (int t = 0; t < len; ++t) mean += float(tile[t*LD_TILE+d]);
    mean /= float(len);
    float s = fmaxf(block_max128(fabsf(mean),scratch) / 127.f, 1e-8f);
    auto bytes = reinterpret_cast<int8_t*>(scratch);
    bytes[perm_d(d)] = q8(mean,1.f/s);
    __syncthreads();
    if (d < HEAD_DIM/16) reinterpret_cast<uint4*>(center)[d] = reinterpret_cast<uint4*>(bytes)[d];
    if (!d) *scale = s;
    return mean;
}

template<class T>
__device__ __forceinline__ void quant_k_rows(const T* tile, int len, const float* mean,
        const float* bias, int8_t* keys, float2* meta) {
    int p = threadIdx.x;
    if (p >= BLOCK) return;
    int t = perm_key(p);
    auto row = tile + t*LD_TILE;
    bool valid = t < len;
    float s = valid ? row_scale<T,true>(row,mean) : 0.f;
    meta[p] = make_float2(s, valid ? (bias ? bias[t] : 0.f) : NEG);
    store_row<T,true>(row,mean,s,keys+p*HEAD_DIM);
}

__device__ __forceinline__ void norm_rope_rows(__nv_bfloat16* tile, int ld, int len,
        const float* coefficients, const __nv_bfloat16* weight, float eps, int rot) {
    int lane = threadIdx.x & 31, channel = 4*lane;
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = float(weight[channel+i]);
    for (int t = threadIdx.x/32; t < len; t += blockDim.x/32) {
        auto row = tile + t*ld + channel;
        float a = float(row[0]), b = float(row[1]), c = float(row[2]), d = float(row[3]);
        float energy = a*a + b*b + c*c + d*d;
#pragma unroll
        for (int off = 16; off; off /= 2) energy += __shfl_xor_sync(0xffffffff,energy,off);
        float inv = rsqrtf(energy/HEAD_DIM + eps);
        int half = rot / 2;
        int partner = channel < half ? lane + half/4 : channel < rot ? lane - half/4 : lane;
        float x[] = {a,b,c,d};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // RoPE consumes the normalized bf16 value.
            float n = float(__float2bfloat16(x[i]*inv*w[i]));
            float paired = __shfl_sync(0xffffffff,n,partner);
            if (channel < rot) {
                auto f = reinterpret_cast<const float2*>(coefficients)[int64_t(t)*rot+channel+i];
                n = f.x*n + f.y*paired;
            }
            row[i] = __float2bfloat16(n);
        }
    }
}

template<bool Unsigned>
__device__ __forceinline__ void mma_bytes(int32_t* acc, const uint32_t* a, const uint32_t* b) {
#if SOL_SM80
#define SOL_BYTE_MMA(TYPE) asm volatile("mma.sync.aligned.m16n8k32.row.col.satfinite.s32." TYPE ".s8.s32 " \
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
    : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
    if constexpr (Unsigned) { SOL_BYTE_MMA("u8"); }
    else { SOL_BYTE_MMA("s8"); }
#undef SOL_BYTE_MMA
#endif
}
__device__ __forceinline__ void mma_s8(int32_t* d, const uint32_t* a, const uint32_t* b) { mma_bytes<false>(d,a,b); }
__device__ __forceinline__ void mma_u8s8(int32_t* d, const uint32_t* a, const uint32_t* b) { mma_bytes<true>(d,a,b); }
__device__ __forceinline__ void mma_bf16(float* acc, const uint32_t* a, const uint32_t* b) {
#if SOL_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

template<bool Probability, int Chunks>
__device__ __forceinline__ void contract_bytes(const int8_t* data, const uint32_t (&a)[Chunks][4],
        int row, int quad, int32_t* acc) {
    constexpr int stride = Probability ? TILE_LDV : TILE_LDK;
    int swizzle = Probability ? swz_v(row) : swz_k(row);
#pragma unroll
    for (int k = 0; k < Chunks; ++k) {
        int byte = 16*((2*k + quad/2) ^ swizzle) + 8*(quad%2);
        auto v = *reinterpret_cast<const uint2*>(data + row*stride + byte);
        uint32_t b[2]{v.x,v.y};
        mma_bytes<Probability>(acc,a[k],b);
    }
}
__device__ __forceinline__ void tile_qk(const int8_t* keys, const uint32_t (&q)[TILE_KC][4],
        int row, int quad, int32_t (&score)[TILE_NKT][4]) {
#pragma unroll
    for (int i = 0; i < TILE_NKT; ++i) {
#pragma unroll
        for (int e = 0; e < 4; ++e) score[i][e] = 0;
        contract_bytes<false>(keys,q,8*i+row,quad,score[i]);
    }
}

template<bool Track>
__device__ __forceinline__ void tile_scores(const int32_t (&dot)[TILE_NKT][4], const float2* key,
        const float (&query)[2], int quad, float (&score)[TILE_NKT][4], float (&peak)[2]) {
#pragma unroll
    for (int i = 0; i < TILE_NKT; ++i) {
        const auto pair = *reinterpret_cast<const float4*>(key + 8*i + 2*quad);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float s = fmaf(math::i2f_exact(dot[i][e]), query[e/2] * (e%2 ? pair.z : pair.x),
                           e%2 ? pair.w : pair.y);
            score[i][e] = s;
            if constexpr (Track) peak[e/2] = fmaxf(peak[e/2],s);
        }
    }
}

__device__ __forceinline__ void tile_rowmax(const float (&score)[TILE_NKT][4],
        float (&peak)[2], bool (&live)[2]) {
#pragma unroll
    for (int i = 0; i < TILE_NKT; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            if (score[i][e] > TILE_MASKED) {
                live[e/2] = true;
                peak[e/2] = fmaxf(peak[e/2],score[i][e]);
            }
}

template<bool Guard>
__device__ __forceinline__ void tile_softmax_pv(float (&score)[TILE_NKT][4], float (&peak)[2],
        bool (&live)[2], const int8_t* values, int row, int quad, float (&maxima)[2],
        float (&denominator)[2], float (&previous)[2], float (&numerator)[TILE_NT][4]) {
    uint32_t prob[TILE_PKC][4];
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int offset = 1; offset <= 2; ++offset) {
            peak[r] = fmaxf(peak[r],__shfl_xor_sync(0xffffffff,peak[r],offset));
            if constexpr (Guard) live[r] |= __shfl_xor_sync(0xffffffff,int(live[r]),offset);
        }
        if (Guard && !live[r]) peak[r] = previous[r];
        alpha[r] = exp2f(previous[r]-peak[r]);
        previous[r] = peak[r];
        maxima[r] = fmaxf(maxima[r],peak[r]);
        float shift = Guard && !live[r] ? 3e38f : peak[r]-7.99435344f;
        uint32_t sum = 0;
#pragma unroll
        for (int k = 0; k < TILE_PKC; ++k) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int i = 4*k + 2*h, e = 2*r;
                auto a = exp2f(score[i][e]-shift), b = exp2f(score[i][e+1]-shift);
                auto c = exp2f(score[i+1][e]-shift), d = exp2f(score[i+1][e+1]-shift);
                auto packed = mma::pack_u8x4_exact_nonneg(a,b,c,d);
                prob[k][2*h+r] = packed;
                sum = __dp4a(packed,0x01010101u,sum);
            }
        }
        sum += __shfl_xor_sync(0xffffffff,sum,1);
        sum += __shfl_xor_sync(0xffffffff,sum,2);
        denominator[r] = denominator[r]*alpha[r] + math::i2f_exact(int(sum));
    }
#pragma unroll
    for (int i = 0; i < TILE_NT; ++i) {
        int32_t dot[4]{};
        contract_bytes<true>(values,prob,8*i+row,quad,dot);
#pragma unroll
        for (int e = 0; e < 4; ++e)
            numerator[i][e] = fmaf(numerator[i][e],alpha[e/2],math::i2f_exact(dot[e]));
    }
}

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    auto x = __floats2bfloat162_rn(lo,hi);
    return reinterpret_cast<uint32_t&>(x);
}
template<bool L1>
__device__ __forceinline__ void copy_async(void* dst, const void* src) {
#if SOL_SM80
    uint32_t address = __cvta_generic_to_shared(dst);
    if constexpr (L1) asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src));
    else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src));
#endif
}
__device__ __forceinline__ void cp_async16(void* d, const void* s) { copy_async<false>(d,s); }
__device__ __forceinline__ void cp_async16_ca(void* d, const void* s) { copy_async<true>(d,s); }
__device__ __forceinline__ void cp_commit() {
#if SOL_SM80
    asm volatile("cp.async.commit_group;");
#endif
}
template<int N> __device__ __forceinline__ void cp_wait() {
#if SOL_SM80
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
#endif
}
}
