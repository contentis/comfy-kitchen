// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include <stdexcept>
#include <string>

namespace {
__device__ int packed_row(int row) {
    return (row & ~14) | ((row & 8) >> 2) | ((row & 6) << 1);
}

template<class T>
__device__ __forceinline__ void load8(const T* input, T (&values)[8]) {
    auto* dst = reinterpret_cast<uint4*>(values);
    auto* src = reinterpret_cast<const uint4*>(input);
    dst[0] = src[0];
    if constexpr (sizeof(T) == 4) dst[1] = src[1];
}

template<class T, int Threads, bool Cache>
__global__ void pack_values(const T* input, int8_t* output, float* scales, int rows, int padded,
    int heads, int dim, int64_t sb, int64_t sh, int64_t sn,
    const int64_t* position = nullptr, int pages = 0, bool init = false) {
    int tile = blockIdx.x % (dim / 8);
    int bh = blockIdx.x / (dim / 8);
    int64_t destination = int64_t(bh) * dim + tile * 8;
    input += (bh / heads) * sb + (bh % heads) * sh + tile * 8;
    if constexpr (Cache) {
        int length = int(*position);
        int page = blockIdx.y + (init ? 0 : max(0, (length - 1) / padded - 1));
        int start = page * padded;
        if (page >= pages || start >= length) return;
        input += (init ? start : start % (sh / sn)) * sn;
        destination += (int64_t(bh / heads) * (pages - 1) + page) * heads * dim;
        rows = min(padded,length-start);
    }
    __shared__ float maximum[8][Threads/32], inverses[8];
    float peak[8]{};
    auto accumulate = [&](int row) {
        alignas(16) T values[8];
        load8(input+row*sn,values);
#pragma unroll
        for (int j = 0; j < 8; ++j) peak[j] = fmaxf(peak[j],fabsf(float(values[j])));
    };
    int row = threadIdx.x;
    for (; row+3*Threads < rows; row += 4*Threads) {
#pragma unroll
        for (int i = 0; i < 4; ++i) accumulate(row+i*Threads);
    }
    for (; row < rows; row += Threads) accumulate(row);
    for (int j = 0; j < 8; ++j) {
        float x = comfy::warp_reduce_fmax(peak[j]);
        if (threadIdx.x % 32 == 0) maximum[j][threadIdx.x / 32] = x;
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        int d = threadIdx.x;
        float peak = 0;
        for (float x : maximum[d]) peak = fmaxf(peak,x);
        float s = fmaxf(peak * (1.f / 127.f),1e-12f);
        scales[destination+d] = s;
        inverses[d] = 1.f / s;
    }
    __syncthreads();
    for (int row = rows - 1 - threadIdx.x; row >= 0; row -= Threads) {
        alignas(16) T values[8];
        load8(input+row*sn,values);
        int col = packed_row(row);
#pragma unroll
        for (int d = 0; d < 8; ++d)
            output[(destination + d) * padded + col] = comfy::float_to_int8_rn(float(values[d])*inverses[d]);
    }
    for (int row = rows + threadIdx.x; row < padded; row += Threads) {
        int col = packed_row(row);
#pragma unroll
        for (int d = 0; d < 8; ++d)
            output[(destination + d) * padded + col] = 0;
    }
}
}

extern "C" void launch_quant_v_int8_kernel(const void* v, void* out, void* scale,
    int B, int H, int N, int D, int padded, int64_t sb, int64_t sh, int64_t sn, int dtype, cudaStream_t stream) {
    int bytes = dtype == 0 ? 4 : 2;
    auto aligned = [bytes](int64_t stride, int size) { return size < 2 || stride % (16 / bytes) == 0; };
    if (uintptr_t(v)%16 || !aligned(sb,B) || !aligned(sh,H) || !aligned(sn,N))
        throw std::runtime_error("quant_v_int8: V base pointer and B/H/N strides must be 16-byte aligned");
    if (D <= 0 || D % 8)
        throw std::runtime_error("quant_v_int8: head_dim must be a positive multiple of 8");
    int blocks = B * H * (D / 8);
    DISPATCH_FP_DTYPE(dtype,T,[&] {
        auto launch = [&](auto threads) {
            constexpr int block_threads = decltype(threads)::value;
            pack_values<T,block_threads,false><<<blocks,block_threads,0,stream>>>(
                static_cast<const T*>(v),static_cast<int8_t*>(out),static_cast<float*>(scale),N,padded,H,D,sb,sh,sn);
        };
        if (N <= 256) launch(std::integral_constant<int,128>{});
        else launch(std::integral_constant<int,512>{});
    });
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("quant_v_int8 kernel launch failed: ") + cudaGetErrorString(error));
}

extern "C" void launch_int8_decode_quant_v(const void* v, int8_t* out, float* scales,
    const int64_t* position, int B, int H, int capacity, int pages, int size, bool init, cudaStream_t stream) {
    pack_values<nv_bfloat16,128,true><<<dim3(B*H*32,init ? pages : 2),128,0,stream>>>(
        static_cast<const nv_bfloat16*>(v),out,scales,size,size,H,256,int64_t(H)*capacity*256,int64_t(capacity)*256,256,
        position,pages,init);
}
