// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include <cfloat>

namespace {
using namespace comfy;

template<class T, int Width, bool Pad, bool High>
__global__ void encode(const T* src, const float* tensor_scale, uint8_t* dst,
    __nv_fp8_e4m3* scales, int64_t groups, int64_t rows, int64_t cols,
    int64_t input_rows, int64_t input_cols) {
    constexpr int lanes = 16/Width;
    auto chunk = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    auto values = quantization::load_group<T,Width,Pad>(src,chunk,cols, input_rows,input_cols);
    float maxval = quantization::group_absmax(values);
    for (int step=lanes/2; step; step/=2) {
        auto other = __shfl_xor_sync(__activemask(),maxval,step,lanes);
        maxval = fmaxf(maxval,other);
    }
    float global = *tensor_scale;
    __nv_fp8_e4m3 local(fminf(448.f, __fdividef(maxval*(1.f/6),global)));
    if (chunk%lanes == 0) {
        auto g = chunk/lanes;
        scales[scale_factor_swizzled_offset(g/groups,g%groups,groups)] = local;
    }
    float inv = fminf(FLT_MAX,__fdividef(1.f,float(local)*global));
    using Storage = std::conditional_t<Width==16,uint64_t,uint16_t>;
    Storage bytes = 0;
#pragma unroll
    for (int p=0; p<Width/2; ++p) {
        auto byte = fp4_pair<High>(float(values.values[2*p])*inv,float(values.values[2*p+1])*inv);
        bytes |= Storage(byte) << (8*p);
    }
    reinterpret_cast<Storage*>(dst)[chunk] = bytes;
}

template<class T, bool High, bool Aligned>
__global__ void decode(const uint8_t* src, const float* tensor_scale, const __nv_fp8_e4m3* scales,
    T* dst, int64_t groups) {
    int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    auto g = i/4;
    float scale = *tensor_scale * float(scales[scale_factor_swizzled_offset(g/groups,g%groups,groups)]);
    uint16_t bits;
    if constexpr (Aligned) bits = reinterpret_cast<const uint16_t*>(src)[i];
    else bits = uint16_t(src[2*i]) | (uint16_t(src[2*i+1])<<8);
    union Output {
        T values[4];
        std::conditional_t<sizeof(T)==2,uint2,uint4> packed;
        __device__ Output() {}
    } out;
#pragma unroll
    for (int p=0; p<2; ++p) {
        auto raw = __nv_cvt_fp4x2_to_halfraw2(uint8_t(bits>>(8*p)),__NV_E2M1);
        auto pair = __half22float2(__half2(raw));
        out.values[2*p] = T((High?pair.y:pair.x)*scale);
        out.values[2*p+1] = T((High?pair.x:pair.y)*scale);
    }
    reinterpret_cast<decltype(out.packed)*>(dst)[i] = out.packed;
}

template<class T,int Width>
void launch_encode(const void* src,const void* scale, void* dst,void* scales,
    int64_t rows,int64_t cols,int64_t ir,int64_t ic,bool high,cudaStream_t stream) {
    int64_t chunks = rows*cols/Width;
    int threads = quantization::block_size(chunks,128);
    bool pad = rows!=ir || cols!=ic || !optimized::aligned_to(src,16);
    DISPATCH_BOOL(pad,Pad,[&] {
        DISPATCH_BOOL(high,High,[&] {
            encode<T,Width,Pad,High><<<chunks/threads,threads,0,stream>>>(
                static_cast<const T*>(src),static_cast<const float*>(scale),static_cast<uint8_t*>(dst),
                static_cast<__nv_fp8_e4m3*>(scales),cols/16,rows,cols,ir,ic);
        });
    });
}
}

extern "C" void launch_quantize_nvfp4_kernel(const void* src,const void* scale,void* dst,void* scales,
    int64_t rows,int64_t cols,int64_t ir,int64_t ic,float,int dtype,bool high,cudaStream_t stream) {
    if (!rows || !cols) return;
    if (rows%16 || cols%16)
        throw std::runtime_error("num_rows and num_cols must be divisible by 16 for FP4 block quantization");
    DISPATCH_HALF_DTYPE(dtype,T,[&] {
        auto run = rows*cols < 4194304 ? launch_encode<T,4> : launch_encode<T,16>;
        run(src,scale,dst,scales,rows,cols,ir,ic,high,stream);
    });
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void launch_dequantize_nvfp4_kernel(const void* src,const void* scale,const void* scales,
    void* dst,int64_t rows,int64_t cols,int dtype,bool high,cudaStream_t stream) {
    if (!rows || !cols) return;
    if (rows%16 || cols%16)
        throw std::runtime_error("num_rows and num_cols must be divisible by 16 for FP4 block dequantization");
    int64_t chunks = rows*cols/4;
    int threads = comfy::quantization::block_size(chunks,128);
    DISPATCH_FP_DTYPE(dtype,T,[&] {
        DISPATCH_BOOL(high,High,[&] {
            DISPATCH_BOOL(comfy::optimized::aligned_to(src,2),Aligned,[&] {
                decode<T,High,Aligned><<<chunks/threads,threads,0,stream>>>(
                    static_cast<const uint8_t*>(src),static_cast<const float*>(scale),
                    static_cast<const __nv_fp8_e4m3*>(scales),static_cast<T*>(dst),cols/16);
            });
        });
    });
    CUDA_CHECK(cudaGetLastError());
}
