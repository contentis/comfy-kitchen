// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include "svdquant_utils.cuh"
#include <algorithm>
#include <climits>
#include <cfloat>

#ifdef COMFY_HAVE_CUTLASS
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass_gemm_common.cuh"
#include <map>
#include <tuple>
#endif

extern "C" void launch_cublas_gemm_int8_kernel(const void*, const void*, void*, int64_t,
    int64_t, int64_t, void*, int64_t, cudaStream_t);
extern "C" bool launch_cutlass_int8_dequant_strided(const void*, const void*, const void*,
    const void*, const void*, void*, int64_t, int64_t, int64_t, int64_t, int, cudaStream_t);

namespace {
using comfy::from_float;
using comfy::svdquant::pack_int4_pair;
using comfy::svdquant::unpack_int4_pair;

template<class T> struct Four { T a,b,c,d; };
template<class T>
__device__ Four<T> butterfly(T a, T b, T c, T d) {
    if constexpr (std::is_same_v<T,float>)
        return {(a+b+c-d)*.5f,(a+b-c+d)*.5f,(a-b+c+d)*.5f,(-a+b+c+d)*.5f};
    else {
        const auto scale = from_float<T>(.5f);
        auto u = __hadd(a,b), v = __hsub(c,d), x = __hsub(a,b), y = __hadd(c,d);
        return {__hmul(scale,__hadd(u,v)), __hmul(scale,__hsub(u,v)),
                __hmul(scale,__hadd(x,y)), __hmul(scale,__hsub(y,x))};
    }
}

template<class T>
__device__ void put(T* out, int stride, Four<T> v) {
    out[0] = v.a; out[stride] = v.b; out[2*stride] = v.c; out[3*stride] = v.d;
}

template<int Stride, class T, bool FloatMath = false>
__device__ void rotate_stage(const T* in, T* out, int thread) {
    int pos = (thread/Stride)*4*Stride + thread%Stride;
    auto p = in + pos;
    if constexpr (FloatMath) {
        auto z = butterfly(float(p[0]),float(p[Stride]),float(p[2*Stride]),float(p[3*Stride]));
        put(out+pos,Stride,Four<T>{from_float<T>(z.a),from_float<T>(z.b),from_float<T>(z.c),from_float<T>(z.d)});
    } else {
        put(out+pos,Stride,butterfly(p[0],p[Stride],p[2*Stride],p[3*Stride]));
    }
}

template<int Group, bool Decode, class T>
__device__ void rotate(T* a, T* b, T* out, int t) {
    if constexpr (Group == 16) {
        rotate_stage<4,T,Decode>(a,out,t);
    } else {
        rotate_stage<4>(a,b,t);
        __syncthreads();
        if constexpr (Group == 64) {
            rotate_stage<16,T,Decode>(b,out,t);
        } else {
            rotate_stage<16>(b,a,t);
            __syncthreads();
            rotate_stage<64>(a,out,t);
        }
    }
}

template<class T>
__device__ float scale_for(float peak) {
    constexpr float cap = std::is_same_v<T,half> ? 65504.f :
        (std::is_same_v<T,nv_bfloat16> ? 3.38953139e38f : FLT_MAX);
    return fmaxf(fminf(cap,peak)*(1.f/7.f),1e-10f);
}

__device__ float noise(uint64_t seed, uint64_t index) {
    uint64_t key = seed + index;
    uint32_t state = (uint32_t(key) ^ uint32_t(key >> 32)) * 747796405u + 2891336453u;
    uint32_t scrambled = ((state >> (4 + (state >> 28))) ^ state) * 277803737u;
    return ((scrambled ^ (scrambled >> 22)) >> 8) * 0x1p-24f;
}

template<bool Stochastic, bool FloatOutput>
__device__ int quantize(float value, float inverse, uint64_t seed, int64_t index) {
    float x = value * inverse;
    if constexpr (Stochastic) x = floorf(x + noise(seed,index));
    if constexpr (FloatOutput) {
        if constexpr (!Stochastic) x = nearbyintf(x);
        return int(fminf(7.f,fmaxf(-7.f,x)));
    }
    return max(-7,min(7,__float2int_rn(x)));
}

__device__ float block_peak(float x) {
    __shared__ float peaks[32];
    x = comfy::svdquant::warp_absmax(x);
    if (threadIdx.x % 32 == 0) peaks[threadIdx.x/32] = x;
    __syncthreads();
    float result = 0;
    for (int i = 0; i < blockDim.x/32; ++i) result = fmaxf(result,peaks[i]);
    return result;
}

template<class Input, class Work, int Group, bool Bytes, bool Stochastic, bool FloatOutput>
__global__ void encode(const Input* x, int8_t* output, float* scales, int k, uint64_t seed) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto row = reinterpret_cast<Work*>(storage);
    auto input = x + int64_t(blockIdx.x)*k;
    int tid = threadIdx.x;
    float peak = 0;
    if constexpr (Group) {
        constexpr int per_group = Group / 4;
        int local = tid / per_group, lane = tid % per_group;
        int groups = blockDim.x / per_group;
        auto temporary = row + k + local * Group;
        for (int first = 0; first < k/Group; first += groups) {
            int g = first + local, col = g * Group + lane*4;
            auto current = g < k/Group ? row + g * Group : temporary;
            Four<Work> values;
            if (g < k/Group) {
                values = butterfly(from_float<Work>(float(input[col])),
                    from_float<Work>(float(input[col+1])), from_float<Work>(float(input[col+2])),
                    from_float<Work>(float(input[col+3])));
            } else {
                auto zero = from_float<Work>(0.f);
                values = {zero,zero,zero,zero};
            }
            put(current+4*lane,1,values);
            __syncthreads();
            // Each stage partitions a tile into disjoint quartets, including in-place stages.
            rotate<Group,false>(current,temporary,current,lane);
            __syncthreads();
        }
        for (int c = tid; c < k; c += blockDim.x) peak = fmaxf(peak,fabsf(float(row[c])));
    } else {
        for (int c = tid; c < k; c += blockDim.x) peak = fmaxf(peak,fabsf(float(input[c])));
    }
    float scale = scale_for<Input>(block_peak(peak));
    if (!tid) scales[blockIdx.x] = scale;
    float reciprocal = 1.f / scale;
    int64_t offset = int64_t(blockIdx.x)*k;
    auto load = [&](int c) {
        return quantize<Stochastic,FloatOutput>(Group ? float(row[c]) : float(input[c]), reciprocal, seed, offset+c);
    };
    if constexpr (Bytes) {
        for (int c = tid*4; c < k; c += blockDim.x*4) {
            char4 values = make_char4(load(c),load(c+1),load(c+2),load(c+3));
            reinterpret_cast<char4*>(output+offset)[c/4] = values;
        }
    } else {
        for (int c = tid*8; c < k; c += blockDim.x*8) {
            uint32_t packed = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                packed |= uint32_t(uint8_t(pack_int4_pair(load(c+2*j),load(c+2*j+1)))) << (8*j);
            reinterpret_cast<uint32_t*>(output+offset/2)[c/8] = packed;
        }
    }
}

template<int Group, class T>
__global__ void decode(const int8_t* q, const float* scales, T* out, int k, bool scalar) {
    extern __shared__ __align__(16) unsigned char storage[];
    constexpr int per_group = Group/4;
    int subtile = threadIdx.x/per_group, lane = threadIdx.x%per_group;
    int g = blockIdx.y*(blockDim.x/per_group) + subtile;
    bool live = g < k/Group;
    int64_t col = int64_t(blockIdx.x)*k + g*Group;
    T* a = reinterpret_cast<T*>(storage) + subtile*2*Group;
    T* b = a + Group;
    int qa=0,qb=0,qc=0,qd=0;
    if (live) {
        auto p = q + col/2 + lane*2;
        unpack_int4_pair(p[0],qa,qb);
        unpack_int4_pair(p[1],qc,qd);
    }
    const float s = float(from_float<T>(scales[scalar ? 0 : blockIdx.x]*.5f));
    int sum = qa+qb+qc+qd;
    put(a+4*lane,1,Four<T>{from_float<T>((sum-2*qd)*s),from_float<T>((sum-2*qc)*s),
                         from_float<T>((sum-2*qb)*s),from_float<T>((sum-2*qa)*s)});
    __syncthreads();
    rotate<Group,true>(a,b,live ? out+col : a,lane);
}

template<int Group, bool Bytes, bool Wide, class Input>
void encode_rows(const void* input, void* output, void* scales, int64_t rows, int k,
                 bool stochastic, uint64_t seed, cudaStream_t stream) {
    using Work = std::conditional_t<Wide,float,Input>;
    int threads = 256;
    if constexpr (Group == 256)
        threads = Wide ? 1024 : rows == 1 ? 512 : k <= 4096 ? 256 : k == 15360 ? 640 : 1024;
    else if constexpr (Group) threads = k > 4096 ? 512 : 128;
    int bytes = Group ? (k + 4*threads)*sizeof(Work) : 0;
    DISPATCH_BOOL(stochastic, Stochastic, [&] {
        auto fn = encode<Input,Work,Group,Bytes,Stochastic,Wide>;
        if (bytes) cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
        fn<<<rows,threads,bytes,stream>>>(static_cast<const Input*>(input),
            static_cast<int8_t*>(output),static_cast<float*>(scales),k,seed);
    });
}

void launch_error(const char* label) {
    if (auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string(label) + cudaGetErrorString(err));
}

template<int Group, class T>
void decode_rows(const void* input, const void* scales, void* output, int64_t rows,
                 int cols, bool scalar, cudaStream_t stream) {
    constexpr int threads = Group == 256 ? 256 : 128;
    constexpr int groups = threads/(Group/4);
    decode<Group><<<dim3(rows,(int64_t(cols)/Group+groups-1)/groups),threads,8*threads*sizeof(T),stream>>>(
        static_cast<const int8_t*>(input),static_cast<const float*>(scales),
        static_cast<T*>(output),cols,scalar);
}

__device__ uint32_t expand4(int8_t p, int8_t q) {
    int a,b,c,d;
    unpack_int4_pair(p,a,b);
    unpack_int4_pair(q,c,d);
    return uint8_t(a) | uint32_t(uint8_t(b))<<8 | uint32_t(uint8_t(c))<<16 | uint32_t(uint8_t(d))<<24;
}

template<bool Aligned>
__global__ void expand(const int8_t* packed, int8_t* expanded, int64_t bytes) {
    int64_t base = 8*(int64_t(blockIdx.x)*blockDim.x+threadIdx.x);
    if (Aligned && base+8 <= bytes) {
        union { uint64_t word; int8_t byte[8]; } v;
        v.word = *reinterpret_cast<const uint64_t*>(packed+base);
        uint4 w{expand4(v.byte[0],v.byte[1]),expand4(v.byte[2],v.byte[3]),
                expand4(v.byte[4],v.byte[5]),expand4(v.byte[6],v.byte[7])};
        *reinterpret_cast<uint4*>(expanded+2*base) = w;
    } else {
        for (int64_t i = base; i < min(base+8,bytes); ++i) {
            int a,b;
            unpack_int4_pair(packed[i],a,b);
            expanded[2*i] = a; expanded[2*i+1] = b;
        }
    }
}

template<class Out, class Bias>
struct Result {
    const float *xs, *ws;
    const Bias* bias;
    Out* y;
    int cols;
    bool scalar;
    __device__ void store(int row, int col, int dot) const {
        float v = float(dot)*xs[row]*ws[scalar ? 0 : col];
        if (bias) v += float(bias[col]);
        y[int64_t(row)*cols+col] = from_float<Out>(v);
    }
};

template<class Out, class Bias>
__global__ void int8_gemv(const int8_t* x, const int8_t* w, int k, Result<Out,Bias> out) {
    int row = blockIdx.y, col = 8*blockIdx.x + threadIdx.x/32;
    if (col >= out.cols) return;
    auto a = reinterpret_cast<const int*>(x + int64_t(row)*k);
    auto b = w + int64_t(col)*(k/2);
    int lane = threadIdx.x%32, v=0;
    for (int j = lane; j < k/4; j += 32)
        v = __dp4a(a[j],int(expand4(b[2*j],b[2*j+1])),v);
#pragma unroll
    for (int shift = 16; shift; shift /= 2) v += __shfl_down_sync(0xffffffff,v,shift);
    if (!lane) out.store(row,col,v);
}

template<class Out, class Bias>
__global__ void finish_chunk(const int32_t* input, int offset, int width, int64_t total,
                             Result<Out,Bias> out) {
    int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < total) out.store(i/width,offset+i%width,input[i]);
}

template<class Out, class Bias>
__global__ void int4_matmul(const int8_t* x, const int8_t* w, int m, int k, Result<Out,Bias> out) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int stages = 3, rows = 32, cols = 256, bytes = 32;
    __shared__ __align__(16) int8_t tile[stages][rows+cols][bytes];
    int tid = threadIdx.x, warp = tid/32, lane = tid%32;
    int row = (warp%2)*16 + lane/4, col = (warp/2)*64 + lane/4;
    int rb = blockIdx.y*rows, cb = blockIdx.x*cols;
    int acc[8][4]{};
    auto stage = [&](int g) {
        if (g >= k/64) return;
        for (int i = tid; i < 2*(rows+cols); i += blockDim.x) {
            int r = i/2, half = i%2;
            auto dest = tile[g%stages][r] + 16*half;
            bool act = r < rows;
            int index = act ? rb+r : cb+r-rows;
            if (index < (act ? m : out.cols)) {
                auto src = (act ? x : w) + int64_t(index)*(k/2) + g*bytes + 16*half;
                comfy::svdquant::cp_async_16b(dest,src);
            } else {
                *reinterpret_cast<uint4*>(dest) = make_uint4(0,0,0,0);
            }
        }
    };
    stage(0);
    comfy::svdquant::cp_async_commit_group();
    stage(1);
    comfy::svdquant::cp_async_commit_group();
    for (int g = 0; g < k/64; ++g) {
        stage(g+2);
        comfy::svdquant::cp_async_commit_group();
        comfy::svdquant::cp_async_wait_group<2>();
        __syncthreads();
        int slot = g%stages, byte = (lane%4)*8;
        auto r0 = *reinterpret_cast<const uint2*>(tile[slot][row]+byte);
        auto r1 = *reinterpret_cast<const uint2*>(tile[slot][row+8]+byte);
        uint32_t a[4]{r0.x,r1.x,r0.y,r1.y};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            auto rv = *reinterpret_cast<const uint2*>(tile[slot][rows+col+8*t]+byte);
            uint32_t b[2]{rv.x,rv.y};
            mma::dot4<mma::Operand::s4,mma::MMAMode::kInplaceUpdate>(acc[t],a,b);
        }
        __syncthreads();
    }
    comfy::svdquant::cp_async_wait_group<0>();
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int r = rb + row + 8*(j/2);
            int c = cb + (warp/2)*64 + 8*t + 2*(lane%4) + j%2;
            if (r < m && c < out.cols) out.store(r,c,acc[t][j]);
        }
#else
    int row = blockIdx.y * 32, col = blockIdx.x * 256 + threadIdx.x;
    if (col < out.cols)
        for (int i = row; i < min(row + 32, m); ++i) out.store(i,col,0);
#endif
}

template<class Invoke>
void output_types(int dtype, int bias_dtype, bool bias, bool validate, Invoke call) {
    if (!validate) {
        dtype = dtype == 1 || dtype == 2 ? dtype : 0;
        bias_dtype = bias_dtype == 1 || bias_dtype == 2 ? bias_dtype : 0;
    }
    DISPATCH_FP_DTYPE(dtype, Out, [&] {
        DISPATCH_FP_DTYPE(bias ? bias_dtype : 0, Bias, [&] { call(Out{}, Bias{}); });
    });
}

int float_bytes(int dtype) {
    if (dtype == 0) return 4;
    if (dtype == 1 || dtype == 2) return 2;
    throw std::runtime_error("unsupported floating point dtype code");
}
}

extern "C" {
void launch_quantize_int4_rowwise_kernel(const void* input, void* output, void* scales,
    int64_t m, int64_t k, int dtype, bool stochastic, uint64_t seed, cudaStream_t stream) {
    if (k % 64) return;
    if (unsigned(dtype) <= 2)
        DISPATCH_FP_DTYPE(dtype,T,[&] { encode_rows<0,false,false,T>(input,output,scales,m,k,stochastic,seed,stream); });
    launch_error("CUDA INT4 rowwise quantization failed: ");
}

void launch_quantize_int4_rowwise_convrot64_kernel(const void* input, void* output, void* scales,
    int64_t m, int64_t k, int group, int dtype, bool stochastic, uint64_t seed, cudaStream_t stream) {
    if ((group != 16 && group != 64 && group != 256) || k % group) return;
    if (unsigned(dtype) <= 2)
        DISPATCH_FP_DTYPE(dtype,T,[&] {
            auto fn = group == 16 ? encode_rows<16,false,false,T> : group == 64 ?
                encode_rows<64,false,false,T> : encode_rows<256,false,false,T>;
            fn(input,output,scales,m,k,stochastic,seed,stream);
        });
    launch_error("CUDA INT4 rowwise convrot quantization failed: ");
}

void launch_quantize_int4_rowwise_convrot64_to_int8_kernel(const void* input, void* output,
    void* scales, int64_t m, int64_t k, int group, int dtype, bool stochastic,
    uint64_t seed, cudaStream_t stream) {
    if (group != 256 || k % 256) return;
    if (unsigned(dtype) <= 2)
        DISPATCH_FP_DTYPE(dtype,T,[&] {
            auto fn = k <= 4096 ? encode_rows<256,true,true,T> : encode_rows<256,true,false,T>;
            fn(input,output,scales,m,k,stochastic,seed,stream);
        });
    launch_error("CUDA INT4 rowwise convrot INT8-output quantization failed: ");
}

void launch_dequantize_int4_convrot64_kernel(const void* input, const void* scales, void* output,
    int64_t rows, int64_t cols, int64_t scale_size, int group, int dtype, cudaStream_t stream) {
    if (!rows || !cols || (group != 16 && group != 64 && group != 256) || cols % group) return;
    if (unsigned(dtype) <= 2)
        DISPATCH_FP_DTYPE(dtype,T,[&] {
            auto fn = group == 16 ? decode_rows<16,T> : group == 64 ? decode_rows<64,T> : decode_rows<256,T>;
            fn(input,scales,output,rows,cols,scale_size==1,stream);
        });
}

void launch_unpack_int4_to_int8_kernel(const void* input, void* output, int64_t rows,
    int64_t half_k, cudaStream_t stream) {
    if (!rows || !half_k) return;
    int64_t size = rows*half_k;
    bool aligned = !(reinterpret_cast<uintptr_t>(input) % 8) && !(reinterpret_cast<uintptr_t>(output) % 16);
    auto fn = aligned ? expand<true> : expand<false>;
    fn<<<(size+2047)/2048,256,0,stream>>>(static_cast<const int8_t*>(input),static_cast<int8_t*>(output),size);
}

void launch_int4_linear_kernel(const void* act, const void* weight, const void* xs,
    const void* ws, const void* bias, void* out, int64_t m, int64_t n, int64_t k,
    bool has_bias, int dtype, int bias_dtype, cudaStream_t stream) {
    if (k % 64) return;
    output_types(dtype,bias_dtype,has_bias,false,[&](auto o, auto b) {
        Result<decltype(o),decltype(b)> result{static_cast<const float*>(xs),static_cast<const float*>(ws),
            has_bias ? static_cast<const decltype(b)*>(bias) : nullptr,static_cast<decltype(o)*>(out),int(n),false};
        int4_matmul<<<dim3((n+255)/256,(m+31)/32),256,0,stream>>>(
            static_cast<const int8_t*>(act),static_cast<const int8_t*>(weight),m,k,result);
    });
}

void launch_int4_weight_int8_act_gemv_dequant_kernel(const void* input, const void* weight,
    const void* xs, const void* ws, const void* bias, void* out, int64_t m, int64_t n,
    int64_t k, int64_t scales, bool has_bias, int dtype, int bias_dtype, cudaStream_t stream) {
    if (!n || !k) return;
    if (k % 4) throw std::runtime_error("int4_weight_int8_act_gemv_dequant requires K divisible by 4");
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
        throw std::runtime_error("int4_weight_int8_act_gemv_dequant only supports M,N,K <= INT_MAX");
    if (scales != 1 && scales != n)
        throw std::runtime_error("INT4 packed GEMV weight scale must be scalar or per-output-channel");
    output_types(dtype,bias_dtype,has_bias,true,[&](auto o, auto b) {
        Result<decltype(o),decltype(b)> result{static_cast<const float*>(xs),static_cast<const float*>(ws),
            has_bias ? static_cast<const decltype(b)*>(bias) : nullptr,static_cast<decltype(o)*>(out),int(n),scales==1};
        int8_gemv<<<dim3((n+7)/8,m),256,0,stream>>>(
            static_cast<const int8_t*>(input),static_cast<const int8_t*>(weight),k,result);
    });
    launch_error("CUDA packed INT4 weight GEMV failed: ");
}

void launch_int4_weight_int8_act_gemm_dequant_chunked_kernel(const void* input, const void* weight,
    const void* xs, const void* ws, const void* bias, void* out, void* packed_workspace,
    void* accumulator, void* lt_workspace, int64_t lt_bytes, int64_t m, int64_t n,
    int64_t k, int64_t scales, int64_t chunk, bool try_cutlass, bool has_bias, int dtype,
    int bias_dtype, cudaStream_t stream) {
    if (!m || !n || !k) return;
    if (k % 2) throw std::runtime_error("int4_weight_int8_act_gemm_dequant_chunked requires K divisible by 2");
    if (chunk <= 0) throw std::runtime_error("int4_weight_int8_act_gemm_dequant_chunked requires positive chunk_cols");
    if (m > INT_MAX || n > INT_MAX || k > INT_MAX || chunk > INT_MAX)
        throw std::runtime_error("int4_weight_int8_act_gemm_dequant_chunked only supports M,N,K,chunk <= INT_MAX");
    if (scales != 1 && scales != n)
        throw std::runtime_error("INT4 chunked GEMM weight scale must be scalar or per-output-channel");
    int stride = float_bytes(dtype), bias_stride = has_bias ? float_bytes(bias_dtype) : 0;
    for (int64_t offset = 0; offset < n; offset += chunk) {
        int64_t width = std::min(n-offset,chunk);
        launch_unpack_int4_to_int8_kernel(static_cast<const int8_t*>(weight)+offset*(k/2),packed_workspace,width,k/2,stream);
        if (try_cutlass && m >= 1024 && (width >= 4096 || (n == 2560 && width == 2560)) &&
            scales != 1 && (!has_bias || bias_dtype == dtype) &&
            launch_cutlass_int8_dequant_strided(input,packed_workspace,xs,
                static_cast<const float*>(ws)+offset,
                has_bias ? static_cast<const char*>(bias)+offset*bias_stride : nullptr,
                static_cast<char*>(out)+offset*stride,m,width,k,n,dtype,stream))
            continue;
        launch_cublas_gemm_int8_kernel(input,packed_workspace,accumulator,m,width,k,lt_workspace,lt_bytes,stream);
        output_types(dtype,bias_dtype,has_bias,true,[&](auto o, auto b) {
            Result<decltype(o),decltype(b)> result{static_cast<const float*>(xs),static_cast<const float*>(ws),
                has_bias ? static_cast<const decltype(b)*>(bias) : nullptr,static_cast<decltype(o)*>(out),int(n),scales==1};
            finish_chunk<<<(m*width+255)/256,256,0,stream>>>(static_cast<const int32_t*>(accumulator),
                offset,width,m*width,result);
        });
    }
    launch_error("CUDA chunked INT4 weight INT8 GEMM failed: ");
}
}

#ifdef COMFY_HAVE_CUTLASS
namespace {
namespace ct = cutlass;
namespace ep = ct::epilogue::threadblock;
template<int M, int N, int K> using Tile = ct::gemm::GemmShape<M,N,K>;

template<class Out>
struct CutlassInt4 {
    const void *input, *weight, *input_scales, *weight_scales, *bias;
    void* output;
    int64_t m,n,k;
    cudaStream_t stream;

    template<bool Bias, int M, int N, int K, int WM, int WN>
    bool run() const {
        using Elem = ct::int4b_t;
        using TB = Tile<M,N,K>;
        using Warp = Tile<WM,WN,K>;
        constexpr int alignment = 128 / ct::sizeof_bits<Out>::value;
        constexpr auto round = ct::FloatRoundStyle::round_to_nearest;
        using Threads = ep::OutputTileThreadLayout<TB,Warp,Out,alignment,1>;
        using Row = cute::Stride<cute::_0,cute::_1,int32_t>;
        using Col = cute::Stride<cute::_1,cute::_0,int32_t>;
        using Matrix = cute::Stride<int64_t,cute::_1,int64_t>;
        using XScale = ep::VisitorColBroadcast<Threads,float,Col>;
        using WScale = ep::VisitorRowBroadcast<Threads,float,Row>;
        using BiasLoad = ep::VisitorRowBroadcast<Threads,Out,Row>;
        using Mul = ep::VisitorCompute<ct::multiplies,float,float,round>;
        using MulFinal = ep::VisitorCompute<ct::multiplies,std::conditional_t<Bias,float,Out>,float,round>;
        using Add = ep::VisitorCompute<ct::plus,Out,float,round>;
        using XScaled = ep::Sm80EVT<Mul,ep::VisitorAccFetch,XScale>;
        using Scaled = ep::Sm80EVT<MulFinal,XScaled,WScale>;
        using Biased = ep::Sm80EVT<Add,Scaled,BiasLoad>;
        using Store = ep::VisitorAuxStore<Threads,Out,round,Matrix>;
        using EVT = ep::Sm80EVT<Store,std::conditional_t<Bias,Biased,Scaled>>;
        using Kernel = typename ct::gemm::kernel::DefaultGemmWithVisitor<
            Elem,ct::layout::RowMajor,ct::ComplexTransform::kNone,32,
            Elem,ct::layout::ColumnMajor,ct::ComplexTransform::kNone,32,
            Out,ct::layout::RowMajor,alignment,int32_t,float,ct::arch::OpClassTensorOp,
            ct::arch::Sm89,TB,Warp,Tile<16,8,64>,EVT,
            ct::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,3,
            ct::arch::OpMultiplyAddSaturate,1>::GemmKernel;
        using Op = ct::gemm::device::GemmUniversalAdapter<Kernel>;
        const auto xs = static_cast<const float*>(input_scales);
        const auto ws = static_cast<const float*>(weight_scales);
        auto a = static_cast<const Elem*>(input), b = static_cast<const Elem*>(weight);
        Row row{cute::_0{},cute::_1{},int(n)};
        typename Scaled::Arguments scaled{{{}, {const_cast<float*>(xs),0.f,{cute::_1{},cute::_0{},int(m)}},{}},
            {const_cast<float*>(ws),0.f,row},{}};
        typename Store::Arguments dest{static_cast<Out*>(output),{n,cute::_1{},m*n}};
        if constexpr (Bias) {
            typename EVT::Arguments args{{scaled,{static_cast<Out*>(const_cast<void*>(bias)),Out(0),row},{}},dest};
            return comfy_cutlass::launch_universal<Op>(a,b,args,m,n,k,stream);
        } else {
            typename EVT::Arguments args{scaled,dest};
            return comfy_cutlass::launch_universal<Op>(a,b,args,m,n,k,stream);
        }
    }

    template<bool Bias>
    bool select() const {
        using Runner = bool (CutlassInt4::*)() const;
        static constexpr Runner variants[] = {
            &CutlassInt4::run<Bias,128,256,128,64,64>,
            &CutlassInt4::run<Bias,128,256,256,64,64>,
            &CutlassInt4::run<Bias,128,512,256,64,128>,
            &CutlassInt4::run<Bias,256,256,256,64,128>,
            &CutlassInt4::run<Bias,256,128,256,64,64>,
            &CutlassInt4::run<Bias,128,128,256,64,64>,
            &CutlassInt4::run<Bias,64,256,256,64,64>
        };
        if (m == 4608 && n == 3072 && k == 15360) return (this->*variants[0])();
        using Shape = std::tuple<int,int64_t,int64_t,int64_t>;
        static std::mutex guard;
        static std::map<Shape,int> cache;
        int device = 0;
        cudaGetDevice(&device);
        Shape shape{device,m,n,k};
        thread_local Shape previous{-1,0,0,0};
        thread_local int chosen = -1;
        if (shape != previous) {
            {
                std::lock_guard<std::mutex> lock(guard);
                auto it = cache.find(shape);
                chosen = it == cache.end() ? -2 : it->second;
            }
            if (chosen == -2) {
                int best = tune(variants);
                std::lock_guard<std::mutex> lock(guard);
                chosen = cache.emplace(shape,best).first->second;
            }
            previous = shape;
        }
        return chosen >= 0 && ((this->*variants[chosen])() || (this->*variants[chosen])());
    }

    template<class Runner, size_t Count>
    int tune(const Runner (&variants)[Count]) const {
        struct Event {
            cudaEvent_t value{};
            Event() { cudaEventCreate(&value); }
            ~Event() { if (value) cudaEventDestroy(value); }
        } start, stop;
        if (!start.value || !stop.value) {
            for (size_t i = 0; i < Count; ++i)
                if ((this->*variants[i])()) return i;
            return -1;
        }
        int selected = -1;
        float fastest = FLT_MAX;
        for (size_t i = 0; i < Count; ++i) {
            auto launch = [&] { return (this->*variants[i])(); };
            if (!launch()) continue;
            for (int j = 0; j < 8; ++j) launch();
            cudaEventRecord(start.value,stream);
            for (int j = 0; j < 32; ++j) launch();
            cudaEventRecord(stop.value,stream);
            if (cudaEventSynchronize(stop.value) != cudaSuccess) continue;
            float ms = 0;
            if (cudaEventElapsedTime(&ms,start.value,stop.value) == cudaSuccess && ms < fastest) {
                selected = i;
                fastest = ms;
            }
        }
        return selected;
    }

    bool run() const { return bias ? select<true>() : select<false>(); }
};
}
#endif

extern "C" bool launch_cutlass_int4_dequant(const void* input, const void* weight, const void* xs,
    const void* ws, const void* bias, void* output, int64_t m, int64_t n, int64_t k,
    int dtype, cudaStream_t stream) {
#ifdef COMFY_HAVE_CUTLASS
    if (!m || !n || !k) return true;
    if (k % 64) return false;
    auto run = [&](auto value) {
        return CutlassInt4<decltype(value)>{input,weight,xs,ws,bias,output,m,n,k,stream}.run();
    };
    switch (dtype) {
        case 0: return run(float{});
        case 1: return run(cutlass::half_t{});
        case 2: return run(cutlass::bfloat16_t{});
    }
#endif
    return false;
}
