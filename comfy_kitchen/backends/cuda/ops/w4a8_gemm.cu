// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"
#include "svdquant_utils.cuh"
#include <climits>

extern "C" bool launch_cutlass_int8_dequant_strided(const void*,const void*,const void*,const void*,
    const void*,void*,int64_t,int64_t,int64_t,int64_t,int,cudaStream_t);

namespace {
constexpr int workers=256;
template<class S> __device__ float scale_value(S value) {
    if constexpr (std::is_same_v<S,uint8_t>) {
        __nv_fp8_e4m3 v;
        v.__x=value;
        return float(v);
    } else return value;
}
__device__ int8_t quantized(float value,float scale) {
    constexpr float magic=12582912.f;
    float shifted=__fadd_rn(__fmul_rn(value,scale),magic);
    return int8_t(__float_as_int(fminf(magic+127,fmaxf(magic-127,shifted))));
}
template<int Bits> __device__ unsigned row_code(const uint8_t* src,int k,int col) {
    unsigned code=(src[col/2]>>(4*(col%2)))&15;
    if constexpr (Bits==6) code|=((src[k/2+col/4]>>(2*(col%4)))&3)<<4;
    return code;
}
template<int Bits> __device__ float level(unsigned code,const float* book) {
    if constexpr (Bits==4) if (book) return book[code];
    return float(int(code)-(1<<(Bits-1)));
}
union Codes16 { uint4 packed; uint32_t words[4]; int8_t values[16]; };
template<int Bits,class Scale>
__device__ Codes16 decode_row(const uint8_t* row,const Scale* scales,const float* book,int k,int g,int col) {
    uint2 low=*reinterpret_cast<const uint2*>(row+col/2);
    unsigned high=0;
    if constexpr (Bits==6) high=*reinterpret_cast<const unsigned*>(row+k/2+col/4);
    Codes16 decoded;
    auto qscale=scale_value(scales[col/g]);
#pragma unroll
    for (int i=0;i<16;++i) {
        unsigned code=((i<8?low.x:low.y)>>(4*(i%8)))&15;
        if constexpr (Bits==6) code|=((high>>(2*i))&3)<<4;
        float s=qscale;
        if constexpr (Bits==4) if (g<16) s=scale_value(scales[(col+i)/g]);
        decoded.values[i]=quantized(level<Bits>(code,book),s);
    }
    return decoded;
}

template<int Bits> struct Record {
    static constexpr int payload=64*Bits, bytes=payload+32;
    const uint8_t* data;
    __device__ uint8_t scale(int lane,int sub) const { return data[payload+4*(lane/4)+sub]; }
    __device__ unsigned codes(int lane,int sub) const {
        if constexpr (Bits==4) return *reinterpret_cast<const uint16_t*>(data+lane*8+2*sub);
        else {
            auto a=reinterpret_cast<const uint2*>(data)[lane];
            unsigned b=reinterpret_cast<const unsigned*>(data+256)[lane];
            switch (sub) {
                case 0: return a.x;
                case 1: return __funnelshift_r(a.x,a.y,24);
                case 2: return __funnelshift_r(a.y,b,16);
                default: return b>>8;
            }
        }
    }
};

template<int Bits,class Scale,bool Packed>
__global__ void expand(const uint8_t* src,const Scale* scales,const float* book,int8_t* out,int64_t vectors,
    int first,int k,int g) {
    __shared__ float levels[16];
    if constexpr (Bits==4) {
        if (book && threadIdx.x<16) levels[threadIdx.x]=book[threadIdx.x];
        if (book) __syncthreads();
    }
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=vectors) return;
    int64_t n=first+i/(k/16);
    int col=16*(i%(k/16));
    const float* table=book?levels:nullptr;
    Codes16 decoded;
    if constexpr (Packed) {
        Record<Bits> r{src+((n/16)*(k/32)+col/32)*Record<Bits>::bytes};
        int lane=4*(n%8), sub=2*(col/16%2)+n/8%2;
        float s=scale_value(r.scale(lane,sub));
#pragma unroll
        for (int j=0;j<4;++j) {
            unsigned codes=r.codes(lane+j,sub);
#pragma unroll
            for (int e=0;e<4;++e) decoded.values[4*j+e]=
                quantized(level<Bits>((codes>>(Bits*e))&((1<<Bits)-1),table),s);
        }
    } else decoded=decode_row<Bits>(src+n*(int64_t(k)*Bits/8),scales+n*(k/g),table,k,g,col);
    reinterpret_cast<uint4*>(out)[i]=decoded.packed;
}

template<class S,bool Packed=false>
void launch_expand(const void* data,const void* scales,const void* book,void* out,
    int64_t n,int64_t k,int64_t group,int64_t bits,int first,cudaStream_t stream) {
    int64_t count=n*(k/16);
    if (!count) return;
    auto launch=[&](auto tag) {
        constexpr int B=decltype(tag)::value;
        expand<B,S,Packed><<<(count+workers-1)/workers,workers,0,stream>>>(
            static_cast<const uint8_t*>(data),static_cast<const S*>(scales),static_cast<const float*>(book),
            static_cast<int8_t*>(out),count,first,k,group);
    };
    if (bits==6) launch(std::integral_constant<int,6>{});
    else launch(std::integral_constant<int,4>{});
}

template<int Bits,bool Scratch>
__global__ void interleave(uint8_t* data,const uint8_t* scales,uint8_t* buffer,int first,int last,int k) {
    using R=Record<Bits>;
    int row_bytes=k*Bits/8, source_bytes=16*row_bytes, target_bytes=(k/32)*R::bytes;
    constexpr int parts=Scratch?1:8;
    for (int slab=last-1-blockIdx.x/parts;slab>=first;--slab) {
        const uint8_t* base=data+int64_t(slab)*source_bytes;
        if constexpr (Scratch) {
            for (int j=threadIdx.x;j<source_bytes/4;j+=blockDim.x)
                reinterpret_cast<uint32_t*>(buffer)[j]=reinterpret_cast<const uint32_t*>(base)[j];
            __syncthreads();
            base=buffer;
        }
        auto dst=data+int64_t(slab)*target_bytes;
        for (int j=(blockIdx.x%parts)*blockDim.x+threadIdx.x;j<target_bytes;j+=parts*blockDim.x) {
            int tile=j/R::bytes, byte=j%R::bytes;
            uint8_t value;
            if (byte>=R::payload) {
                int s=byte-R::payload, row=s/4+8*(s%2);
                value=scales[(int64_t(slab)*16+row)*(k/16)+2*tile+s/2%2];
            } else {
                int lane=byte<256?byte/8:(byte-256)/4;
                int local=byte<256?byte%8:8+(byte-256)%4;
                int sub=local/(Bits/2), row=lane/4+8*(sub%2);
                int col=32*tile+16*(sub/2)+4*(lane%4);
                const uint8_t* src=base+row*row_bytes;
                if constexpr (Bits==4) value=src[col/2+local%2];
                else {
                    unsigned word=0;
#pragma unroll
                    for (int e=0;e<4;++e) word|=row_code<6>(src,k,col+e)<<(6*e);
                    value=word>>(8*(local%3));
                }
            }
            dst[j]=value;
        }
        if constexpr (Scratch) __syncthreads();
        else break;
    }
}

struct Gemm {
    const int8_t* x;
    const uint8_t* w;
    const float *channels,*rows;
    int m,n,k,group;
};
template<class T,int Bits>
__global__ void gemv(Gemm g,const uint8_t* scales,const float* book,const T* bias,T* out) {
    __shared__ float table[16];
    if constexpr (Bits==4) {
        if (threadIdx.x<16) table[threadIdx.x]=level<4>(threadIdx.x,book);
        __syncthreads();
    }
    int lane=threadIdx.x%32, col=4*blockIdx.x+threadIdx.x/32;
    if (col>=g.n) return;
    auto row=g.w+int64_t(col)*(g.k*Bits/8);
    auto s=scales+int64_t(col)*(g.k/g.group);
    int sums[8]{};
    for (int k=lane*16;k<g.k;k+=16*32) {
        auto vec=decode_row<Bits>(row,s,table,g.k,g.group,k);
        for (int r=0;r<g.m;++r) {
            auto x=reinterpret_cast<const int*>(g.x+int64_t(r)*g.k+k);
#pragma unroll
            for (int j=0;j<4;++j) sums[r]=__dp4a(x[j],int(vec.words[j]),sums[r]);
        }
    }
    for (int r=0;r<g.m;++r) {
        int acc=sums[r];
#pragma unroll
        for (int t=16;t;t/=2) acc+=__shfl_xor_sync(~0u,acc,t);
        if (!lane) out[int64_t(r)*g.n+col]=T(float(acc)*g.rows[r]*g.channels[col]+(bias?float(bias[col]):0));
    }
}

__device__ uint32_t lookup(uint32_t codes,uint4 table) {
    uint32_t selector=codes&0x7777u;
    auto lo=__byte_perm(table.x,table.y,selector);
    auto hi=__byte_perm(table.z,table.w,selector);
    return __byte_perm(lo,hi,0x3210u|((codes&0x8888u)>>1));
}

template<class T,int Bits>
__global__ void packed_gemm(Gemm g,const uint4* lut,const float* bias,const T* residual,const T* res_scale,
    int* workspace,int* counters,T* out,int depth) {
#if __CUDA_ARCH__ >= 800
    using R=Record<Bits>;
    constexpr int warps=8, stages=4;
    using L=std::conditional_t<Bits==4,uint4,float>;
    __shared__ L table[256];
    __shared__ uint4 activations[8][33];
    __shared__ alignas(16) uint8_t stage[warps][stages][R::bytes];
    int tid=threadIdx.x, lane=tid%32, warp=tid/32, group=lane/4, part=lane%4;
    int n=blockIdx.x*warps+warp;
    for (int i=tid;i<256;i+=blockDim.x) {
        if constexpr (Bits==4) table[i]=lut[i];
        else table[i]=scale_value(uint8_t(i));
    }
    int k0=blockIdx.y*depth;
    for (int i=tid;i<16*depth;i+=blockDim.x) {
        int row=i/(2*depth), col=i%(2*depth);
        activations[row][col]=row<g.m?
            reinterpret_cast<const uint4*>(g.x+int64_t(row)*g.k+k0*32)[col]:uint4{};
    }
    __syncthreads();
    if (n>=g.n/16) return;
    auto fill=[&](int i) {
        if (i<depth && lane<R::bytes/16) comfy::svdquant::cp_async_16b(stage[warp][i%stages]+16*lane,
            g.w+(int64_t(n)*(g.k/32)+k0+i)*R::bytes+16*lane);
        comfy::svdquant::cp_async_commit_group();
    };
    for (int i=0;i<stages-1;++i) fill(i);
    int sum[4]{};
    for (int t=0;t<depth;++t) {
        fill(t+stages-1);
        comfy::svdquant::cp_async_wait_group<stages-1>();
        __syncwarp();
        R record{stage[warp][t%stages]};
        uint32_t a[4],b[2]{};
#pragma unroll
        for (int p=0;p<4;++p) {
            unsigned codes=record.codes(lane,p);
            auto scale=table[record.scale(lane,p)];
            if constexpr (Bits==4) a[p]=lookup(codes,scale);
            else {
                unsigned value=0;
#pragma unroll
                for (int i=0;i<4;++i)
                    value|=uint32_t(uint8_t(quantized(level<6>((codes>>(6*i))&63,nullptr),scale)))<<(8*i);
                a[p]=value;
            }
        }
        auto v=reinterpret_cast<const uint32_t*>(&activations[group][2*t])+part;
        b[0]=v[0]; b[1]=v[4];
        mma::dot4<mma::Operand::s8,mma::MMAMode::kInplaceUpdate>(sum,a,b);
        __syncwarp();
    }
    comfy::svdquant::cp_async_wait_group<0>();
    int64_t offsets[4];
#pragma unroll
    for (int i=0;i<4;++i) {
        int row=2*part+i%2, col=16*n+group+8*(i/2);
        offsets[i]=int64_t(row)*g.n+col;
        if (row<g.m) atomicAdd(workspace+offsets[i],sum[i]);
    }
    __threadfence();
    __syncwarp();
    int prior=lane==0?atomicAdd(counters+n,1):0;
    if (__shfl_sync(~0u,prior,0)!=gridDim.y-1) return;
#pragma unroll
    for (int i=0;i<4;++i) {
        int row=2*part+i%2, col=16*n+group+8*(i/2);
        if (row>=g.m) continue;
        auto at=offsets[i];
        float linear=float(__ldcg(workspace+at))*g.rows[row]*g.channels[col]+(bias?bias[col]:0.f);
        if (residual) linear=float(residual[at])+float(res_scale[col])*float(T(linear));
        out[at]=T(linear);
        workspace[at]=0;
    }
    __syncwarp();
    if (!lane) counters[n]=0;
#endif
}
}

extern "C" void launch_pack_w4a8_mma_inplace(void* data,const void* scales,void* scratch,
    int64_t n,int64_t k,int bits,cudaStream_t stream) {
    auto launch=[&](auto tag) {
        constexpr int B=decltype(tag)::value;
        auto bytes=static_cast<uint8_t*>(data);
        auto s=static_cast<const uint8_t*>(scales);
        auto temp=static_cast<uint8_t*>(scratch);
        int last=n/16;
        while (last>2*B) {
            int first=(last*(2*B)+2*B)/(2*B+1);
            interleave<B,false><<<(last-first)*8,256,0,stream>>>(bytes,s,temp,first,last,k);
            last=first;
        }
        if (last) interleave<B,true><<<1,1024,0,stream>>>(bytes,s,temp,0,last,k);
    };
    if (bits==4) launch(std::integral_constant<int,4>{});
    else launch(std::integral_constant<int,6>{});
}

extern "C" void launch_dequant_int4_grouped_to_int8(const void* data,const void* scales,const void* book,
    void* out,int64_t n,int64_t k,int64_t g,int64_t bits,cudaStream_t stream) {
    launch_expand<float>(data,scales,book,out,n,k,g,bits,0,stream);
}
extern "C" void launch_dequant_int4_grouped_to_int8_e4m3(const void* data,const void* scales,const void* book,
    void* out,int64_t n,int64_t k,int64_t g,int64_t bits,cudaStream_t stream) {
    launch_expand<uint8_t>(data,scales,book,out,n,k,g,bits,0,stream);
}

extern "C" bool launch_w4a8_codebook_gemm_chunked(const void* x,const void* wt,const void* scales,
    const void* book,const void* channels,const void* rows,const void* bias,void* scratch,void* out,
    int64_t m,int64_t n,int64_t k,int64_t g,int64_t chunk,int64_t bits,bool packed,int dtype,cudaStream_t stream) {
    if (chunk<=0 || k<=0 || g<=0) return false;
    int stride=dtype==0?4:2;
    for (int64_t start=0;start<n;start+=chunk) {
        int64_t cols=std::min(chunk,n-start);
        if (packed) launch_expand<uint8_t,true>(wt,nullptr,book,scratch,cols,k,g,bits,start,stream);
        else launch_expand<uint8_t>(static_cast<const uint8_t*>(wt)+start*(k*bits/8),
            static_cast<const uint8_t*>(scales)+start*(k/g),book,scratch,cols,k,g,bits,0,stream);
        if (!launch_cutlass_int8_dequant_strided(x,scratch,rows,static_cast<const float*>(channels)+start,
            bias?static_cast<const char*>(bias)+start*stride:nullptr,static_cast<char*>(out)+start*stride,
            m,cols,k,n,dtype,stream)) return false;
    }
    return true;
}

extern "C" bool launch_w4a8_codebook_mma(const void* x,const void* weight,const void* decode_lut,
    const void* channels,const void* rows,const void* bias,const void* residual,const void* res_scale,
    void* workspace,void* counters,void* out,int64_t m,int64_t n,int64_t k,int64_t g,int64_t bits,
    int dtype,cudaStream_t stream) {
    if (!m || !n || !k) return true;
    if (m>8 || n>INT_MAX || k>INT_MAX || n%16 || k%256 || g!=16 ||
        (bits!=4 && bits!=6) || (bits==4 && !decode_lut)) return false;
    int device,major;
    if (cudaGetDevice(&device)!=cudaSuccess ||
        cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device)!=cudaSuccess || major<8) return false;
    Gemm args{static_cast<const int8_t*>(x),static_cast<const uint8_t*>(weight),
        static_cast<const float*>(channels),static_cast<const float*>(rows),int(m),int(n),int(k),int(g)};
    int depth=k%512?8:16;
    dim3 grid((n+127)/128,k/(32*depth));
    DISPATCH_FP_DTYPE(dtype,T,[&] {
        auto launch=[&](auto tag) {
            packed_gemm<T,decltype(tag)::value><<<grid,256,0,stream>>>(args,static_cast<const uint4*>(decode_lut),
                static_cast<const float*>(bias),static_cast<const T*>(residual),static_cast<const T*>(res_scale),
                static_cast<int*>(workspace),static_cast<int*>(counters),static_cast<T*>(out),depth);
        };
        if (bits==4) launch(std::integral_constant<int,4>{});
        else launch(std::integral_constant<int,6>{});
    });
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) throw std::runtime_error(std::string("W4A8 packed MMA failed: ")+cudaGetErrorString(status));
    return true;
}

extern "C" bool launch_w4a8_codebook_gemv(const void* x,const void* weight,const void* scales,const void* book,
    const void* channels,const void* rows,const void* bias,void* out,int64_t m,int64_t n,int64_t k,
    int64_t g,int64_t bits,int dtype,cudaStream_t stream) {
    if (m<1 || m>8 || !n) return false;
    Gemm args{static_cast<const int8_t*>(x),static_cast<const uint8_t*>(weight),
        static_cast<const float*>(channels),static_cast<const float*>(rows),int(m),int(n),int(k),int(g)};
    auto typed=[&](auto* ptr) {
        using T=std::remove_pointer_t<decltype(ptr)>;
        auto run=[&](auto tag) {
            gemv<T,decltype(tag)::value><<<(n+3)/4,128,0,stream>>>(args,static_cast<const uint8_t*>(scales),
                static_cast<const float*>(book),static_cast<const T*>(bias),static_cast<T*>(out));
        };
        if (bits==6) run(std::integral_constant<int,6>{});
        else run(std::integral_constant<int,4>{});
    };
    if (dtype==0) typed(static_cast<float*>(nullptr));
    else if (dtype==1) typed(static_cast<half*>(nullptr));
    else typed(static_cast<nv_bfloat16*>(nullptr));
    return cudaGetLastError()==cudaSuccess;
}

namespace {
__device__ float draw(int64_t index,uint64_t seed) {
    uint32_t state=(uint32_t(index)^uint32_t(seed)^uint32_t(seed>>32))*747796405u+2891336453u;
    uint32_t bits=((state>>((state>>28)+4))^state)*277803737u;
    return float((bits^(bits>>22))>>8)*0x1p-24f;
}
template<class F> __device__ int boundary(F value,int count,float x,bool upper) {
    int a=0,b=count;
    while (a<b) {
        int m=(a+b)/2;
        float v=value(m);
        if (upper?v<=x:v<x) a=m+1;
        else b=m;
    }
    return a;
}
template<int Count,bool Sorted,bool Unique,class F>
__device__ int nearest(F value,float x) {
    if constexpr (Sorted) {
        int pos=boundary(value,Count,x,false);
        int a=max(0,pos-1),b=min(Count-1,pos);
        float lo=value(a),hi=value(b);
        if (fabsf(x-hi)<fabsf(x-lo)) return b;
        if constexpr (Unique) return a;
        else return boundary(value,Count,lo,false);
    } else {
        int best=0;
        float dist=fabsf(x-value(0));
#pragma unroll
        for (int i=1;i<Count;++i) {
            float other=fabsf(x-value(i));
            if (other<dist) { best=i; dist=other; }
        }
        return best;
    }
}
__device__ float grid_value(float v) { return fminf(127.f,fmaxf(-127.f,nearbyintf(v))); }

template<int Shift>
__device__ void radix4(float (&values)[8],int lane) {
    float next[8];
#pragma unroll
    for (int r=0;r<8;++r) {
        int element=r*32+lane;
        int choice=(element>>Shift)&3;
        float input[4];
#pragma unroll
        for (int i=0;i<4;++i) {
            int bits=(i^choice)<<Shift;
            float x=values[r^(bits>>5)];
            if constexpr (Shift<5) x=__shfl_xor_sync(~0u,x,bits&31);
            input[i]=i+choice==3?-x:x;
        }
        next[r]=0.5f*((input[0]+input[1])+input[2]+input[3]);
    }
#pragma unroll
    for (int i=0;i<8;++i) values[i]=next[i];
}

template<class T,int Group>
__device__ void rotate(const T* src,T* dst,int k) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for (int first=warp*256;first<k;first+=(blockDim.x/32)*256) {
        float values[8];
#pragma unroll
        for (int r=0;r<8;++r) values[r]=float(src[first+r*32+lane]);
        radix4<0>(values,lane);
        radix4<2>(values,lane);
        // Bits 4 and 5 straddle the warp and register coordinates.
        float result[8];
#pragma unroll
        for (int r=0;r<8;++r) {
            int pair=r&~1, side=lane/16, choice=2*(r&1)+side;
            float a=values[pair],b=values[pair+1];
            float cx=__shfl_xor_sync(~0u,a,16),dx=__shfl_xor_sync(~0u,b,16);
            float e[]{side?cx:a,side?a:cx,side?dx:b,side?b:dx};
            e[3-choice]=-e[3-choice];
            result[r]=0.5f*((e[0]+e[1])+e[2]+e[3]);
        }
#pragma unroll
        for (int r=0;r<8;++r) values[r]=result[r];
        radix4<6>(values,lane);
#pragma unroll
        for (int r=0;r<8;++r) {
            int i=first+r*32+lane;
            dst[i+2*(i/Group)]=T(values[r]);
        }
    }
}

template<class T,int Bits,int Group,bool Fused,bool Stochastic>
__global__ __launch_bounds__(512) void requantize(const T* input,const float* book,uint8_t* packed,uint8_t* scales,float* channels,
    int k,uint64_t seed) {
    constexpr int levels=Bits==4?16:63;
    __shared__ float cb[16], peaks[32];
    extern __shared__ float shared[];
    int64_t row=int64_t(blockIdx.x), base=row*k;
    int groups=k/Group;
    const T* src=input+base;
    T* rotated=reinterpret_cast<T*>(shared+groups);
    if constexpr (Bits==4)
        if (threadIdx.x<16) cb[threadIdx.x]=book[threadIdx.x];
    if constexpr (Fused) rotate<T,Group>(src,rotated,k);
    __syncthreads();
    auto sample=[&](int i) {
        if constexpr (Fused) return float(rotated[i+2*(i/Group)]);
        else return float(src[i]);
    };
    float peak=0.f;
    auto codebook=[&](int i) {return cb[i];};
    for (int group=threadIdx.x;group<groups;group+=blockDim.x) {
        int start=Group*group;
        float vals[Group], largest=0.f;
#pragma unroll
        for (int i=0;i<Group;++i) {
            vals[i]=sample(start+i);
            largest=fmaxf(largest,fabsf(vals[i]));
        }
        float step=fmaxf(largest/(Bits==4?1.f:31.f),1e-8f);
        auto fit=[&](float v,float s) {
            float normalized=Fused?v*(1.f/s):v/s;
            if constexpr (Bits==4) return cb[nearest<16,Fused,true>(codebook,normalized)];
            else return fminf(31.f,fmaxf(-31.f,nearbyintf(normalized)));
        };
#pragma unroll
        for (int pass=0;pass<2;++pass) {
            float xy=0,yy=0;
#pragma unroll
            for (int i=0;i<Group;++i) {
                float q=fit(vals[i],step);
                xy+=vals[i]*q;
                yy+=q*q;
            }
            step=fmaxf(xy/fmaxf(yy,1e-8f),1e-8f);
        }
        shared[group]=step;
#pragma unroll
        for (float v:vals) peak=fmaxf(peak,fabsf(fit(v,step)*step));
    }
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    peak=comfy::warp_reduce_fmax(peak);
    if (!lane) peaks[warp]=peak;
    __syncthreads();
    if (!warp) {
        float maxval=comfy::warp_reduce_fmax(lane<blockDim.x/32?peaks[lane]:0.f);
        if (!lane) peaks[0]=fmaxf(maxval/127.f,1e-8f);
    }
    __syncthreads();
    float channel=peaks[0];
    if (!threadIdx.x) channels[row]=channel;
    auto output=packed+row*(k*Bits/8);
    for (int group=threadIdx.x;group<groups;group+=blockDim.x) {
        uint8_t bits=__nv_fp8_e4m3(shared[group]/channel).__x;
        scales[row*groups+group]=bits;
        float rel=scale_value(bits);
        float staged_levels[16];
        if constexpr (!Fused)
#pragma unroll
            for (int i=0;i<16;++i) staged_levels[i]=grid_value(cb[i]*rel);
        auto value=[&](int i) {
            if constexpr (Bits==6) return grid_value(float(i-31)*rel);
            else if constexpr (Fused) return grid_value(cb[i]*rel);
            else return staged_levels[i];
        };
        int start=group*Group;
#pragma unroll
        for (int j=0;j<Group;j+=4) {
            unsigned codes[4];
#pragma unroll
            for (int i=0;i<4;++i) {
                int col=start+j+i;
                float input=sample(col);
                float x=Fused?input*(1.f/channel):input/channel;
                int code;
                if constexpr (Bits==6) {
                    int pos=__float2int_rn((ceilf(x)-0.5f)/fmaxf(rel,1e-30f)+31);
                    pos=min(max(pos,0),levels);
                    while (pos>0 && value(pos-1)>=x) --pos;
                    while (pos<levels && value(pos)<x) ++pos;
                    int lo=max(pos-1,0),hi=min(pos,levels-1);
                    if constexpr (Stochastic) {
                        lo=min(lo,levels-2);
                        code=lo+(x>value(lo)+draw(base+col,seed)*(value(lo+1)-value(lo)));
                    } else code=fabsf(x-value(hi))<fabsf(x-value(lo))?hi:lo;
                    ++code;
                } else if constexpr (Stochastic) {
                    int pos=0;
                    if constexpr (Fused) {
                        pos=boundary(value,levels,x,true);
                    } else {
#pragma unroll
                        for (int q=0;q<levels;++q) pos+=value(q)<=x;
                    }
                    int lo=min(max(pos-1,0),levels-2);
                    code=lo+(x>value(lo)+draw(base+col,seed)*(value(lo+1)-value(lo)));
                } else code=nearest<levels,Fused,false>(value,x);
                codes[i]=code;
            }
            int col=start+j;
            output[col/2]=(codes[0]&15)|((codes[1]&15)<<4);
            output[col/2+1]=(codes[2]&15)|((codes[3]&15)<<4);
            if constexpr (Bits==6)
                output[k/2+col/4]=(codes[0]>>4)|((codes[1]>>4)<<2)|((codes[2]>>4)<<4)|((codes[3]>>4)<<6);
        }
    }
}

template<int Bits,int Group,bool Fused>
bool launch_requantize(const void* src,const void* codebook,void* out,void* scales,void* channels,
    int64_t n,int64_t k,int dtype,bool sr,uint64_t seed,cudaStream_t stream) {
    int threads=256;
    int64_t bytes=k/Group*sizeof(float);
    if constexpr (Fused) {
        bytes+=(k+2*(k/Group))*2;
        if (Bits==4 && k<=2048) threads=((k/Group+31)/32)*32;
        else if (k>(Bits==4?16384:8192)) threads=512;
    }
    int device,limit;
    if (cudaGetDevice(&device)!=cudaSuccess ||
        cudaDeviceGetAttribute(&limit,Fused?cudaDevAttrMaxSharedMemoryPerBlockOptin:
            cudaDevAttrMaxSharedMemoryPerBlock,device)!=cudaSuccess || bytes+(Fused?256:192)>limit) return false;
    auto run=[&](auto* t,auto stochastic) {
        using T=std::remove_pointer_t<decltype(t)>;
        auto fn=requantize<T,Bits,Group,Fused,decltype(stochastic)::value>;
        if constexpr (Fused)
            if (cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        fn<<<n,threads,bytes,stream>>>(static_cast<const T*>(src),static_cast<const float*>(codebook),
            static_cast<uint8_t*>(out),static_cast<uint8_t*>(scales),static_cast<float*>(channels),k,seed);
        return cudaGetLastError()==cudaSuccess;
    };
    auto typed=[&](auto* t) {
        return sr?run(t,std::true_type{}):run(t,std::false_type{});
    };
    if constexpr (!Fused) if (dtype==0) return typed(static_cast<float*>(nullptr));
    if (dtype==1) return typed(static_cast<half*>(nullptr));
    return typed(static_cast<nv_bfloat16*>(nullptr));
}
}

extern "C" bool launch_quantize_wxa8_convrot_fused(const void* weight,const void* book,
    void* packed,void* rel,void* channel,int64_t n,int64_t k,int bits,int group,int dtype,bool sr,
    uint64_t seed,cudaStream_t stream) {
    if (k<=0 || k%256 || group<=0 || k%group || dtype==0) return false;
    if (bits==4 && group==16)
        return launch_requantize<4,16,true>(weight,book,packed,rel,channel,n,k,dtype,sr,seed,stream);
    if (bits==6 && group==16)
        return launch_requantize<6,16,true>(weight,nullptr,packed,rel,channel,n,k,dtype,sr,seed,stream);
    if (bits==6 && group==32)
        return launch_requantize<6,32,true>(weight,nullptr,packed,rel,channel,n,k,dtype,sr,seed,stream);
    if (bits==6 && group==64)
        return launch_requantize<6,64,true>(weight,nullptr,packed,rel,channel,n,k,dtype,sr,seed,stream);
    return false;
}
extern "C" bool launch_quantize_w4a8_convrot(const void* rotated,const void* book,
    void* packed,void* rel,void* channel,int64_t n,int64_t k,int dtype,bool sr,uint64_t seed,cudaStream_t stream) {
    return launch_requantize<4,16,false>(rotated,book,packed,rel,channel,n,k,dtype,sr,seed,stream);
}
