// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include "rope_device.cuh"
#include "utils.cuh"

namespace {
struct Layout {
    int64_t a,b,c,d;
    __host__ __device__ int64_t offset(int64_t x,int64_t y,int64_t z) const {
        return a*x+b*y+c*z;
    }
};
struct Head {
    const void* src;
    void* dst;
    const void* scale;
    Layout input,output;
    int64_t scale_stride;
};
struct Work {
    Head heads[2];
    const void* frequencies;
    Layout f;
    int64_t matrix_row,matrix_col;
    int64_t batch,axis1,axis2;
    int64_t fb,f1,f2;
    int width,rot;
    float eps;
    bool pair,split;
};

template<bool Split>
struct alignas(16) Bf16Chunk {
    uint64_t word[2];
    __device__ void read(const nv_bfloat16* row,int lane,bool valid) {
        word[0]=word[1]=0;
        if (!valid) return;
        if constexpr (Split) {
            word[0]=reinterpret_cast<const uint64_t*>(row)[lane];
            word[1]=reinterpret_cast<const uint64_t*>(row+64)[lane];
        } else {
            auto v=reinterpret_cast<const ulonglong2*>(row)[lane];
            word[0]=v.x;
            word[1]=v.y;
        }
    }
    __device__ float value(int pair,int side) const {
        int i=Split?4*side+pair:2*pair+side;
        return __uint_as_float(uint32_t(uint16_t(word[i/4]>>(16*(i%4))))<<16);
    }
    __device__ void put(int pair,int side,float v) {
        int i=Split?4*side+pair:2*pair+side;
        word[i/4]|=uint64_t(__bfloat16_as_ushort(nv_bfloat16(v)))<<(16*(i%4));
    }
    __device__ void save(nv_bfloat16* row,int lane) const {
        if constexpr (Split) {
            reinterpret_cast<uint64_t*>(row)[lane]=word[0];
            reinterpret_cast<uint64_t*>(row+64)[lane]=word[1];
        } else reinterpret_cast<ulonglong2*>(row)[lane]=make_ulonglong2(word[0],word[1]);
    }
};

template<class S,bool Split,bool BNHD>
__global__ void rotary128(Work w,int heads,int tokens,int head_tiles) {
    constexpr int depth=4, head_tile=16;
    int64_t warp=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    int t=warp%tokens, b=warp/(tokens*head_tiles), first=int(warp/tokens%head_tiles)*head_tile;
    if (b>=w.batch) return;
    int lane=threadIdx.x%16;
    auto h=w.heads[threadIdx.x%32/16];
    auto src=static_cast<const nv_bfloat16*>(h.src);
    auto dst=static_cast<nv_bfloat16*>(h.dst);
    auto weight=static_cast<const S*>(h.scale);
    auto f=static_cast<const float4*>(w.frequencies)+64*t+4*lane;
    float4 coeff[4];
    float2 scales[4];
#pragma unroll
    for (int i=0;i<4;++i) {
        int pair=4*lane+i;
        int x=Split?pair:2*pair, y=Split?pair+64:2*pair+1;
        coeff[i]=f[i];
        scales[i]=make_float2(float(weight[x]),float(weight[y]));
    }
    auto row=[&](int head) {
        return 128*(BNHD?(int64_t(b)*tokens+t)*heads+head:(int64_t(b)*heads+head)*tokens+t);
    };
    Bf16Chunk<Split> pipeline[depth];
#pragma unroll
    for (int i=0;i<depth;++i)
        pipeline[i].read(src+row(first+i),lane,first+i<heads);
#pragma unroll
    for (int i=0;i<head_tile;++i) {
        auto buffer=pipeline[i%depth];
        if (i+depth<head_tile)
            pipeline[i%depth].read(src+row(first+i+depth),lane,first+i+depth<heads);
        float input[4][2], sum=0.f;
#pragma unroll
        for (int p=0;p<4;++p) {
            float x=buffer.value(p,0), y=buffer.value(p,1);
            input[p][0]=x;
            input[p][1]=y;
            sum+=x*x+y*y;
        }
#pragma unroll
        for (int d=8;d;d/=2) sum+=__shfl_xor_sync(~0u,sum,d,16);
        float inv;
        float variance=sum*0.0078125f+w.eps;
        asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(variance));
        Bf16Chunk<Split> out{};
#pragma unroll
        for (int p=0;p<4;++p) {
            float x=float(nv_bfloat16(input[p][0]*inv*scales[p].x));
            float y=float(nv_bfloat16(input[p][1]*inv*scales[p].y));
            auto c=coeff[p];
            out.put(p,0,fmaf(c.y,y,c.x*x));
            out.put(p,1,fmaf(c.z,x,c.w*y));
        }
        if (first+i<heads) out.save(dst+row(first+i),lane);
    }
}

bool launch_rotary128(Work w,int dtype,int freq_dtype,int scale_dtype,cudaStream_t stream) {
    if (!w.pair || dtype!=2 || freq_dtype!=0 || (scale_dtype!=0 && scale_dtype!=2) ||
        w.width!=128 || w.rot!=128 || w.fb!=1 || w.batch<1 || w.batch>2) return false;
    bool bnhd=w.f2==1 && w.f1==w.axis1;
    if (!bnhd && (w.f1!=1 || w.f2!=w.axis2)) return false;
    int64_t heads=bnhd?w.axis2:w.axis1,tokens=bnhd?w.axis1:w.axis2;
    if ((heads!=8 && heads!=16 && heads!=32) || tokens<1024 || tokens>32768 ||
        (tokens&(tokens-1)) || w.batch*heads*tokens<32768) return false;
    if (w.f.d!=4 || w.matrix_row!=2 || w.matrix_col!=1 ||
        (bnhd?w.f.b:w.f.c)!=256 || !comfy::optimized::aligned_to(w.frequencies,16)) return false;
    auto contiguous=[&](Layout l) {
        return l.a==w.axis1*w.axis2*128 && l.b==w.axis2*128 && l.c==128 && l.d==1;
    };
    uintptr_t ranges[4];
    uint64_t bytes=w.batch*heads*tokens*256;
    for (int h=0;h<2;++h) {
        auto a=w.heads[h];
        if (a.scale_stride!=1 || !contiguous(a.input) || !contiguous(a.output) ||
            !comfy::optimized::aligned_to(a.src,16) || !comfy::optimized::aligned_to(a.dst,16)) return false;
        ranges[h]=reinterpret_cast<uintptr_t>(a.src);
        ranges[h+2]=reinterpret_cast<uintptr_t>(a.dst);
    }
    for (int i=2;i<4;++i)
        for (int j=0;j<i;++j)
            if (std::max(ranges[i],ranges[j])-std::min(ranges[i],ranges[j])<bytes) return false;
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    static thread_local int cached=-1,arch=0;
    if (device!=cached) {
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props,device));
        arch=props.major*10+props.minor;
        cached=device;
    }
    if ((arch!=90 && arch!=103 && arch!=120) || (bnhd && arch!=90) ||
        (arch==120 && heads<16)) return false;
    int threads=w.split && scale_dtype==2?64:128;
    int tiles=(heads+15)/16, warps=w.batch*tokens*tiles;
    DISPATCH_BOOL(w.split,Split,[&] {
        DISPATCH_BOOL(bnhd,BNHD,[&] {
            auto launch=[&](auto* s) {
                using S=std::remove_pointer_t<decltype(s)>;
                rotary128<S,Split,BNHD><<<(warps+threads/32-1)/(threads/32),threads,0,stream>>>(
                    w,heads,tokens,tiles);
            };
            if (scale_dtype==0) launch(static_cast<float*>(nullptr));
            else launch(static_cast<nv_bfloat16*>(nullptr));
        });
    });
    CUDA_CHECK(cudaGetLastError());
    return true;
}

template<class T,class S,bool Rms>
__device__ T normalize(T x,const S* weight,int64_t step,int i,float inv) {
    if constexpr (Rms) return T(float(x)*inv*float(weight[i*step]));
    return x;
}

template<class T,class F,class S,bool Rms,bool Split,bool Packed,bool Paired>
__global__ void rotate_heads(Work w) {
    int64_t row=int64_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32;
    if (row>=w.batch*w.axis1*w.axis2) return;
    int lane=threadIdx.x%32;
    int64_t z=row%w.axis2,y=row/w.axis2%w.axis1,x=row/(w.axis1*w.axis2);
    const F* freq=static_cast<const F*>(w.frequencies)+
        w.f.offset(w.fb==1?0:x,w.f1==1?0:y,w.f2==1?0:z);
    const T* in[Paired?2:1];
    T* out[Paired?2:1];
    float inv[Paired?2:1];
    constexpr int heads=Paired?2:1;
    for (int h=0;h<heads;++h) {
        auto t=w.heads[h];
        in[h]= static_cast<const T*>(t.src)+t.input.offset(x,y,z);
        out[h]=static_cast<T*>(t.dst)+t.output.offset(x,y,z);
        if constexpr (Rms)
            inv[h]=rsqrtf(comfy::rope::rms_sum<T,Packed>(in[h],w.width,t.input.d,lane)/w.width+w.eps);
        else inv[h]=1;
    }
    int pairs=w.rot/2;
    using C=std::conditional_t<Rms,float,F>;
    for (int i=lane;i<pairs;i+=32) {
        F coeff[4];
        comfy::rope::load_rotation(freq,i*w.f.d,w.matrix_row,w.matrix_col,coeff[0],coeff[1],coeff[2],coeff[3]);
#pragma unroll
        for (int h=0;h<heads;++h) {
            auto t=w.heads[h];
            auto weight=static_cast<const S*>(t.scale);
            T a,b;
            comfy::rope::load_head_pair<T,Split,Packed>(in[h],i,pairs,t.input.d,a,b);
            int j=Split?i:i*2, k=Split?i+pairs:j+1;
            C p=C(normalize<T,S,Rms>(a,weight,t.scale_stride,j,inv[h]));
            C q=C(normalize<T,S,Rms>(b,weight,t.scale_stride,k,inv[h]));
            C first,second;
            comfy::rope::rotate(p,q,C(coeff[0]),C(coeff[1]),C(coeff[2]),C(coeff[3]),first,second);
            comfy::rope::store_head_pair<T,Split,Packed>(out[h],i,pairs,t.output.d,T(first),T(second));
        }
    }
    for (int h=0;h<heads;++h) {
        auto t=w.heads[h];
        auto weight=static_cast<const S*>(t.scale);
        for (int i=w.rot+lane;i<w.width;i+=32)
            out[h][i*t.output.d]=normalize<T,S,Rms>(in[h][i*t.input.d],weight,t.scale_stride,i,inv[h]);
    }
}

template<class T,class F,class S,bool Rms>
void launch(Work w,cudaStream_t stream) {
    int64_t rows=w.batch*w.axis1*w.axis2;
    if (!rows) return;
    auto aligned=[](const void* ptr,Layout l) {
        return l.d==1 && !(l.a%2 || l.b%2 || l.c%2) && comfy::optimized::aligned_to(ptr,2*sizeof(T));
    };
    bool packed=true;
    for (int h=0;h<(w.pair?2:1);++h) {
        auto& t=w.heads[h];
        if (t.src==t.dst) t.output=t.input;
        packed &= aligned(t.src,t.input) && aligned(t.dst,t.output);
    }
    DISPATCH_BOOL(w.split,Split,[&] {
        DISPATCH_BOOL(packed,Packed,[&] {
            DISPATCH_BOOL(w.pair,Paired,[&] {
                rotate_heads<T,F,S,Rms,Split,Packed,Paired><<<(rows+3)/4,128,0,stream>>>(w);
            });
        });
    });
    CUDA_CHECK(cudaGetLastError());
}
}

extern "C" void launch_apply_rope_kernel(const void* q,const void* k,const void* freq,
    void* qo,void* ko,int64_t b,int64_t n1,int64_t n2,int64_t d,int64_t fb,int64_t f1,int64_t f2,
    int64_t q0,int64_t q1,int64_t q2,int64_t q3,int64_t k0,int64_t k1,int64_t k2,int64_t k3,
    int64_t o0,int64_t o1,int64_t o2,int64_t o3,int64_t p0,int64_t p1,int64_t p2,int64_t p3,
    int64_t s0,int64_t s1,int64_t s2,int64_t s3,int64_t s4,int64_t s5,
    int dtype,int fdtype,bool pair,bool split,cudaStream_t stream) {
    Work w{{{q,qo,nullptr,{q0,q1,q2,q3},{o0,o1,o2,o3},0},
            {k,ko,nullptr,{k0,k1,k2,k3},{p0,p1,p2,p3},0}},
        freq,{s0,s1,s2,s3},s4,s5,b,n1,n2,fb,f1,f2,int(d),int(d),0,pair,split};
    DISPATCH_HALF_INPUT_FP_FREQS_DTYPES(dtype,fdtype,T,F,[&] { launch<T,F,float,false>(w,stream); });
}
extern "C" void launch_rms_rope_kernel(const void* q,const void* k,const void* freq,
    const void* qw,const void* kw,void* qo,void* ko,int64_t b,int64_t n1,int64_t n2,int64_t d,
    int64_t rot,int64_t fb,int64_t f1,int64_t f2,
    int64_t q0,int64_t q1,int64_t q2,int64_t q3,int64_t k0,int64_t k1,int64_t k2,int64_t k3,
    int64_t o0,int64_t o1,int64_t o2,int64_t o3,int64_t p0,int64_t p1,int64_t p2,int64_t p3,
    int64_t s0,int64_t s1,int64_t s2,int64_t s3,int64_t s4,int64_t s5,int64_t qs,int64_t ks,
    float eps,int dtype,int fdtype,int sdtype,bool pair,bool split,cudaStream_t stream) {
    Work w{{{q,qo,qw,{q0,q1,q2,q3},{o0,o1,o2,o3},qs},
            {k,ko,kw,{k0,k1,k2,k3},{p0,p1,p2,p3},ks}},
        freq,{s0,s1,s2,s3},s4,s5,b,n1,n2,fb,f1,f2,int(d),int(rot),eps,pair,split};
    if (launch_rotary128(w,dtype,fdtype,sdtype,stream)) return;
    DISPATCH_HALF_INPUT_FP_FREQS_DTYPES(dtype,fdtype,T,F,[&] {
        DISPATCH_FP_DTYPE(sdtype,S,[&] { launch<T,F,S,true>(w,stream); });
    });
}
