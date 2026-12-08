// SPDX-License-Identifier: Apache-2.0
#include "svdquant_utils.cuh"
#include "dtype_dispatch.cuh"

namespace {
using namespace comfy::svdquant;
constexpr int rows=32, cols=128, stride=32, stages=3;

struct Layout {
    int m,n,k,r;
    bool packed,shared,fused;
    __device__ int64_t wrow(int col,int g) const {
        return packed ? ((int64_t(col/cols)*(k/64)+g)*cols+col%cols)*stride
                      : int64_t(col)*(k/2)+g*stride;
    }
    __device__ int64_t wscale(int col,int g) const {
        return packed ? (int64_t(col/cols)*(k/64)+g)*cols+col%cols : int64_t(g)*n+col;
    }
    __device__ int64_t up(int col,int rank) const {
        return packed ? (int64_t(col/cols)*r+rank)*cols+col%cols : int64_t(col)*r+rank;
    }
};

template<class T,bool Unsigned,bool Fast>
__global__ void multiply(const int8_t* a,const int8_t* b,const T* as,const T* ws,const T* la,
    const T* lu,const T* bias,T* output,Layout l) {
#if __CUDA_ARCH__ < 800
    trap_pre_sm80();
#else
    struct alignas(16) Stage { uint4 x[rows][2], w[cols][2]; T scales[cols]; };
    __shared__ Stage stage[stages];
    int worker=threadIdx.x, group=(worker/4)%8, sub=worker%4, warp=worker/32;
    int m0=blockIdx.y*rows,n0=blockIdx.x*cols;
    int mr=m0+(warp%2)*16+group,nr=n0+(warp/2)*32;
    int total=l.k/64;
    auto fill=[&](int g) {
        if (g>=total) return;
        auto& dst=stage[g%stages];
        int wcol=n0+worker/2;
        if (wcol<l.n) cp_async_16b(&dst.w[worker/2][worker%2],b+l.wrow(wcol,g)+16*(worker%2));
        else dst.w[worker/2][worker%2]=uint4{};
        if (worker<rows*2) {
            int xrow=m0+worker/2;
            if (xrow<l.m)
                cp_async_16b(&dst.x[worker/2][worker%2],a+int64_t(xrow)*(l.k/2)+g*stride+16*(worker%2));
            else dst.x[worker/2][worker%2]=uint4{};
        }
        if (l.shared && worker<cols) {
            int c=n0+worker;
            dst.scales[worker]= c<l.n?ws[l.wscale(c,g)]:T(0.f);
        }
    };
    float acc[4][4]{};
    T reduced[4][4];
    if constexpr (Fast)
        for (auto& tile:reduced) for(auto& e:tile) e=T(0.f);
    for (int warm=0;warm<stages-1;++warm) { fill(warm); cp_async_commit_group(); }
    for (int g=0;g<total;++g) {
        fill(g+stages-1);
        cp_async_commit_group();
        cp_async_wait_group<stages-1>();
        __syncthreads();
        const auto& src=stage[g%stages];
        int local=mr-m0;
        auto x0=reinterpret_cast<const uint2*>(src.x[local])[sub];
        auto x1=reinterpret_cast<const uint2*>(src.x[local+8])[sub];
        uint32_t ax[]{x0.x,x1.x,x0.y,x1.y};
        float sa[2]{mr<l.m?float(as[int64_t(g)*l.m+mr]):0,
                    mr+8<l.m?float(as[int64_t(g)*l.m+mr+8]):0};
#pragma unroll
        for (int j=0;j<4;++j) {
            int base=nr+j*8;
            auto bt=reinterpret_cast<const uint2*>(src.w[base-n0+group])[sub];
            uint32_t bx[]{bt.x,bt.y};
            int dot[4],zero[4]{};
            if constexpr (Unsigned) mma_m16n8k64_u4s4s32(ax,bx,zero,dot);
            else mma_m16n8k64_s4s4s32(ax,bx,zero,dot);
#pragma unroll
            for (int e=0;e<4;++e) {
                int c=base+2*sub+e%2;
                float sw=c>=l.n?0:float(l.shared?src.scales[c-n0]:ws[l.wscale(c,g)]);
                if constexpr (Fast) {
                    T scale=T(sa[e/2]*sw);
                    reduced[j][e]=T(fmaf(float(T(float(dot[e]))),float(scale),float(reduced[j][e])));
                } else acc[j][e]+=float(dot[e])*sa[e/2]*sw;
            }
        }
        __syncthreads();
    }
    cp_async_wait_group<0>();
    if (l.fused) {
        auto word=[](T v,T u) {
            if constexpr (std::is_same_v<T,half>)
            return uint32_t(__half_as_ushort(v))|(uint32_t(__half_as_ushort(u))<<16);
        else return uint32_t(__bfloat16_as_ushort(v))|(uint32_t(__bfloat16_as_ushort(u))<<16);
        };
        auto left=[&](int m,int r) { return m<l.m && r<l.r?la[int64_t(m)*l.r+r]:T(0.f); };
        auto right=[&](int n,int r) { return n<l.n && r<l.r?lu[l.up(n,r)]:T(0.f); };
        for (int g=0;g<l.r;g+=16) {
            int r=g+2*sub;
            uint32_t aa[]{word(left(mr,r),left(mr,r+1)),word(left(mr+8,r),left(mr+8,r+1)),
                word(left(mr,r+8),left(mr,r+9)),word(left(mr+8,r+8),left(mr+8,r+9))};
#pragma unroll
            for (int j=0;j<4;++j) {
                int n=nr+8*j+group;
                uint32_t bb[]{word(right(n,r),right(n,r+1)),word(right(n,r+8),right(n,r+9))};
                if constexpr (Fast) {
                    float correction[4]{};
                    mma_m16n8k16_f32<T>(correction,aa,bb);
                    for (int e=0;e<4;++e) acc[j][e]+=correction[e];
                } else mma_m16n8k16_f32<T>(acc[j],aa,bb);
            }
        }
    }
    for (int j=0;j<4;++j)
        for (int e=0;e<4;++e) {
            int m=mr+8*(e/2), n=nr+8*j+2*sub+e%2;
            if (m>=l.m || n>=l.n) continue;
            float v=acc[j][e];
            if constexpr (Fast) v+=float(reduced[j][e]);
            output[int64_t(m)*l.n+n]=T(v+(bias?float(bias[n]):0.f));
        }
#endif
}
}

extern "C" void launch_svdquant_scaled_mm_w4a4_kernel(const void* act,const void* wgt,
    const void* ascales,const void* wscales,const void* lora,const void* up,const void* bias,
    void* out,int m,int n,int k,int r,int unsigned_act,int dtype,int packed,int fast,int shared,
    int fuse,cudaStream_t stream) {
    if (k%64 || !m || !n || (dtype!=1 && dtype!=2)) return;
    Layout l{m,n,k,r,packed!=0,shared!=0,fuse!=0};
    DISPATCH_HALF_DTYPE(dtype,T,[&] {
        DISPATCH_BOOL(unsigned_act,Unsigned,[&] {
            DISPATCH_BOOL(fast,Fast,[&] {
                multiply<T,Unsigned,Fast><<<dim3((n+cols-1)/cols,(m+rows-1)/rows),256,0,stream>>>(
                    static_cast<const int8_t*>(act),static_cast<const int8_t*>(wgt),
                    static_cast<const T*>(ascales),static_cast<const T*>(wscales),
                    static_cast<const T*>(lora),static_cast<const T*>(up),static_cast<const T*>(bias),
                    static_cast<T*>(out),l);
            });
        });
    });
}
