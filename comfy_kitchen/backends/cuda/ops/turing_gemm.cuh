// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "utils.cuh"
#include <climits>

#ifdef COMFY_HAVE_CUTLASS
namespace comfy::turing {
template<int Bits>
__device__ void dot(int (&c)[2],uint32_t a,uint32_t b) {
#if __CUDA_ARCH__ >= 750
    if constexpr (Bits==8)
        asm("mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
            : "+r"(c[0]),"+r"(c[1]) : "r"(a),"r"(b));
    else
        asm("mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};"
            : "+r"(c[0]),"+r"(c[1]) : "r"(a),"r"(b));
#endif
}
template<int Bits,class T,int Rows,int Cols,int WarpRows,int WarpCols>
__global__ void multiply(const uint32_t* a,const uint32_t* b,const float* xs,const float* ws,
    const void* bias,T* out,int m,int n,int k,bool scalar) {
    constexpr int stage_words=16, padding=4, warps_n=Cols/WarpCols;
    __shared__ alignas(16) uint32_t x[Rows][stage_words+padding];
    __shared__ alignas(16) uint32_t w[Cols][stage_words+padding];
    int tid=threadIdx.x, warp=tid/32, lane=tid%32, group=lane/4, part=lane%4;
    int m0=blockIdx.y*Rows,n0=blockIdx.x*Cols;
    int local_m=(warp/warps_n)*WarpRows, local_n=(warp%warps_n)*WarpCols;
    int sum[WarpRows/8][WarpCols/8][2]{};
    for (int base=0;base<k;base+=stage_words) {
        for (int i=tid;i<(Rows+Cols)*(stage_words/4);i+=blockDim.x) {
            int row=i/(stage_words/4), col=4*(i%(stage_words/4));
            bool activation=row<Rows;
            int r=activation?m0+row:n0+row-Rows;
            auto src=activation?a:b;
            auto dst=activation?x[row]:w[row-Rows];
            uint4 v{};
            if (r<(activation?m:n) && base+col<k)
                v=*reinterpret_cast<const uint4*>(src+int64_t(r)*k+base+col);
            *reinterpret_cast<uint4*>(dst+col)=v;
        }
        __syncthreads();
#pragma unroll
        for (int s=0;s<stage_words;s+=4) {
            uint32_t weight[WarpCols/8];
#pragma unroll
            for (int j=0;j<WarpCols/8;++j)
                weight[j]=w[local_n+8*j+group][s+part];
#pragma unroll
            for (int i=0;i<WarpRows/8;++i) {
                auto p=x[local_m+8*i+group][s+part];
#pragma unroll
                for (int j=0;j<WarpCols/8;++j) dot<Bits>(sum[i][j],p,weight[j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i=0;i<WarpRows/8;++i) {
        int row=m0+local_m+8*i+group;
        if (row>=m) continue;
#pragma unroll
        for (int j=0;j<WarpCols/8;++j)
#pragma unroll
            for (int e=0;e<2;++e) {
                int col=n0+local_n+8*j+2*part+e;
                if (col>=n) continue;
                using Bias=std::conditional_t<Bits==4,float,T>;
                float add=bias?float(static_cast<const Bias*>(bias)[col]):0;
                out[int64_t(row)*n+col]=T(float(sum[i][j][e])*xs[row]*ws[scalar?0:col]+add);
            }
    }
}

template<int R,int C,int WR,int WC> struct Tile {
    static constexpr int rows=R, cols=C, wr=WR, wc=WC;
};
template<int Bits>
bool launch(const void* a,const void* b,const void* xs,const void* ws,const void* bias,void* out,
    int64_t m,int64_t n,int64_t k,int dtype,bool scalar,cudaStream_t stream) {
    if (!m || !n || !k) return true;
    if (m<0 || n<0 || k<0 || m>INT_MAX || n>INT_MAX || k>INT_MAX ||
        k%(Bits==4?64:16) || dtype<0 || dtype>2) return false;
    constexpr int align=16;
    if (!optimized::aligned_to(a,align) || !optimized::aligned_to(b,align) ||
        !optimized::aligned_to(out,16) || n%(dtype==0?4:8)) return false;
    auto run=[&](auto* t) {
        using T=std::remove_pointer_t<decltype(t)>;
        auto tile=[&](auto dims) {
            constexpr int rows=decltype(dims)::rows, cols=decltype(dims)::cols;
            constexpr int wr=decltype(dims)::wr, wc=decltype(dims)::wc;
            multiply<Bits,T,rows,cols,wr,wc><<<dim3((n+cols-1)/cols,(m+rows-1)/rows),
                32*(rows/wr)*(cols/wc),0,stream>>>(
                static_cast<const uint32_t*>(a),static_cast<const uint32_t*>(b),
                static_cast<const float*>(xs),static_cast<const float*>(ws),bias,static_cast<T*>(out),m,n,k*Bits/32,scalar);
        };
        if constexpr (Bits==4) {
            if (m<=64) tile(Tile<16,64,16,32>{});
            else if (m<=128) tile(Tile<32,64,32,32>{});
            else if (m<=256) tile(Tile<64,64,32,32>{});
            else tile(Tile<128,256,64,64>{});
        } else {
            if (m<=32) tile(Tile<16,64,16,32>{});
            else if (m<=128 && n<8192) tile(Tile<32,64,32,32>{});
            else if (m<=512) tile(Tile<64,128,32,64>{});
            else tile(Tile<128,256,64,64>{});
        }
    };
    if (dtype==0) run(static_cast<float*>(nullptr));
    else if (dtype==1) run(static_cast<half*>(nullptr));
    else run(static_cast<nv_bfloat16*>(nullptr));
    return cudaGetLastError()==cudaSuccess;
}
}
#endif
