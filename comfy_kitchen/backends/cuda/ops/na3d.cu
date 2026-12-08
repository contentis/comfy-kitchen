// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "svdquant_utils.cuh"
#include <stdexcept>
#include <string>

namespace {
struct Axis {
    int length,window;
    bool causal;
    __device__ int begin(int i) const {
        return causal?max(0,i-window+1):min(max(i-window/2,0),length-window);
    }
    __device__ int end(int i) const { return causal?i+1:begin(i)+window; }
};
struct Geometry {
    Axis t,h,w;
    int heads;
    float scale;
};
template<class T> __device__ uint32_t pair(T a,T b) {
    if constexpr (std::is_same_v<T,half>)
        return uint32_t(__half_as_ushort(a))|(uint32_t(__half_as_ushort(b))<<16);
    else return uint32_t(__bfloat16_as_ushort(a))|(uint32_t(__bfloat16_as_ushort(b))<<16);
}
template<class T> __device__ uint32_t pair(const T* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ float max4(float x) {
    x=fmaxf(x,__shfl_xor_sync(~0u,x,1));
    return fmaxf(x,__shfl_xor_sync(~0u,x,2));
}
__device__ float sum4(float x) {
    x+=__shfl_xor_sync(~0u,x,1);
    return x+__shfl_xor_sync(~0u,x,2);
}
template<class T,int D,int Warps>
__global__ __launch_bounds__(32*Warps) void attention(const T* q,const T* k,const T* v,T* output,Geometry g) {
#if __CUDA_ARCH__ >= 800
    constexpr int keytile=32;
    struct alignas(16) Tile { T k[keytile][D+8], vt[D][keytile+8]; };
    __shared__ Tile tile;
    int lane=threadIdx.x, group=lane/4, part=lane%4;
    int block_start=16*blockIdx.x*Warps, start=block_start+16*threadIdx.y;
    int head=blockIdx.z%g.heads,b=blockIdx.z/g.heads;
    int t=blockIdx.y/g.h.length,h=blockIdx.y%g.h.length;
    int row[2]{start+group,start+group+8};
    auto index=[&](int t,int h,int w) {
        return ((((int64_t(b)*g.t.length+t)*g.h.length+h)*g.w.length+w)*g.heads+head)*D;
    };
    float accum[D/8][4]{};
    constexpr float masked=-3.0e38f;
    float peak[2]{masked,masked}, total[2]{};
    uint32_t af[D/16][4];
#pragma unroll
    for (int d=0;d<D/16;++d) {
        int col=d*16+2*part;
        for (int r=0;r<2;++r) {
            const T* ptr=q+index(t,h,min(row[r],g.w.length-1))+col;
            af[d][r]=pair(ptr);
            af[d][r+2]=pair(ptr+8);
        }
    }
    int row0=min(row[0],g.w.length-1), row1=min(row[1],g.w.length-1);
    int begin[2]{g.w.begin(row0),g.w.begin(row1)}, end[2]{g.w.end(row0),g.w.end(row1)};
    int w0=g.w.begin(block_start),w1=g.w.end(min(block_start+16*Warps-1,g.w.length-1));
    int warp_start=g.w.begin(min(start,g.w.length-1)), warp_end=g.w.end(min(start+15,g.w.length-1));
    for (int kt=g.t.begin(t);kt<g.t.end(t);++kt)
        for (int kh=g.h.begin(h);kh<g.h.end(h);++kh)
            for (int tile_w=w0;tile_w<w1;tile_w+=keytile) {
                for (int i=32*threadIdx.y+lane;i<keytile*(D/8);i+=32*Warps) {
                    int key=i/(D/8), col=8*(i%(D/8));
                    bool live=tile_w+key<w1;
                    int64_t offset=index(kt,kh,tile_w+key)+col;
                    auto kv=live?*reinterpret_cast<const uint4*>(k+offset):uint4{};
                    auto vv=live?*reinterpret_cast<const uint4*>(v+offset):uint4{};
                    *reinterpret_cast<uint4*>(&tile.k[key][col])=kv;
                    const T* values=reinterpret_cast<const T*>(&vv);
#pragma unroll
                    for (int d=0;d<8;++d) tile.vt[col+d][key]=values[d];
                }
                __syncthreads();
                if (tile_w<warp_end && tile_w+keytile>warp_start) {
                    float prob[keytile/8][4]{};
#pragma unroll
                    for (int key=0;key<keytile/8;++key)
#pragma unroll
                        for (int d=0;d<D/16;++d) {
                            auto ptr=&tile.k[8*key+group][16*d+2*part];
                            uint32_t frag[]{pair(ptr),pair(ptr+8)};
                            comfy::svdquant::mma_m16n8k16_f32<T>(prob[key],af[d],frag);
                        }
#pragma unroll
                    for (int r=0;r<2;++r) {
                        float best=peak[r];
#pragma unroll
                        for (int j=0;j<keytile/4;++j) {
                            int key=tile_w+8*(j/2)+2*part+j%2;
                            float& x=prob[j/2][2*r+j%2];
                            x=key>=begin[r] && key<end[r] && key<w1?x*g.scale:masked;
                            best=fmaxf(best,x);
                        }
                        float next=max4(best);
                        float keep=__expf(peak[r]-next);
                        float sum=0;
#pragma unroll
                        for (int j=0;j<keytile/4;++j) {
                            auto& x=prob[j/2][2*r+j%2];
                            x=x<=masked?0.f:__expf(x-next);
                            sum+=x;
                        }
                        total[r]=total[r]*keep+sum4(sum);
                        peak[r]=next;
#pragma unroll
                        for(auto& fragment:accum) {
                            fragment[2*r]*=keep;
                            fragment[2*r+1]*=keep;
                        }
                    }
#pragma unroll
                    for (int k=0;k<keytile/16;++k) {
                        uint32_t p[4];
#pragma unroll
                        for (int e=0;e<4;++e) {
                            auto x=prob[2*k+e/2];
                            p[e]=pair(T(x[2*(e%2)]),T(x[2*(e%2)+1]));
                        }
#pragma unroll
                        for (int d=0;d<D/8;++d) {
                            auto ptr=&tile.vt[8*d+group][k*16+2*part];
                            uint32_t vf[]{pair(ptr),pair(ptr+8)};
                            comfy::svdquant::mma_m16n8k16_f32<T>(accum[d],p,vf);
                        }
                    }
                }
                __syncthreads();
            }
    for (int r=0;r<2;++r) if (row[r]<g.w.length) {
        T* dst=output+index(t,h,row[r]);
        float inv=1.f/fmaxf(total[r],1e-30f);
#pragma unroll
        for (int d=0;d<D/8;++d) {
            *reinterpret_cast<uint32_t*>(dst+8*d+2*part)=
                pair(T(accum[d][2*r]*inv),T(accum[d][2*r+1]*inv));
        }
    }
#endif
}

template<class T,int D>
void run(const void* q,const void* k,const void* v,void* out,Geometry geo,int batch,cudaStream_t stream) {
    auto launch=[&](auto tag) {
        constexpr int warps=decltype(tag)::value;
        dim3 blocks((geo.w.length+16*warps-1)/(16*warps),geo.t.length*geo.h.length,batch*geo.heads);
        attention<T,D,warps><<<blocks,dim3(32,warps),0,stream>>>(
            static_cast<const T*>(q),static_cast<const T*>(k),static_cast<const T*>(v),
            static_cast<T*>(out),geo);
    };
    if (geo.w.length>16 && geo.w.length<=32) launch(std::integral_constant<int,2>{});
    else launch(std::integral_constant<int,1>{});
}
}
extern "C" void launch_na3d_kernel(const void* q,const void* k,const void* v,void* out,
    int batch,int t,int h,int w,int heads,int width,int kt,int kh,int kw,
    int ct,int ch,int cw,float scale,int dtype,cudaStream_t stream) {
    if (dtype!=1 && dtype!=2)
        throw std::runtime_error("na3d supports FP16/BF16 only, got dtype code "+std::to_string(dtype));
    Geometry geo{{t,ct?kt:std::min(t,kt),ct!=0},{h,ch?kh:std::min(h,kh),ch!=0},
        {w,cw?kw:std::min(w,kw),cw!=0},heads,scale};
    auto typed=[&](auto* tag) {
        using T=std::remove_pointer_t<decltype(tag)>;
        switch (width) {
            case 16: run<T,16>(q,k,v,out,geo,batch,stream); break;
            case 32: run<T,32>(q,k,v,out,geo,batch,stream); break;
            case 48: run<T,48>(q,k,v,out,geo,batch,stream); break;
            case 64: run<T,64>(q,k,v,out,geo,batch,stream); break;
            default: throw std::runtime_error("na3d supports head_dim 16/32/48/64, got "+std::to_string(width));
        }
    };
    if (dtype==1) typed(static_cast<half*>(nullptr));
    else typed(static_cast<nv_bfloat16*>(nullptr));
}
