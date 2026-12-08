// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
#include "sol_workspace.cuh"

namespace sol {
namespace {
constexpr int D = HEAD_DIM;
struct Pooled {
    float *keys, *mean, *variance;
    explicit Pooled(Workspace w) : keys(w.get<float>(scratch)),
        mean(keys+int64_t(w.heads())*w.pooled*D), variance(mean+int64_t(w.heads())*D) {}
};

template<class T>
__global__ void pool(Workspace w, Input k, Input v, const int32_t* lengths, float* keys) {
    int i = blockIdx.x, bh = blockIdx.y, d = threadIdx.x;
    float key = 0, value = 0, maxval = 0;
    if (i < w.blocks) {
        int len = block_len_of(lengths,i,w.t);
        int b = bh/w.h, h = bh%w.h;
        auto kp = k.tile<T>(b,i*BLOCK,h)+d;
        auto vp = v.tile<T>(b,i*BLOCK,h)+d;
        for (int j = 0; j < len; ++j) {
            key += float(kp[j*k.t]);
            float x = float(vp[j*v.t]);
            value += x;
            maxval = fmaxf(maxval,fabsf(x));
        }
        key /= len;
        atomicMax(reinterpret_cast<unsigned*>(w.get<float>(vsc)+bh*D+d),__float_as_uint(maxval));
    }
    keys[(int64_t(bh)*w.pooled+i)*D+d] = key;
    w.get<nv_bfloat16>(vcT)[(int64_t(bh)*D+d)*w.pooled+i] = nv_bfloat16(value);
}

__global__ void pool_stats(Workspace w, Pooled p, const int32_t* lengths, float* next) {
    int bh = blockIdx.x, d = threadIdx.x, channel = bh*D+d;
    float mean = 0, square = 0, total = 0;
    int rows = 0;
    for (int i = 0; i < w.blocks; ++i) {
        auto& key = p.keys[(int64_t(bh)*w.pooled+i)*D+d];
        float x = key;
        if (next) {
            int n = block_len_of(lengths,i,w.t);
            rows += n;
            total += x;
            key = x = x/n;
        }
        mean += x;
        square = fmaf(x,x,square);
    }
    mean /= w.blocks;
    p.mean[channel] = mean;
    p.variance[channel] = fmaxf(square/w.blocks - mean*mean,0.f);
    if (next) next[channel] = total/rows;
    else {
        auto& s = w.get<float>(vsc)[channel];
        s = fmaxf(s/127.f,1e-8f);
    }
}

__global__ void pooled_keys(Workspace w, Pooled p) {
    __shared__ float reduction[D];
    int i = blockIdx.x, bh = blockIdx.y, d = threadIdx.x;
    int64_t row = int64_t(bh)*w.pooled+i;
    bool valid = i < w.blocks;
    float x = valid ? p.keys[row*D+d] - p.mean[bh*D+d] : 0;
    float s = fmaxf(block_max128(fabsf(x),reduction)/127.f,1e-12f);
    w.get<int8_t>(kciP)[row*D+perm_d(d)] = q8(x,1.f/s);
    if (!d) w.get<float>(kcs)[row] = valid ? s : 0;
}

__device__ void store_threshold(Workspace w, Pooled p, Routing r, float tau,
                                int64_t row, float center, float* reduction) {
    int d = threadIdx.x;
    float var = block_sum128(center*center*p.variance[blockIdx.y*D+d],reduction);
    if (!d) w.get<float>(thr)[row] = tau * sqrtf(var*r.scale*r.scale + 1e-6f);
}

template<class T, bool Query>
__global__ void pack_tokens(Workspace w, Input input, Pooled p, const float* bias,
                            Routing r, float tau) {
    __shared__ __align__(16) T tile[BLOCK*LD_TILE];
    __shared__ float reduction[D];
    int i = blockIdx.x, bh = blockIdx.y, b = bh/w.h, h = bh%w.h;
    int start = i*BLOCK, len = block_len_of(r.length,i,w.t);
    stage_tile64(tile,input.tile<T>(b,start,h),input.t,len);
    __syncthreads();
    if constexpr (Query) {
        int64_t token = (int64_t(b)*w.t+start)*w.h+h;
        quant_q_rows(tile,len,min(BLOCK,w.t-start),w.get<int8_t>(qiP)+token*D,
                     w.get<float>(qs)+token,w.h);
        __syncthreads();
        int64_t row = int64_t(bh)*w.blocks+i;
        float center = centroid_quant(tile,len,reduction,w.get<int8_t>(cen8)+row*D,w.get<float>(cens)+row);
        w.get<float>(qmean)[(int64_t(bh)*w.pooled+i)*D+threadIdx.x] = center;
        __syncthreads();
        store_threshold(w,p,r,tau,row,center,reduction);
    } else {
        int64_t token = int64_t(bh)*w.padded+start;
        quant_k_rows(tile,len,p.mean+bh*D,bias ? bias+int64_t(b)*w.t+start : nullptr,
                     w.get<int8_t>(kiP)+token*D,w.get<float2>(ksb)+token);
    }
}

__global__ void producer_threshold(Workspace w, Pooled p, Routing r, float tau) {
    __shared__ float reduction[D];
    int64_t row = int64_t(blockIdx.y)*w.blocks+blockIdx.x;
    float c = w.get<int8_t>(cen8)[row*D+perm_d(threadIdx.x)]*w.get<float>(cens)[row];
    store_threshold(w,p,r,tau,row,c,reduction);
}

template<class T>
void preprocess_typed(Workspace w, Input q, Input k, Input v, const float* bias,
                      Routing r, float tau, cudaStream_t stream) {
    Pooled p(w);
    dim3 pooled(w.pooled,w.heads()), blocks(w.blocks,w.heads());
    cudaMemsetAsync(w.get<void>(vsc),0,size_t(w.heads())*D*sizeof(float),stream);
    pool<T><<<pooled,D,0,stream>>>(w,k,v,r.length,p.keys);
    pool_stats<<<w.heads(),D,0,stream>>>(w,p,r.length,nullptr);
    pooled_keys<<<pooled,D,0,stream>>>(w,p);
    pack_tokens<T,true><<<blocks,D,0,stream>>>(w,q,p,nullptr,r,tau);
    pack_tokens<T,false><<<blocks,D,0,stream>>>(w,k,p,bias,r,tau);
}
}

void preprocess(Workspace w, Input q, Input k, Input v, const float* bias,
                Routing r, float tau, int elem, cudaStream_t stream) {
    auto launch = elem == SOL_FP16 ? preprocess_typed<half> : preprocess_typed<nv_bfloat16>;
    launch(w,q,k,v,bias,r,tau,stream);
}

void finish(Workspace w, float* mean, Routing r, float tau, cudaStream_t stream) {
    Pooled p(w);
    pool_stats<<<w.heads(),D,0,stream>>>(w,p,r.length,mean);
    pooled_keys<<<dim3(w.pooled,w.heads()),D,0,stream>>>(w,p);
    producer_threshold<<<dim3(w.blocks,w.heads()),D,0,stream>>>(w,p,r,tau);
}
}
