// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
#include "sol_workspace.cuh"

namespace sol {
namespace {
constexpr int D = HEAD_DIM;
constexpr int tile_bytes = BLOCK*D;

__device__ void stage_block(Workspace w, int bh, int block, int8_t* key, int8_t* value) {
    int t = block*BLOCK;
    stage_k(key,w.get<int8_t>(kiP)+(int64_t(bh)*w.padded+t)*D);
    stage_v(value,w.get<int8_t>(vTi)+int64_t(bh)*D*w.padded+t,w.padded);
}

__device__ void gather(Workspace w, int bh, const uint32_t* tokens, int valid,
                        int8_t* k, int8_t* v, float2* meta) {
    int64_t head = int64_t(bh)*w.padded;
    const auto* key = w.get<int8_t>(kiP);
    const auto* value = w.get<int8_t>(vRow);
    auto packed = [](int token) { return (token & ~63) + perm_key_inv(token & 63); };
    int t = threadIdx.x;
    if (t < BLOCK) {
        int i = perm_key(t);
        meta[t] = i < valid ? w.get<float2>(ksb)[head+packed(tokens[i])] : make_float2(0,NEG);
    }
    for (int i = t; i < BLOCK*(D/16); i += blockDim.x) {
        int row = i/(D/16), chunk = i%(D/16), index = perm_key(row);
        int8_t* dst = k + row*D + 16*(chunk^swz_k(row));
        if (index < valid) cp_async16(dst,key+(head+packed(tokens[index]))*D+16*chunk);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0,0,0,0);
        uint4 bytes = row < valid
            ? *reinterpret_cast<const uint4*>(value+(head+tokens[row])*D+16*chunk)
            : make_uint4(0,0,0,0);
        int col = perm_d(row);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            int channel = 16*chunk+j;
            v[channel*BLOCK + 16*((col/16)^swz_v(channel)) + col%16] =
                reinterpret_cast<const int8_t*>(&bytes)[j];
        }
    }
}

template<class T>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__global__ __launch_bounds__(128,3)
#else
__global__ __launch_bounds__(128)
#endif
void query_attention(Workspace w, float scale, T* out) {
#if SOL_SM80
    __shared__ __align__(16) int8_t keys[2][tile_bytes], values[2][tile_bytes];
    int qb = blockIdx.x, bh = blockIdx.y, h = bh%w.h, b = bh/w.h;
    int t = threadIdx.x, quad = t%4, row = t%32/4;
    int first = qb*BLOCK+t/32*16+row;
    int64_t start = int64_t(b)*w.t*w.h+h;
    int64_t q0 = start+int64_t(min(first,w.t-1))*w.h;
    int64_t q1 = start+int64_t(min(first+8,w.t-1))*w.h;
    uint32_t query[TILE_KC][4];
    auto q = w.get<int8_t>(qiP);
    auto query_scale = w.get<float>(qs);
    query_fragments(q+q0*D,q+q1*D,quad,query);
    float qs_pair[2]{query_scale[q0]*scale,query_scale[q1]*scale};
    int64_t state = int64_t(bh)*w.blocks+qb;
    float maximum[2]{w.get<float>(mPart)[state],w.get<float>(mPart)[state]};
    float previous[2]{maximum[0],maximum[1]};
    float denom[2]{w.get<float>(lPart)[state],w.get<float>(lPart)[state]};
    float result[D/8][4];
#pragma unroll
    for (int d = 0; d < D/8; ++d)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            result[d][e] = float(w.get<nv_bfloat16>(oPart)[state*D+8*d+2*quad+e%2]);

    auto consume = [&](int slot, const float2* meta) {
        int32_t dots[TILE_NKT][4];
        float score[TILE_NKT][4], peak[2]{maximum[0]-20.f,maximum[1]-20.f};
        bool valid[2]{true,true};
        tile_qk(keys[slot],query,row,quad,dots);
        tile_scores<true>(dots,meta,qs_pair,quad,score,peak);
        tile_softmax_pv<false>(score,peak,valid,values[slot],row,quad,maximum,denom,previous,result);
    };
    auto list = w.get<uint16_t>(idx)+state*w.blocks;
    int count = w.get<int32_t>(cnt)[state];
    if (count) stage_block(w,bh,list[0],keys[0],values[0]);
    cp_commit();
    for (int i = 0; i < count; ++i) {
        if (i+1 < count) stage_block(w,bh,list[i+1],keys[(i+1)%2],values[(i+1)%2]);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        consume(i%2,w.get<float2>(ksb)+int64_t(bh)*w.padded+list[i]*BLOCK);
        __syncthreads();
    }
    if (w.budget) {
        cp_wait<0>();
        __syncthreads();
        int64_t group = int64_t(bh)*w.groups()+qb/TOK_GROUP;
        int n = min(w.get<int32_t>(tokCnt)[group],w.budget);
        auto tokens = w.get<uint32_t>(tokIdx)+group*w.budget;
        auto meta = reinterpret_cast<float2*>(values[1]);
        for (int i = 0; i < n; i += BLOCK) {
            gather(w,bh,tokens+i,min(BLOCK,n-i),keys[0],values[0],meta);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
            consume(0,meta);
            __syncthreads();
        }
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int token = first+p*8;
        if (token >= w.t) continue;
        auto output = out+(start+int64_t(token)*w.h)*D;
        float inv = 1.f/fmaxf(denom[p],1e-30f);
#pragma unroll
        for (int i = 0; i < D/8; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int d = i*8+2*quad+j;
                output[d] = T(result[i][2*p+j]*inv*w.get<float>(vsc)[bh*D+d]);
            }
    }
#endif
}
}

void exact(Workspace w, float scale, void* output, int elem, cudaStream_t stream) {
    dim3 grid(w.blocks,w.heads());
    if (elem == SOL_FP16) query_attention<<<grid,128,0,stream>>>(w,scale,static_cast<half*>(output));
    else query_attention<<<grid,128,0,stream>>>(w,scale,static_cast<nv_bfloat16*>(output));
}
}
