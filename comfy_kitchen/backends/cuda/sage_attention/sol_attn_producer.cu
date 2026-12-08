// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
#include "sol_workspace.cuh"

namespace sol {
namespace {
constexpr int D = HEAD_DIM;

__global__ void pack_chunk(Workspace w, const nv_bfloat16* qkv, const float* fab,
                            const nv_bfloat16* qw, const nv_bfloat16* kw, const float* mean,
                            const float* scale, const int32_t* lengths, float epsilon,
                            int rot, int start, int count) {
    __shared__ __align__(16) nv_bfloat16 tile[BLOCK*LD_TILE];
    __shared__ float reduction[D];
    int local = blockIdx.x*BLOCK, end = start+local, h = blockIdx.y, d = threadIdx.x;
    if (end >= w.t) return;
    int block = end/BLOCK, rows = min(BLOCK,min(count-local,w.t-end));
    int len = min(rows,block_len_of(lengths,block,w.t));
    if (len <= 0) return;
    int64_t pitch = 3*w.h*D;
    auto input = qkv + local*pitch + h*D;
    auto coefficients = fab + int64_t(end)*rot*2;
    int64_t query = int64_t(h)*w.blocks+block;
    int64_t pooled = (int64_t(h)*w.pooled+block)*D+d;
    int64_t key = int64_t(h)*w.padded+block*BLOCK;
    int64_t token = int64_t(end)*w.h+h;

    stage_tile64(tile,input,pitch,len);
    __syncthreads();
    norm_rope_rows(tile,LD_TILE,len,coefficients,qw,epsilon,rot);
    __syncthreads();
    quant_q_rows(tile,len,rows,w.get<int8_t>(qiP)+token*D,w.get<float>(qs)+token,w.h);
    __syncthreads();
    w.get<float>(qmean)[pooled] = centroid_quant(tile,len,reduction,
        w.get<int8_t>(cen8)+query*D,w.get<float>(cens)+query);
    __syncthreads();

    stage_tile64(tile,input+w.h*D,pitch,len);
    __syncthreads();
    norm_rope_rows(tile,LD_TILE,len,coefficients,kw,epsilon,rot);
    __syncthreads();
    float key_sum = 0;
    for (int t = 0; t < len; ++t) key_sum += float(tile[t*LD_TILE+d]);
    w.get<float>(scratch)[pooled] = key_sum;
    quant_k_rows(tile,len,mean+h*D,nullptr,w.get<int8_t>(kiP)+key*D,w.get<float2>(ksb)+key);
    __syncthreads();

    stage_tile64(tile,input+2*w.h*D,pitch,len);
    __syncthreads();
    int channel = h*D+d;
    float inverse = 1.f/scale[channel], sum = 0, peak = 0;
    alignas(16) int8_t packed[BLOCK];
    for (int t = 0; t < BLOCK; ++t) {
        float x = float(tile[t*LD_TILE+d]);
        sum += x;
        peak = fmaxf(peak,fabsf(x));
        int8_t value = q8(x,inverse);
        packed[perm_d(t)] = value;
        if (w.budget) w.get<int8_t>(vRow)[(key+t)*D+d] = value;
    }
    auto dst = w.get<int8_t>(vTi)+int64_t(channel)*w.padded+block*BLOCK;
    for (int j = 0; j < BLOCK/16; ++j)
        reinterpret_cast<uint4*>(dst)[j] = reinterpret_cast<const uint4*>(packed)[j];
    w.get<nv_bfloat16>(vcT)[int64_t(channel)*w.pooled+block] = nv_bfloat16(sum);
    atomicMax(reinterpret_cast<unsigned*>(w.get<float>(statsV)+channel),__float_as_uint(peak));
}
}

void produce(Workspace w, const void* qkv, const float* fab, const void* qw, const void* kw,
             const float* mean, const float* scale, const int32_t* lengths, float epsilon,
             int rot, int start, int count, cudaStream_t stream) {
    pack_chunk<<<dim3((count+63)/64,w.h),D,0,stream>>>(w,static_cast<const nv_bfloat16*>(qkv),fab,
        static_cast<const nv_bfloat16*>(qw),static_cast<const nv_bfloat16*>(kw),
        mean,scale,lengths,epsilon,rot,start,count);
}
}
