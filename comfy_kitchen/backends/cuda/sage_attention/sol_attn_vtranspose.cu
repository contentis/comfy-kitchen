// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
#include "sol_workspace.cuh"

namespace sol {
namespace {
template<class T>
__global__ void transpose_values(Workspace w, Input v) {
    constexpr int D = HEAD_DIM, width = 32, pad = width+4;
    __shared__ int8_t tile[width][pad];
    int bh = blockIdx.y, token = blockIdx.x*width, channel = blockIdx.z*width;
    int d = threadIdx.x%width, lane_row = threadIdx.x/width;
    float inv = 1.f/w.get<float>(vsc)[bh*D+channel+d];
    for (int r = lane_row; r < width; r += blockDim.x/width) {
        int row = token+r;
        int8_t x = row < w.t ? q8(float(v.tile<T>(bh/w.h,row,bh%w.h)[channel+d]),inv) : 0;
        tile[perm_d(r)][d] = x;
        if (w.budget) w.get<int8_t>(vRow)[(int64_t(bh)*w.padded+row)*D+channel+d] = x;
    }
    __syncthreads();
    for (int c = lane_row; c < width; c += blockDim.x/width)
        w.get<int8_t>(vTi)[int64_t(bh*D+channel+c)*w.padded+token+d] = tile[d][c];
}
}

void transpose(Workspace w, Input v, int elem, cudaStream_t stream) {
    dim3 grid(w.padded/32,w.heads(),HEAD_DIM/32);
    if (elem == SOL_FP16) transpose_values<half><<<grid,256,0,stream>>>(w,v);
    else transpose_values<nv_bfloat16><<<grid,256,0,stream>>>(w,v);
}
}
