// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
#include "sol_workspace.cuh"

namespace sol {
namespace {
constexpr int D = HEAD_DIM;
constexpr int score_tiles = BLOCK/8;

__device__ unsigned row_flags(unsigned flags) {
    flags |= __shfl_xor_sync(0xffffffff,flags,1);
    return flags | __shfl_xor_sync(0xffffffff,flags,2);
}

__device__ float row_max(float x) {
    x = fmaxf(x,__shfl_xor_sync(0xffffffff,x,1));
    return fmaxf(x,__shfl_xor_sync(0xffffffff,x,2));
}

__device__ float row_sum(float x) {
    x += __shfl_xor_sync(0xffffffff,x,1);
    return x + __shfl_xor_sync(0xffffffff,x,2);
}

__global__ __launch_bounds__(128) void route_blocks(Workspace w, Routing r) {
#if SOL_SM80
    __shared__ __align__(16) int8_t keys[BLOCK*D];
    __shared__ __align__(16) nv_bfloat16 values[D][BLOCK+8];
    __shared__ int lengths[BLOCK];

    int bh = blockIdx.y, t = threadIdx.x, row = (t%32)/4, quad = t%4;
    int first = blockIdx.x*BLOCK + (t/32)*16+row;
    int query[2]{first, first+8};
    int64_t q[2]{int64_t(bh)*w.blocks+min(first,w.blocks-1),
                 int64_t(bh)*w.blocks+min(first+8,w.blocks-1)};
    bool live[2]{query[0]<w.blocks,query[1]<w.blocks};
    uint16_t* list[2]{w.get<uint16_t>(idx)+q[0]*w.blocks,w.get<uint16_t>(idx)+q[1]*w.blocks};
    int n_sink = max(0,min(r.sink_last,w.blocks)-r.sink_first);
    int count[2]{n_sink,n_sink};
    for (int p = 0; p < 2; ++p)
        if (live[p])
            for (int i = quad; i < n_sink; i += 4) list[p][i] = r.sink_first+i;

    uint32_t query_bytes[TILE_KC][4];
    auto center = w.get<int8_t>(cen8);
    query_fragments(center+q[0]*D,center+q[1]*D,quad,query_bytes);
    float query_scale[2]{w.get<float>(cens)[q[0]]*r.scale,w.get<float>(cens)[q[1]]*r.scale};
    float threshold[2]{r.threshold[q[0]],r.threshold[q[1]]};
    float maximum[2]{NEG,NEG}, denom[2]{}, reference[2]{NEG,NEG};
    float accum[D/8][4]{};
    for (int start = 0; start < w.blocks; start += BLOCK) {
        auto slot = int64_t(bh)*w.pooled+start;
        stage_k(keys,w.get<int8_t>(kciP)+slot*D,true);
        if (r.tail) {
            for (int i = t; i < D*(BLOCK/8); i += blockDim.x) {
                int channel = i/(BLOCK/8), col = i%(BLOCK/8)*8;
                cp_async16_ca(&values[channel][col],w.get<nv_bfloat16>(vcT)+
                    int64_t(bh*D+channel)*w.pooled+start+col);
            }
        }
        if (t < BLOCK) lengths[t] = start+t < w.blocks ? block_len_of(r.length,start+t,w.t) : 0;
        cp_commit();
        cp_wait<0>();
        __syncthreads();

        int32_t dots[score_tiles][4];
        tile_qk(keys,query_bytes,row,quad,dots);
        float prob[score_tiles][4];
        bool chosen[2][score_tiles][2], remaining[2][score_tiles][2];
        unsigned bits[2][2]{};
        float peak[2]{maximum[0],maximum[1]};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int i = 0; i < score_tiles; ++i) {
                int c = i*8+quad*2, k = start+c;
                unsigned unrouted = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int id = k+j, elem = 2*p+j;
                    bool available = live[p] && id < w.blocks && !r.sink(id);
                    float score = float(dots[i][elem])*query_scale[p]*w.get<float>(kcs)[slot+c+j];
                    prob[i][elem] = score;
                    chosen[p][i][j] = available && (r.dense(query[p]) || abs(query[p]-id) <= 1 || score >= threshold[p]);
                    remaining[p][i][j] = available && !chosen[p][i][j];
                    if (remaining[p][i][j]) unrouted |= 1u << j;
                }
                unsigned peer = w.budget ? __shfl_xor_sync(0xffffffff,unrouted | (live[p]?4:0),4) : 0;
                unsigned token = w.budget ? unrouted & ((peer&4) ? peer : 3) : 0;
                unsigned flags = (unsigned(chosen[p][i][0]) | (unsigned(chosen[p][i][1]) << 1)) << (2*quad);
                unsigned group = row_flags(flags);
                int prior = __popc(group & ((1u<<(2*quad))-1));
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int elem = 2*p+j;
                    if (chosen[p][i][j]) list[p][count[p]+prior++] = k+j;
                    bool candidate = (token >> j) & 1;
                    if (candidate) {
                        bits[p][c/32] |= 1u << ((c+j)%32);
                        reference[p] = fmaxf(reference[p],prob[i][elem]);
                    }
                    if (!r.tail || !remaining[p][i][j] || candidate) prob[i][elem] = NEG;
                    peak[p] = fmaxf(peak[p],prob[i][elem]);
                }
                count[p] += __popc(group);
            }
            if (w.budget) {
#pragma unroll
                for (int word = 0; word < 2; ++word) {
                    unsigned flags = row_flags(bits[p][word]);
                    int index = start/32+word;
                    if (!quad && live[p] && index < w.words())
                        w.get<uint32_t>(tokBits)[q[p]*w.words()+index] = flags;
                }
            }
        }
        if (r.tail) {
            float alpha[2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                peak[p] = row_max(peak[p]);
                alpha[p] = exp2f(maximum[p]-peak[p]);
                maximum[p] = peak[p];
                float mass = 0;
#pragma unroll
                for (int i = 0; i < score_tiles; ++i) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto& x = prob[i][2*p+j];
                        x = x <= NEG ? 0.f : exp2f(x-peak[p]);
                        mass += x*lengths[i*8+quad*2+j];
                    }
                }
                denom[p] = denom[p]*alpha[p]+row_sum(mass);
            }
            uint32_t weights[BLOCK/16][4];
#pragma unroll
            for (int k = 0; k < BLOCK/16; ++k)
#pragma unroll
                for (int n = 0; n < 4; ++n)
                    weights[k][n] = pack_bf2(prob[2*k+n/2][2*(n%2)],prob[2*k+n/2][2*(n%2)+1]);
#pragma unroll
            for (int d = 0; d < D/8; ++d) {
#pragma unroll
                for (int e = 0; e < 4; ++e) accum[d][e] *= alpha[e/2];
                auto v = reinterpret_cast<const uint32_t*>(&values[8*d+row][0])+quad;
#pragma unroll
                for (int k = 0; k < BLOCK/16; ++k) {
                    uint32_t operand[2]{v[8*k],v[8*k+4]};
                    mma_bf16(accum[d],weights[k],operand);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float ref = row_max(reference[p]);
        if (!live[p]) continue;
        if (!quad) {
            w.get<int32_t>(cnt)[q[p]] = count[p];
            w.get<float>(mPart)[q[p]] = maximum[p];
            w.get<float>(lPart)[q[p]] = denom[p]*255.f;
            if (w.budget) w.get<float>(tokRef)[q[p]] = ref;
        }
#pragma unroll
        for (int d = 0; d < D/8; ++d)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int channel = 8*d+2*quad+j;
                float scale = w.get<float>(vsc)[bh*D+channel];
                w.get<nv_bfloat16>(oPart)[q[p]*D+channel] = nv_bfloat16(accum[d][2*p+j]*(255.f/scale));
            }
    }
#endif
}
}

void route(Workspace w, Routing r, cudaStream_t stream) {
    route_blocks<<<dim3((w.blocks+63)/64,w.heads()),128,0,stream>>>(w,r);
}
}
