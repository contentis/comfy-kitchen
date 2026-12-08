// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
#include "sol_workspace.cuh"
#include <algorithm>

namespace sol {
namespace {
constexpr int D = HEAD_DIM, bins = TOK_HIST_BINS, threads = 128;
constexpr int tile_bytes = BLOCK*D;
constexpr float window = 8.f;

__device__ int bin_index(float x) {
    return x < 24.f ? int(x*4.f) : (x >= 86.f ? bins-1 : 96+int((x-24.f)*0.5f));
}
__device__ float bin_edge(int i) {
    return i <= 96 ? i*0.25f : 24.f+(i-96)*2.f;
}

__global__ void group_queries(Workspace w) {
    __shared__ float reduction[D];
    int group = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    int first = group*TOK_GROUP, end = min(first+TOK_GROUP,w.blocks);
    int64_t dst = int64_t(head)*w.groups()+group, query_base = int64_t(head)*w.blocks+first;
    float x = 0;
    for (int q = first; q < end; ++q)
        x += w.get<float>(qmean)[(int64_t(head)*w.pooled+q)*D+d];
    x /= end-first;
    float scale = fmaxf(block_max128(fabsf(x),reduction)/127.f,1e-8f);
    w.get<int8_t>(gCen8)[dst*D+perm_d(d)] = q8(x,1.f/scale);
    if (!d) {
        w.get<float>(gCens)[dst] = scale;
        float peak = NEG;
        for (int q = first; q < end; ++q)
            peak = fmaxf(peak,w.get<float>(tokRef)[query_base+q-first]);
        w.get<float>(gRef)[dst] = peak;
    }
    for (int word = d; word < w.words(); word += D) {
        unsigned mask = ~0u;
        for (int q = first; q < end; ++q)
            mask &= w.get<uint32_t>(tokBits)[(query_base+q-first)*w.words()+word];
        w.get<uint32_t>(gBits)[dst*w.words()+word] = mask;
    }
}

__global__ void union_tiles(Workspace w) {
    __shared__ uint32_t mask[2048];
    int head = blockIdx.y, start = blockIdx.x*BLOCK, num_groups = w.groups();
    auto src = w.get<uint32_t>(gBits)+int64_t(head)*num_groups*w.words();
    for (int word = threadIdx.x; word < w.words(); word += blockDim.x) {
        unsigned value = 0;
        for (int g = start; g < min(num_groups,start+BLOCK); ++g)
            value |= src[int64_t(g)*w.words()+word];
        mask[word] = value;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int64_t slot = int64_t(head)*gridDim.x+blockIdx.x;
        auto list = w.get<uint16_t>(tokTiles)+slot*w.blocks;
        int n = 0;
        for (int word = 0; word < w.words(); ++word)
            for (unsigned bits = mask[word]; bits; bits &= bits-1)
                list[n++] = uint16_t(word*32+__ffs(bits)-1);
        w.get<int32_t>(tokTileCnt)[slot] = n;
    }
}

template<bool Count>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200 || (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890))
__global__ __launch_bounds__(threads,3)
#else
__global__ __launch_bounds__(threads)
#endif
void token_tiles(Workspace w, Routing r) {
#if SOL_SM80
    extern __shared__ __align__(16) int8_t storage[];
    auto keys = reinterpret_cast<int8_t (*)[tile_bytes]>(storage);
    auto values = keys+2;
    auto histogram = reinterpret_cast<unsigned*>(keys+2);
    __shared__ float limits[BLOCK];

    int bh = blockIdx.z, t = threadIdx.x, quad = t%4, row = t%32/4;
    int split = blockIdx.y, groups = w.groups(), group_base = blockIdx.x*BLOCK;
    int lane_row[2]{t/32*16+row,t/32*16+row+8};
    int group[2]{group_base+lane_row[0],group_base+lane_row[1]};
    int64_t base = int64_t(bh)*groups;
    int64_t g[2]{base+min(group[0],groups-1),base+min(group[1],groups-1)};
    auto active = [&](int i) {
        int first = i*TOK_GROUP;
        return i < groups && !(r.dense(first) && r.dense(min(w.blocks-1,first+TOK_GROUP-1)));
    };
    bool enabled[2]{active(group[0]),active(group[1])};
    float reference[2]{w.get<float>(gRef)[g[0]],w.get<float>(gRef)[g[1]]};
    auto histograms = w.get<unsigned>(tokHist);
    if constexpr (Count) {
        for (int i = t; i < BLOCK*bins/2; i += threads) histogram[i] = 0;
    } else if (t < BLOCK) {
        int query_group = group_base+t;
        float limit = 3e38f;
        if (active(query_group)) {
            int64_t i = base+query_group;
            unsigned sum = 0;
            int bin = bins-1;
            for (; bin >= 0; --bin) {
                sum += histograms[i*bins+bin];
                if (sum > unsigned(w.budget)) break;
            }
            limit = w.get<float>(gRef)[i] - window + bin_edge(bin+1);
        }
        limits[t] = limit;
    }
    __syncthreads();
    uint32_t query[TILE_KC][4];
    auto center = w.get<int8_t>(gCen8);
    query_fragments(center+g[0]*D,center+g[1]*D,quad,query);
    float scale[2]{w.get<float>(gCens)[g[0]]*r.scale,w.get<float>(gCens)[g[1]]*r.scale};
    float maximum[2]{NEG,NEG}, previous[2]{NEG,NEG}, denom[2]{}, output[D/8][4]{};
    int64_t slab = int64_t(bh)*gridDim.x+blockIdx.x;
    auto list = w.get<uint16_t>(tokTiles)+slab*w.blocks;
    int n = w.get<int32_t>(tokTileCnt)[slab];
    int span = (n+gridDim.y-1)/gridDim.y, end = min(n,(split+1)*span), start = split*span;
    auto load = [&](int block, int slot) {
        int64_t key = int64_t(bh)*w.padded+block*BLOCK;
        stage_k(keys[slot],w.get<int8_t>(kiP)+key*D);
        if (!Count && r.tail)
            stage_v(values[slot],w.get<int8_t>(vTi)+int64_t(bh)*w.padded*D+block*BLOCK,w.padded);
    };
    if (start < end) load(list[start],0);
    cp_commit();

    for (int i = start; i < end; ++i) {
        int slot = (i-start)%2, block = list[i];
        if (i+1 < end) load(list[i+1],1-slot);
        cp_commit();
        cp_wait<1>();
        __syncthreads();
        bool use[2];
#pragma unroll
        for (int p = 0; p < 2; ++p)
            use[p] = enabled[p] && ((w.get<uint32_t>(gBits)[g[p]*w.words()+block/32] >> (block%32)) & 1);
        if (!__all_sync(0xffffffff,!use[0] && !use[1])) {
            int32_t dots[TILE_NKT][4];
            float score[TILE_NKT][4], peak[2]{maximum[0]-20.f,maximum[1]-20.f};
            bool valid[2]{};
            tile_qk(keys[slot],query,row,quad,dots);
            tile_scores<false>(dots,w.get<float2>(ksb)+int64_t(bh)*w.padded+block*BLOCK,scale,quad,score,peak);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                unsigned selected = 0;
#pragma unroll
                for (int j = 0; j < TILE_NKT*2; ++j) {
                    float& x = score[j/2][p*2+j%2];
                    if (!use[p]) x = NEG;
                    if (x > TILE_MASKED) {
                        if constexpr (Count) {
                            float rel = x-reference[p]+window;
                            if (rel >= 0) {
                                int bin = bin_index(rel);
                                atomicAdd(histogram+(lane_row[p]*bins+bin)/2,1u << (16*(bin%2)));
                            }
                        } else if (x >= limits[lane_row[p]]) selected |= 1u << j;
                    }
                }
                if constexpr (!Count) {
                    unsigned mine = __popc(selected), prefix = mine;
                    for (int delta = 1; delta <= 2; delta *= 2) {
                        unsigned prev = __shfl_up_sync(0xffffffff,prefix,delta,4);
                        if (quad >= delta) prefix += prev;
                    }
                    unsigned total = __shfl_sync(0xffffffff,prefix,3,4), pos = 0;
                    if (!quad && total) pos = atomicAdd(w.get<int32_t>(tokCnt)+g[p],total);
                    pos = __shfl_sync(0xffffffff,pos,0,4)+prefix-mine;
#pragma unroll
                    for (int j = 0; j < TILE_NKT*2; ++j) {
                        if ((selected >> j) & 1) {
                            if (pos < unsigned(w.budget)) {
                                int packed_key = j/2*8+quad*2+j%2;
                                w.get<uint32_t>(tokIdx)[g[p]*w.budget+pos] = block*BLOCK+perm_key(packed_key);
                                score[j/2][p*2+j%2] = NEG;
                            }
                            ++pos;
                        }
                    }
                }
            }
            if (!Count && r.tail) {
                tile_rowmax(score,peak,valid);
                tile_softmax_pv<true>(score,peak,valid,values[slot],row,quad,maximum,denom,previous,output);
            }
        }
        __syncthreads();
    }

    if constexpr (Count) {
        for (int i = t; i < BLOCK*bins; i += threads) {
            int query_group = group_base+i/bins;
            unsigned n = (histogram[i/2] >> (16*(i%2))) & 0xffff;
            if (n && query_group < groups)
                atomicAdd(histograms+(base+query_group)*bins+i%bins,n);
        }
    } else {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (group[p] >= groups) continue;
            int64_t part = (int64_t(split)*w.heads()+bh)*groups+group[p];
            float weight = maximum[p] > TILE_MASKED ? exp2f(previous[p]-maximum[p]) : 1.f;
            if (!quad) {
                w.get<float>(tokPartM)[part] = maximum[p];
                w.get<float>(tokPartL)[part] = denom[p]*weight;
            }
#pragma unroll
            for (int d = 0; d < D/8; ++d)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    w.get<nv_bfloat16>(tokPartO)[part*D+8*d+quad*2+j] = nv_bfloat16(output[d][2*p+j]*weight);
        }
    }
#endif
}

__global__ void sort_tokens(Workspace w) {
    __shared__ uint32_t list[NTOK_MAX];
    int64_t g = int64_t(blockIdx.y)*w.groups()+blockIdx.x;
    int n = min(w.get<int32_t>(tokCnt)[g],w.budget), t = threadIdx.x;
    auto tokens = w.get<uint32_t>(tokIdx)+g*w.budget;
    list[t] = t < n ? tokens[t] : UINT32_MAX;
    __syncthreads();
    for (int size = 2; size <= NTOK_MAX; size *= 2)
        for (int stride = size/2; stride; stride /= 2) {
            int partner = t^stride;
            if (partner > t) {
                bool ascending = !(t&size);
                uint32_t a = list[t], b = list[partner];
                list[t] = ascending ? min(a,b) : max(a,b);
                list[partner] = ascending ? max(a,b) : min(a,b);
            }
            __syncthreads();
        }
    if (t < n) tokens[t] = list[t];
}

__global__ void merge(Workspace w, int splits) {
    int bh = blockIdx.y, q = blockIdx.x, d = threadIdx.x;
    int64_t row = int64_t(bh)*w.blocks+q, group = int64_t(bh)*w.groups()+q/TOK_GROUP;
    int64_t stride = int64_t(w.heads())*w.groups();
    auto pmax = w.get<float>(tokPartM)+group;
    auto pdenom = w.get<float>(tokPartL)+group;
    auto pvalue = w.get<nv_bfloat16>(tokPartO)+group*D+d;
    float old_max = w.get<float>(mPart)[row], maximum = old_max;
    for (int i = 0; i < splits; ++i) maximum = fmaxf(maximum,pmax[i*stride]);
    float weight = old_max > TILE_MASKED ? exp2f(old_max-maximum) : 0;
    auto& value = w.get<nv_bfloat16>(oPart)[row*D+d];
    float sum = float(value)*weight, denom = w.get<float>(lPart)[row]*weight;
    for (int i = 0; i < splits; ++i) {
        int64_t offset = i*stride;
        weight = pmax[offset] > TILE_MASKED ? exp2f(pmax[offset]-maximum) : 0;
        sum += float(pvalue[offset*D])*weight;
        denom += pdenom[offset]*weight;
    }
    __syncthreads();
    value = nv_bfloat16(sum);
    if (!d) {
        w.get<float>(mPart)[row] = maximum;
        w.get<float>(lPart)[row] = denom;
    }
}
}

int token_splits(int groups) {
    int tiles = std::max(1,(groups+63)/64);
    return std::clamp((512+tiles-1)/tiles,1,8);
}

void augment(Workspace w, Routing r, cudaStream_t stream) {
    int groups = w.groups(), tiles = (groups+63)/64, splits = token_splits(groups);
    dim3 grouped(groups,w.heads());
    group_queries<<<grouped,D,0,stream>>>(w);
    union_tiles<<<dim3(tiles,w.heads()),threads,0,stream>>>(w);
    size_t rows = size_t(groups)*w.heads();
    cudaMemsetAsync(w.get<void>(tokHist),0,rows*bins*sizeof(unsigned),stream);
    cudaMemsetAsync(w.get<void>(tokCnt),0,rows*sizeof(int32_t),stream);
    int count_splits = std::max(splits,(w.blocks+1022)/1023);
    token_tiles<true><<<dim3(tiles,count_splits,w.heads()),threads,2*tile_bytes+BLOCK*bins*2,stream>>>(w,r);
    token_tiles<false><<<dim3(tiles,splits,w.heads()),threads,4*tile_bytes,stream>>>(w,r);
    sort_tokens<<<grouped,NTOK_MAX,0,stream>>>(w);
    merge<<<dim3(w.blocks,w.heads()),D,0,stream>>>(w,splits);
}
}
