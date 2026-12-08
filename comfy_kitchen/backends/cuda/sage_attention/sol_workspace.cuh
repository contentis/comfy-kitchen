#pragma once
#include "sol_layout.cuh"

namespace sol {
// The first four plan entries are dimensions; the rest are byte offsets or size.
enum Slot {
    Tp, NTB, NPAD, NQ, qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr,
    cen8, cens, idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx,
    tokCnt, tokRef, tokHist, tokBits, tokTiles, tokTileCnt, gCen8, gCens,
    gRef, gBits, tokPartO, tokPartM, tokPartL, scratch, total, slot_count
};

struct Workspace {
    int b, t, h, budget, blocks, padded, pooled;
    int64_t offsets[slot_count];
    char* base;
    Workspace(void* data, int batch, int tokens, int heads, int token_budget);
    template<class T> __host__ __device__ T* get(Slot name) const {
        return reinterpret_cast<T*>(base + offsets[name]);
    }
    __host__ __device__ int heads() const { return b*h; }
    __host__ __device__ int words() const { return (blocks+31)/32; }
    __host__ __device__ int groups() const { return (blocks+1)/2; }
};

struct Input {
    const void* data;
    int64_t b, t, h;
    template<class T> __device__ const T* tile(int batch, int token, int head) const {
        return static_cast<const T*>(data) + batch*b + token*t + head*h;
    }
};

struct Routing {
    const int32_t* length;
    const float* threshold;
    int sink_first, sink_last, query_first, query_last;
    bool tail;
    float scale;
    __device__ bool sink(int i) const { return i >= sink_first && i < sink_last; }
    __device__ bool dense(int i) const { return i >= query_first && i < query_last; }
};

int token_splits(int groups);
void preprocess(Workspace w, Input q, Input k, Input v, const float* bias, Routing r,
                float tau, int elem, cudaStream_t stream);
void finish(Workspace w, float* mean, Routing r, float tau, cudaStream_t stream);
void produce(Workspace w, const void* qkv, const float* fab, const void* qw, const void* kw,
             const float* mean, const float* scale, const int32_t* lengths, float epsilon,
             int rot, int start, int count, cudaStream_t stream);
void transpose(Workspace w, Input v, int elem, cudaStream_t stream);
void route(Workspace w, Routing r, cudaStream_t stream);
void augment(Workspace w, Routing r, cudaStream_t stream);
void exact(Workspace w, float scale, void* output, int elem, cudaStream_t stream);

__device__ inline void query_fragments(const int8_t* low, const int8_t* high, int quad,
                                       uint32_t (&a)[TILE_KC][4]) {
#pragma unroll
    for (int k = 0; k < TILE_KC; ++k) {
        auto x = reinterpret_cast<const uint2*>(low + 32*k)[quad];
        auto y = reinterpret_cast<const uint2*>(high + 32*k)[quad];
        a[k][0] = x.x; a[k][1] = y.x;
        a[k][2] = x.y; a[k][3] = y.y;
    }
}

__device__ inline void stage_k(int8_t* dst, const int8_t* src, bool ca = false) {
    for (int i = threadIdx.x; i < BLOCK*(HEAD_DIM/16); i += blockDim.x) {
        int row = i/(HEAD_DIM/16), vec = i%(HEAD_DIM/16);
        auto address = dst + row*HEAD_DIM + 16*(vec^swz_k(row));
        if (ca) cp_async16_ca(address,src + 16*i);
        else cp_async16(address,src + 16*i);
    }
}

__device__ inline void stage_v(int8_t* dst, const int8_t* src, int pitch) {
    for (int i = threadIdx.x; i < HEAD_DIM*(BLOCK/16); i += blockDim.x) {
        int d = i/(BLOCK/16), vec = i%(BLOCK/16);
        cp_async16(dst + d*BLOCK + 16*(vec^swz_v(d)),src + int64_t(d)*pitch + 16*vec);
    }
}
}
