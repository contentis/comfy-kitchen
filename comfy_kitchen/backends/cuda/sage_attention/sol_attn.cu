// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
#include "sol_workspace.cuh"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace sol {
Workspace::Workspace(void* data, int batch, int tokens, int heads, int token_budget)
    : b(batch), t(tokens), h(heads), budget(token_budget), blocks((int64_t(tokens)+63)/64),
      padded(blocks*64), pooled((blocks+63)&~63), offsets{}, base(static_cast<char*>(data)) {
    offsets[Tp] = padded;
    offsets[NTB] = offsets[NQ] = blocks;
    offsets[NPAD] = pooled;
    int64_t bh = int64_t(b)*h, rows = bh*t, channels = bh*HEAD_DIM, queries = bh*blocks;
    int64_t pooled_rows = bh*pooled, key_rows = bh*padded, next = 0;
    auto reserve = [&](Slot slot, int64_t bytes) {
        offsets[slot] = next;
        next = (next + bytes + 15) & ~int64_t(15);
    };
    reserve(qiP, rows*HEAD_DIM);
    reserve(qs, rows*4);
    reserve(kiP, key_rows*HEAD_DIM);
    reserve(ksb, key_rows*8);
    reserve(vTi, key_rows*HEAD_DIM);
    reserve(vsc, channels*4);
    reserve(kciP, pooled_rows*HEAD_DIM);
    reserve(kcs, pooled_rows*4);
    reserve(vcT, pooled_rows*HEAD_DIM*2);
    reserve(thr, queries*4);
    reserve(idx, queries*blocks*2);
    reserve(cnt, queries*4);
    reserve(cen8, queries*HEAD_DIM);
    reserve(cens, queries*4);
    reserve(oPart, queries*HEAD_DIM*2);
    reserve(mPart, queries*4);
    reserve(lPart, queries*4);
    reserve(statsV, channels*4);
    reserve(qmean, pooled_rows*HEAD_DIM*4);
    int64_t on = budget != 0, grouped = on*bh*groups();
    int64_t union_tiles = on*bh*((groups()+63)/64), parts = grouped*token_splits(groups());
    reserve(vRow,on*key_rows*HEAD_DIM);
    reserve(tokRef,on*queries*4);
    reserve(tokBits,on*queries*words()*4);
    reserve(gCen8,grouped*HEAD_DIM);
    reserve(gCens,grouped*4);
    reserve(gRef,grouped*4);
    reserve(gBits,grouped*words()*4);
    reserve(tokIdx,grouped*budget*4);
    reserve(tokCnt,grouped*4);
    reserve(tokHist,grouped*TOK_HIST_BINS*4);
    reserve(tokTiles,union_tiles*blocks*2);
    reserve(tokTileCnt,union_tiles*4);
    reserve(tokPartO,parts*HEAD_DIM*2);
    reserve(tokPartM,parts*4);
    reserve(tokPartL,parts*4);
    reserve(scratch,(pooled_rows*HEAD_DIM+2*channels)*sizeof(float));
    offsets[total] = next;
}
}

namespace {
using namespace sol;
constexpr float log2e = 1.4426950408889634f;

void validate_budget(int n) {
    if (n < 0 || n > NTOK_MAX || n % BLOCK)
        throw std::runtime_error("sol_attn: token_aug must be a multiple of 64 up to " +
                                 std::to_string(NTOK_MAX) + ", got " + std::to_string(n));
}

void validate_shape(int b, int t, int h) {
    if ((int64_t(t)+63)/64 > 65535)
        throw std::runtime_error("sol_attn: seq_len too long for 16-bit block ids");
    if (int64_t(b)*h > 65535)
        throw std::runtime_error("sol_attn: batch * num_heads exceeds the 65535 grid limit");
}

Routing routing(const void* lengths, const void* threshold, int s0, int s1,
                int q0, int q1, int tail, float scale) {
    return {static_cast<const int32_t*>(lengths), static_cast<const float*>(threshold),
            s0,s1,q0,q1,tail != 0,scale*log2e};
}

void attend(Workspace w, Routing r, void* out, int elem, cudaStream_t stream) {
    if (!r.threshold) r.threshold = w.get<float>(thr);
    route(w,r,stream);
    if (w.budget) augment(w,r,stream);
    exact(w,r.scale,out,elem,stream);
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("sol_attn: kernel launch failed: ") + cudaGetErrorString(status));
}
}

extern "C" const char* const sol_attn_plan_names[] = {
    "Tp", "NTB", "NPAD", "NQ",
    "qiP", "qs", "kiP", "ksb", "vTi", "vsc", "kciP", "kcs", "vcT", "thr", "cen8", "cens",
    "idx", "cnt", "oPart", "mPart", "lPart", "statsV", "qmean",
    "vRow", "tokIdx", "tokCnt", "tokRef", "tokHist", "tokBits", "tokTiles", "tokTileCnt",
    "gCen8", "gCens", "gRef", "gBits", "tokPartO", "tokPartM", "tokPartL", "scratch", "total", nullptr
};

extern "C" int sol_attn_plan(int b, int t, int h, int budget, int64_t* out, int capacity) {
    validate_budget(budget);
    Workspace w(nullptr,b,t,h,budget);
    if (capacity >= slot_count) std::copy_n(w.offsets,slot_count,out);
    return slot_count;
}

extern "C" void sol_producer_begin(void* data, int b, int t, int h, int budget, cudaStream_t stream) {
    validate_shape(b,t,h);
    validate_budget(budget);
    Workspace w(data,b,t,h,budget);
    size_t channels = size_t(w.heads()) * HEAD_DIM;
    cudaMemsetAsync(w.get<void>(vcT),0,channels*w.pooled*sizeof(nv_bfloat16),stream);
    cudaMemsetAsync(w.get<void>(statsV),0,channels*sizeof(float),stream);
}

extern "C" void sol_producer_chunk(
    void* data, const void* qkv, const void* fab, const void* qw, const void* kw,
    const void* mean, const void* scale, const void* lengths, float epsilon, int rot, int start,
    int count, int b, int t, int h, int budget, cudaStream_t stream) {
    validate_budget(budget);
    produce(Workspace(data,b,t,h,budget),qkv,static_cast<const float*>(fab),qw,kw,
            static_cast<const float*>(mean),static_cast<const float*>(scale),
            static_cast<const int32_t*>(lengths),epsilon,rot,start,count,stream);
}

extern "C" void launch_sol_attn_core(
    void* data, void* out, const void* scale_v, void* mean, void* amax, const void* lengths,
    int tail, int b, int t, int h, float tau, float scale, const void* threshold,
    int s0, int s1, int q0, int q1, int budget, cudaStream_t stream) {
    validate_shape(b,t,h);
    validate_budget(budget);
    Workspace w(data,b,t,h,budget);
    auto r = routing(lengths,threshold,s0,s1,q0,q1,tail,scale);
    size_t bytes = size_t(w.heads())*HEAD_DIM*sizeof(float);
    cudaMemcpyAsync(w.get<void>(vsc),scale_v,bytes,cudaMemcpyDeviceToDevice,stream);
    finish(w,static_cast<float*>(mean),r,tau,stream);
    attend(w,r,out,SOL_BF16,stream);
    cudaMemcpyAsync(amax,w.get<void>(statsV),bytes,cudaMemcpyDeviceToDevice,stream);
}

extern "C" void launch_sol_attn(
    const void* q, const void* k, const void* v, void* out, void* data,
    int b, int t, int h, int d, int elem, float tau, float scale,
    const void* bias, const void* threshold, const void* lengths, int tail, int s0, int s1, int q0, int q1,
    int64_t qb, int64_t qt, int64_t qh, int64_t kb, int64_t kt, int64_t kh,
    int64_t vb, int64_t vt, int64_t vh, int budget, cudaStream_t stream) {
    if (d != HEAD_DIM) throw std::runtime_error("sol_attn supports head_dim 128, got " + std::to_string(d));
    validate_shape(b,t,h);
    validate_budget(budget);
    Workspace w(data,b,t,h,budget);
    auto r = routing(lengths,threshold,s0,s1,q0,q1,tail,scale);
    Input value{v,vb,vt,vh};
    preprocess(w,{q,qb,qt,qh},{k,kb,kt,kh},value,static_cast<const float*>(bias),r,tau,elem,stream);
    transpose(w,value,elem,stream);
    attend(w,r,out,elem,stream);
}
