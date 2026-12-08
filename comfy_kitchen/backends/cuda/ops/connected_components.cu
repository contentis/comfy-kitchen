// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "utils.cuh"

namespace {
__device__ int root(int* parents, int node) {
    auto links = static_cast<const volatile int*>(parents);
    while (true) {
        int next = links[node];
        if (next == node) return node;
        int skip = links[next];
        if (skip != next) atomicMin(parents + node, skip);
        node = skip;
    }
}

template<class Index>
__global__ void join_edges(const Index* edges, int64_t count, int* parents) {
    int64_t edge = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (edge >= count) return;
    int a = edges[2 * edge], b = edges[2 * edge + 1];
    do {
        a = root(parents, a);
        b = root(parents, b);
        if (a == b) return;
        if (a < b) { int tmp = a; a = b; b = tmp; }
    } while (atomicCAS(parents + a, a, b) != a);
}

__global__ void flatten(int* parents, int64_t* labels, int count) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node < count) {
        const int label = root(parents, node);
        atomicExch(parents + node, label);
        labels[node] = label;
    }
}
}
extern "C" void launch_connected_components(const void* edges, int64_t count, bool wide,
        int nodes, void* parent, void* labels, cudaStream_t stream) {
    if (nodes <= 0) return;
    constexpr int threads = 256;
    auto parents = static_cast<int*>(parent);
    if (count > 0) {
        auto blocks = (count + threads - 1) / threads;
        if (wide)
            join_edges<<<blocks, threads, 0, stream>>>(static_cast<const int64_t*>(edges), count, parents);
        else
            join_edges<<<blocks, threads, 0, stream>>>(static_cast<const int32_t*>(edges), count, parents);
    }
    flatten<<<(int64_t(nodes) + threads - 1) / threads, threads, 0, stream>>>(
        parents, static_cast<int64_t*>(labels), nodes);
    CUDA_CHECK(cudaGetLastError());
}
