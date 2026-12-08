// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "utils.cuh"

namespace {
constexpr int threads = 128;
struct Triangle {
    int a, b, c;
    __device__ bool includes(int v) const { return a == v || b == v || c == v; }
};

struct Mesh {
    const float3* vertices;
    const Triangle* triangles;
    const int* offsets;
    const int* incidence;
    __device__ Triangle face(int i) const { return triangles[incidence[i]]; }
    __device__ int degree(int v) const { return offsets[v + 1] - offsets[v]; }
    __device__ bool contains(int begin, int end, int v) const {
        for (; begin < end; ++begin)
            if (face(begin).includes(v)) return true;
        return false;
    }
    __device__ bool link(int a, int b, int limit) const {
        if (degree(a) > degree(b)) { int tmp = a; a = b; b = tmp; }
        for (int i = offsets[a]; i < offsets[a+1]; ++i) {
            auto f = face(i);
            int vertices[] = {f.a, f.b, f.c};
            for (int v : vertices) {
                if (v == a || v == b || contains(offsets[a], i, v)) continue;
                int search = b, target = v;
                if (degree(v) < degree(b)) { search = v; target = b; }
                if (contains(offsets[search], offsets[search+1], target) && --limit < 0)
                    return false;
            }
        }
        return true;
    }
};

__device__ float3 difference(float3 a, float3 b) {
    return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}
__device__ float inner(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }

struct Geometry {
    float3 normal;
    float length, squared_edges;
    __device__ Geometry(float3 p, float3 q, float3 r) {
        auto u = difference(q, p), v = difference(r, p), w = difference(r, q);
        normal = make_float3(u.y*v.z-u.z*v.y, u.z*v.x-u.x*v.z, u.x*v.y-u.y*v.x);
        length = sqrtf(inner(normal, normal));
        squared_edges = inner(u,u) + inner(v,v) + inner(w,w);
    }
    __device__ bool usable() const { return length > 1e-6f * squared_edges; }
};

__global__ void index_faces(const int* faces, const int* offsets, int* cursor, int* fan, int corners) {
    int corner = blockIdx.x * blockDim.x + threadIdx.x;
    if (corner < corners) {
        int vertex = faces[corner];
        int slot = atomicAdd(cursor + vertex, 1);
        fan[offsets[vertex] + slot] = corner / 3;
    }
}

__global__ void examine(Mesh mesh, const int2* edges, const float3* positions, int count,
                         float cosine, int* flips, float* skinny, bool* link) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count) return;
    auto endpoints = edges[e];
    auto p = positions[e];
    int moved = 0, removed = 0, reversed = 0;
    int64_t total = 0;
    constexpr float units = 16777216.f;
    for (int side = 0; side < 2; ++side) {
        int v = side ? endpoints.y : endpoints.x, other = side ? endpoints.x : endpoints.y;
        for (int i = mesh.offsets[v]; i < mesh.offsets[v+1]; ++i) {
            auto t = mesh.face(i);
            if (t.includes(other)) {
                if (!side) ++removed;
                continue;
            }
            auto a = mesh.vertices[t.a], b = mesh.vertices[t.b], c = mesh.vertices[t.c];
            Geometry old(a,b,c), now(t.a == v ? p : a, t.b == v ? p : b, t.c == v ? p : c);
            reversed += old.usable() && now.usable() &&
                inner(old.normal, now.normal) < cosine * old.length * now.length;
            float shape = (2.f * sqrtf(3.f)) * now.length / fmaxf(now.squared_edges, 1e-20f);
            // Fixed point keeps the result independent of the order of the face indices.
            total += int64_t((1.f - fminf(1.f, fmaxf(0.f, shape))) * units);
            ++moved;
        }
    }
    flips[e] = reversed;
    skinny[e] = moved ? float(total) / (units * moved) : 0.f;
    link[e] = mesh.link(endpoints.x, endpoints.y, removed);
}
}

extern "C" void launch_edge_collapse_checks(const void* verts, const void* faces,
    const void* offsets, void* cursor, void* fan, const void* edges, const void* positions,
    int corners, int count, float cosine, void* flips, void* skinny, void* link, cudaStream_t stream) {
    if (count <= 0) return;
    Mesh mesh{static_cast<const float3*>(verts), static_cast<const Triangle*>(faces),
              static_cast<const int*>(offsets), static_cast<const int*>(fan)};
    if (corners > 0) {
        index_faces<<<(int64_t(corners)+threads-1)/threads, threads, 0, stream>>>(
            static_cast<const int*>(faces), mesh.offsets, static_cast<int*>(cursor), static_cast<int*>(fan), corners);
        CUDA_CHECK(cudaGetLastError());
    }
    examine<<<(int64_t(count)+threads-1)/threads, threads, 0, stream>>>(mesh,
        static_cast<const int2*>(edges), static_cast<const float3*>(positions), count,
        cosine, static_cast<int*>(flips), static_cast<float*>(skinny), static_cast<bool*>(link));
    CUDA_CHECK(cudaGetLastError());
}
