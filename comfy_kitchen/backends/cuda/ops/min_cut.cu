// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "utils.cuh"

namespace {
constexpr int threads=128;
int blocks(int n) { return (n+threads-1)/threads; }
__device__ int id() { return blockIdx.x*blockDim.x+threadIdx.x; }
struct Queue {
    int* entries;
    int* size;
    __device__ void append(int node) const { entries[atomicAdd(size,1)]=node; }
    __device__ void insert(int node,int* flags) const {
        if (!atomicExch(flags+node,1)) append(node);
    }
};
struct Graph {
    const int* neighbors;
    const int8_t* reverse;
    const float* capacity;
    int degree;
    __device__ int start(int vertex) const { return vertex*degree; }
    __device__ int back(int edge) const { return start(neighbors[edge])+reverse[edge]; }
};

__global__ void residuals(Graph g,int n,float* r,int8_t* reverse) {
    int v=id();
    if (v>=n) return;
    for (int i=g.start(v);i<g.start(v+1);++i) {
        int u=g.neighbors[i], slot=0;
        if (u>=0)
            for (int k=0;k<g.degree;++k)
                if (g.neighbors[g.start(u)+k]==v) { slot=k; break; }
        reverse[i]=slot;
        r[i]=u<0?0:g.capacity[i];
    }
}
__global__ void seed(int n,const float* sink,int* height,float tol,int unreachable,Queue q) {
    int i=id();
    if (i>=n) return;
    bool live=sink[i]>tol;
    height[i]=live?1:unreachable;
    if (live) q.append(i);
}
__global__ void expand(Graph g,const int* current,int count,int* height,int depth,
    float tol,int unreachable,Queue next) {
    int i=id();
    if (i>=count) return;
    int v=current[i];
    for (int edge=g.start(v);edge<g.start(v+1);++edge) {
        int u=g.neighbors[edge];
        if (u>=0 && g.capacity[g.back(edge)]>tol && atomicCAS(height+u,unreachable,depth)==unreachable)
            next.append(u);
    }
}
__global__ void rebuild(int n,const float* excess,const int* height,float tol,int unreachable,
    Queue q,int* queued) {
    int v=id();
    if (v>=n) return;
    queued[v]=0;
    if (excess[v]>tol && height[v]<unreachable) q.append(v);
}

struct Step {
    Graph graph;
    float *residual,*excess,*sink,*incoming;
    int *height,*proposed,*queued,*active;
    float tol;
    int unreachable;
    Queue next;
};
__global__ void discharge(Step s,const int* vertices,const int* count) {
    int i=id();
    if (i>=*count) return;
    int v=vertices[i], height=s.height[v];
    float excess=s.excess[v];
    if (height>=s.unreachable || excess<=s.tol) return;
    if (height==1 && s.sink[v]>s.tol) {
        auto transfer=fminf(s.sink[v],excess);
        s.sink[v]-=transfer;
        excess-=transfer;
    }
    for (int edge=s.graph.start(v);edge<s.graph.start(v+1) && excess>s.tol;++edge) {
        int u=s.graph.neighbors[edge];
        if (u<0 || height!=s.height[u]+1) continue;
        float cap=s.residual[edge];
        if (cap<=s.tol) continue;
        float transfer=fminf(cap,excess);
        int back=s.graph.back(edge);
        s.residual[edge]=cap-transfer;
        s.residual[back]+=transfer;
        s.incoming[back]=transfer;
        excess-=transfer;
        s.next.insert(u,s.queued);
    }
    s.excess[v]=excess;
    if (excess>s.tol) s.next.insert(v,s.queued);
}
__global__ void update(Step s) {
    int i=id();
    if (i>=*s.next.size) return;
    int v=s.next.entries[i], height=s.height[v];
    s.queued[v]=0;
    float excess=s.excess[v];
    for (int edge=s.graph.start(v);edge<s.graph.start(v+1);++edge) {
        excess+=s.incoming[edge];
        s.incoming[edge]=0;
    }
    s.excess[v]=excess;
    if (excess>s.tol && height<s.unreachable) {
        int lowest=s.sink[v]>s.tol?0:s.unreachable;
        for (int edge=s.graph.start(v);edge<s.graph.start(v+1);++edge) {
            int u=s.graph.neighbors[edge];
            if (u>=0 && s.residual[edge]>s.tol) lowest=min(lowest,s.height[u]);
        }
        height=min(s.unreachable,max(height,lowest+1));
        if (height<s.unreachable) atomicAdd(s.active,1);
    }
    s.proposed[v]=height;
}
__global__ void publish(Step s) {
    int i=id();
    if (i<*s.next.size) {
        int v=s.next.entries[i];
        s.height[v]=s.proposed[v];
    }
}
void clear(void* ptr,cudaStream_t stream) { CUDA_CHECK(cudaMemsetAsync(ptr,0,sizeof(int),stream)); }
}

extern "C" void launch_min_cut_init(int n,int degree,const void* neighbors,const void* cap,
    void* residual,void* rev,cudaStream_t stream) {
    if (n<=0) return;
    Graph g{static_cast<const int*>(neighbors),nullptr,static_cast<const float*>(cap),degree};
    residuals<<<blocks(n),threads,0,stream>>>(g,n,static_cast<float*>(residual),static_cast<int8_t*>(rev));
    CUDA_CHECK(cudaGetLastError());
}
extern "C" void launch_min_cut_global_relabel(int n,int degree,const void* nbr,const void* reverse,
    const void* residual,const void* sink,float tol,int unreachable,void* heights,void* entries,
    void* sizes,cudaStream_t stream) {
    if (n<=0) return;
    Graph g{static_cast<const int*>(nbr),static_cast<const int8_t*>(reverse),
        static_cast<const float*>(residual),degree};
    auto h=static_cast<int*>(heights);
    Queue q{static_cast<int*>(entries),static_cast<int*>(sizes)};
    Queue prev{q.entries+n,q.size+1};
    clear(q.size,stream);
    seed<<<blocks(n),threads,0,stream>>>(n,static_cast<const float*>(sink),h,tol,unreachable,q);
    for (int depth=2;;++depth) {
        int count;
        CUDA_CHECK(cudaMemcpyAsync(&count,q.size,sizeof(count),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (!count) break;
        std::swap(q,prev);
        clear(q.size,stream);
        expand<<<blocks(count),threads,0,stream>>>(g,prev.entries,count,h,depth,tol,unreachable,q);
    }
    CUDA_CHECK(cudaGetLastError());
}
extern "C" void launch_min_cut_rebuild_active(int n,const void* excess,const void* heights,
    float tol,int unreachable,void* list,void* count,void* queued,cudaStream_t stream) {
    if (n<=0) return;
    clear(count,stream);
    rebuild<<<blocks(n),threads,0,stream>>>(n,static_cast<const float*>(excess),
        static_cast<const int*>(heights),tol,unreachable,{static_cast<int*>(list),static_cast<int*>(count)},
        static_cast<int*>(queued));
    CUDA_CHECK(cudaGetLastError());
}
extern "C" void launch_min_cut_iterate(int n,int degree,const void* nbr,const void* reverse,
    void* residual,void* excess,void* sink,void* heights,void* incoming,void* proposed,
    float tol,int unreachable,const void* list,const void* count,void* list_out,void* count_out,
    void* queued,void* active,cudaStream_t stream) {
    if (n<=0) return;
    clear(count_out,stream);
    clear(active,stream);
    Step step{{static_cast<const int*>(nbr),static_cast<const int8_t*>(reverse),nullptr,degree},
        static_cast<float*>(residual),static_cast<float*>(excess),static_cast<float*>(sink),
        static_cast<float*>(incoming),static_cast<int*>(heights),static_cast<int*>(proposed),
        static_cast<int*>(queued),static_cast<int*>(active),tol,unreachable,
        {static_cast<int*>(list_out),static_cast<int*>(count_out)}};
    discharge<<<blocks(n),threads,0,stream>>>(step,static_cast<const int*>(list),static_cast<const int*>(count));
    update<<<blocks(n),threads,0,stream>>>(step);
    publish<<<blocks(n),threads,0,stream>>>(step);
    CUDA_CHECK(cudaGetLastError());
}
