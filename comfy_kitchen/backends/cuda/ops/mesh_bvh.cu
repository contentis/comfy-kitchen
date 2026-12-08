// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "utils.cuh"

namespace {
constexpr int threads=256;
int grid(int n) { return (n+threads-1)/threads; }
__device__ int worker() { return blockIdx.x*blockDim.x+threadIdx.x; }
struct KeyRange {
    const unsigned long long* keys;
    int count, index;
    __device__ int prefix(int64_t j) const {
        if (j<0 || j>=count) return -1;
        auto bits=keys[index]^keys[j];
        return bits?__clzll(bits):64+__clz(unsigned(index^j));
    }
};
__global__ void build(const unsigned long long* keys,int n,int* children,int* parents) {
    int i=worker();
    if (i>=n-1) return;
    KeyRange range{keys,n,i};
    int left=range.prefix(i-1), right=range.prefix(i+1);
    int direction=right>left?1:-1, outside=min(left,right);
    int limit=1;
    while (range.prefix(i+int64_t(direction)*limit)>outside) limit*=2;
    int span=0;
    for (int step=limit/2;step;step/=2)
        if (range.prefix(i+int64_t(direction)*(span+step))>outside) span+=step;
    int edge=i+direction*span, common=range.prefix(edge);
    int split=0;
    for (int step=limit/2;step;step/=2)
        if (split+step<span && range.prefix(i+int64_t(direction)*(split+step))>common) split+=step;
    int middle=i+direction*split+(direction<0?-1:0);
    int a=middle+(middle==min(i,edge)?n-1:0);
    int b=middle+1+(middle+1==max(i,edge)?n-1:0);
    children[2*i]=a;
    children[2*i+1]=b;
    parents[a]=parents[b]=i;
}

__global__ void bounds(const float* triangles,int n,const int* children,const int* parents,int* arrivals,
    float* areas) {
    int i=worker();
    if (i>=n) return;
    int node=n-1+i;
    auto triangle=triangles+9LL*i;
    auto box=areas+6LL*node;
    for (int d=0;d<3;++d) {
        float a=triangle[d], b=triangle[3+d], c=triangle[6+d];
        box[d]=fminf(fminf(a,b),c);
        box[3+d]=fmaxf(fmaxf(a,b),c);
    }
    while (node) {
        __threadfence();
        node=parents[node];
        if (atomicAdd(arrivals+node,1)==0) break;
        box=areas+6LL*node;
        const float* a=areas+6LL*children[2*node];
        const float* b=areas+6LL*children[2*node+1];
        for (int d=0;d<6;++d) {
            float x=__ldcg(a+d), y=__ldcg(b+d);
            box[d]=d<3?fminf(x,y):fmaxf(x,y);
        }
    }
}

template<class T> struct Vec {
    T x,y,z;
    __device__ Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    __device__ Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    __device__ Vec operator*(T s) const { return {x*s,y*s,z*s}; }
    __device__ T dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    __device__ Vec cross(Vec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    __device__ T norm2() const { return dot(*this); }
};
template<class T=float> __device__ Vec<T> load(const float* p) { return {p[0],p[1],p[2]}; }

template<class T>
__device__ Vec<T> project(Vec<T> p,Vec<T> a,Vec<T> b,Vec<T> c,bool thin) {
    Vec<T> ab=b-a, ac=c-a, ap=p-a, n=ab.cross(ac);
    if (!thin) {
        T a0=ab.dot(ap), a1=ac.dot(ap), b0=ab.dot(p-b), b1=ac.dot(p-b),
            c0=ab.dot(p-c), c1=ac.dot(p-c);
        T u=b0*c1-c0*b1, v=c0*a1-a0*c1, w=a0*b1-b0*a1;
        if (a0<=0 && a1<=0) return a;
        if (b0>=0 && b0>=b1) return b;
        if (c1>=0 && c1>=c0) return c;
        if (w<=0 && a0>=0 && b0<=0) return a+ab*(a0/(a0-b0));
        if (v<=0 && a1>=0 && c1<=0) return a+ac*(a1/(a1-c1));
        if (u<=0 && b1>=b0 && c0>=c1) return b+(c-b)*((b1-b0)/((b1-b0)+(c0-c1)));
        T inv=1/(u+v+w);
        return a+ab*(v*inv)+ac*(w*inv);
    }
    Vec<T> vertices[]{a,b,c}, best=a;
    T best_dist=INFINITY, n2=n.norm2();
    for (int e=0;e<3;++e) {
        auto start=vertices[e], delta=vertices[(e+1)%3]-start;
        T length=delta.norm2();
        T t=length>0?fmin(T(1),fmax(T(0),(p-start).dot(delta)/length)):0;
        auto q=start+delta*t;
        T dist=(p-q).norm2();
        if (dist<best_dist) { best=q; best_dist=dist; }
    }
    if (n2>0) {
        T frac=ap.dot(n)/n2;
        auto q=p-n*frac;
        if (frac*frac*n2<best_dist && ab.cross(q-a).dot(n)>=0 &&
            (c-b).cross(q-b).dot(n)>=0 && (a-c).cross(q-c).dot(n)>=0) best=q;
    }
    return best;
}
struct Point {
    Vec<float> p;
    __device__ float box(const float* b,float) const {
        Vec<float> d{fmaxf(0,fmaxf(b[0]-p.x,p.x-b[3])),fmaxf(0,fmaxf(b[1]-p.y,p.y-b[4])),
            fmaxf(0,fmaxf(b[2]-p.z,p.z-b[5]))};
        return d.norm2();
    }
    __device__ float evaluate(const float* t,float,Vec<float>& q) const {
        auto a=load(t), b=load(t+3), c=load(t+6);
        float extent=fmaxf((b-a).norm2(),fmaxf((c-a).norm2(),(c-b).norm2()));
        if ((b-a).cross(c-a).norm2()<=1e-4f*extent*extent) {
            auto r=project(Vec<double>{p.x,p.y,p.z},load<double>(t),load<double>(t+3),load<double>(t+6),true);
            q={float(r.x),float(r.y),float(r.z)};
        } else q=project(p,a,b,c,false);
        return (p-q).norm2();
    }
};
struct Ray {
    float o[3],inv[3],min_t;
    int x,y,z;
    float sx,sy;
    bool cull;
    __device__ Ray(const float* origin,const float* dir,float low,bool back):min_t(low),cull(back) {
        for (int i=0;i<3;++i) { o[i]=origin[i]; inv[i]=1.f/dir[i]; }
        z=fabsf(dir[0])>fabsf(dir[1])?0:1;
        if (fabsf(dir[z])<=fabsf(dir[2])) z=2;
        x=(z+(dir[z]<0?2:1))%3;
        y=(z+(dir[z]<0?1:2))%3;
        sx=dir[x]/dir[z];
        sy=dir[y]/dir[z];
    }
    __device__ float box(const float* b,float upper) const {
        float low=min_t;
        for (int i=0;i<3;++i) {
            float a=(b[i]-o[i])*inv[i], z=(b[i+3]-o[i])*inv[i];
            if (!isnan(a) && !isnan(z)) {
                low=fmaxf(low,fminf(a,z));
                upper=fminf(upper,fmaxf(a,z));
            }
        }
        return low<=upper+8e-7f*fabsf(upper)?low:INFINITY;
    }
    __device__ float evaluate(const float* t,float upper,Vec<float>&) const {
        float u[3],v[3],depth[3],e[3];
#pragma unroll
        for (int i=0;i<3;++i) {
            depth[i]=t[3*i+z]-o[z];
            u[i]=fmaf(-sx,depth[i],t[3*i+x]-o[x]);
            v[i]=fmaf(-sy,depth[i],t[3*i+y]-o[y]);
        }
#pragma unroll
        for (int i=0;i<3;++i) {
            int a=(i+2)%3,b=(i+1)%3;
            e[i]=__fsub_rn(__fmul_rn(u[a],v[b]),__fmul_rn(v[a],u[b]));
        }
        if (!e[0] || !e[1] || !e[2])
            for (int i=0;i<3;++i) {
                int a=(i+2)%3,b=(i+1)%3;
                e[i]=float(double(u[a])*v[b]-double(v[a])*u[b]);
            }
        if ((e[0]<0 || e[1]<0 || e[2]<0) && (e[0]>0 || e[1]>0 || e[2]>0)) return INFINITY;
        float sum=e[0]+e[1]+e[2];
        if (!sum || (cull && sum<0)) return INFINITY;
        float hit=(e[0]*depth[0]+e[1]*depth[1]+e[2]*depth[2])*inv[z]/sum;
        return hit>min_t && hit<upper?hit:INFINITY;
    }
};
struct Mesh { const float* triangles; const int* ids; int leaves; const int* children; const float* boxes; };

template<bool Hit>
__global__ void query(Mesh mesh,int n,const float* origins,const float* directions,float lo,float hi,
    bool cull,float* distance,float* point,long long* face) {
    int i=worker();
    if (i>=n) return;
    auto base=origins+3LL*i;
    auto test=[&] {
        if constexpr (Hit) return Ray(base,directions+3LL*i,lo,cull);
        else return Point{load(base)};
    }();
    float best=Hit?hi:hi*hi;
    int leaf=-1, top=0, stack[96], leaf_start=mesh.leaves-1;
    Vec<float> nearest;
    if constexpr (!Hit) nearest=test.p;
    if (mesh.leaves>0 && test.box(mesh.boxes,best)<best) stack[top++]=0;
    while (top) {
        int node=stack[--top];
        if constexpr (!Hit)
            if (test.box(mesh.boxes+6LL*node,best)>=best) continue;
        if (node>=leaf_start) {
            Vec<float> candidate;
            float d=test.evaluate(mesh.triangles+9LL*(node-leaf_start),best,candidate);
            if (d<best) {
                best=d;
                leaf=node-leaf_start;
                if constexpr (!Hit) nearest=candidate;
            }
        } else {
            int a=mesh.children[2*node],b=mesh.children[2*node+1];
            float da=test.box(mesh.boxes+6LL*a,best), db=test.box(mesh.boxes+6LL*b,best);
            if (fmaxf(da,db)<best) stack[top++]=da<=db?b:a;
            if (fminf(da,db)<best) stack[top++]=da<=db?a:b;
        }
    }
    face[i]=leaf<0?-1:mesh.ids[leaf];
    if constexpr (Hit) distance[i]=best;
    else {
        distance[i]=leaf<0?hi:sqrtf(best);
        auto dst=point+3LL*i;
        dst[0]=nearest.x; dst[1]=nearest.y; dst[2]=nearest.z;
    }
}
Mesh mesh(const void* tris,const void* index,int n,const void* child,const void* box) {
    return {static_cast<const float*>(tris),static_cast<const int*>(index),n,
        static_cast<const int*>(child),static_cast<const float*>(box)};
}
}
extern "C" void launch_mesh_bvh_build(const void* codes,const void* tris,int n,void* child,
    void* parent,void* visits,void* box,cudaStream_t stream) {
    if (n<=0) return;
    auto children=static_cast<int*>(child), parents=static_cast<int*>(parent);
    if (n>1) {
        build<<<grid(n-1),threads,0,stream>>>(static_cast<const unsigned long long*>(codes),n,children,parents);
        CUDA_CHECK(cudaGetLastError());
    }
    bounds<<<grid(n),threads,0,stream>>>(static_cast<const float*>(tris),n,children,parents,
        static_cast<int*>(visits),static_cast<float*>(box));
    CUDA_CHECK(cudaGetLastError());
}
extern "C" void launch_closest_point_on_mesh(const void* points,int count,const void* tris,const void* index,
    int n,const void* child,const void* boxes,float max_dist,void* dist,void* closest,void* face,cudaStream_t stream) {
    if (count<=0) return;
    query<false><<<grid(count),threads,0,stream>>>(mesh(tris,index,n,child,boxes),count,
        static_cast<const float*>(points),nullptr,0,max_dist,false,static_cast<float*>(dist),
        static_cast<float*>(closest),static_cast<long long*>(face));
    CUDA_CHECK(cudaGetLastError());
}
extern "C" void launch_closest_hit_on_mesh(const void* origins,const void* directions,int count,
    const void* tris,const void* index,int n,const void* child,const void* boxes,float lo,float hi,
    bool cull,void* dist,void* face,cudaStream_t stream) {
    if (count<=0) return;
    query<true><<<grid(count),threads,0,stream>>>(mesh(tris,index,n,child,boxes),count,
        static_cast<const float*>(origins),static_cast<const float*>(directions),lo,hi,cull,
        static_cast<float*>(dist),nullptr,static_cast<long long*>(face));
    CUDA_CHECK(cudaGetLastError());
}
