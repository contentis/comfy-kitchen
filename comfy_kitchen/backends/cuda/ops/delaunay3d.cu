// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "utils.cuh"
#include <climits>

namespace {
struct Quad {
    int v[4];
    __device__ int& operator[](int i) { return v[i]; }
    __device__ int operator[](int i) const { return v[i]; }
    __device__ int slot(int vertex) const {
        for (int i = 0; i < 4; ++i)
            if (v[i] == vertex) return i;
        return -1;
    }
};

struct Face { int a, b, c; };

// Face f omits vertex f. Links encode (tet * 4 + face), with -1 at the boundary.
__device__ Face face(Quad t, int f) {
    constexpr int order[4][3]{{1, 3, 2}, {0, 2, 3}, {0, 3, 1}, {0, 1, 2}};
    return {t[order[f][0]], t[order[f][1]], t[order[f][2]]};
}

__device__ uint3 face_key(Quad t, int f) {
    auto s = face(t, f);
    int low = min(s.a, min(s.b, s.c)), high = max(s.a, max(s.b, s.c));
    return make_uint3(low, s.a + s.b + s.c - low - high, high);
}

struct Wide {
    double high, low;
    __device__ explicit operator double() const { return high + low; }
};

__device__ Wide sum(double a, double b) {
    double s = a + b, delta = s - a;
    return {s, (a - (s - delta)) + (b - delta)};
}
__device__ Wide operator+(Wide a, Wide b) {
    auto s = sum(a.high, b.high);
    return sum(s.high, (s.low + a.low) + b.low);
}
__device__ Wide operator-(Wide a, Wide b) { return a + Wide{-b.high, -b.low}; }
__device__ Wide operator*(Wide a, Wide b) {
    double high = __dmul_rn(a.high, b.high);
    return sum(high, fma(a.high, b.high, -high) + (a.high * b.low + a.low * b.high));
}

template<class T>
struct Vec {
    T x, y, z;
    __device__ Vec cross(Vec b) const { return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x}; }
    __device__ T dot(Vec b) const { return x * b.x + y * b.y + z * b.z; }
};
using Point = Vec<double>;
__device__ Point operator-(Point a, Point b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ Point abs_point(Point a) { return {fabs(a.x), fabs(a.y), fabs(a.z)}; }
__device__ Point cross_bound(Point a, Point b) {
    a = abs_point(a); b = abs_point(b);
    return {a.y * b.z + a.z * b.y, a.z * b.x + a.x * b.z, a.x * b.y + a.y * b.x};
}
__device__ Vec<Wide> difference(Point a, Point b) {
    return {sum(a.x, -b.x), sum(a.y, -b.y), sum(a.z, -b.z)};
}
__device__ __noinline__ double precise_orientation(Point a, Point b, Point c, Point d) {
    return double(difference(b, a).dot(difference(c, a).cross(difference(d, a))));
}
__device__ double orientation(Point a, Point b, Point c, Point d) {
    Point u = b - a, v = c - a, w = d - a;
    double det = u.dot(v.cross(w)), bound = abs_point(u).dot(cross_bound(v, w));
    if (fabs(det) > 1e-14 * bound) return det;
    det = precise_orientation(a, b, c, d);
    return fabs(det) > 1e-28 * bound ? det : 0.;
}
__device__ double orientation(const Point* xyz, Face f, int d) {
    return orientation(xyz[f.a], xyz[f.b], xyz[f.c], xyz[d]);
}
__device__ bool inside_sphere(const Point* xyz, Quad tet, int query) {
    Point v[4];
    double squared[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = xyz[tet[i]] - xyz[query];
        squared[i] = v[i].dot(v[i]);
    }
    double positive = 0., negative = 0., bound = 0.;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        Point a = v[(i + 1) & 3], b = v[(i + 2) & 3], c = v[(i + 3) & 3];
        double term = squared[i] * a.dot(b.cross(c));
        if (i & 1) negative += term;
        else positive += term;
        bound += squared[i] * abs_point(a).dot(cross_bound(b, c));
    }
    return positive - negative > 1e-13 * bound;
}
__device__ int destination(const Quad* tets, const Point* xyz, int p, const int* ids, int count) {
    int best = ids[0];
    double best_margin = -INFINITY;
    for (int i = 0; i < count; ++i) {
        int id = ids[i];
        if (id < 0) continue;
        Quad t = tets[id];
        double margin = INFINITY;
        for (int f = 0; f < 4; ++f)
            margin = fmin(margin, orientation(xyz, face(t, f), p));
        if (margin >= 0.) return id;
        if (margin > best_margin) {
            best = id;
            best_margin = margin;
        }
    }
    return best;
}
__device__ int index() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ Quad children(int t, int end, const int* rank) {
    int start = end + 3 * rank[t];
    return {t, start, start + 1, start + 2};
}
__global__ void point_vote(int count, const int* membership, const int* priority, int* vote) {
    int p = index();
    if (p < count && membership[p] >= 0)
        atomicMin(vote + membership[p], priority[p]);
}
__global__ void subdivide(int count, const int* vote, const int* rank, const int* points,
                          Quad* tets, Quad* links, uint8_t* alive, int* member, uint8_t* active) {
    int id = index();
    if (id >= count || vote[id] == INT_MAX) return;
    Quad v = tets[id], old_links = links[id], ids = children(id, count, rank);
    int point = points[vote[id]];
    member[point] = -1;
    for (int f = 0; f < 4; ++f) {
        int child = ids[f];
        Quad next = v, adj{};
        next[f] = point;
        int next_link = old_links[f];
        if (next_link >= 0) {
            int neighbor = next_link / 4, side = next_link % 4;
            if (vote[neighbor] == INT_MAX)
                links[neighbor][side] = 4 * child + f;
            else
                next_link = 4 * children(neighbor, count, rank)[side] + side;
        }
        for (int side = 0; side < 4; ++side)
            adj[side] = side == f ? next_link : 4 * ids[side] + f;
        tets[child] = next;
        links[child] = adj;
        alive[child] = active[child] = 1;
    }
}
__global__ void move_points(int n, int end, const int* marks, const int* rank, const int* replacements,
                            const Quad* tets, const Point* points, int* member) {
    int p = index();
    if (p >= n || member[p] < 0) return;
    int old = member[p], mark = marks[old];
    if (replacements) {
        if (mark) member[p] = destination(tets, points, p, replacements + 3 * (mark - 1), 3);
    } else if (mark != INT_MAX) {
        auto ids = children(old, end, rank);
        member[p] = destination(tets, points, p, ids.v, 4);
    }
}
struct Flip {
    int info, other, third;
};
__device__ Flip candidate(int id, int f, const uint8_t* active, const Quad* tets,
                          const Quad* links, const Point* points, uint8_t* retry) {
    int link = links[id][f], other = link / 4;
    if (link < 0 || (other < id && active[other])) return {};
    Quad a = tets[id], b = tets[other];
    int d = a[f], e = b[link % 4];
    if (!inside_sphere(points, a, e)) return {};
    auto triangle = face(a, f);
    int x[]{triangle.a, triangle.b, triangle.c};
    int reflex = -1;
    for (int i = 0; i < 3; ++i) {
        double test = orientation(points, {x[i], x[(i + 1) % 3], e}, d);
        if (!test || (test < 0 && reflex >= 0)) {
            retry[id] = 1;
            return {};
        }
        if (test < 0) reflex = i;
    }
    if (reflex < 0) return {1, other, -1};
    int pivot = x[(reflex + 2) % 3];
    int p = links[id][a.slot(pivot)], q = links[other][b.slot(pivot)];
    double u = orientation(points, {pivot, d, e}, x[reflex]);
    double v = orientation(points, {pivot, d, e}, x[(reflex + 1) % 3]);
    if (p >= 0 && q >= 0 && p / 4 == q / 4 && u && v && (u > 0) != (v > 0))
        return {2 + 4 * reflex, other, p / 4};
    retry[id] = 1;
    return {};
}
__global__ void detect(int n, const int* active_ids, const uint8_t* active, const Quad* tets,
                       const Quad* links, const Point* points, int* kind, int* second, int* third,
                       int* owner, uint8_t* retry) {
    int i = index();
    if (i >= n) return;
    int id = active_ids[i];
    for (int f = 0; f < 4; ++f) {
        int k = 4 * i + f;
        auto move = candidate(id, f, active, tets, links, points, retry);
        kind[k] = move.info;
        if (!move.info) continue;
        second[k] = move.other;
        third[k] = move.third;
        atomicMin(owner + id, k);
        atomicMin(owner + move.other, k);
        if (move.third >= 0) atomicMin(owner + move.third, k);
    }
}
__global__ void decide(int n, const int* active, const int* kind, const int* second, const int* third,
                       const int* owner, int* run, uint8_t* retry) {
    int k = index();
    if (k >= n) return;
    int selected = kind[k];
    if (selected) {
        int a = active[k / 4], b = second[k], c = third[k];
        if (owner[a] != k || owner[b] != k || (c >= 0 && owner[c] != k)) {
            retry[a] = retry[b] = 1;
            selected = 0;
        }
    }
    run[k] = selected;
}
__device__ bool equal_face(uint3 a, uint3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

__global__ void execute_flip(int n, const int* active, const int* run, const int* second, const int* third,
                             const int* extra, const int* rank, int end, const Point* points,
                             Quad* tets, Quad* links, uint8_t* alive, int* flipped, Quad* redirect,
                             uint8_t* pending, int* replacement, uint8_t* next) {
    int k = index();
    if (k >= n || !run[k]) return;
    const bool grow = run[k] == 1;
    int f = k % 4, old_count = grow ? 2 : 3, count = 5 - old_count;
    int old_ids[]{active[k / 4], second[k], grow ? -1 : third[k]};
    int ids[]{old_ids[0], old_ids[1], grow ? end + extra[k] : -1};
    Quad initial[3], neighbors[3], result[3];
    for (int i = 0; i < old_count; ++i) {
        initial[i] = tets[old_ids[i]];
        neighbors[i] = links[old_ids[i]];
    }

    auto triangle = face(initial[0], f);
    int x[]{triangle.a, triangle.b, triangle.c};
    int d = initial[0][f], e = initial[1][neighbors[0][f] % 4];
    if (grow) {
        for (int i = 0; i < 3; ++i)
            result[i] = {x[i], x[(i + 1) % 3], e, d};
    } else {
        int r = run[k] / 4, pivot = x[(r + 2) % 3];
        for (int i = 0; i < 2; ++i) {
            int apex = x[(r + i) % 3];
            bool forward = orientation(points, {pivot, d, e}, apex) >= 0.;
            result[i] = {pivot, forward ? d : e, forward ? e : d, apex};
        }
        alive[old_ids[2]] = 0;
    }

    uint3 keys[3][4];
    for (int i = 0; i < old_count; ++i)
        for (int side = 0; side < 4; ++side)
            keys[i][side] = face_key(initial[i], side);

    for (int i = 0; i < count; ++i) {
        int id = ids[i];
        Quad adjacency{};
        for (int side = 0; side < 4; ++side) {
            uint3 key = face_key(result[i], side);
            int link = -1;
            bool matched = false;
            for (int j = 0; j < old_count && !matched; ++j) {
                for (int s = 0; s < 4; ++s) {
                    if (!equal_face(key, keys[j][s])) continue;
                    redirect[old_ids[j]][s] = 4 * id + side;
                    link = neighbors[j][s];
                    matched = true;
                    break;
                }
            }
            pending[4 * id + side] = matched && link >= 0;
            if (!matched) {
                for (int j = 0; j < count; ++j)
                    if (i != j)
                        for (int s = 0; s < 4; ++s)
                            if (equal_face(key, face_key(result[j], s))) link = 4 * ids[j] + s;
            }
            adjacency[side] = link;
        }
        tets[id] = result[i];
        links[id] = adjacency;
        alive[id] = next[id] = 1;
    }
    int out = rank[k];
    for (int i = 0; i < old_count; ++i) flipped[old_ids[i]] = out + 1;
    for (int i = 0; i < 3; ++i) replacement[3 * out + i] = ids[i];
}
__global__ void reconnect(int n, const int* replacement, const int* flipped, const Quad* redirect,
                          Quad* links, uint8_t* pending) {
    int i = index();
    if (i >= n) return;
    for (int j = 0; j < 3; ++j) {
        int id = replacement[3 * i + j];
        if (id < 0) continue;
        for (int side = 0; side < 4; ++side) {
            auto& flag = pending[4 * id + side];
            if (!flag) continue;
            flag = 0;
            int link = links[id][side], neighbor = link / 4, f = link % 4;
            if (flipped[neighbor]) links[id][side] = redirect[neighbor][f];
            else links[neighbor][f] = 4 * id + side;
        }
    }
}
__global__ void gather(int n, const uint8_t* alive, const int* new_id, const Quad* tets,
                       const Quad* links, Quad* out, Quad* out_links) {
    int old = index();
    if (old >= n || !alive[old]) return;
    int id = new_id[old];
    Quad adj = links[old];
    for (int f = 0; f < 4; ++f) {
        int link = adj[f];
        if (link >= 0) adj[f] = 4 * new_id[link / 4] + link % 4;
    }
    out[id] = tets[old];
    out_links[id] = adj;
}
constexpr int threads = 256;
template<class Kernel, class... Args>
void run(int n, cudaStream_t stream, Kernel kernel, Args... args) {
    if (n <= 0) return;
    kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(n, args...);
    CUDA_CHECK(cudaGetLastError());
}
template<class T = int, class U>
auto as(U* ptr) { return static_cast<typename std::conditional_t<std::is_const_v<U>, const T, T>*>(ptr); }
}

extern "C" void launch_delaunay_vote(const void* membership, const void* priority, int n, void* vote,
                                     cudaStream_t stream) {
    run(n, stream, point_vote, as(membership), as(priority), as(vote));
}
extern "C" void launch_delaunay_split(int n, const void* vote, const void* rank, const void* points,
                                      void* tets, void* links, void* alive, void* member, void* active,
                                      cudaStream_t stream) {
    run(n, stream, subdivide, as(vote), as(rank), as(points), as<Quad>(tets), as<Quad>(links),
        as<uint8_t>(alive), as(member), as<uint8_t>(active));
}
extern "C" void launch_delaunay_relocate_split(int n, const void* vote, const void* rank, int end,
                                               const void* tets, const void* points, void* member, cudaStream_t stream) {
    run(n, stream, move_points, end, as(vote), as(rank), static_cast<const int*>(nullptr),
        as<Quad>(tets), as<Point>(points), as(member));
}
extern "C" void launch_delaunay_flip_detect(int n, const void* active_ids, const void* active, const void* tets,
                                            const void* links, const void* points, void* kind, void* second,
                                            void* third, void* owner, void* retry, cudaStream_t stream) {
    run(n, stream, detect, as(active_ids), as<uint8_t>(active), as<Quad>(tets), as<Quad>(links),
        as<Point>(points), as(kind), as(second), as(third), as(owner), as<uint8_t>(retry));
}
extern "C" void launch_delaunay_flip_decide(int n, const void* active, const void* kind, const void* second,
                                            const void* third, const void* owner, void* exec, void* retry,
                                            cudaStream_t stream) {
    run(n, stream, decide, as(active), as(kind), as(second), as(third), as(owner), as(exec), as<uint8_t>(retry));
}
extern "C" void launch_delaunay_flip_execute(int n, const void* active, const void* exec, const void* second,
                                             const void* third, const void* extra, const void* rank, int end,
                                             const void* points, void* tets, void* links, void* alive,
                                             void* flipped, void* redirect, void* pending, void* replacement,
                                             void* next, cudaStream_t stream) {
    run(n, stream, execute_flip, as(active), as(exec), as(second), as(third), as(extra), as(rank), end,
        as<Point>(points), as<Quad>(tets), as<Quad>(links), as<uint8_t>(alive), as(flipped),
        as<Quad>(redirect), as<uint8_t>(pending), as(replacement), as<uint8_t>(next));
}
extern "C" void launch_delaunay_flip_fixup(int n, const void* replacement, const void* flipped,
                                           const void* redirect, void* links, void* pending, cudaStream_t stream) {
    run(n, stream, reconnect, as(replacement), as(flipped), as<Quad>(redirect), as<Quad>(links), as<uint8_t>(pending));
}
extern "C" void launch_delaunay_relocate_flip(int n, const void* flipped, const void* replacement,
                                              const void* tets, const void* points, void* member, cudaStream_t stream) {
    run(n, stream, move_points, 0, as(flipped), static_cast<const int*>(nullptr), as(replacement),
        as<Quad>(tets), as<Point>(points), as(member));
}
extern "C" void launch_delaunay_compact(int n, const void* alive, const void* new_id, const void* tets,
                                        const void* links, void* out, void* out_links, cudaStream_t stream) {
    run(n, stream, gather, as<uint8_t>(alive), as(new_id), as<Quad>(tets), as<Quad>(links),
        as<Quad>(out), as<Quad>(out_links));
}
