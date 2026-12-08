// SPDX-License-Identifier: Apache-2.0
#include "float_utils.cuh"

namespace {
struct Shape { int m,n,k,g; };
template<class T>
struct Operands {
    const T *x, *scales, *zeros;
    const uint8_t* w;
    T* y;
    Shape d;

    __device__ float decode(uint8_t packed, int shift, float scale, float zero) const {
        return (int((packed >> shift) & 15) - 8) * scale + zero;
    }
};

template<class T>
__global__ void direct(Operands<T> a) {
    int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    auto d = a.d;
    if (col >= d.n) return;
    float sum = 0;
    for (int first = 0; first + d.g <= d.k; first += d.g) {
        int i = first / d.g * d.n + col;
        float scale = float(a.scales[i]), zero = float(a.zeros[i]);
        for (int j = first; j < first+d.g; j += 2) {
            uint8_t bits = a.w[(int64_t(col)*d.k+j)/2];
            sum += float(a.x[int64_t(row)*d.k+j]) * a.decode(bits,0,scale,zero);
            sum += float(a.x[int64_t(row)*d.k+j+1]) * a.decode(bits,4,scale,zero);
        }
    }
    a.y[int64_t(row)*d.n+col] = comfy::from_float<T>(sum);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
template<class T>
__device__ void mma(float* c, uint32_t* a, uint32_t b0, uint32_t b1) {
#define AWQ_MMA(type) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." type "." type ".f32 " \
    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) \
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1))
    if constexpr (std::is_same_v<T,half>) { AWQ_MMA("f16"); }
    else { AWQ_MMA("bf16"); }
#undef AWQ_MMA
}

__device__ void tile_load(uint32_t* reg, const void* address) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
        : "r"(uint32_t(__cvta_generic_to_shared(address))));
}
#endif

template<class T>
__global__ void tiled(Operands<T> a) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    constexpr int stride = 72;
    __shared__ __align__(16) T x[16][stride], w[128][stride];
    unsigned t = threadIdx.x, lane = t % 32, warp_col = (t / 32) * 32;
    int base_n = blockIdx.x * 128, base_m = blockIdx.y * 16;
    int n = base_n + t, m = base_m + t/8;
    auto d = a.d;
    float sums[4][4]{};
    for (int first = 0; first < d.k; first += 64) {
        int idx = first / 64 * d.n + n;
        float scale = n < d.n ? float(a.scales[idx]) : 0, zero = n < d.n ? float(a.zeros[idx]) : 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint8_t bits = n < d.n ? a.w[(int64_t(n)*d.k + first)/2+j] : 0;
            w[t][2*j] = comfy::from_float<T>(a.decode(bits,0,scale,zero));
            w[t][2*j+1] = comfy::from_float<T>(a.decode(bits,4,scale,zero));
        }
        int col = t % 8 * 8;
        auto dest = reinterpret_cast<uint4*>(&x[t/8][col]);
        *dest = m < d.m ? *reinterpret_cast<const uint4*>(a.x+int64_t(m)*d.k+first+col)
                        : make_uint4(0,0,0,0);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 64; k += 16) {
            uint32_t av[4];
            int pos = k + (lane/16)*8;
            tile_load(av, &x[lane%16][pos]);
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                uint32_t bv[4];
                tile_load(bv, &w[warp_col+pair*16+lane%16][pos]);
                mma<T>(sums[2*pair], av, bv[0], bv[2]);
                mma<T>(sums[2*pair+1], av, bv[1], bv[3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int row = base_m + lane/4 + e/2*8;
            int col = base_n + warp_col + 8*tile + 2*(lane%4) + e%2;
            if (row < d.m && col < d.n)
                a.y[int64_t(row)*d.n+col] = comfy::from_float<T>(sums[tile][e]);
        }
    }
#endif
}

template<class T>
void launch(const void* x, const void* w, const void* scale, const void* zero, void* out,
            Shape d, bool tensor_cores, cudaStream_t stream) {
    Operands<T> a{static_cast<const T*>(x), static_cast<const T*>(scale), static_cast<const T*>(zero),
                  static_cast<const uint8_t*>(w), static_cast<T*>(out), d};
    int columns = (int64_t(d.n) + 127) / 128;
    if (tensor_cores)
        tiled<<<dim3(columns, (int64_t(d.m)+15)/16), 128, 0, stream>>>(a);
    else
        direct<<<dim3(columns, d.m), 128, 0, stream>>>(a);
}
}

extern "C" void launch_awq_w4a16_kernel(const void* x, const void* w, const void* scales,
    const void* zeros, void* out, int m, int n, int k, int g, int dtype, cudaStream_t stream) {
    int device = 0, major = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    bool tiled = major >= 8 && m > 8 && g == 64 && k % 64 == 0;
    Shape d{m,n,k,g};
    if (dtype == 1) launch<half>(x,w,scales,zeros,out,d,tiled,stream);
    if (dtype == 2) launch<nv_bfloat16>(x,w,scales,zeros,out,d,tiled,stream);
}
