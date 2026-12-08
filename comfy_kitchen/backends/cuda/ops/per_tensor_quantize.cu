// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "dtype_dispatch.cuh"
#include "float_utils.cuh"

namespace {
constexpr int threads = 128;

template<class T, int N> struct alignas(sizeof(T)*N) Pack { T x[N]; };

template<bool Quantize, bool Vector, class I, class O>
__global__ void convert(const I* src, O* dst, const float* scale, int64_t n) {
    constexpr int width = Quantize ? 16 : 8;
    int64_t start = (int64_t(blockIdx.x)*blockDim.x + threadIdx.x)*width;
    if (start >= n) return;
    Pack<O, width> result;
    constexpr int load = 16/sizeof(I) < width ? 16/sizeof(I) : width;
    float s = *scale;
    for (int i = 0; i < width; i += load) {
        Pack<I, load> input;
        if constexpr (Vector) input = *reinterpret_cast<const Pack<I, load>*>(src+start+i);
#pragma unroll
        for (int j = 0; j < load; ++j) {
            if (!Vector && start+i+j >= n) break;
            float v = float(Vector ? input.x[j] : src[start+i+j]);
            if constexpr (Quantize) {
                constexpr float limit = comfy::FP8LimitsTrait<O>::max;
                v = fminf(limit, fmaxf(-limit, v/s));
            } else v *= s;
            result.x[i+j] = O(v);
        }
    }
    if constexpr (Vector) {
        constexpr int store = 16/sizeof(O);
#pragma unroll
        for (int i = 0; i < width; i += store)
            *reinterpret_cast<Pack<O, store>*>(dst+start+i) =
                *reinterpret_cast<Pack<O, store>*>(result.x+i);
    } else {
        for (int i = 0; i < width && start+i < n; ++i) dst[start+i] = result.x[i];
    }
}

template<class I, class O>
__global__ void stochastic(uint8_t* bytes, const I* input, int64_t n) {
    int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n) return;
    constexpr bool e4 = std::is_same_v<O, __nv_fp8_e4m3>;
    constexpr int bias = e4 ? 7 : 15, mantissa = e4 ? 3 : 2;
    constexpr float limit = comfy::FP8LimitsTrait<O>::max;
    float x = float(half(float(input[i]))), magnitude = fabsf(x);
    float exponent = fminf(e4 ? 15 : 31, fmaxf(0, floorf(log2f(magnitude))+bias));
    float spacing = exp2f(fmaxf(exponent, 1)-bias-mantissa);
    float base = exponent ? exp2f(exponent-bias) : 0;
    float level = base + spacing*floorf((magnitude-base)/spacing + bytes[i]*(1.f/256));
    float sign = x < 0 ? -1 : (x > 0 ? 1 : 0);
    bytes[i] = O(fminf(limit, fmaxf(-limit, sign*level))).__x;
}

void check_launch() {
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA kernel launch failed: ") + cudaGetErrorString(status));
}

template<bool Q, class I, class O>
void launch(const void* src, void* dst, const void* scale, int64_t n, cudaStream_t stream) {
    constexpr int width = Q ? 16 : 8;
    auto run = [&](auto flag) {
        convert<Q, decltype(flag)::value, I, O><<<(n+threads*width-1)/(threads*width), threads, 0, stream>>>(
            static_cast<const I*>(src), static_cast<O*>(dst), static_cast<const float*>(scale), n);
    };
    constexpr int input_align = width*sizeof(I) < 16 ? width*sizeof(I) : 16;
    if (n%width == 0 && comfy::optimized::aligned_to(src,input_align) &&
        comfy::optimized::aligned_to(dst,16)) run(std::true_type{});
    else run(std::false_type{});
    check_launch();
}
}

extern "C" void launch_quantize_fp8_kernel(const void* input, void* output, const void* scale,
    int64_t n, int input_code, int output_code, cudaStream_t stream) {
    if (!n) return;
    DISPATCH_INPUT_FP8_OUTPUT_DTYPES(input_code, output_code, I, O, [&] {
        launch<true,I,O>(input,output,scale,n,stream);
    });
}

extern "C" void launch_dequantize_fp8_kernel(const void* input, void* output, const void* scale,
    int64_t n, int input_code, int output_code, cudaStream_t stream) {
    if (!n) return;
    DISPATCH_FP8_INPUT_FP_OUTPUT_DTYPES(input_code, output_code, I, O, [&] {
        launch<false,I,O>(input,output,scale,n,stream);
    });
}

extern "C" void launch_stochastic_round_fp8_kernel(void* bytes, const void* input, int64_t n,
    int rng_code, int input_code, int output_code, cudaStream_t stream) {
    if (!n) return;
    if (rng_code != 3) throw std::runtime_error("stochastic_round_fp8 requires uint8 RNG storage");
    DISPATCH_INPUT_FP8_OUTPUT_DTYPES(input_code, output_code, I, O, [&] {
        stochastic<I,O><<<(n+threads-1)/threads,threads,0,stream>>>(
            static_cast<uint8_t*>(bytes),static_cast<const I*>(input),n);
    });
    check_launch();
}
