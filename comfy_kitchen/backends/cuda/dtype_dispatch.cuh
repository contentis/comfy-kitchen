// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace comfy {
enum : int {
    DTYPE_CODE_FLOAT32 = 0,
    DTYPE_CODE_FLOAT16 = 1,
    DTYPE_CODE_BFLOAT16 = 2,
    DTYPE_CODE_FLOAT8_E4M3FN = 5,
    DTYPE_CODE_FLOAT8_E5M2 = 6,
};

template<class T> struct DTypeIdentity { using type = T; };
template<int Code> struct DTypeMap;
template<> struct DTypeMap<0> : DTypeIdentity<float> {};
template<> struct DTypeMap<1> : DTypeIdentity<half> {};
template<> struct DTypeMap<2> : DTypeIdentity<nv_bfloat16> {};

template<int Code> struct FP8DTypeMap;
template<> struct FP8DTypeMap<5> : DTypeIdentity<__nv_fp8_e4m3> {};
template<> struct FP8DTypeMap<6> : DTypeIdentity<__nv_fp8_e5m2> {};

inline cudaDataType_t dtype_code_to_cuda_type(int code) {
    constexpr cudaDataType_t types[]{CUDA_R_32F, CUDA_R_16F, CUDA_R_16BF};
    if (unsigned(code) < 3)
        return types[code];
    throw std::runtime_error("Unsupported dtype code for CUDA type: " + std::to_string(code));
}

template<template<int> class Map, int First, int... Rest, class F>
decltype(auto) dispatch_type(int code, const char* error, F&& invoke) {
    if (code == First)
        return invoke(std::integral_constant<int, First>{});
    if constexpr (sizeof...(Rest))
        return dispatch_type<Map, Rest...>(code, error, std::forward<F>(invoke));
    else
        throw std::runtime_error(error + std::to_string(code));
}
}

#define COMFY_DTYPE_CASES(map, codes, code, error, name, ...) \
    ::comfy::dispatch_type<::comfy::map, COMFY_DTYPE_EXPAND codes>(code, error, [&](auto tag) { \
        using name = typename ::comfy::map<decltype(tag)::value>::type; \
        return __VA_ARGS__(); \
    })
#define COMFY_DTYPE_EXPAND(...) __VA_ARGS__
#define DISPATCH_INPUT_DTYPE(code, name, ...) \
    COMFY_DTYPE_CASES(DTypeMap, (0,1,2), code, "Unsupported input dtype code: ", name, __VA_ARGS__)
#define DISPATCH_FP_DTYPE(code, name, ...) \
    COMFY_DTYPE_CASES(DTypeMap, (0,1,2), code, "Unsupported dtype code (only FP32/FP16/BF16 supported): ", name, __VA_ARGS__)
#define DISPATCH_HALF_DTYPE(code, name, ...) \
    COMFY_DTYPE_CASES(DTypeMap, (1,2), code, "Unsupported dtype code (only FP16/BF16 supported): ", name, __VA_ARGS__)
#define DISPATCH_FP8_OUTPUT_DTYPE(code, name, ...) \
    COMFY_DTYPE_CASES(FP8DTypeMap, (5,6), code, "Unsupported FP8 output dtype code: ", name, __VA_ARGS__)
#define DISPATCH_INPUT_FP8_OUTPUT_DTYPES(in, out, I, O, ...) \
    DISPATCH_INPUT_DTYPE(in, I, [&] { return DISPATCH_FP8_OUTPUT_DTYPE(out, O, __VA_ARGS__); })
#define DISPATCH_FP8_INPUT_HALF_OUTPUT_DTYPES(in, out, I, O, ...) \
    DISPATCH_FP8_OUTPUT_DTYPE(in, I, [&] { return DISPATCH_HALF_DTYPE(out, O, __VA_ARGS__); })
#define DISPATCH_FP8_INPUT_FP_OUTPUT_DTYPES(in, out, I, O, ...) \
    DISPATCH_FP8_OUTPUT_DTYPE(in, I, [&] { return DISPATCH_FP_DTYPE(out, O, __VA_ARGS__); })
#define DISPATCH_HALF_INPUT_FP_FREQS_DTYPES(in, out, I, O, ...) \
    DISPATCH_HALF_DTYPE(in, I, [&] { return DISPATCH_FP_DTYPE(out, O, __VA_ARGS__); })
#define DISPATCH_BOOL(condition, flag, ...) \
    ([&] { \
        auto invoke = [&](auto value) { \
            constexpr bool flag = decltype(value)::value; \
            return __VA_ARGS__(); \
        }; \
        return (condition) ? invoke(std::true_type{}) : invoke(std::false_type{}); \
    }())
