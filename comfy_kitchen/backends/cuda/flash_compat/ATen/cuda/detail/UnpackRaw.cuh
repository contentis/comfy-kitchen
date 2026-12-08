#pragma once
#include "../CUDAGeneratorImpl.h"
#include <tuple>

namespace at::cuda::philox {
__host__ __device__ __forceinline__ auto unpack(PhiloxCudaState state) {
    return std::tuple<std::uint64_t, std::uint64_t>(state.seed, state.offset);
}
}
