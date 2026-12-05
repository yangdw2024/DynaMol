#pragma once

#include <cuda_runtime.h>
#include <math.h>

namespace compact_float_math {

inline constexpr float minimum_squared_distance = 0x1p-4f;
inline constexpr float maximum_squared_distance = 0x1p4f;

inline bool supports(float core, float below) {
    return core >= minimum_squared_distance && below <= maximum_squared_distance && core < below;
}

__device__ __forceinline__ float reciprocal(float distance2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    float seed;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(seed) : "f"(distance2));
    // Same Newton correction as the normal-range SM 120 __frcp_rn path.
    const float residual = __fmaf_rn(-distance2, seed, 1.0f);
    return __fmaf_rn(seed, residual, seed);
#else
    return __frcp_rn(distance2);
#endif
}

struct Roots {
    float root;
    float inverse_root;
};

__device__ __forceinline__ Roots roots(float distance2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    float seed;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(seed) : "f"(distance2));
    // The generic sqrtf uses this correction and rsqrtf repeats the seed.
    const float initial = __fmul_rn(distance2, seed);
    const float half_seed = __fmul_rn(0.5f, seed);
    const float residual = __fmaf_rn(-initial, initial, distance2);
    return {__fmaf_rn(residual, half_seed, initial), seed};
#else
    return {sqrtf(distance2), rsqrtf(distance2)};
#endif
}

} // namespace compact_float_math
