// Warp subgroups own one source particle each. Each lane gathers a different
// target lane of the rectangular tile and contributes through a shuffle tree.
#include <float.h>
#include <limits>
#include "compact_float_math.cuh"

struct alignas(32) PackedPosition {
    float4 high;
    float4 low;
};

struct FastCutoff {
    float below, above, core;

    static FastCutoff build(const double* p) {
        // Bound roundoff in the packed coordinate subtractions, image shift
        // and squared norm. Resolve the resulting cutoff interval in f64.
        double span = p[8];
        for (int k = 0; k < 6; ++k) span += fabs(p[k]);
        // An absolute term covers squared-distance underflow in very small boxes.
        const double band = 32.0 * FLT_EPSILON * span + 8.0 * sqrt(static_cast<double>(FLT_MIN));
        const double lower = fmax(0.0, p[8] - band);
        const double upper = p[8] + band;
        const double core = p[6] + band;
        return {nextafterf(static_cast<float>(lower * lower), 0.0f),
                nextafterf(static_cast<float>(upper * upper), std::numeric_limits<float>::infinity()),
                nextafterf(static_cast<float>(core * core), std::numeric_limits<float>::infinity())};
    }
};

struct FastPotential {
    double cutoff2;
    float sigma2, epsilon4, start, start2, s_a, s_b, s_u;

    FastPotential() = default;
    __host__ __device__ explicit FastPotential(const double* p)
        : cutoff2(p[8] * p[8]), sigma2(static_cast<float>(p[6] * p[6])),
          epsilon4(static_cast<float>(4.0 * p[7])), start(static_cast<float>(p[9])),
          start2(start * start), s_a(static_cast<float>(p[10])),
          s_b(static_cast<float>(p[11])), s_u(static_cast<float>(p[12])) {}
};

enum class PairResult { outside, inside, invalid };

// Reduce the larger operand before subtracting the smaller one. For an
// opposite-face pair the first subtraction is exact by Sterbenz's lemma.
// Pairs outside that interval retain the original f64 evaluation.
template <bool bounded = false>
__device__ __forceinline__ float shifted_delta(
    float ah, float al, float bh, float bl, float2 shift, bool& compensated
) {
    if constexpr (bounded) {
        const float left = shift.x > 0.0f ? ah - shift.x : ah;
        const float right = shift.x < 0.0f ? bh + shift.x : bh;
        return (left - right) + ((al - bl) - shift.y);
    }
    float leading = ah - bh;
    if (shift.x > 0.0f) {
        compensated &= ah >= 0.5f * shift.x && ah <= 2.0f * shift.x;
        leading = (ah - shift.x) - bh;
    } else if (shift.x < 0.0f) {
        compensated &= bh >= -0.5f * shift.x && bh <= -2.0f * shift.x;
        leading = ah - (bh + shift.x);
    }
    return leading + ((al - bl) - shift.y);
}

template <bool sample, bool periodic = false, bool normal_math = false, bool bounded = false>
__device__ __forceinline__ PairResult fast_pair(
    const double* coordinates, const double* p, const FastPotential& lj, FastCutoff cutoff,
    const PackedPosition& a, const PackedPosition& b, const double* shift, unsigned image,
    int id, int other_id, TiledError* error, float (&f)[3], float& u,
    const float2* packed_shifts = nullptr
) {
    static_assert((!normal_math && !bounded) || periodic);
    float d[3];
    bool usable = true;
    if constexpr (periodic) {
        if (image != 13) {
            const float2* s = packed_shifts + 3 * image;
            d[0] = shifted_delta<bounded>(a.high.x, a.low.x, b.high.x, b.low.x, s[0], usable);
            d[1] = shifted_delta<bounded>(a.high.y, a.low.y, b.high.y, b.low.y, s[1], usable);
            d[2] = shifted_delta<bounded>(a.high.z, a.low.z, b.high.z, b.low.z, s[2], usable);
        } else {
            // The orthorhombic device list assigns zero translation to image 13.
            d[0] = (a.high.x - b.high.x) + (a.low.x - b.low.x);
            d[1] = (a.high.y - b.high.y) + (a.low.y - b.low.y);
            d[2] = (a.high.z - b.high.z) + (a.low.z - b.low.z);
        }
    } else {
        d[0] = (a.high.x - b.high.x) + (a.low.x - b.low.x) - static_cast<float>(shift[0]);
        d[1] = (a.high.y - b.high.y) + (a.low.y - b.low.y) - static_cast<float>(shift[1]);
        d[2] = (a.high.z - b.high.z) + (a.low.z - b.low.z) - static_cast<float>(shift[2]);
    }
    const float r2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
    if (usable && (bounded || isfinite(r2)) && r2 > cutoff.above) return PairResult::outside;
    if (!(usable && r2 < cutoff.below && r2 >= cutoff.core) || (!periodic && image != 13)) {
        // Resolve the strict cutoff, repulsive core and unsafe shifts in f64.
        const double* ri = coordinates + 3 * static_cast<size_t>(id);
        const double* rj = coordinates + 3 * static_cast<size_t>(other_id);
        const double exact[3] = {(ri[0] - rj[0]) - shift[0], (ri[1] - rj[1]) - shift[1],
                                 (ri[2] - rj[2]) - shift[2]};
        const double distance2 = norm2(exact);
        if (!isfinite(distance2)) {
            tiled_error(error, 2, id, other_id);
            return PairResult::invalid;
        }
        if (distance2 >= lj.cutoff2) return PairResult::outside;
        if (distance2 == 0.0) {
            tiled_error(error, 1, min(id, other_id), max(id, other_id));
            return PairResult::invalid;
        }
        const float mixed_r2 = static_cast<float>(distance2);
        if (mixed_r2 == 0.0f || !isfinite(mixed_r2)) {
            tiled_error(error, 2, id, other_id);
            return PairResult::invalid;
        }
        const MixedPair pair = MixedInteraction(p).evaluate(distance2, mixed_r2);
        if constexpr (sample) u = pair.energy;
        for (int k = 0; k < 3; ++k) {
            f[k] = pair.compensated
                ? (pair.factor * SplitFloat::from_double(exact[k])).leading
                : pair.factor.leading * static_cast<float>(exact[k]);
        }
    } else {
        const float inverse = normal_math ? compact_float_math::reciprocal(r2)
                                          : __frcp_rn(r2);
        const float s = lj.sigma2 * inverse;
        const float q = s * s * s;
        const float u6 = lj.epsilon4 * q;
        float factor = (6.0f * u6) * (2.0f * q - 1.0f) * inverse;
        if constexpr (sample) u = u6 * (q - 1.0f) - lj.s_u;
        if (r2 > lj.start2) {
            if constexpr (normal_math) {
                const auto roots = compact_float_math::roots(r2);
                const float x = roots.root - lj.start;
                factor += x * x * (lj.s_a + x * lj.s_b) * roots.inverse_root;
                if constexpr (sample) u -= x * x * x * (lj.s_a / 3.0f + x * lj.s_b / 4.0f);
            } else {
                const float x = sqrtf(r2) - lj.start;
                factor += x * x * (lj.s_a + x * lj.s_b) * rsqrtf(r2);
                if constexpr (sample) u -= x * x * x * (lj.s_a / 3.0f + x * lj.s_b / 4.0f);
            }
        }
        for (int k = 0; k < 3; ++k) f[k] = factor * d[k];
    }
    if (!(fabsf(f[0]) <= guard && fabsf(f[1]) <= guard && fabsf(f[2]) <= guard)) {
        tiled_error(error, 4, min(id, other_id), max(id, other_id));
        return PairResult::invalid;
    }
    return PairResult::inside;
}

__global__ void pack_fast_positions(const double* position, const int* ids, unsigned slots,
                                    PackedPosition* packed, TiledError* error,
                                    const unsigned* rebuild) {
    if (!resident_ready(error, rebuild)) return;
    const unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= slots) return;
    const int id = ids[slot];
    if (id < 0) {
        packed[slot] = {make_float4(0.0f, 0.0f, 0.0f, __int_as_float(-1)), make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
        return;
    }
    const double* p = position + 3 * static_cast<size_t>(id);
    const float x = static_cast<float>(p[0]);
    const float y = static_cast<float>(p[1]);
    const float z = static_cast<float>(p[2]);
    if (!(isfinite(x) && isfinite(y) && isfinite(z))) {
        tiled_error(error, 2, id, id);
        return;
    }
    packed[slot] = {make_float4(x, y, z, __int_as_float(id)),
                    make_float4(static_cast<float>(p[0] - x), static_cast<float>(p[1] - y),
                                static_cast<float>(p[2] - z), 0.0f)};
}

__device__ double skin_distance2(const double* position, int a, int b, const double* shift) {
    const double* ri = position + 3 * static_cast<size_t>(a);
    const double* rj = position + 3 * static_cast<size_t>(b);
    const double d[3] = {(ri[0] - rj[0]) - shift[0], (ri[1] - rj[1]) - shift[1],
                         (ri[2] - rj[2]) - shift[2]};
    return norm2(d);
}

template <unsigned source_width, unsigned target_width, bool half = false>
__device__ bool in_skin(const double* position, const int* ids, unsigned source,
                        unsigned target, unsigned pair, const double* shift, double radius2) {
    if (pair >= source_width * target_width) return false;
    if constexpr (half) {
        if (source == target && pair / target_width >= pair % target_width) return false;
    }
    const int a = ids[source * source_width + pair / target_width];
    const int b = ids[target * target_width + pair % target_width];
    return a >= 0 && b >= 0 && a != b && skin_distance2(position, a, b, shift) <= radius2;
}

template <unsigned source_width, unsigned target_width, bool half = false>
__global__ void prune_fast_tiles(const double* position, const int* ids, NeighborRange* ranges,
                                 Neighbor* neighbors, unsigned long long* masks, const double* shifts,
                                 unsigned first, unsigned end, double radius2) {
    const unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned source = first + thread / 32;
    if (source >= end) return;
    const unsigned lane = threadIdx.x % 32;
    const NeighborRange range = ranges[source];
    unsigned next = range.first;
    // Each warp compacts exclusively within its source range. No write
    // can touch the unread suffix of that range or any other source's list.
    for (unsigned entry = range.first; entry < range.end; ++entry) {
        const Neighbor neighbor = neighbors[entry];
        // Even rejected tiles reach the ballot before compaction can overwrite
        // their old entries. Every lane must see one decision per iteration.
        const bool owned = !half || neighbor.cluster >= source;
        const double* shift = shifts + 3 * neighbor.image;
        const bool lower = owned && in_skin<source_width, target_width, half>(
            position, ids, source, neighbor.cluster, lane, shift, radius2);
        unsigned long long mask = __ballot_sync(0xffffffffu, lower);
        if constexpr (source_width * target_width == 64) {
            const bool upper = owned && in_skin<source_width, target_width, half>(
                position, ids, source, neighbor.cluster, lane + 32, shift, radius2);
            mask |= static_cast<unsigned long long>(__ballot_sync(0xffffffffu, upper)) << 32;
        }
        if (mask == 0) continue;
        if (lane == 0) {
            neighbors[next] = neighbor;
            masks[next] = mask;
        }
        ++next;
    }
    if (lane == 0) ranges[source].end = next;
}

template <unsigned source_width, unsigned target_width, bool sample>
__global__ void fast_tiles(const double* coordinates, const PackedPosition* packed,
                           const int* ids, const NeighborRange* ranges, const Neighbor* neighbors,
                           const unsigned long long* masks, const double* shifts, const double* p, FastCutoff cutoff,
                           unsigned first, unsigned end, double* output, TiledError* error,
                           const unsigned* rebuild) {
    if (!resident_ready(error, rebuild)) return;
    const size_t work = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t slot = first + work / target_width;
    const unsigned lane = threadIdx.x % target_width;
    const int id = slot < end ? ids[slot] : -1;
    float accum[4] = {};
    if (id >= 0) {
        const PackedPosition a = packed[slot];
        const NeighborRange range = ranges[slot / source_width];
        const auto bit = 1ull << ((slot % source_width) * target_width + lane);
        const FastPotential lj(p);
        for (unsigned entry = range.first; entry < range.end; ++entry) {
            if ((masks[entry] & bit) == 0) continue;
            const Neighbor neighbor = neighbors[entry];
            const unsigned target = neighbor.cluster * target_width + lane;
            const int other_id = ids[target];
            if (other_id < 0 || id == other_id) continue;
            float f[3];
            float u;
            const PairResult result = fast_pair<sample>(coordinates, p, lj, cutoff, a, packed[target],
                shifts + 3 * neighbor.image, neighbor.image, id, other_id, error, f, u);
            if (result == PairResult::invalid) break;
            if (result == PairResult::outside) continue;
            if constexpr (sample) accum[0] += 0.5f * u;
            for (int k = 0; k < 3; ++k) accum[1 + k] += f[k];
        }
    }
    for (unsigned offset = target_width / 2; offset > 0; offset /= 2) {
        if constexpr (sample) accum[0] += __shfl_down_sync(0xffffffffu, accum[0], offset, target_width);
        for (int k = 1; k < 4; ++k) accum[k] += __shfl_down_sync(0xffffffffu, accum[k], offset, target_width);
    }
    if (lane == 0 && slot < end) {
        if (!isfinite(accum[0])) { tiled_error(error, 2, id, id); return; }
        for (int k = 1; k < 4; ++k) {
            if (!(fabsf(accum[k]) < 2147483648.0f)) {
                tiled_error(error, 8, id, id);
                return;
            }
        }
        double* row = output + 4 * static_cast<size_t>(slot);
        for (int k = 0; k < 4; ++k) row[k] = accum[k];
    }
}
