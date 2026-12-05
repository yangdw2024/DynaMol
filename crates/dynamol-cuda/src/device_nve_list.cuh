#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

struct NveGrid {
    unsigned x, y, z;

    __host__ __device__ unsigned size() const { return x * y * z; }
    __device__ unsigned key(int i, int j, int k) const { return (i * y + j) * z + k; }
    __device__ int3 cell(unsigned bin) const {
        return make_int3(bin / (y*z), (bin / z) % y, bin % z);
    }
};

struct NveBoxBounds {
    float low[3], high[3];
};

struct alignas(16) SkinPosition {
    float x, y, z;
    int atom;
};

struct SkinBand {
    float inside, outside;

    static SkinBand build(double radius2, const double* corner) {
        const double radius = sqrt(radius2);
        const double scale = radius + fabs(corner[0]) + fabs(corner[1]) + fabs(corner[2]);
        if (!(scale > 0.0 && scale < sqrt(static_cast<double>(FLT_MAX)) / 8.0)) {
            return {0.0f, std::numeric_limits<float>::infinity()};
        }
        // Wrapped coordinates and image shifts are bounded by the box.
        // Cover FP32 conversion, two subtractions, the squared norm and the
        // much smaller f64 error. The absolute term also covers underflow.
        const double band = 32.0 * FLT_EPSILON * scale + 8.0 * sqrt(static_cast<double>(FLT_MIN));
        const double low = fmax(0.0, radius - band);
        const double high = radius + band;
        return {nextafterf(static_cast<float>(low * low), 0.0f),
                nextafterf(static_cast<float>(high * high), std::numeric_limits<float>::infinity())};
    }
};

struct InnerSkin {
    double radius2 = 0.0;
    double travel_limit2 = 0.0;
    SkinBand band{};

    static InnerSkin build(const double* parameters, double outer_limit2) {
        const double cutoff = parameters[8];
        const double scale = std::max({parameters[0], parameters[1], parameters[2], cutoff});
        const double pad = 64.0 * DBL_EPSILON * scale;
        const double half_skin = sqrt(outer_limit2) / 3.0;
        const double limit = half_skin - pad;
        const double padded_radius = cutoff + 2.0 * half_skin + pad;
        const double squared = padded_radius * padded_radius;
        if (!(limit > 0.0 && isfinite(squared))) return {};
        return {squared, limit * limit, SkinBand::build(squared, parameters)};
    }
};

__global__ void key_nve_particles(const double* positions, const double* parameters,
                                  unsigned atoms, NveGrid grid, unsigned long long* keys,
                                  int* values, TiledError* error) {
    const unsigned atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= atoms) return;
    const double* r = positions + 3 * static_cast<size_t>(atom);
    const unsigned bins[3] = {grid.x, grid.y, grid.z};
    int address[3];
    unsigned morton = 0;
    for (unsigned k = 0; k < 3; ++k) {
        double fraction = r[k] / parameters[k];
        if (!(fraction >= -64.0 * DBL_EPSILON && fraction <= 1.0 + 64.0 * DBL_EPSILON)) {
            tiled_error(error, 2, atom, atom);
            fraction = 0.0; // A safe key for this rejected state.
        }
        const double scaled = fraction * bins[k];
        const int bin = max(0, min(static_cast<int>(bins[k]) - 1, static_cast<int>(floor(scaled))));
        address[k] = bin;
        const unsigned subcell = max(0, min(7, static_cast<int>(8.0 * (scaled - bin))));
        for (unsigned bit = 0; bit < 3; ++bit) morton |= ((subcell >> bit) & 1u) << (3 * bit + k);
    }
    keys[atom] = (static_cast<unsigned long long>(grid.key(address[0], address[1], address[2])) << 9) | morton;
    values[atom] = atom;
}

__global__ void locate_nve_bins(const unsigned long long* keys, unsigned atoms, NeighborRange* bins) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= atoms) return;
    const unsigned cell = keys[i] >> 9;
    if (i == 0 || keys[i - 1] >> 9 != cell) bins[cell].first = i;
    if (i + 1 == atoms || keys[i + 1] >> 9 != cell) bins[cell].end = i + 1;
}

__global__ void size_nve_bins(const NeighborRange* bins, unsigned count, unsigned* sizes) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > count) return;
    sizes[i] = i < count ? (bins[i].end - bins[i].first + half_width - 1) / half_width : 0;
}

__global__ void cluster_nve_bins(const double* positions, const int* sorted, const NeighborRange* bins,
                                 const unsigned* offsets, int* ids, SkinPosition* skin_positions,
                                 unsigned* cells, NveBoxBounds* bounds) {
    const unsigned bin = blockIdx.x;
    const NeighborRange span = bins[bin];
    const unsigned first = offsets[bin];
    const unsigned count = offsets[bin + 1] - first;
    for (unsigned cluster = threadIdx.x; cluster < count; cluster += blockDim.x) {
        const unsigned output = first + cluster;
        NveBoxBounds box{};
        for (unsigned member = 0; member < half_width; ++member) {
            const unsigned index = span.first + cluster * half_width + member;
            const int atom = index < span.end ? sorted[index] : -1;
            const unsigned slot = half_width * output + member;
            ids[slot] = atom;
            skin_positions[slot] = {0.0f, 0.0f, 0.0f, atom};
            if (atom < 0) continue;
            const double* r = positions + 3 * static_cast<size_t>(atom);
            const float packed[3] = {static_cast<float>(r[0]), static_cast<float>(r[1]), static_cast<float>(r[2])};
            skin_positions[slot] = {packed[0], packed[1], packed[2], atom};
            for (unsigned k = 0; k < 3; ++k) {
                box.low[k] = member == 0 ? packed[k] : fminf(box.low[k], packed[k]);
                box.high[k] = member == 0 ? packed[k] : fmaxf(box.high[k], packed[k]);
            }
        }
        cells[output] = bin;
        bounds[output] = box;
    }
}

__device__ unsigned nve_wrap_bin(int& index, unsigned count) {
    if (index < 0) {
        index += count;
        return 0;
    }
    if (static_cast<unsigned>(index) == count) {
        index = 0;
        return 2;
    }
    return 1;
}

template <bool half>
__device__ NeighborRange nve_adjacent(NveGrid grid, int3 cell, unsigned& offset, const unsigned* offsets,
                                      unsigned source, unsigned& image) {
    int i = cell.x + static_cast<int>(offset / 9) - 1;
    int j = cell.y + static_cast<int>((offset / 3) % 3) - 1;
    int k = cell.z + static_cast<int>(offset % 3) - 1;
    const unsigned x = nve_wrap_bin(i, grid.x);
    const unsigned y = nve_wrap_bin(j, grid.y);
    const unsigned z = nve_wrap_bin(k, grid.z);
    image = (x * 3 + y) * 3 + z;
    const unsigned bin = grid.key(i, j, k);
    // Neighbor bins along z have consecutive keys and a common image
    // until either the z coordinate wraps or the x/y offset changes.
    const unsigned span = min(3u - offset % 3u, grid.z - static_cast<unsigned>(k));
    offset += span;
    const unsigned end = offsets[bin + span];
    const unsigned first = offsets[bin];
    if constexpr (half) return {min(max(source, first), end), end};
    return {first, end};
}

template <bool half>
__global__ void reserve_nve_tiles(NveGrid grid, const unsigned* cells, const unsigned* offsets,
                                  unsigned clusters, unsigned long long* sizes, unsigned* maximum) {
    const unsigned source = blockIdx.x * blockDim.x + threadIdx.x;
    if (source > clusters) return;
    if (source == clusters) {
        sizes[source] = 0;
        return;
    }
    const int3 cell = grid.cell(cells[source]);
    unsigned size = 0;
    for (unsigned offset = 0; offset < 27;) {
        unsigned image;
        const NeighborRange allowed = nve_adjacent<half>(grid, cell, offset, offsets, source, image);
        size += allowed.end - allowed.first;
    }
    sizes[source] = size;
    atomicMax(maximum, size);
}

__device__ float nve_box_distance2(const NveBoxBounds& a, const NveBoxBounds& b, float3 image) {
    const float shift[3] = {image.x, image.y, image.z};
    float d[3];
    // The rounded pair subtraction is monotone between these two extremes.
    // Bound the same f32 squared distance used by the buffered pair filter.
    for (unsigned k = 0; k < 3; ++k) {
        const float lo = (a.low[k] - b.high[k]) - shift[k];
        const float hi = (a.high[k] - b.low[k]) - shift[k];
        d[k] = fmaxf(0.0f, fmaxf(lo, -hi));
    }
    return __fmaf_rn(d[0], d[0], __fmaf_rn(d[1], d[1], d[2] * d[2]));
}

__device__ unsigned nve_box_candidates(const NveBoxBounds& box, const NveBoxBounds* targets,
                                        float3 shift, float outside, unsigned lane, unsigned count) {
    const bool live = lane < count && !(nve_box_distance2(box, targets[lane], shift) > outside);
    return __ballot_sync(0xffffffffu, live);
}

__global__ void bound_nve_tile_storage(NveGrid grid, const unsigned* cells, const unsigned* bins,
                                       const NveBoxBounds* bounds, const double* shifts, float outside,
                                       unsigned first, unsigned end, unsigned long long* sizes) {
    const unsigned source = first + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (source >= end) return;
    const unsigned lane = threadIdx.x % 32;
    const int3 cell = grid.cell(cells[source]);
    const NveBoxBounds box = bounds[source];
    unsigned size = 0;
    for (unsigned offset = 0; offset < 27;) {
        unsigned image;
        const NeighborRange allowed = nve_adjacent<false>(grid, cell, offset, bins, source, image);
        const double* shift = shifts + 3 * image;
        const float3 shift32 = make_float3(static_cast<float>(shift[0]), static_cast<float>(shift[1]),
                                           static_cast<float>(shift[2]));
        for (unsigned target = allowed.first; target < allowed.end; target += 32) {
            const unsigned count = min(32u, allowed.end - target);
            size += __popc(nve_box_candidates(box, bounds + target, shift32, outside, lane, count));
        }
    }
    // A surviving box can emit at most one tile, and the fill uses the same predicate.
    if (lane == 0) sizes[source] = size;
}

template <bool inner>
__device__ unsigned select_skin_pair(const SkinPosition& a, const SkinPosition& b,
                                     const double* positions, const double* shift, float3 shift32,
                                     double radius2, SkinBand band, InnerSkin skin) {
    if (a.atom < 0 || b.atom < 0 || a.atom == b.atom) return 0;
    const float x = (a.x - b.x) - shift32.x;
    const float y = (a.y - b.y) - shift32.y;
    const float z = (a.z - b.z) - shift32.z;
    const float approx2 = __fmaf_rn(x, x, __fmaf_rn(y, y, z * z));
    const bool outside = approx2 > band.outside;
    if constexpr (inner) {
        const bool inside_inner = approx2 < skin.band.inside;
        const bool inside_shell = (approx2 > skin.band.outside) & (approx2 < band.inside);
        // Keep the interval decisions in predicates so the three common
        // outcomes reconverge before neighboring lanes form tile masks.
        if (outside | inside_inner | inside_shell) {
            return outside ? 0u : (inside_inner ? 2u : 1u);
        }
    } else {
        if (outside) return 0;
        if (approx2 < band.inside) return 1;
    }
    const double exact = skin_distance2(positions, a.atom, b.atom, shift);
    if (!(exact <= radius2)) return 0;
    if constexpr (inner) {
        if (exact <= skin.radius2) return 2;
    }
    return 1;
}

template <bool half, bool inner = false>
__global__ void fill_nve_tiles(const double* positions, const SkinPosition* skin_positions, NveGrid grid,
                               const unsigned* cells, const unsigned* bins, const NveBoxBounds* bounds,
                               const unsigned long long* offsets, const double* shifts, double radius2,
                               SkinBand band, InnerSkin skin, unsigned first, unsigned end, NeighborRange* ranges,
                               Neighbor* neighbors, unsigned long long* masks, unsigned long long* inner_masks) {
    const unsigned source = first + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (source >= end) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned j = lane % half_width;
    const unsigned i = lane / half_width;
    const SkinPosition lower_source = skin_positions[half_width * source + i];
    const SkinPosition upper_source = skin_positions[half_width * source + i + half_width / 2];
    const int3 cell = grid.cell(cells[source]);
    const NveBoxBounds box = bounds[source];
    const unsigned begin = static_cast<unsigned>(offsets[source]);
    unsigned next = begin;
    for (unsigned offset = 0; offset < 27;) {
        unsigned image;
        const NeighborRange allowed = nve_adjacent<half>(grid, cell, offset, bins, source, image);
        const double* shift = shifts + 3 * image;
        const float3 shift32 = make_float3(static_cast<float>(shift[0]), static_cast<float>(shift[1]),
                                           static_cast<float>(shift[2]));
        for (unsigned first_target = allowed.first; first_target < allowed.end;) {
            const unsigned candidates = min(32u, allowed.end - first_target);
            unsigned accepted = nve_box_candidates(box, bounds + first_target, shift32, band.outside, lane, candidates);
            // Iterate the surviving bits in the original target order.
            while (accepted != 0) {
                const unsigned target = first_target + (__ffs(accepted) - 1);
                accepted &= accepted - 1;
                const SkinPosition target_position = skin_positions[half_width * target + j];
                const unsigned lower = !half || source != target || i < j ?
                    select_skin_pair<inner>(lower_source, target_position, positions, shift, shift32, radius2, band, skin) : 0;
                const unsigned upper = !half || source != target || i + half_width / 2 < j ?
                    select_skin_pair<inner>(upper_source, target_position, positions, shift, shift32, radius2, band, skin) : 0;
                const auto mask = static_cast<unsigned long long>(__ballot_sync(0xffffffffu, lower != 0)) |
                                  (static_cast<unsigned long long>(__ballot_sync(0xffffffffu, upper != 0)) << 32);
                if (mask == 0) continue;
                if constexpr (inner) {
                    const auto prefix = static_cast<unsigned long long>(__ballot_sync(0xffffffffu, lower == 2)) |
                                        (static_cast<unsigned long long>(__ballot_sync(0xffffffffu, upper == 2)) << 32);
                    if (lane == 0) inner_masks[next] = prefix;
                }
                if (lane == 0) {
                    neighbors[next] = {target, image};
                    masks[next] = mask;
                }
                ++next;
            }
            first_target += candidates;
        }
    }
    if (lane == 0) ranges[source] = {begin, next};
}

struct DeviceNveList {
    DeviceBuffer<unsigned long long> key, sorted_key, tile_sizes, tile_offsets;
    DeviceBuffer<int> atom, sorted_atom;
    DeviceBuffer<NeighborRange> bin_ranges;
    DeviceBuffer<unsigned> bin_sizes, bin_offsets, cells, maximum;
    DeviceBuffer<NveBoxBounds> bounds;
    DeviceBuffer<SkinPosition> skin_positions;
    DeviceBuffer<unsigned char> workspace;

    template <typename T>
    cudaError_t scan(const T* source, T* dest, unsigned count, cudaStream_t stream) {
        size_t bytes = 0;
        auto status = cub::DeviceScan::ExclusiveSum(nullptr, bytes, source, dest, count, stream);
        if (status == cudaSuccess) status = workspace.allocate(bytes);
        if (status == cudaSuccess) status = cub::DeviceScan::ExclusiveSum(workspace.data, bytes, source, dest, count, stream);
        return status;
    }

    cudaError_t sort(unsigned count, unsigned bins, cudaStream_t stream) {
        // Keys consist of a bin index followed by nine Morton bits.
        // Ignoring the high zero bits preserves the stable full-key order.
        unsigned end_bit = 9;
        for (unsigned highest = bins - 1; highest != 0; highest >>= 1) ++end_bit;
        size_t bytes = 0;
        auto status = cub::DeviceRadixSort::SortPairs(nullptr, bytes, key.data, sorted_key.data,
            atom.data, sorted_atom.data, count, 0, end_bit, stream);
        if (status == cudaSuccess) status = workspace.allocate(bytes);
        if (status == cudaSuccess) status = cub::DeviceRadixSort::SortPairs(workspace.data, bytes, key.data, sorted_key.data,
            atom.data, sorted_atom.data, count, 0, end_bit, stream);
        return status;
    }
};
