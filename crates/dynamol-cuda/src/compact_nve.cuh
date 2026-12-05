// Two 16-lane groups process independent source rows in each warp.
static constexpr unsigned compact_force_width = 16;
static constexpr unsigned compact_image_bits = 5;
static constexpr unsigned compact_tile_lanes = 32;
static_assert(compact_tile_lanes * 8 < (1u << 16));

template <bool inner>
__global__ void count_compact_rows(const NeighborRange* ranges, const unsigned long long* masks,
                                   const unsigned long long* inner_masks, unsigned slots,
                                   unsigned long long* counts, unsigned* inner_counts) {
    const unsigned slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot > slots) return;
    unsigned total = 0;
    [[maybe_unused]] unsigned prefix = 0;
    if (slot < slots) {
        const auto range = ranges[slot / 8];
        const unsigned shift = (slot % 8) * 8;
        for (unsigned entry = range.first; entry < range.end; ++entry) {
            total += __popc(static_cast<unsigned>(masks[entry] >> shift) & 255u);
            if constexpr (inner) {
                prefix += __popc(static_cast<unsigned>(inner_masks[entry] >> shift) & 255u);
            }
        }
        if constexpr (inner) inner_counts[slot] = prefix;
    }
    counts[slot] = total;
}

__device__ void write_compact_mask(unsigned bits, unsigned output, Neighbor tile, unsigned* columns) {
    while (bits != 0) {
        const unsigned row = __ffs(bits) - 1;
        columns[output++] = ((tile.cluster * 8 + row) << compact_image_bits) | tile.image;
        bits &= bits - 1;
    }
}

template <bool inner>
__global__ void fill_compact_rows(const NeighborRange* ranges, const Neighbor* neighbors,
                                  const unsigned long long* masks, const unsigned long long* inner_masks,
                                  unsigned slots, const unsigned long long* offsets,
                                  const unsigned* inner_counts, unsigned* inner_ends, unsigned* columns) {
    constexpr unsigned lanes = compact_tile_lanes;
    const unsigned work = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned slot = work / lanes;
    const unsigned lane = threadIdx.x % lanes;
    // Each warp owns a stable chunk of one row and visits its tiles in order.
    if (slot >= slots) return;
    const NeighborRange range = ranges[slot / 8];
    const unsigned shift = (slot % 8) * 8;
    unsigned output = static_cast<unsigned>(offsets[slot]);
    [[maybe_unused]] unsigned prefix_output = output;
    if constexpr (inner) {
        output += inner_counts[slot];
        if (lane == 0) inner_ends[slot] = output;
    }
    for (unsigned first = range.first; first < range.end;) {
        const unsigned count = min(lanes, range.end - first);
        unsigned leading = 0;
        unsigned trailing = 0;
        Neighbor tile{};
        if (lane < count) {
            const unsigned entry = first + lane;
            const unsigned active = static_cast<unsigned>(masks[entry] >> shift) & 255u;
            if (active != 0) tile = neighbors[entry];
            if constexpr (inner) {
                leading = active & (static_cast<unsigned>(inner_masks[entry] >> shift) & 255u);
            }
            trailing = active & ~leading;
        }
        // Each half accrues at most eight visits per lane, so the two
        // stable prefixes can share one scan without a carry between them.
        const unsigned pair_counts = (__popc(trailing) << 16) | __popc(leading);
        unsigned inclusive = pair_counts;
        for (unsigned offset = 1; offset < lanes; offset *= 2) {
            const unsigned before = __shfl_up_sync(0xffffffffu, inclusive, offset, lanes);
            if (lane >= offset) inclusive += before;
        }
        const unsigned exclusive = inclusive - pair_counts;
        const unsigned advance = __shfl_sync(0xffffffffu, inclusive, lanes - 1, lanes);
        if constexpr (inner) {
            write_compact_mask(leading, prefix_output + (exclusive & 0xffffu), tile, columns);
            prefix_output += (advance & 0xffffu);
        }
        write_compact_mask(trailing, output + (exclusive >> 16), tile, columns);
        output += advance >> 16;
        first += count;
    }
}

__global__ void compact_dispatch_ranges(const unsigned long long* offsets, unsigned clusters,
                                        NeighborRange* ranges) {
    const unsigned cluster = blockIdx.x * blockDim.x + threadIdx.x;
    if (cluster >= clusters) return;
    ranges[cluster] = {static_cast<unsigned>(offsets[8u * cluster]),
                       static_cast<unsigned>(offsets[8u * (cluster + 1)])};
}

struct CompactNveList {
    DeviceBuffer<unsigned long long> counts, offsets, inner_masks;
    DeviceBuffer<unsigned> entries, inner_counts, inner_ends, expired;
    DeviceBuffer<NeighborRange> dispatch_ranges;
    bool active = false;
    bool inner_active = false;

    // Memory for the compact representation is optional. The tiled list
    // already exists and remains usable if this additional allocation fails.
    cudaError_t check_allocation(cudaError_t status) {
        if (status != cudaErrorMemoryAllocation) return status;
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) return pending;
        status = counts.release();
        if (status == cudaSuccess) status = offsets.release();
        if (status == cudaSuccess) status = entries.release();
        if (status == cudaSuccess) status = release_inner();
        return status;
    }

    cudaError_t release_inner() {
        auto status = inner_masks.release();
        if (status == cudaSuccess) status = inner_counts.release();
        if (status == cudaSuccess) status = inner_ends.release();
        if (status == cudaSuccess) status = expired.release();
        return status;
    }

    cudaError_t prepare_inner(unsigned slots, unsigned capacity, bool& enabled) {
        enabled = false;
        if (slots - 1 > (UINT_MAX >> compact_image_bits)) return cudaSuccess;
        auto status = inner_masks.allocate(capacity);
        if (status == cudaSuccess) status = inner_counts.allocate(slots);
        if (status == cudaSuccess) status = inner_ends.allocate(slots);
        if (status == cudaSuccess) status = expired.allocate(1);
        if (status == cudaErrorMemoryAllocation) {
            const auto pending = cudaGetLastError();
            if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) return pending;
            return release_inner();
        }
        enabled = status == cudaSuccess;
        return status;
    }

    cudaError_t rebuild(DeviceNveList& builder, const NeighborRange* ranges, const Neighbor* neighbors,
                        const unsigned long long* masks, unsigned slots, bool inner, cudaStream_t stream) {
        active = false;
        inner_active = false;
        if (slots - 1 > (UINT_MAX >> compact_image_bits)) return cudaSuccess;
        auto status = counts.allocate(slots + 1);
        if (status == cudaSuccess) status = offsets.allocate(slots + 1);
        if (status != cudaSuccess) return check_allocation(status);
        const unsigned blocks = (slots + threads_per_block) / threads_per_block;
        auto count = inner ? count_compact_rows<true> : count_compact_rows<false>;
        count<<<blocks, threads_per_block, 0, stream>>>(
            ranges, masks, inner_masks.data, slots, counts.data, inner_counts.data);
        status = cudaGetLastError();
        if (status == cudaSuccess) status = builder.scan(counts.data, offsets.data, slots + 1, stream);
        unsigned long long used = 0;
        if (status == cudaSuccess) status = cudaMemcpyAsync(&used, offsets.data + slots, sizeof(used),
                                                           cudaMemcpyDeviceToHost, stream);
        const auto synced = cudaStreamSynchronize(stream);
        if (status != cudaSuccess) return status;
        if (synced != cudaSuccess) return synced;
        if (used > UINT_MAX - compact_force_width) return cudaSuccess;
        status = entries.allocate(static_cast<size_t>(used));
        if (status != cudaSuccess) return check_allocation(status);
        auto fill = inner ? fill_compact_rows<true> : fill_compact_rows<false>;
        constexpr unsigned rows_per_block = threads_per_block / compact_tile_lanes;
        static_assert(threads_per_block % compact_tile_lanes == 0);
        // Compute the launch in rows so a full 27-bit slot range fits.
        const unsigned fill_blocks = (slots + rows_per_block - 1) / rows_per_block;
        fill<<<fill_blocks, threads_per_block, 0, stream>>>(
            ranges, neighbors, masks, inner_masks.data, slots, offsets.data,
            inner_counts.data, inner_ends.data, entries.data);
        status = cudaGetLastError();
        if (status == cudaSuccess && inner) {
            status = cudaMemsetAsync(expired.data, 0, sizeof(unsigned), stream);
        }
        active = status == cudaSuccess;
        inner_active = active && inner;
        return status;
    }

    cudaError_t dispatch(unsigned clusters, cudaStream_t stream, const NeighborRange*& ranges,
                         unsigned& pairs_per_entry) {
        auto status = dispatch_ranges.allocate(clusters);
        if (status == cudaErrorMemoryAllocation) {
            const auto pending = cudaGetLastError();
            if (pending == cudaSuccess || pending == cudaErrorMemoryAllocation) return cudaSuccess;
            return pending;
        }
        if (status != cudaSuccess) return status;
        const unsigned blocks = (clusters + threads_per_block - 1) / threads_per_block;
        compact_dispatch_ranges<<<blocks, threads_per_block, 0, stream>>>(
            offsets.data, clusters, dispatch_ranges.data);
        status = cudaGetLastError();
        if (status == cudaSuccess) {
            ranges = dispatch_ranges.data;
            pairs_per_entry = 1;
        }
        return status;
    }
};

// Read both split-coordinate halves in one aligned SM 120 load.
__device__ __forceinline__ PackedPosition load_compact_position(const PackedPosition* position) {
    static_assert(sizeof(PackedPosition) == 32 && alignof(PackedPosition) == 32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    PackedPosition value{};
    asm("ld.global.nc.L2::128B.v8.f32 {%0, %1, %2, %3, %4, %5, %6, _}, [%7];"
        : "=f"(value.high.x), "=f"(value.high.y), "=f"(value.high.z), "=f"(value.high.w),
          "=f"(value.low.x), "=f"(value.low.y), "=f"(value.low.z)
        : "l"(position) : "memory");
    return value;
#else
    return {__ldg(&position->high), __ldg(&position->low)};
#endif
}

// Budget the force registers for eleven resident blocks on the SM 120 target.
template <bool sample, bool inner, bool normal_math = false, bool bounded = false>
__global__ __launch_bounds__(threads_per_block, 11) void compact_force_rows(
    const double* coordinates, const PackedPosition* packed, const int* ids,
    const unsigned long long* offsets, const unsigned* columns, const unsigned* inner_ends,
    const unsigned* expired, const double* shifts, const float2* packed_shifts,
    const double* p, FastPotential lj, FastCutoff cutoff, unsigned first, unsigned end, double* output,
    TiledError* error, const unsigned* rebuild
) {
    if (!resident_ready(error, rebuild)) return;
    constexpr unsigned width = compact_force_width;
    const unsigned lane = threadIdx.x % width;
    const size_t work = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t slot = first + work / width;
    const int id = slot < end ? ids[slot] : -1;
    float sums[4] = {};
    if (id >= 0) {
        const PackedPosition a = packed[slot];
        const auto start = static_cast<unsigned>(offsets[slot]);
        unsigned stop = static_cast<unsigned>(offsets[slot + 1]);
        if constexpr (inner) {
            if (*expired == 0) stop = inner_ends[slot];
        }
        unsigned index = start + lane;
        unsigned code = index < stop ? __ldcs(columns + index) : 0;
        for (; index < stop;) {
            const unsigned current = code;
            index += width;
            if (index < stop) code = __ldcs(columns + index);
            const unsigned target = current >> compact_image_bits;
            const unsigned image = current & ((1u << compact_image_bits) - 1);
            // The spare word carries the original atom ID without a separate gather.
            const PackedPosition b = load_compact_position(packed + target);
            const int other_id = __float_as_int(b.high.w);
            if (other_id < 0 || id == other_id) continue;
            float f[3], u;
            const auto result = fast_pair<sample, true, normal_math, bounded>(coordinates, p, lj, cutoff, a, b,
                shifts + 3 * image, image, id, other_id, error, f, u, packed_shifts);
            if (result == PairResult::invalid) break;
            if (result == PairResult::outside) continue;
            if constexpr (sample) sums[0] += 0.5f * u;
            for (unsigned k = 0; k < 3; ++k) sums[1 + k] += f[k];
        }
    }
    for (unsigned offset = width / 2; offset > 0; offset /= 2) {
        if constexpr (sample) sums[0] += __shfl_down_sync(0xffffffffu, sums[0], offset, width);
        for (unsigned k = 1; k < 4; ++k) sums[k] += __shfl_down_sync(0xffffffffu, sums[k], offset, width);
    }
    if (lane == 0 && slot < end) {
        if (!isfinite(sums[0])) { tiled_error(error, 2, id, id); return; }
        for (unsigned k = 1; k < 4; ++k) {
            if (!(fabsf(sums[k]) < 2147483648.0f)) {
                tiled_error(error, 8, id, id);
                return;
            }
        }
        double* row = output + 4 * static_cast<size_t>(slot);
        for (unsigned k = 0; k < 4; ++k) row[k] = sums[k];
    }
}
