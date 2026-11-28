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
    double low[3], high[3];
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
                                 const unsigned* offsets, int* ids, unsigned* cells, NveBoxBounds* bounds) {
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
            ids[half_width * output + member] = atom;
            if (atom < 0) continue;
            const double* r = positions + 3 * static_cast<size_t>(atom);
            for (unsigned k = 0; k < 3; ++k) {
                box.low[k] = member == 0 ? r[k] : fmin(box.low[k], r[k]);
                box.high[k] = member == 0 ? r[k] : fmax(box.high[k], r[k]);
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
__device__ NeighborRange nve_adjacent(NveGrid grid, int3 cell, unsigned offset, const unsigned* offsets,
                                      unsigned source, unsigned& image) {
    int i = cell.x + static_cast<int>(offset / 9) - 1;
    int j = cell.y + static_cast<int>((offset / 3) % 3) - 1;
    int k = cell.z + static_cast<int>(offset % 3) - 1;
    const unsigned x = nve_wrap_bin(i, grid.x);
    const unsigned y = nve_wrap_bin(j, grid.y);
    const unsigned z = nve_wrap_bin(k, grid.z);
    image = (x * 3 + y) * 3 + z;
    const unsigned bin = grid.key(i, j, k);
    const unsigned end = offsets[bin + 1];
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
    for (unsigned offset = 0; offset < 27; ++offset) {
        unsigned image;
        const NeighborRange allowed = nve_adjacent<half>(grid, cell, offset, offsets, source, image);
        size += allowed.end - allowed.first;
    }
    sizes[source] = size;
    atomicMax(maximum, size);
}

__device__ double nve_box_distance2(const NveBoxBounds& a, const NveBoxBounds& b, const double* shift) {
    double d[3];
    for (unsigned k = 0; k < 3; ++k) {
        d[k] = fmax(0.0, fmax((a.low[k] - b.high[k]) - shift[k], (b.low[k] - a.high[k]) + shift[k]));
    }
    return norm2(d);
}

template <bool half>
__global__ void fill_nve_tiles(const double* positions, const int* ids, NveGrid grid,
                               const unsigned* cells, const unsigned* bins, const NveBoxBounds* bounds,
                               const unsigned long long* offsets, const double* shifts, double radius2,
                               unsigned first, unsigned end, NeighborRange* ranges,
                               Neighbor* neighbors, unsigned long long* masks) {
    const unsigned source = first + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (source >= end) return;
    const unsigned lane = threadIdx.x % 32;
    const int3 cell = grid.cell(cells[source]);
    const NveBoxBounds box = bounds[source];
    const unsigned begin = static_cast<unsigned>(offsets[source]);
    unsigned next = begin;
    for (unsigned offset = 0; offset < 27; ++offset) {
        unsigned image;
        const NeighborRange allowed = nve_adjacent<half>(grid, cell, offset, bins, source, image);
        const double* shift = shifts + 3 * image;
        for (unsigned target = allowed.first; target < allowed.end; ++target) {
            // The box test is common to all lanes and avoids exact tests for
            // the many cluster pairs that are entirely outside the skin.
            const double distance2 = lane == 0 ? nve_box_distance2(box, bounds[target], shift) : 0.0;
            if (__shfl_sync(0xffffffffu, distance2, 0) > radius2) continue;
            const bool lower = in_skin<8, 8, half>(positions, ids, source, target, lane, shift, radius2);
            const bool upper = in_skin<8, 8, half>(positions, ids, source, target, lane + 32, shift, radius2);
            const auto mask = static_cast<unsigned long long>(__ballot_sync(0xffffffffu, lower)) |
                              (static_cast<unsigned long long>(__ballot_sync(0xffffffffu, upper)) << 32);
            if (mask == 0) continue;
            if (lane == 0) {
                neighbors[next] = {target, image};
                masks[next] = mask;
            }
            ++next;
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
    DeviceBuffer<unsigned char> workspace;

    template <typename T>
    cudaError_t scan(const T* source, T* dest, unsigned count, cudaStream_t stream) {
        size_t bytes = 0;
        auto status = cub::DeviceScan::ExclusiveSum(nullptr, bytes, source, dest, count, stream);
        if (status == cudaSuccess) status = workspace.allocate(bytes);
        if (status == cudaSuccess) status = cub::DeviceScan::ExclusiveSum(workspace.data, bytes, source, dest, count, stream);
        return status;
    }

    cudaError_t sort(unsigned count, cudaStream_t stream) {
        size_t bytes = 0;
        auto status = cub::DeviceRadixSort::SortPairs(nullptr, bytes, key.data, sorted_key.data,
            atom.data, sorted_atom.data, count, 0, 64, stream);
        if (status == cudaSuccess) status = workspace.allocate(bytes);
        if (status == cudaSuccess) status = cub::DeviceRadixSort::SortPairs(workspace.data, bytes, key.data, sorted_key.data,
            atom.data, sorted_atom.data, count, 0, 64, stream);
        return status;
    }
};
