// Compiled with point.cu to reuse the same short-range force implementation.
#include <algorithm>
#include <memory>
#include <new>
#include "fast_nve.cuh"
#include "half_nve.cuh"
#include "device_nve_list.cuh"

static constexpr unsigned batch_capacity = 20;
static constexpr unsigned thermo_columns = 5;
static constexpr double image_limit = 4503599627370496.0; // 2^52, as in dynamol-core.

struct NveControl {
    TiledError error;
    unsigned rebuild;
    unsigned completed;
};
static_assert(sizeof(NveControl) == 24 && sizeof(long long) == 8);

__global__ void rebase_nve(double* positions, double* anchors, long long* images, const double* p,
                           unsigned atoms, NveControl* control) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= atoms) return;
    const size_t i = 3 * static_cast<size_t>(id);
    const double z = positions[i + 2] / p[2];
    const double y = (positions[i + 1] - p[5] * z) / p[1];
    const double x = (positions[i] - p[3] * y - p[4] * z) / p[0];
    const double fractional[3] = {x, y, z};
    double lattice[3];
    long long next_image[3];
    for (int k = 0; k < 3; ++k) {
        if (!(fabs(fractional[k]) < image_limit)) {
            tiled_error(&control->error, 32, id, id);
            return;
        }
        lattice[k] = floor(fractional[k]);
        const long long next = images[i + k] + static_cast<long long>(lattice[k]);
        if (!(fabs(static_cast<double>(next)) < image_limit)) {
            tiled_error(&control->error, 32, id, id);
            return;
        }
        next_image[k] = next;
    }
    double translation[3];
    cartesian(p, lattice, translation);
    for (int k = 0; k < 3; ++k) {
        const double wrapped = positions[i + k] - translation[k];
        if (!isfinite(wrapped)) {
            tiled_error(&control->error, 16, id, id);
            return;
        }
        positions[i + k] = anchors[i + k] = wrapped;
        images[i + k] = next_image[k];
    }
}

__global__ void drift_nve(double* positions, double* velocities, const double* mass,
                          const double* forces, const double* anchors, unsigned atoms,
                          double dt, double limit2, unsigned expected, bool scheduled, NveControl* control) {
    // The full-step counter is constant during drift. All lanes complete this
    // drift even if one requests a rebuild, and later queued drifts then stop.
    if (control->completed != expected) return;
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= atoms) return;
    const size_t i = 3 * static_cast<size_t>(id);
    const double half = 0.5 * dt / mass[id];
    double travel[3];
    for (int k = 0; k < 3; ++k) {
        const double v = velocities[i + k] + half * forces[i + k];
        const double q = positions[i + k] + dt * v;
        if (!isfinite(v) || !isfinite(q)) {
            tiled_error(&control->error, 16, id, id);
            return;
        }
        velocities[i + k] = v;
        positions[i + k] = q;
        travel[k] = q - anchors[i + k];
    }
    if ((scheduled && id == 0) || norm2(travel) >= limit2) atomicOr(&control->rebuild, 1u);
}

template <bool sample, bool half_list = false>
__global__ void kick_nve(double* velocities, const double* mass, double* forces, const int* ids,
                          const double* rows, const unsigned long long* half_forces,
                          unsigned slots, double dt, double* partial,
                          NveControl* control) {
    if (!resident_ready(&control->error, &control->rebuild)) return;
    const unsigned lane = threadIdx.x;
    const unsigned slot = blockIdx.x * blockDim.x + lane;
    const int id = slot < slots ? ids[slot] : -1;
    double values[thermo_columns] = {};
    if (id >= 0) {
        const size_t i = 3 * static_cast<size_t>(id);
        const double* row = rows + 4 * static_cast<size_t>(slot);
        const double m = mass[id];
        const double half = dt == 0.0 ? 0.0 : 0.5 * dt / m;
        double v[3];
        for (int k = 0; k < 3; ++k) {
            if constexpr (half_list) {
                const long long fixed = static_cast<long long>(half_forces[3 * static_cast<size_t>(slot) + k]);
                forces[i + k] = static_cast<double>(fixed) / force_scale;
            } else {
                forces[i + k] = row[1 + k];
            }
            v[k] = velocities[i + k];
            if (dt != 0.0) velocities[i + k] = v[k] += half * forces[i + k];
            if (!isfinite(v[k])) tiled_error(&control->error, 16, id, id);
            if constexpr (sample) {
                values[2 + k] = m * v[k];
                if (!isfinite(values[2 + k])) tiled_error(&control->error, 16, id, id);
            }
        }
        values[0] = row[0];
        values[1] = 0.5 * m * norm2(v);
        if (!isfinite(values[1])) tiled_error(&control->error, 16, id, id);
    }
    if constexpr (sample) {
        __shared__ double scratch[thermo_columns][threads_per_block];
        for (unsigned k = 0; k < thermo_columns; ++k) scratch[k][lane] = values[k];
        __syncthreads();
        for (unsigned offset = threads_per_block / 2; offset > 0; offset /= 2) {
            if (lane < offset) {
                for (unsigned k = 0; k < thermo_columns; ++k) scratch[k][lane] += scratch[k][lane + offset];
            }
            __syncthreads();
        }
        if (lane == 0) {
            for (unsigned k = 0; k < thermo_columns; ++k) {
                partial[thermo_columns * static_cast<size_t>(blockIdx.x) + k] = scratch[k][0];
            }
        }
    }
}

__global__ void record_nve(const double* partial, unsigned blocks, double* samples,
                           bool sample, NveControl* control) {
    if (control->error.flags != 0 || control->rebuild != 0) return;
    if (control->completed >= batch_capacity) {
        tiled_error(&control->error, 16, -1, -1);
        return;
    }
    if (!sample) { ++control->completed; return; }
    double totals[thermo_columns] = {};
    for (unsigned block = 0; block < blocks; ++block) {
        for (unsigned k = 0; k < thermo_columns; ++k) {
            totals[k] += partial[thermo_columns * static_cast<size_t>(block) + k];
        }
    }
    for (unsigned k = 0; k < thermo_columns; ++k) {
        if (!isfinite(totals[k])) { tiled_error(&control->error, 16, -1, -1); return; }
    }
    if (!isfinite(totals[0] + totals[1])) { tiled_error(&control->error, 16, -1, -1); return; }
    for (unsigned k = 0; k < thermo_columns; ++k) samples[thermo_columns * control->completed + k] = totals[k];
    ++control->completed;
}

struct ResidentNve {
    cudaStream_t stream = nullptr;
    unsigned atoms = 0;
    unsigned slots = 0;
    unsigned spans = 0;
    unsigned mode = 0;
    unsigned source_width = cluster_width, target_width = cluster_width;
    FastCutoff fast_cutoff{};
    double limit2 = 0.0;
    std::unique_ptr<unsigned[]> span_ends;
    DeviceBuffer<double> position, velocity, mass, force, anchor, potential, shifts, rows, partial, samples;
    DeviceBuffer<long long> images;
    DeviceBuffer<int> ids;
    DeviceBuffer<NeighborRange> ranges;
    DeviceBuffer<Neighbor> neighbors;
    DeviceBuffer<unsigned> masks;
    DeviceBuffer<unsigned long long> fast_masks;
    DeviceBuffer<unsigned long long> half_forces;
    DeviceBuffer<PackedPosition> packed;
    DeviceBuffer<NveControl> control;
    DeviceNveList device_list;

    ~ResidentNve() { if (stream != nullptr) cudaStreamDestroy(stream); }

    cudaError_t sync(cudaError_t queued) const {
        const cudaError_t result = cudaStreamSynchronize(stream);
        return queued == cudaSuccess ? result : queued;
    }

    template <typename T>
    cudaError_t upload(DeviceBuffer<T>& buffer, const T* src, size_t count) {
        if (count == 0) return cudaSuccess;
        const cudaError_t result = buffer.allocate(count);
        if (result != cudaSuccess) return result;
        return cudaMemcpyAsync(buffer.data, src, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    }

    template <typename T>
    cudaError_t download(T* dst, const T* src, size_t count) const {
        return cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost, stream);
    }

    cudaError_t clear_completed() const {
        return cudaMemsetAsync(&control.data->completed, 0, sizeof(unsigned), stream);
    }

    cudaError_t rebase() const {
        const unsigned blocks = (atoms + threads_per_block - 1) / threads_per_block;
        rebase_nve<<<blocks, threads_per_block, 0, stream>>>(
            position.data, anchor.data, images.data, potential.data, atoms, control.data);
        return cudaGetLastError();
    }

    bool half_list() const { return mode == 5 || mode == 6; }

    cudaError_t allocate_fast_layout(unsigned slots_to_allocate, unsigned entries) {
        auto status = packed.allocate(slots_to_allocate);
        if (status == cudaSuccess && half_list()) {
            status = half_forces.allocate(3 * static_cast<size_t>(slots_to_allocate));
        }
        if (status == cudaSuccess) status = fast_masks.allocate(entries);
        return status;
    }

    template <bool sample>
    cudaError_t launch_fast(unsigned first, unsigned end) const {
        if (half_list()) {
            half_tiles<sample><<<(end - first) / half_width, threads_per_block, 0, stream>>>(
                position.data, packed.data, ids.data, ranges.data, neighbors.data, fast_masks.data,
                shifts.data, potential.data, fast_cutoff, first / half_width,
                half_forces.data, rows.data, &control.data->error, &control.data->rebuild);
            return cudaGetLastError();
        }
        auto kernel = fast_tiles<4, 4, sample>;
        if (mode == 3) kernel = fast_tiles<8, 4, sample>;
        if (mode >= 4) kernel = fast_tiles<8, 8, sample>;
        const size_t work = static_cast<size_t>(end - first) * target_width;
        const unsigned blocks = static_cast<unsigned>((work + threads_per_block - 1) / threads_per_block);
        kernel<<<blocks, threads_per_block, 0, stream>>>(
            position.data, packed.data, ids.data, ranges.data, neighbors.data, fast_masks.data,
            shifts.data, potential.data,
            fast_cutoff, first, end, rows.data, &control.data->error, &control.data->rebuild);
        return cudaGetLastError();
    }

    cudaError_t prune_fast(unsigned first, unsigned end, double radius2) const {
        auto kernel = prune_fast_tiles<4, 4>;
        if (mode == 3) kernel = prune_fast_tiles<8, 4>;
        if (mode == 4) kernel = prune_fast_tiles<8, 8>;
        if (mode == 5) kernel = prune_fast_tiles<8, 8, true>;
        constexpr unsigned warps = threads_per_block / 32;
        const unsigned blocks = (end - first + warps - 1) / warps;
        kernel<<<blocks, threads_per_block, 0, stream>>>(
            position.data, ids.data, ranges.data, neighbors.data, fast_masks.data, shifts.data,
            first, end, radius2);
        return cudaGetLastError();
    }

    cudaError_t finish_step(double dt, bool sample) const {
        unsigned first = 0;
        const unsigned blocks = (slots + threads_per_block - 1) / threads_per_block;
        if (half_list()) {
            const auto status = cudaMemsetAsync(half_forces.data, 0,
                3 * static_cast<size_t>(slots) * sizeof(unsigned long long), stream);
            if (status != cudaSuccess) return status;
        }
        if (mode >= 2) {
            pack_fast_positions<<<blocks, threads_per_block, 0, stream>>>(
                position.data, ids.data, slots, packed.data, &control.data->error, &control.data->rebuild);
            const cudaError_t status = cudaGetLastError();
            if (status != cudaSuccess) return status;
        }
        auto kernel = mode == 1 ? tiled_point<true, true> : tiled_point<false, true>;
        for (unsigned span = 0; span < spans; ++span) {
            const unsigned end = span_ends[span];
            cudaError_t status;
            if (mode >= 2) {
                status = sample ? launch_fast<true>(first, end) : launch_fast<false>(first, end);
            } else {
                const unsigned span_blocks = (end - first + threads_per_block - 1) / threads_per_block;
                kernel<<<span_blocks, threads_per_block, 0, stream>>>(
                    position.data, ids.data, ranges.data, neighbors.data, shifts.data, potential.data,
                    first, end, rows.data, &control.data->error, &control.data->rebuild, masks.data);
                status = cudaGetLastError();
            }
            if (status != cudaSuccess) return status;
            first = end;
        }
        auto kick = sample ? kick_nve<true> : kick_nve<false>;
        if (half_list()) kick = sample ? kick_nve<true, true> : kick_nve<false, true>;
        kick<<<blocks, threads_per_block, 0, stream>>>(
            velocity.data, mass.data, force.data, ids.data, rows.data, half_forces.data,
            slots, dt, partial.data, control.data);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) return status;
        record_nve<<<1, 1, 0, stream>>>(partial.data, blocks, samples.data, sample, control.data);
        return cudaGetLastError();
    }

    cudaError_t read_status(cudaError_t status, double* output, NveControl* result, unsigned count) const {
        if (status == cudaSuccess) status = download(result, control.data, 1);
        if (status == cudaSuccess) status = download(output, samples.data, thermo_columns * count);
        return sync(status);
    }
};

extern "C" int dynamol_nve_create(const double* position, const double* velocity, const double* mass,
                                 const double* parameters, unsigned atoms, unsigned mode, double limit2,
                                 ResidentNve** output) {
    cudaError_t status = cudaSetDevice(0);
    if (status != cudaSuccess) return status;
    std::unique_ptr<ResidentNve> state(new (std::nothrow) ResidentNve);
    if (!state) return cudaErrorMemoryAllocation;
    status = cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return status;
    state->atoms = atoms;
    if (mode > 7) return cudaErrorInvalidValue;
    state->mode = mode;
    state->source_width = mode >= 3 ? 8 : 4;
    state->target_width = mode >= 4 ? 8 : 4;
    if (mode >= 2) state->fast_cutoff = FastCutoff::build(parameters);
    state->limit2 = limit2;
    const size_t components = 3 * static_cast<size_t>(atoms);
    status = state->upload(state->position, position, components);
    if (status == cudaSuccess) status = state->upload(state->velocity, velocity, components);
    if (status == cudaSuccess) status = state->upload(state->mass, mass, atoms);
    if (status == cudaSuccess) status = state->upload(state->potential, parameters, 13);
    if (status == cudaSuccess) status = state->force.allocate(components);
    if (status == cudaSuccess) status = state->anchor.allocate(components);
    if (status == cudaSuccess) status = state->images.allocate(components);
    if (status == cudaSuccess) status = state->samples.allocate(batch_capacity * thermo_columns);
    if (status == cudaSuccess) status = state->control.allocate(1);
    if (status == cudaSuccess) status = cudaMemsetAsync(state->images.data, 0,
                                                       components * sizeof(long long), state->stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(state->samples.data, 0,
                                                       batch_capacity * thermo_columns * sizeof(double), state->stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(state->control.data, 0, sizeof(NveControl), state->stream);
    status = state->sync(status);
    if (status == cudaSuccess) *output = state.release();
    return status;
}

extern "C" void dynamol_nve_destroy(ResidentNve* state) { delete state; }

extern "C" int dynamol_nve_rebase(ResidentNve* state, double* coordinates, NveControl* control) {
    cudaError_t status = state->rebase();
    if (status == cudaSuccess) status = state->download(control, state->control.data, 1);
    if (status == cudaSuccess) status = state->download(coordinates, state->position.data,
                                                       3 * static_cast<size_t>(state->atoms));
    return state->sync(status);
}

extern "C" int dynamol_nve_install(ResidentNve* state, const int* ids, const NeighborRange* ranges,
                                  unsigned clusters, const Neighbor* neighbors, const unsigned* masks,
                                  unsigned entries, const double* shifts, double list_radius2) {
    std::unique_ptr<unsigned[]> ends(new (std::nothrow) unsigned[clusters]);
    if (!ends) return cudaErrorMemoryAllocation;
    unsigned spans = 0;
    for (unsigned begin = 0; begin < clusters;) {
        const unsigned end = tiled_end(ranges, begin, clusters, state->source_width * state->target_width);
        if (end == begin) return cudaErrorInvalidConfiguration;
        ends[spans++] = end * state->source_width;
        begin = end;
    }
    const unsigned slots = state->source_width * clusters;
    const size_t blocks = (slots + threads_per_block - 1) / threads_per_block;
    cudaError_t status = state->upload(state->ids, ids, slots);
    if (status == cudaSuccess) status = state->upload(state->ranges, ranges, clusters);
    if (status == cudaSuccess) status = state->upload(state->neighbors, neighbors, entries);
    if (status == cudaSuccess && state->mode < 2) status = state->upload(state->masks, masks, entries);
    if (status == cudaSuccess && state->mode >= 2) status = state->allocate_fast_layout(slots, entries);
    if (status == cudaSuccess) status = state->upload(state->shifts, shifts, 27 * 3);
    if (status == cudaSuccess) status = state->rows.allocate(4 * static_cast<size_t>(slots));
    if (status == cudaSuccess) status = state->partial.allocate(thermo_columns * blocks);
    if (state->mode >= 2) {
        unsigned first = 0;
        for (unsigned span = 0; status == cudaSuccess && span < spans; ++span) {
            const unsigned end = ends[span] / state->source_width;
            status = state->prune_fast(first, end, list_radius2);
            first = end;
        }
    }
    if (status == cudaSuccess) status = cudaMemsetAsync(&state->control.data->rebuild, 0,
                                                       sizeof(unsigned), state->stream);
    status = state->sync(status);
    if (status == cudaSuccess) {
        state->span_ends = std::move(ends);
        state->spans = spans;
        state->slots = slots;
    }
    return status;
}

// Only metadata crosses the PCIe boundary. The counts bound the subsequent
// allocations and desktop GPU dispatches before any neighbor writes.
extern "C" int dynamol_nve_rebuild_device(ResidentNve* state, const unsigned* shape, const double* shifts,
                                         double radius2, NveControl* control, unsigned* capacity) {
    const NveGrid grid{shape[0], shape[1], shape[2]};
    const unsigned cells = grid.size();
    const unsigned atoms = state->atoms;
    const auto stream = state->stream;
    DeviceNveList& list = state->device_list;
    auto status = list.key.allocate(atoms);
    if (status == cudaSuccess) status = list.sorted_key.allocate(atoms);
    if (status == cudaSuccess) status = list.atom.allocate(atoms);
    if (status == cudaSuccess) status = list.sorted_atom.allocate(atoms);
    if (status == cudaSuccess) status = list.bin_ranges.allocate(cells);
    if (status == cudaSuccess) status = list.bin_sizes.allocate(cells + 1);
    if (status == cudaSuccess) status = list.bin_offsets.allocate(cells + 1);
    if (status == cudaSuccess) status = state->upload(state->shifts, shifts, 27 * 3);
    if (status == cudaSuccess) status = state->rebase();
    if (status != cudaSuccess) return state->sync(status);
    const unsigned atom_blocks = (atoms + threads_per_block - 1) / threads_per_block;
    key_nve_particles<<<atom_blocks, threads_per_block, 0, stream>>>(
        state->position.data, state->potential.data, atoms, grid, list.key.data, list.atom.data,
        &state->control.data->error);
    status = cudaGetLastError();
    if (status == cudaSuccess) status = list.sort(atoms, stream);
    if (status == cudaSuccess) status = cudaMemsetAsync(list.bin_ranges.data, 0,
        static_cast<size_t>(cells) * sizeof(NeighborRange), stream);
    if (status != cudaSuccess) return state->sync(status);
    locate_nve_bins<<<atom_blocks, threads_per_block, 0, stream>>>(list.sorted_key.data, atoms, list.bin_ranges.data);
    status = cudaGetLastError();
    if (status != cudaSuccess) return state->sync(status);
    const unsigned cell_blocks = (cells + threads_per_block) / threads_per_block;
    size_nve_bins<<<cell_blocks, threads_per_block, 0, stream>>>(list.bin_ranges.data, cells, list.bin_sizes.data);
    status = cudaGetLastError();
    if (status == cudaSuccess) status = list.scan(list.bin_sizes.data, list.bin_offsets.data, cells + 1, stream);
    unsigned clusters = 0;
    if (status == cudaSuccess) status = state->download(&clusters, list.bin_offsets.data + cells, 1);
    if (status == cudaSuccess) status = state->download(control, state->control.data, 1);
    status = state->sync(status);
    if (status != cudaSuccess || control->error.flags != 0) return status;
    if (clusters == 0 || clusters > atoms || clusters > UINT_MAX / half_width) return cudaErrorInvalidConfiguration;

    const unsigned slots = half_width * clusters;
    status = state->ids.allocate(slots);
    if (status == cudaSuccess) status = state->ranges.allocate(clusters);
    if (status == cudaSuccess) status = list.cells.allocate(clusters);
    if (status == cudaSuccess) status = list.bounds.allocate(clusters);
    if (status == cudaSuccess) status = list.tile_sizes.allocate(clusters + 1);
    if (status == cudaSuccess) status = list.tile_offsets.allocate(clusters + 1);
    if (status == cudaSuccess) status = list.maximum.allocate(1);
    if (status == cudaSuccess) status = cudaMemsetAsync(list.maximum.data, 0, sizeof(unsigned), stream);
    if (status != cudaSuccess) return state->sync(status);
    cluster_nve_bins<<<cells, threads_per_block, 0, stream>>>(
        state->position.data, list.sorted_atom.data, list.bin_ranges.data, list.bin_offsets.data,
        state->ids.data, list.cells.data, list.bounds.data);
    status = cudaGetLastError();
    if (status != cudaSuccess) return state->sync(status);
    auto reserve = state->half_list() ? reserve_nve_tiles<true> : reserve_nve_tiles<false>;
    reserve<<<(clusters + threads_per_block) / threads_per_block, threads_per_block, 0, stream>>>(
        grid, list.cells.data, list.bin_offsets.data, clusters, list.tile_sizes.data, list.maximum.data);
    status = cudaGetLastError();
    if (status == cudaSuccess) status = list.scan(list.tile_sizes.data, list.tile_offsets.data, clusters + 1, stream);
    unsigned long long entries = 0;
    unsigned maximum = 0;
    if (status == cudaSuccess) status = state->download(&entries, list.tile_offsets.data + clusters, 1);
    if (status == cudaSuccess) status = state->download(&maximum, list.maximum.data, 1);
    status = state->sync(status);
    if (status != cudaSuccess) return status;
    constexpr unsigned tile_limit = (8u * 1024u * 1024u) / (half_width * half_width);
    if (entries > UINT_MAX || maximum > tile_limit) return cudaErrorInvalidConfiguration;
    *capacity = static_cast<unsigned>(entries);
    status = state->neighbors.allocate(*capacity);
    if (status == cudaSuccess) status = state->allocate_fast_layout(slots, *capacity);
    if (status == cudaSuccess) status = state->rows.allocate(4 * static_cast<size_t>(slots));
    if (status == cudaSuccess) status = state->partial.allocate(
        thermo_columns * ((static_cast<size_t>(slots) + threads_per_block - 1) / threads_per_block));
    if (status != cudaSuccess) return state->sync(status);

    std::unique_ptr<unsigned[]> ends(new (std::nothrow) unsigned[clusters]);
    if (!ends) return cudaErrorMemoryAllocation;
    const unsigned chunk = tile_limit / std::max(1u, maximum);
    unsigned spans = 0;
    constexpr unsigned warps = threads_per_block / 32;
    auto fill = state->half_list() ? fill_nve_tiles<true> : fill_nve_tiles<false>;
    for (unsigned first = 0; status == cudaSuccess && first < clusters;) {
        const unsigned end = first + std::min(chunk, clusters - first);
        fill<<<(end - first + warps - 1) / warps, threads_per_block, 0, stream>>>(
            state->position.data, state->ids.data, grid, list.cells.data, list.bin_offsets.data, list.bounds.data,
            list.tile_offsets.data, state->shifts.data, radius2, first, end, state->ranges.data,
            state->neighbors.data, state->fast_masks.data);
        status = cudaGetLastError();
        ends[spans++] = half_width * end;
        first = end;
    }
    if (status == cudaSuccess) status = cudaMemsetAsync(&state->control.data->rebuild, 0, sizeof(unsigned), stream);
    status = state->sync(status);
    if (status == cudaSuccess) {
        state->span_ends = std::move(ends);
        state->spans = spans;
        state->slots = slots;
    }
    return status;
}

extern "C" int dynamol_nve_finish(ResidentNve* state, double dt, unsigned sample,
                                 double* output, NveControl* result) {
    cudaError_t status = state->clear_completed();
    if (status == cudaSuccess) status = state->finish_step(dt, sample != 0);
    return state->read_status(status, output, result, 1);
}

extern "C" int dynamol_nve_batch(ResidentNve* state, double dt, unsigned count, unsigned sample_mask,
                                unsigned rebuild_last, double* output,
                                NveControl* result) {
    if (count == 0 || count > batch_capacity) return cudaErrorInvalidValue;
    const unsigned blocks = (state->atoms + threads_per_block - 1) / threads_per_block;
    cudaError_t status = state->clear_completed();
    for (unsigned step = 0; status == cudaSuccess && step < count; ++step) {
        drift_nve<<<blocks, threads_per_block, 0, state->stream>>>(
            state->position.data, state->velocity.data, state->mass.data, state->force.data,
            state->anchor.data, state->atoms, dt, state->limit2, step,
            rebuild_last != 0 && step + 1 == count, state->control.data);
        status = cudaGetLastError();
        if (status == cudaSuccess) status = state->finish_step(dt, (sample_mask & (1u << step)) != 0);
    }
    return state->read_status(status, output, result, count);
}

extern "C" int dynamol_nve_snapshot(ResidentNve* state, double* position, double* velocity, long long* images) {
    const size_t components = 3 * static_cast<size_t>(state->atoms);
    cudaError_t status = state->download(position, state->position.data, components);
    if (status == cudaSuccess) status = state->download(velocity, state->velocity.data, components);
    if (status == cudaSuccess) status = state->download(images, state->images.data, components);
    return state->sync(status);
}

// Used by the Rust regression test to compare the emitted mask bits against
// an independent enumeration on a small periodic system.
extern "C" int dynamol_nve_inspect_list(ResidentNve* state, unsigned* sizes, int* ids,
                                       NeighborRange* ranges, Neighbor* neighbors, unsigned long long* masks) {
    if (ids == nullptr) {
        sizes[0] = state->slots;
        sizes[1] = static_cast<unsigned>(state->neighbors.capacity);
        return cudaSuccess;
    }
    if (sizes[0] != state->slots || sizes[1] != state->neighbors.capacity) return cudaErrorInvalidValue;
    auto status = state->download(ids, state->ids.data, sizes[0]);
    if (status == cudaSuccess) status = state->download(ranges, state->ranges.data, sizes[0] / half_width);
    if (status == cudaSuccess && sizes[1] != 0) status = state->download(neighbors, state->neighbors.data, sizes[1]);
    if (status == cudaSuccess && sizes[1] != 0) status = state->download(masks, state->fast_masks.data, sizes[1]);
    return state->sync(status);
}
