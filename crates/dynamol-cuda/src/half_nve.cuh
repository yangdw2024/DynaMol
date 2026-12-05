static constexpr unsigned half_width = 8;
static constexpr unsigned half_warps = threads_per_block / 32;

// Each argument is a reduced tile contribution. Fixed-point atomics preserve
// the sum across scheduling orders and across sampled and unsampled steps.
__device__ void add_half_force(unsigned long long* sums, unsigned slot, int atom,
                               const float* values, TiledError* error) {
    for (unsigned k = 0; k < 3; ++k) {
        const double scaled = static_cast<double>(values[k]) * force_scale;
        if (!(scaled >= -0x1p63 && scaled < 0x1p63)) {
            tiled_error(error, 8, atom, atom);
            return;
        }
        const long long delta = __double2ll_rn(scaled);
        if (delta == 0) continue;
        auto* sum = sums + 3 * static_cast<size_t>(slot) + k;
        auto bits = atomicCAS(sum, 0ull, 0ull);
        while (true) {
            const auto value = static_cast<long long>(bits);
            if ((delta > 0 && value > LLONG_MAX - delta) || (delta < 0 && value < LLONG_MIN - delta)) {
                tiled_error(error, 8, atom, atom);
                return;
            }
            const auto previous = atomicCAS(sum, bits, static_cast<unsigned long long>(value + delta));
            if (previous == bits) break;
            bits = previous;
        }
    }
}

template <bool sample>
__global__ void half_tiles(const double* coordinates, const PackedPosition* packed, const int* ids,
                           const NeighborRange* ranges, const Neighbor* neighbors,
                           const unsigned long long* masks, const double* shifts, const double* p,
                           FastCutoff cutoff, unsigned first, unsigned long long* forces, double* rows,
                           TiledError* error, const unsigned* rebuild) {
    if (!resident_ready(error, rebuild)) return;

    const unsigned source = first + blockIdx.x;
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned j = lane % half_width;
    const unsigned row = lane / half_width;
    const unsigned slot[2] = {half_width * source + row, half_width * source + row + 4};
    const int id[2] = {ids[slot[0]], ids[slot[1]]};
    // A warp owns one target tile at a time. Each lane visits two rows.
    const PackedPosition a[2] = {
        id[0] >= 0 ? packed[slot[0]] : PackedPosition{},
        id[1] >= 0 ? packed[slot[1]] : PackedPosition{}
    };
    const FastPotential lj(p);
    const NeighborRange range = ranges[source];
    float source_force[2][3] = {};
    [[maybe_unused]] float source_energy[2] = {};
    for (unsigned entry = range.first + warp; entry < range.end; entry += half_warps) {
        const unsigned long long mask = masks[entry];
        const Neighbor neighbor = neighbors[entry];
        const unsigned target = half_width * neighbor.cluster + j;
        const int other_id = ids[target];
        float target_force[3] = {};
        if (other_id >= 0 && ((mask >> lane) & 0x100000001ull) != 0) {
            const PackedPosition b = packed[target];
            const double* shift = shifts + 3 * neighbor.image;
            #pragma unroll
            for (unsigned part = 0; part < 2; ++part) {
                if (((mask >> (32 * part + lane)) & 1ull) == 0) continue;
                float f[3];
                float u;
                const PairResult result = fast_pair<sample>(coordinates, p, lj, cutoff, a[part], b,
                    shift, neighbor.image, id[part], other_id, error, f, u);
                if (result != PairResult::inside) continue;
                if constexpr (sample) source_energy[part] += u;
                #pragma unroll
                for (unsigned k = 0; k < 3; ++k) {
                    source_force[part][k] += f[k];
                    target_force[k] -= f[k];
                }
            }
        }
        // Sum the eight source rows for each target before touching global forces.
        #pragma unroll
        for (unsigned k = 0; k < 3; ++k) {
            target_force[k] += __shfl_down_sync(0xffffffffu, target_force[k], 16);
            target_force[k] += __shfl_down_sync(0xffffffffu, target_force[k], 8);
        }
        if (lane < half_width && other_id >= 0) add_half_force(forces, target, other_id, target_force, error);
    }

    __shared__ float source_partial[half_warps][half_width][3];
    [[maybe_unused]] __shared__ float energy_partial[half_warps][half_width];
    #pragma unroll
    for (unsigned part = 0; part < 2; ++part) {
        for (unsigned offset = half_width / 2; offset > 0; offset /= 2) {
            #pragma unroll
            for (unsigned k = 0; k < 3; ++k) {
                source_force[part][k] += __shfl_down_sync(0xffffffffu, source_force[part][k], offset, half_width);
            }
            if constexpr (sample) {
                source_energy[part] += __shfl_down_sync(0xffffffffu, source_energy[part], offset, half_width);
            }
        }
        if (j == 0) {
            const unsigned member = row + 4 * part;
            for (unsigned k = 0; k < 3; ++k) source_partial[warp][member][k] = source_force[part][k];
            if constexpr (sample) energy_partial[warp][member] = source_energy[part];
        }
    }
    __syncthreads();
    const unsigned member = threadIdx.x;
    if (member < half_width) {
        const unsigned output = half_width * source + member;
        const int atom = ids[output];
        if (atom < 0) return;
        float sum[3] = {};
        double energy = 0.0;
        for (unsigned w = 0; w < half_warps; ++w) {
            for (unsigned k = 0; k < 3; ++k) sum[k] += source_partial[w][member][k];
            if constexpr (sample) energy += energy_partial[w][member];
        }
        add_half_force(forces, output, atom, sum, error);
        rows[4 * static_cast<size_t>(output)] = energy;
    }
}
