#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstddef>

template <typename T> struct DeviceBuffer {
    T* data = nullptr;
    size_t capacity = 0;
    cudaError_t allocate(size_t count) {
        if (count <= capacity) return cudaSuccess;
        cudaError_t status = release();
        if (status == cudaSuccess) {
            status = cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T));
            if (status == cudaSuccess) capacity = count;
        }
        return status;
    }
    cudaError_t upload(const T* host, size_t count) {
        cudaError_t status = allocate(count);
        return status == cudaSuccess ? cudaMemcpy(data, host, count * sizeof(T), cudaMemcpyHostToDevice) : status;
    }
    cudaError_t release() {
        if (data == nullptr) return cudaSuccess;
        cudaError_t status = cudaFree(data);
        data = nullptr;
        capacity = 0;
        return status;
    }
    ~DeviceBuffer() { if (data != nullptr) cudaFree(data); }
};

__device__ void flag_error(unsigned* flags, int* pair, unsigned value, int i, int j) {
    unsigned previous = atomicOr(flags, value);
    if (previous == 0) {
        pair[0] = i;
        pair[1] = j;
    }
}

__device__ void cartesian(const double* p, const double* v, double* r) {
    r[0] = p[0] * v[0] + p[3] * v[1] + p[4] * v[2];
    r[1] = p[1] * v[1] + p[5] * v[2];
    r[2] = p[2] * v[2];
}

__device__ double norm2(const double* v) {
    return v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
}

struct Interaction {
    double energy;
    double radial_factor;
};

__device__ Interaction lj_f64(const double* p, double r2) {
    double r = sqrt(r2);
    double ratio2 = p[6] * p[6] / r2;
    double q = ratio2 * ratio2 * ratio2;
    double u6 = 4.0 * p[7] * q;
    double x = fmax(0.0, r - p[9]);
    double energy = u6 * (q - 1.0) - p[12] - x * x * x * (p[10] / 3.0 + x * p[11] / 4.0);
    double factor = 6.0 * u6 * (2.0 * q - 1.0) / r2 + x * x * (p[10] + x * p[11]) / r;
    return {energy, factor};
}

__device__ Interaction softcore_f64(const double* p, double r2) {
    const double sigma2 = p[6] * p[6];
    const double t = r2 / sigma2;
    const double inv = 1.0 / (p[13] + t * t * t);
    const double scale = 4.0 * p[7];  // epsilon is scaled by lambda on the host.
    const double r = sqrt(r2);
    const double x = fmax(0.0, r - p[9]);
    const double energy = scale * inv * (inv - 1.0) - p[12] - x * x * x * (p[10] / 3.0 + x * p[11] / 4.0);
    // (r/sigma)^6 / r^2 = (r^2/sigma^2)^2 / sigma^2, including at r=0.
    double factor = 6.0 * scale * (t * t / sigma2) * inv * inv * (2.0 * inv - 1.0);
    if (x > 0.0) factor += x * x * (p[10] + x * p[11]) / r;
    return {energy, factor};
}

__device__ void minimum_image(const double* p, const double* raw, double* best) {
    double center[3];
    center[2] = raw[2] / p[2];
    center[1] = (raw[1] - p[5] * center[2]) / p[1];
    center[0] = (raw[0] - p[3] * center[1] - p[4] * center[2]) / p[0];
    for (int k = 0; k < 3; ++k) center[k] = round(center[k]);
    double base[3], initial[3];
    cartesian(p, center, base);
    for (int k = 0; k < 3; ++k) best[k] = initial[k] = raw[k] - base[k];
    if (p[3] == 0.0 && p[4] == 0.0 && p[5] == 0.0) return;
    double best_square = norm2(best);
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
                double lattice[3] = {static_cast<double>(x), static_cast<double>(y), static_cast<double>(z)};
                double shift[3], candidate[3];
                cartesian(p, lattice, shift);
                for (int k = 0; k < 3; ++k) candidate[k] = initial[k] - shift[k];
                double square = norm2(candidate);
                if (square < best_square) {
                    best_square = square;
                    for (int k = 0; k < 3; ++k) best[k] = candidate[k];
                }
            }
        }
    }
}

__global__ void point_f64(const double* coordinates, int count, const double* p,
                          double* output, unsigned* flags, int* pair) {
    int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= count) return;
    double row[13] = {};
    for (int other = 0; other < count; ++other) {
        if (atom == other) continue;
        int i = min(atom, other), j = max(atom, other);
        double raw[3], d[3];
        for (int k = 0; k < 3; ++k) raw[k] = coordinates[3 * i + k] - coordinates[3 * j + k];
        minimum_image(p, raw, d);
        double r2 = norm2(d);
        if (!isfinite(r2)) { flag_error(flags, pair, 2, i, j); return; }
        if (r2 >= p[8] * p[8]) continue;
        if (r2 == 0.0) { flag_error(flags, pair, 1, i, j); return; }
        auto [energy, factor] = lj_f64(p, r2);
        if (!isfinite(energy) || !isfinite(factor)) { flag_error(flags, pair, 2, i, j); return; }
        row[0] += 0.5 * energy;
        for (int k = 0; k < 3; ++k) {
            double force = factor * d[k];
            if (!isfinite(force) || fabs(force) > 1.0e9) {
                flag_error(flags, pair, 4, i, j);
                return;
            }
            row[1 + k] += atom == i ? force : -force;
            for (int a = 0; a < 3; ++a) row[4 + 3 * a + k] -= 0.25 * d[a] * force;
        }
    }
    for (int k = 0; k < 13; ++k) {
        if (!isfinite(row[k])) { flag_error(flags, pair, 2, atom, atom); return; }
        output[13 * atom + k] = row[k];
    }
}

extern "C" int dynamol_cuda_point_f64(const double* coordinates, int count, const double* parameters,
                                     double* results, unsigned* flags, int* pair) {
    DeviceBuffer<double> positions, potential, output;
    DeviceBuffer<unsigned> status_flags;
    DeviceBuffer<int> error_pair;
    cudaError_t status = cudaSetDevice(0);
    if (status == cudaSuccess) status = positions.allocate(static_cast<size_t>(count) * 3);
    if (status == cudaSuccess) status = potential.allocate(13);
    if (status == cudaSuccess) status = output.allocate(static_cast<size_t>(count) * 13);
    if (status == cudaSuccess) status = status_flags.allocate(1);
    if (status == cudaSuccess) status = error_pair.allocate(2);
    if (status == cudaSuccess) status = cudaMemcpy(positions.data, coordinates, static_cast<size_t>(count) * 3 * sizeof(double), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(potential.data, parameters, 13 * sizeof(double), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemset(status_flags.data, 0, sizeof(unsigned));
    if (status == cudaSuccess) status = cudaMemset(error_pair.data, 0xff, 2 * sizeof(int));
    if (status == cudaSuccess) {
        point_f64<<<(count + 127) / 128, 128>>>(positions.data, count, potential.data, output.data, status_flags.data, error_pair.data);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) status = cudaMemcpy(flags, status_flags.data, sizeof(unsigned), cudaMemcpyDeviceToHost);
    if (status == cudaSuccess) status = cudaMemcpy(pair, error_pair.data, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    if (status == cudaSuccess && *flags == 0) status = cudaMemcpy(results, output.data, static_cast<size_t>(count) * 13 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaError_t releases[] = {error_pair.release(), status_flags.release(), output.release(), potential.release(), positions.release()};
    for (cudaError_t release : releases) {
        if (status == cudaSuccess) status = release;
    }
    return static_cast<int>(status);
}

struct Neighbor {
    unsigned cluster;
    unsigned image;
};

struct NeighborRange {
    unsigned first;
    unsigned end;
};

struct TiledError {
    unsigned flags;
    unsigned reason;
    int i;
    int j;
};

static_assert(sizeof(Neighbor) == 8 && sizeof(NeighborRange) == 8 && sizeof(TiledError) == 16);
static constexpr unsigned cluster_width = 4;
static constexpr unsigned threads_per_block = 128;
static constexpr double force_scale = 4294967296.0;
static constexpr double guard = 1.0e9;

__device__ void tiled_error(TiledError* error, unsigned reason, int i, int j) {
    if (atomicOr(&error->flags, reason) == 0) {
        error->reason = reason;
        error->i = i;
        error->j = j;
    }
}

__device__ bool accumulate_force(long long& sum, double force) {
    // The caller has checked finiteness and |force| <= 1e9 before conversion.
    long long delta = __double2ll_rn(force * force_scale);
    if ((delta > 0 && sum > LLONG_MAX - delta) || (delta < 0 && sum < LLONG_MIN - delta)) {
        return false;
    }
    sum += delta;
    return true;
}

struct SplitFloat {
    float leading;
    float trailing;

    __device__ static SplitFloat from_double(double value) {
        const float rounded = static_cast<float>(value);
        return {rounded, static_cast<float>(value - static_cast<double>(rounded))};
    }

    __device__ static SplitFloat normalize(float leading, float trailing) {
        const float sum = leading + trailing;
        return {sum, trailing - (sum - leading)};
    }

    __device__ SplitFloat operator*(SplitFloat other) const {
        const float top = leading * other.leading;
        const float residual = fmaf(leading, other.leading, -top)
                               + (leading * other.trailing + trailing * other.leading);
        return normalize(top, residual);
    }

    __device__ SplitFloat operator/(SplitFloat other) const {
        const float top = leading / other.leading;
        const float residual = fmaf(-top, other.leading, leading) + (trailing - top * other.trailing);
        return normalize(top, residual / other.leading);
    }
};

struct MixedPair {
    float energy;
    SplitFloat factor;
    bool compensated;
};

struct MixedInteraction {
    SplitFloat sigma2;
    SplitFloat epsilon24;
    float epsilon4;
    float start;
    float a;
    float b;
    float shift;

    __device__ explicit MixedInteraction(const double* p)
        : sigma2(SplitFloat::from_double(p[6] * p[6])), epsilon24(SplitFloat::from_double(24.0 * p[7])),
          epsilon4(static_cast<float>(4.0 * p[7])),
          start(static_cast<float>(p[9])), a(static_cast<float>(p[10])), b(static_cast<float>(p[11])),
          shift(static_cast<float>(p[12])) {}

    __device__ MixedPair evaluate(double distance2, float r2) const {
        const float x = fmaxf(0.0f, sqrtf(r2) - start);
        const float switch_energy = shift + x * x * x * (a / 3.0f + x * b / 4.0f);
        const float switch_force = x * x * (a + x * b) * rsqrtf(r2);
        if (r2 < sigma2.leading) {
            // Strong repulsion amplifies early f32 rounding through (sigma/r)^12.
            // Keep the residual in a second f32 until the Cartesian force is rounded.
            const SplitFloat squared = SplitFloat::from_double(distance2);
            const SplitFloat ratio = sigma2 / squared;
            const SplitFloat q = ratio * ratio * ratio;
            const float twice_q = 2.0f * q.leading;
            const SplitFloat repulsive = SplitFloat::normalize(twice_q, 2.0f * q.trailing - 1.0f);
            const SplitFloat factor = (epsilon24 * q * repulsive) / squared;
            return {epsilon4 * q.leading * (q.leading - 1.0f) - switch_energy,
                    SplitFloat::normalize(factor.leading, factor.trailing + switch_force), true};
        }
        const float ratio = sigma2.leading / r2;
        const float q = ratio * ratio * ratio;
        const float u6 = epsilon4 * q;
        const float factor = (6.0f * u6) * (2.0f * q - 1.0f) / r2 + switch_force;
        return {u6 * (q - 1.0f) - switch_energy, {factor, 0.0f}, false};
    }
};

__device__ bool resident_ready(TiledError* error, const unsigned* rebuild) {
    __shared__ unsigned ready;
    if (threadIdx.x == 0) {
        const unsigned flags = __nv_atomic_load_n(&error->flags, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
        ready = flags == 0 && *rebuild == 0;
    }
    __syncthreads();
    return ready != 0;
}

template <bool mixed, bool resident = false, bool softened = false>
__global__ void tiled_point(const double* coordinates, const int* ids, const NeighborRange* ranges,
                            const Neighbor* neighbors, const double* shifts, const double* p,
                            unsigned first, unsigned end, double* output, TiledError* error,
                            const unsigned* rebuild, const unsigned* masks) {
    if constexpr (resident) {
        if (!resident_ready(error, rebuild)) return;
    }
    constexpr int columns = resident ? 4 : 13;
    unsigned atom = first + blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= end) return;
    double* result = output + columns * static_cast<size_t>(atom);
    const int id = ids[atom];
    if (id < 0) {
        for (int k = 0; k < columns; ++k) result[k] = 0.0;
        return;
    }
    const size_t position_index = resident ? static_cast<size_t>(id) : atom;
    const double* position = coordinates + 3 * position_index;
    const NeighborRange range = ranges[atom / cluster_width];
    const double cutoff2 = p[8] * p[8];
    const MixedInteraction mixed_lj(p);
    double row[columns] = {};
    [[maybe_unused]] long long fixed[3] = {};
    for (unsigned entry = range.first; entry < range.end; ++entry) {
        const Neighbor neighbor = neighbors[entry];
        const double* shift = shifts + 3 * neighbor.image;
        const unsigned start = neighbor.cluster * cluster_width;
        unsigned lanes = 0xf;
        if constexpr (resident) lanes &= masks[entry] >> ((atom % cluster_width) * cluster_width);
        while (lanes != 0) {
            const unsigned other = start + static_cast<unsigned>(__ffs(static_cast<int>(lanes)) - 1);
            lanes &= lanes - 1;
            const int other_id = ids[other];
            if (other_id < 0 || other == atom) continue;
            const size_t other_index = resident ? static_cast<size_t>(other_id) : other;
            const double* other_pos = coordinates + 3 * other_index;
            double d[3];
            for (int k = 0; k < 3; ++k) d[k] = (position[k] - other_pos[k]) - shift[k];
            const double r2 = norm2(d);
            if (!isfinite(r2)) { tiled_error(error, 2, id, other_id); return; }
            if (r2 >= cutoff2) continue;
            if (r2 == 0.0 && !softened) {
                tiled_error(error, 1, min(id, other_id), max(id, other_id));
                return;
            }
            double energy, force[3];
            if constexpr (mixed) {
                // Check image and cutoff in f64, then round the short-range
                // squared distance and displacement once for f32 arithmetic.
                const float single_r2 = static_cast<float>(r2);
                if (single_r2 == 0.0f || !isfinite(single_r2)) {
                    tiled_error(error, 2, id, other_id);
                    return;
                }
                const MixedPair pair = mixed_lj.evaluate(r2, single_r2);
                energy = pair.energy;
                for (int k = 0; k < 3; ++k) {
                    force[k] = pair.compensated
                        ? (pair.factor * SplitFloat::from_double(d[k])).leading
                        : pair.factor.leading * static_cast<float>(d[k]);
                }
            } else {
                const Interaction pair = softened ? softcore_f64(p, r2) : lj_f64(p, r2);
                energy = pair.energy;
                for (int k = 0; k < 3; ++k) force[k] = pair.radial_factor * d[k];
            }
            row[0] += 0.5 * energy;
            for (int k = 0; k < 3; ++k) {
                const double component = force[k];
                if (!isfinite(component) || fabs(component) > guard) {
                    tiled_error(error, 4, min(id, other_id), max(id, other_id));
                    return;
                }
                if constexpr (mixed) {
                    if (!accumulate_force(fixed[k], component)) {
                        tiled_error(error, 8, id, other_id);
                        return;
                    }
                } else {
                    row[1 + k] += component;
                }
                if constexpr (!resident) {
                    // Two directions per physical pair. The virial itself is -1/2 r ⊗ F.
                    for (int a = 0; a < 3; ++a) row[4 + 3 * a + k] -= 0.25 * d[a] * component;
                }
            }
        }
    }
    if constexpr (mixed) {
        for (int k = 0; k < 3; ++k) row[1 + k] = static_cast<double>(fixed[k]) / force_scale;
    }
    for (int k = 0; k < columns; ++k) {
        if (!isfinite(row[k])) { tiled_error(error, 2, id, id); return; }
        result[k] = row[k];
    }
}

// Bound the work of each force launch on desktop GPUs shared with a display.
unsigned tiled_end(const NeighborRange* ranges, unsigned begin, unsigned clusters,
                   unsigned tile_pairs = cluster_width * cluster_width) {
    const unsigned limit = (8u * 1024u * 1024u) / tile_pairs;
    unsigned visits = 0;
    unsigned end = begin;
    for (; end < clusters; ++end) {
        const unsigned next = ranges[end].end - ranges[end].first;
        if (next > limit - visits) break;
        visits += next;
    }
    return end;
}

extern "C" int dynamol_cuda_tiled_point(const double* coordinates, const int* ids, const NeighborRange* ranges,
                                       unsigned clusters, const Neighbor* neighbors, unsigned neighbor_count,
                                       const double* shifts, const double* parameters, unsigned interaction,
                                       double* results, TiledError* error) {
    if (interaction > 2) return cudaErrorInvalidValue;
    DeviceBuffer<double> positions, images, potential, output;
    DeviceBuffer<int> stable_ids;
    DeviceBuffer<NeighborRange> candidate_ranges;
    DeviceBuffer<Neighbor> candidate_neighbors;
    DeviceBuffer<TiledError> device_error;
    const size_t slots = static_cast<size_t>(clusters) * cluster_width;
    cudaError_t status = cudaSetDevice(0);
    if (status == cudaSuccess) status = positions.upload(coordinates, slots * 3);
    if (status == cudaSuccess) status = stable_ids.upload(ids, slots);
    if (status == cudaSuccess) status = candidate_ranges.upload(ranges, clusters);
    if (status == cudaSuccess) status = candidate_neighbors.upload(neighbors, neighbor_count);
    if (status == cudaSuccess) status = images.upload(shifts, 27 * 3);
    if (status == cudaSuccess) status = potential.upload(parameters, interaction == 2 ? 14 : 13);
    if (status == cudaSuccess) status = output.allocate(slots * 13);
    if (status == cudaSuccess) status = device_error.allocate(1);
    if (status == cudaSuccess) status = cudaMemset(device_error.data, 0, sizeof(TiledError));

    for (unsigned begin = 0; status == cudaSuccess && begin < clusters;) {
        const unsigned end = tiled_end(ranges, begin, clusters);
        if (begin == end) { status = cudaErrorInvalidConfiguration; break; }
        const unsigned first_slot = begin * cluster_width, end_slot = end * cluster_width;
        const unsigned blocks = (end_slot - first_slot + 127) / 128;
        auto kernel = tiled_point<false>;
        if (interaction == 1) kernel = tiled_point<true>;
        if (interaction == 2) kernel = tiled_point<false, false, true>;
        kernel<<<blocks, 128>>>(positions.data, stable_ids.data, candidate_ranges.data, candidate_neighbors.data,
                                images.data, potential.data, first_slot, end_slot, output.data, device_error.data, nullptr, nullptr);
        status = cudaGetLastError();
        if (status == cudaSuccess) status = cudaMemcpy(error, device_error.data, sizeof(TiledError), cudaMemcpyDeviceToHost);
        if (status == cudaSuccess && error->flags != 0) break;
        begin = end;
    }
    if (status == cudaSuccess && error->flags == 0) {
        status = cudaMemcpy(results, output.data, slots * 13 * sizeof(double), cudaMemcpyDeviceToHost);
    }
    cudaError_t releases[] = {device_error.release(), output.release(), potential.release(), images.release(),
                              candidate_neighbors.release(), candidate_ranges.release(), stable_ids.release(), positions.release()};
    for (cudaError_t release : releases) {
        if (status == cudaSuccess) status = release;
    }
    return static_cast<int>(status);
}

#include "resident_nve.cuh"
