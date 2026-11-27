#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

template <typename T> struct DeviceBuffer {
    T* data = nullptr;
    cudaError_t allocate(size_t count) {
        return cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T));
    }
    cudaError_t release() {
        if (data == nullptr) return cudaSuccess;
        cudaError_t status = cudaFree(data);
        data = nullptr;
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
        double r = sqrt(r2);
        double ratio2 = p[6] * p[6] / r2;
        double q = ratio2 * ratio2 * ratio2;
        double u6 = 4.0 * p[7] * q;
        double x = fmax(0.0, r - p[9]);
        double energy = u6 * (q - 1.0) - p[12] - x * x * x * (p[10] / 3.0 + x * p[11] / 4.0);
        double factor = 6.0 * u6 * (2.0 * q - 1.0) / r2 + x * x * (p[10] + x * p[11]) / r;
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
