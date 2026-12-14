// Clean-room CUDA kernels for M2 bonded, M3A SPME (cuFFT) + LINCS/Leap-frog,
// M3B 2D film 3dc + dual 9-3 Z-walls, and M5 158k OPV GPU stress benchmark.
// Strictly follows PHYSICS_SPEC.md units (nm, ps, amu, kJ/mol, e) and safety guards.

#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFElec = 138.935457644382;
constexpr double kWallHardGuardNm = 0.05;

struct CellMat {
    double ax, by, cz;
    double bx, cx, cy;
};

__device__ __forceinline__ void mic_vec(const CellMat& c, double dx, double dy, double dz,
                                        double& ox, double& oy, double& oz) {
    // Fractional coordinates for lower-triangular H:
    // sz = dz / cz
    // sy = (dy - cy * sz) / by
    // sx = (dx - bx * sy - cx * sz) / ax
    double sz = dz / c.cz;
    double sy = (dy - c.cy * sz) / c.by;
    double sx = (dx - c.bx * sy - c.cx * sz) / c.ax;
    double nz = rint(sz);
    double ny = rint(sy);
    double nx = rint(sx);
    ox = dx - (c.ax * nx + c.bx * ny + c.cx * nz);
    oy = dy - (c.by * ny + c.cy * nz);
    oz = dz - (c.cz * nz);
}

__device__ __forceinline__ void add_pair_virial(double* vir, double dx, double dy, double dz,
                                                double fx, double fy, double fz) {
    atomicAdd(&vir[0], -0.5 * dx * fx);
    atomicAdd(&vir[1], -0.5 * dx * fy);
    atomicAdd(&vir[2], -0.5 * dx * fz);
    atomicAdd(&vir[3], -0.5 * dy * fx);
    atomicAdd(&vir[4], -0.5 * dy * fy);
    atomicAdd(&vir[5], -0.5 * dy * fz);
    atomicAdd(&vir[6], -0.5 * dz * fx);
    atomicAdd(&vir[7], -0.5 * dz * fy);
    atomicAdd(&vir[8], -0.5 * dz * fz);
}

// ============================================================================
// 1. M2 BONDED KERNELS (bonds/1, angles/1, dihedrals/4 & 9)
// ============================================================================

struct BondGpu {
    int32_t i, j;
    double r0, k;
};

struct AngleGpu {
    int32_t i, j, k;
    double theta0, k_theta;
};

struct DihedralGpu {
    int32_t i, j, k, l;
    double phi0, k_phi;
    int32_t mult;
};

__global__ void kernel_bonds(const double* pos, const BondGpu* bonds, int n_bonds,
                             CellMat cell, double* forces, double* energy, double* virial,
                             uint32_t* err_flag) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bonds) return;
    BondGpu b = bonds[idx];
    double dx, dy, dz;
    mic_vec(cell,
            pos[3 * b.i] - pos[3 * b.j],
            pos[3 * b.i + 1] - pos[3 * b.j + 1],
            pos[3 * b.i + 2] - pos[3 * b.j + 2],
            dx, dy, dz);
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (r < 1e-12 || !isfinite(r)) {
        atomicOr(err_flag, 1u);
        return;
    }
    double dr = r - b.r0;
    double u = 0.5 * b.k * dr * dr;
    double f_over_r = -b.k * dr / r;
    double fx = f_over_r * dx;
    double fy = f_over_r * dy;
    double fz = f_over_r * dz;
    atomicAdd(energy, u);
    atomicAdd(&forces[3 * b.i], fx);
    atomicAdd(&forces[3 * b.i + 1], fy);
    atomicAdd(&forces[3 * b.i + 2], fz);
    atomicAdd(&forces[3 * b.j], -fx);
    atomicAdd(&forces[3 * b.j + 1], -fy);
    atomicAdd(&forces[3 * b.j + 2], -fz);
    add_pair_virial(virial, dx, dy, dz, fx, fy, fz);
}

__global__ void kernel_angles(const double* pos, const AngleGpu* angles, int n_angles,
                              CellMat cell, double* forces, double* energy, double* virial,
                              uint32_t* err_flag) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_angles) return;
    AngleGpu a = angles[idx];
    double rij_x, rij_y, rij_z, rkj_x, rkj_y, rkj_z;
    mic_vec(cell,
            pos[3 * a.i] - pos[3 * a.j],
            pos[3 * a.i + 1] - pos[3 * a.j + 1],
            pos[3 * a.i + 2] - pos[3 * a.j + 2],
            rij_x, rij_y, rij_z);
    mic_vec(cell,
            pos[3 * a.k] - pos[3 * a.j],
            pos[3 * a.k + 1] - pos[3 * a.j + 1],
            pos[3 * a.k + 2] - pos[3 * a.j + 2],
            rkj_x, rkj_y, rkj_z);
    double r1 = sqrt(rij_x * rij_x + rij_y * rij_y + rij_z * rij_z);
    double r2 = sqrt(rkj_x * rkj_x + rkj_y * rkj_y + rkj_z * rkj_z);
    if (r1 < 1e-12 || r2 < 1e-12) {
        atomicOr(err_flag, 2u);
        return;
    }
    double u1x = rij_x / r1, u1y = rij_y / r1, u1z = rij_z / r1;
    double u2x = rkj_x / r2, u2y = rkj_y / r2, u2z = rkj_z / r2;
    double cos_t = fmax(-1.0, fmin(1.0, u1x * u2x + u1y * u2y + u1z * u2z));
    double sin_t = sqrt(fmax(0.0, 1.0 - cos_t * cos_t));
    if (sin_t < 1e-10) {
        atomicOr(err_flag, 2u);
        return;
    }
    double theta = acos(cos_t);
    double dt = theta - a.theta0;
    double u = 0.5 * a.k_theta * dt * dt;
    double pref = a.k_theta * dt / sin_t;
    double fi_x = pref * (u2x - cos_t * u1x) / r1;
    double fi_y = pref * (u2y - cos_t * u1y) / r1;
    double fi_z = pref * (u2z - cos_t * u1z) / r1;
    double fk_x = pref * (u1x - cos_t * u2x) / r2;
    double fk_y = pref * (u1y - cos_t * u2y) / r2;
    double fk_z = pref * (u1z - cos_t * u2z) / r2;
    atomicAdd(energy, u);
    atomicAdd(&forces[3 * a.i], fi_x);
    atomicAdd(&forces[3 * a.i + 1], fi_y);
    atomicAdd(&forces[3 * a.i + 2], fi_z);
    atomicAdd(&forces[3 * a.k], fk_x);
    atomicAdd(&forces[3 * a.k + 1], fk_y);
    atomicAdd(&forces[3 * a.k + 2], fk_z);
    atomicAdd(&forces[3 * a.j], -(fi_x + fk_x));
    atomicAdd(&forces[3 * a.j + 1], -(fi_y + fk_y));
    atomicAdd(&forces[3 * a.j + 2], -(fi_z + fk_z));
    add_pair_virial(virial, rij_x, rij_y, rij_z, fi_x, fi_y, fi_z);
    add_pair_virial(virial, rkj_x, rkj_y, rkj_z, fk_x, fk_y, fk_z);
}

__global__ void kernel_dihedrals(const double* pos, const DihedralGpu* dihs, int n_dihs,
                                 CellMat cell, double* forces, double* energy, double* virial,
                                 uint32_t* err_flag) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dihs) return;
    DihedralGpu d = dihs[idx];
    double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    // b1 = r_i - r_j, b2 = r_k - r_j, b3 = r_l - r_k (Blondel & Karplus convention)
    mic_vec(cell, pos[3*d.i]-pos[3*d.j], pos[3*d.i+1]-pos[3*d.j+1], pos[3*d.i+2]-pos[3*d.j+2], b1x, b1y, b1z);
    mic_vec(cell, pos[3*d.k]-pos[3*d.j], pos[3*d.k+1]-pos[3*d.j+1], pos[3*d.k+2]-pos[3*d.j+2], b2x, b2y, b2z);
    mic_vec(cell, pos[3*d.l]-pos[3*d.k], pos[3*d.l+1]-pos[3*d.k+1], pos[3*d.l+2]-pos[3*d.k+2], b3x, b3y, b3z);

    // m = b1 x b2, n = b3 x b2 -> standard GROMACS: F = b1 x (-b2), G = b2 x b3
    // Using m = (-b1) x b2 = (r_j - r_i) x (r_k - r_j), n = b2 x b3
    double mx = (-b1y) * b2z - (-b1z) * b2y;
    double my = (-b1z) * b2x - (-b1x) * b2z;
    double mz = (-b1x) * b2y - (-b1y) * b2x;
    double nx = b2y * b3z - b2z * b3y;
    double ny = b2z * b3x - b2x * b3z;
    double nz = b2x * b3y - b2y * b3x;
    double m2 = mx * mx + my * my + mz * mz;
    double n2 = nx * nx + ny * ny + nz * nz;
    double b2_norm = sqrt(b2x * b2x + b2y * b2y + b2z * b2z);
    if (m2 < 1e-20 || n2 < 1e-20 || b2_norm < 1e-12) {
        atomicOr(err_flag, 4u);
        return;
    }
    double cos_num = mx * nx + my * ny + mz * nz;
    double sin_num = b2_norm * ((-b1x) * nx + (-b1y) * ny + (-b1z) * nz);
    double phi = atan2(sin_num, cos_num);
    double arg = static_cast<double>(d.mult) * phi - d.phi0;
    double u = d.k_phi * (1.0 + cos(arg));
    double du_dphi = -d.k_phi * static_cast<double>(d.mult) * sin(arg);

    double fi_scale = du_dphi * b2_norm / m2;
    double fl_scale = -du_dphi * b2_norm / n2;
    double fi_x = fi_scale * mx, fi_y = fi_scale * my, fi_z = fi_scale * mz;
    double fl_x = fl_scale * nx, fl_y = fl_scale * ny, fl_z = fl_scale * nz;

    double b2_sq = b2_norm * b2_norm;
    double dot12 = (b1x * b2x + b1y * b2y + b1z * b2z) / b2_sq;
    double dot32 = (b3x * b2x + b3y * b2y + b3z * b2z) / b2_sq;
    double fj_x = (dot12 - 1.0) * fi_x + dot32 * fl_x;
    double fj_y = (dot12 - 1.0) * fi_y + dot32 * fl_y;
    double fj_z = (dot12 - 1.0) * fi_z + dot32 * fl_z;
    double fk_x = -(fi_x + fj_x + fl_x);
    double fk_y = -(fi_y + fj_y + fl_y);
    double fk_z = -(fi_z + fj_z + fl_z);

    atomicAdd(energy, u);
    atomicAdd(&forces[3 * d.i], fi_x); atomicAdd(&forces[3 * d.i + 1], fi_y); atomicAdd(&forces[3 * d.i + 2], fi_z);
    atomicAdd(&forces[3 * d.j], fj_x); atomicAdd(&forces[3 * d.j + 1], fj_y); atomicAdd(&forces[3 * d.j + 2], fj_z);
    atomicAdd(&forces[3 * d.k], fk_x); atomicAdd(&forces[3 * d.k + 1], fk_y); atomicAdd(&forces[3 * d.k + 2], fk_z);
    atomicAdd(&forces[3 * d.l], fl_x); atomicAdd(&forces[3 * d.l + 1], fl_y); atomicAdd(&forces[3 * d.l + 2], fl_z);
    // Pairwise virial using local connected displacements relative to j
    add_pair_virial(virial, b1x, b1y, b1z, fi_x, fi_y, fi_z);
    add_pair_virial(virial, b2x, b2y, b2z, fk_x + fl_x, fk_y + fl_y, fk_z + fl_z);
    add_pair_virial(virial, b3x, b3y, b3z, fl_x, fl_y, fl_z);
}

// ============================================================================
// 2. M3B 2D FILM KERNELS (3dc dipole correction & dual 9-3 Z-walls)
// ============================================================================

__global__ void kernel_3dc_dipole(const double* pos, const double* q, int n, double lz,
                                  double* d_mz, uint32_t* err_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double z = pos[3 * i + 2];
    if (z <= 0.0 || z >= lz || !isfinite(z)) {
        atomicOr(err_flag, 1u);
        return;
    }
    atomicAdd(d_mz, q[i] * z);
}

__global__ void kernel_3dc_forces(const double* q, int n, double f_coeff, double* forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    forces[3 * i + 2] += f_coeff * q[i];
}

__device__ __forceinline__ void wall_93_raw(double d, double sigma, double eps, double rho,
                                            double& u, double& fd) {
    double pref = (2.0 / 3.0) * kPi * rho * eps * sigma * sigma * sigma;
    double sr = sigma / d;
    double sr3 = sr * sr * sr;
    double sr9 = sr3 * sr3 * sr3;
    u = pref * ((2.0 / 15.0) * sr9 - sr3);
    fd = pref * (1.2 * sr9 - 3.0 * sr3) / d;
}

__global__ void kernel_zwalls(const double* pos, const double* sigmas, const double* epsilons,
                              int n, double lz, int enable_bot, int enable_top,
                              double rho, double cutoff, double r_linpot,
                              double* forces, double* energy, double* vir_zz, uint32_t* err_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double z = pos[3 * i + 2];
    double sig = sigmas[i];
    double eps = epsilons[i];
    double u_cut = 0.0, fd_cut = 0.0;
    wall_93_raw(cutoff, sig, eps, rho, u_cut, fd_cut);

    double dists[2] = { z, lz - z };
    double signs[2] = { 1.0, -1.0 };
    int enabled[2] = { enable_bot, enable_top };
    double u_sum = 0.0, fz_sum = 0.0, vzz_sum = 0.0;
    for (int w = 0; w < 2; ++w) {
        if (!enabled[w]) continue;
        double d = dists[w];
        if (d < kWallHardGuardNm || !isfinite(d)) {
            atomicOr(err_flag, 1u);
            return;
        }
        if (d >= cutoff) continue;
        double u = 0.0, fd = 0.0;
        if (r_linpot > 0.0 && d < r_linpot) {
            double u_lin = 0.0, f_lin = 0.0;
            wall_93_raw(r_linpot, sig, eps, rho, u_lin, f_lin);
            u = (u_lin - u_cut) - f_lin * (d - r_linpot);
            fd = f_lin;
        } else {
            double u_raw = 0.0;
            wall_93_raw(d, sig, eps, rho, u_raw, fd);
            u = u_raw - u_cut;
        }
        u_sum += u;
        fz_sum += signs[w] * fd;
        vzz_sum -= 0.5 * d * fd;
    }
    forces[3 * i + 2] += fz_sum;
    if (u_sum != 0.0) atomicAdd(energy, u_sum);
    if (vzz_sum != 0.0) atomicAdd(vir_zz, vzz_sum);
}

// ============================================================================
// 3. M3A SPME (cuFFT) GPU KERNELS (4th-order B-spline + CUFFT_Z2Z)
// ============================================================================

__device__ __forceinline__ void bspline4(double w, double m[4], double dm[4]) {
    double w2 = w * w;
    double w3 = w2 * w;
    double omw = 1.0 - w;
    double omw2 = omw * omw;
    double omw3 = omw2 * omw;
    m[0] = w3 / 6.0;
    m[1] = (-3.0 * w3 + 3.0 * w2 + 3.0 * w + 1.0) / 6.0;
    m[2] = (3.0 * w3 - 6.0 * w2 + 4.0) / 6.0;
    m[3] = omw3 / 6.0;
    dm[0] = 0.5 * w2;
    dm[1] = -1.5 * w2 + w + 0.5;
    dm[2] = 1.5 * w2 - 2.0 * w;
    dm[3] = -0.5 * omw2;
}

__global__ void kernel_spme_spread(const double* pos, const double* q, int n,
                                   CellMat cell, int nx, int ny, int nz,
                                   cufftDoubleComplex* grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double qi = q[i];
    if (qi == 0.0) return;
    double rx = pos[3 * i], ry = pos[3 * i + 1], rz = pos[3 * i + 2];
    double sz = rz / cell.cz;
    double sy = (ry - cell.cy * sz) / cell.by;
    double sx = (rx - cell.bx * sy - cell.cx * sz) / cell.ax;
    double ux = (sx - floor(sx)) * nx;
    double uy = (sy - floor(sy)) * ny;
    double uz = (sz - floor(sz)) * nz;
    int bx = static_cast<int>(floor(ux));
    int by = static_cast<int>(floor(uy));
    int bz = static_cast<int>(floor(uz));
    double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4(ux - floor(ux), mx, dmx);
    bspline4(uy - floor(uy), my, dmy);
    bspline4(uz - floor(uz), mz, dmz);
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        double qx = qi * mx[ix];
        for (int iy = 0; iy < 4; ++iy) {
            int gy = (by - iy) % ny; if (gy < 0) gy += ny;
            double qxy = qx * my[iy];
            int row = (gx * ny + gy) * nz;
            for (int iz = 0; iz < 4; ++iz) {
                int gz = (bz - iz) % nz; if (gz < 0) gz += nz;
                atomicAdd(&grid[row + gz].x, qxy * mz[iz]);
            }
        }
    }
}

__global__ void kernel_spme_kspace(cufftDoubleComplex* grid, int nx, int ny, int nz,
                                   const double* bx_mod, const double* by_mod, const double* bz_mod,
                                   CellMat cell, double beta, double* energy_rec, double* virial) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nx * ny * nz;
    if (tid >= total) return;
    if (tid == 0) {
        grid[0].x = 0.0;
        grid[0].y = 0.0;
        return;
    }
    int iz = tid % nz;
    int tmp = tid / nz;
    int iy = tmp % ny;
    int ix = tmp / ny;
    bool is_tric = (fabs(cell.bx) > 1e-12 || fabs(cell.cx) > 1e-12 || fabs(cell.cy) > 1e-12);
    bool is_nyq = (((nx & 1) == 0 && ix == (nx >> 1))
                || ((ny & 1) == 0 && iy == (ny >> 1))
                || ((nz & 1) == 0 && iz == (nz >> 1)));
    if (is_tric && is_nyq) {
        grid[tid].x = 0.0;
        grid[tid].y = 0.0;
        return;
    }

    double kx_i = (ix <= nx / 2) ? static_cast<double>(ix) : static_cast<double>(ix - nx);
    double ky_i = (iy <= ny / 2) ? static_cast<double>(iy) : static_cast<double>(iy - ny);
    double kz_i = (iz <= nz / 2) ? static_cast<double>(iz) : static_cast<double>(iz - nz);

    // inv_h rows for lower-triangular H:
    double ih00 = 1.0 / cell.ax;
    double ih01 = -cell.bx / (cell.ax * cell.by);
    double ih02 = (cell.bx * cell.cy - cell.by * cell.cx) / (cell.ax * cell.by * cell.cz);
    double ih11 = 1.0 / cell.by;
    double ih12 = -cell.cy / (cell.by * cell.cz);
    double ih22 = 1.0 / cell.cz;

    double kx = 2.0 * kPi * (ih00 * kx_i);
    double ky = 2.0 * kPi * (ih01 * kx_i + ih11 * ky_i);
    double kz = 2.0 * kPi * (ih02 * kx_i + ih12 * ky_i + ih22 * kz_i);
    double k2 = kx * kx + ky * ky + kz * kz;
    double vol = cell.ax * cell.by * cell.cz;
    double g = (2.0 * kPi * kFElec / vol) * exp(-k2 / (4.0 * beta * beta)) / k2
               * bx_mod[ix] * by_mod[iy] * bz_mod[iz];

    cufftDoubleComplex qk = grid[tid];
    double norm2 = qk.x * qk.x + qk.y * qk.y;
    double e_term = g * norm2;
    atomicAdd(energy_rec, e_term);

    double vf = 2.0 / k2 + 1.0 / (2.0 * beta * beta);
    double kv[3] = { kx, ky, kz };
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            double delta = (a == b) ? 1.0 : 0.0;
            atomicAdd(&virial[3 * a + b], 0.5 * e_term * (vf * kv[a] * kv[b] - delta));
        }
    }
    // Scale by 2*g (note: cuFFT INVERSE is unnormalized, so IFFT already has the N_grid factor!)
    double scale = 2.0 * g;
    grid[tid].x = qk.x * scale;
    grid[tid].y = qk.y * scale;
}

__global__ void kernel_spme_gather(const double* pos, const double* q, int n,
                                   CellMat cell, int nx, int ny, int nz,
                                   const cufftDoubleComplex* phi_grid, double* forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double qi = q[i];
    if (qi == 0.0) return;
    double rx = pos[3 * i], ry = pos[3 * i + 1], rz = pos[3 * i + 2];
    double sz = rz / cell.cz;
    double sy = (ry - cell.cy * sz) / cell.by;
    double sx = (rx - cell.bx * sy - cell.cx * sz) / cell.ax;
    double ux = (sx - floor(sx)) * nx;
    double uy = (sy - floor(sy)) * ny;
    double uz = (sz - floor(sz)) * nz;
    int bx = static_cast<int>(floor(ux));
    int by = static_cast<int>(floor(uy));
    int bz = static_cast<int>(floor(uz));
    double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4(ux - floor(ux), mx, dmx);
    bspline4(uy - floor(uy), my, dmy);
    bspline4(uz - floor(uz), mz, dmz);

    double gux = 0.0, guy = 0.0, guz = 0.0;
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        for (int iy = 0; iy < 4; ++iy) {
            int gy = (by - iy) % ny; if (gy < 0) gy += ny;
            int row = (gx * ny + gy) * nz;
            for (int iz = 0; iz < 4; ++iz) {
                int gz = (bz - iz) % nz; if (gz < 0) gz += nz;
                double phi = phi_grid[row + gz].x;
                gux += dmx[ix] * my[iy] * mz[iz] * phi;
                guy += mx[ix] * dmy[iy] * mz[iz] * phi;
                guz += mx[ix] * my[iy] * dmz[iz] * phi;
            }
        }
    }
    double gsx = gux * nx;
    double gsy = guy * ny;
    double gsz = guz * nz;

    double ih00 = 1.0 / cell.ax;
    double ih01 = -cell.bx / (cell.ax * cell.by);
    double ih02 = (cell.bx * cell.cy - cell.by * cell.cx) / (cell.ax * cell.by * cell.cz);
    double ih11 = 1.0 / cell.by;
    double ih12 = -cell.cy / (cell.by * cell.cz);
    double ih22 = 1.0 / cell.cz;

    forces[3 * i]     -= qi * (ih00 * gsx);
    forces[3 * i + 1] -= qi * (ih01 * gsx + ih11 * gsy);
    forces[3 * i + 2] -= qi * (ih02 * gsx + ih12 * gsy + ih22 * gsz);
}

void compute_bspline4_moduli(int k_dim, std::vector<double>& out) {
    out.resize(k_dim);
    constexpr double m4[3] = { 1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0 };
    for (int m = 0; m < k_dim; ++m) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < 3; ++j) {
            double ang = 2.0 * kPi * static_cast<double>(m * j) / static_cast<double>(k_dim);
            re += m4[j] * cos(ang);
            im += m4[j] * sin(ang);
        }
        out[m] = 1.0 / (re * re + im * im);
    }
}

} // namespace

extern "C" {

int dynamol_cuda_bonded_f64(
    const double* h_pos, int n_atoms, const double* cell_params,
    const BondGpu* h_bonds, int n_bonds,
    const AngleGpu* h_angles, int n_angles,
    const DihedralGpu* h_dihs, int n_dihs,
    double* h_forces, double* h_energy, double* h_virial, uint32_t* h_err_flag
) {
    CellMat cell{cell_params[0], cell_params[1], cell_params[2],
                 cell_params[3], cell_params[4], cell_params[5]};
    double *d_pos = nullptr, *d_forces = nullptr, *d_energy = nullptr, *d_virial = nullptr;
    uint32_t* d_err = nullptr;
    BondGpu* d_bonds = nullptr;
    AngleGpu* d_angles = nullptr;
    DihedralGpu* d_dihs = nullptr;

    cudaError_t st = cudaMalloc(&d_pos, sizeof(double) * 3 * n_atoms);
    if (st != cudaSuccess) return static_cast<int>(st);
    cudaMalloc(&d_forces, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&d_energy, sizeof(double));
    cudaMalloc(&d_virial, sizeof(double) * 9);
    cudaMalloc(&d_err, sizeof(uint32_t));

    cudaMemcpy(d_pos, h_pos, sizeof(double) * 3 * n_atoms, cudaMemcpyHostToDevice);
    cudaMemset(d_forces, 0, sizeof(double) * 3 * n_atoms);
    cudaMemset(d_energy, 0, sizeof(double));
    cudaMemset(d_virial, 0, sizeof(double) * 9);
    cudaMemset(d_err, 0, sizeof(uint32_t));

    if (n_bonds > 0) {
        cudaMalloc(&d_bonds, sizeof(BondGpu) * n_bonds);
        cudaMemcpy(d_bonds, h_bonds, sizeof(BondGpu) * n_bonds, cudaMemcpyHostToDevice);
        kernel_bonds<<<(n_bonds + 255) / 256, 256>>>(d_pos, d_bonds, n_bonds, cell, d_forces, d_energy, d_virial, d_err);
    }
    if (n_angles > 0) {
        cudaMalloc(&d_angles, sizeof(AngleGpu) * n_angles);
        cudaMemcpy(d_angles, h_angles, sizeof(AngleGpu) * n_angles, cudaMemcpyHostToDevice);
        kernel_angles<<<(n_angles + 255) / 256, 256>>>(d_pos, d_angles, n_angles, cell, d_forces, d_energy, d_virial, d_err);
    }
    if (n_dihs > 0) {
        cudaMalloc(&d_dihs, sizeof(DihedralGpu) * n_dihs);
        cudaMemcpy(d_dihs, h_dihs, sizeof(DihedralGpu) * n_dihs, cudaMemcpyHostToDevice);
        kernel_dihedrals<<<(n_dihs + 255) / 256, 256>>>(d_pos, d_dihs, n_dihs, cell, d_forces, d_energy, d_virial, d_err);
    }
    st = cudaDeviceSynchronize();
    cudaMemcpy(h_forces, d_forces, sizeof(double) * 3 * n_atoms, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_energy, d_energy, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_virial, d_virial, sizeof(double) * 9, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_err_flag, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    if (d_bonds) cudaFree(d_bonds);
    if (d_angles) cudaFree(d_angles);
    if (d_dihs) cudaFree(d_dihs);
    cudaFree(d_pos); cudaFree(d_forces); cudaFree(d_energy); cudaFree(d_virial); cudaFree(d_err);
    return static_cast<int>(st);
}

int dynamol_cuda_3dc_f64(
    const double* h_pos, const double* h_q, int n_atoms,
    const double* cell_params, double ewald_zfac,
    double* h_forces, double* h_energy, double* h_virial, uint32_t* h_err_flag
) {
    double *d_pos = nullptr, *d_q = nullptr, *d_forces = nullptr, *d_mz = nullptr;
    uint32_t* d_err = nullptr;
    cudaError_t st = cudaMalloc(&d_pos, sizeof(double) * 3 * n_atoms);
    if (st != cudaSuccess) return static_cast<int>(st);
    cudaMalloc(&d_q, sizeof(double) * n_atoms);
    cudaMalloc(&d_forces, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&d_mz, sizeof(double));
    cudaMalloc(&d_err, sizeof(uint32_t));

    cudaMemcpy(d_pos, h_pos, sizeof(double) * 3 * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemset(d_forces, 0, sizeof(double) * 3 * n_atoms);
    cudaMemset(d_mz, 0, sizeof(double));
    cudaMemset(d_err, 0, sizeof(uint32_t));

    int blocks = (n_atoms + 255) / 256;
    kernel_3dc_dipole<<<blocks, 256>>>(d_pos, d_q, n_atoms, cell_params[2], d_mz, d_err);
    cudaDeviceSynchronize();
    uint32_t err = 0;
    double mz = 0.0;
    cudaMemcpy(&err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&mz, d_mz, sizeof(double), cudaMemcpyDeviceToHost);
    *h_err_flag = err;
    if (err == 0) {
        double vol_ext = cell_params[0] * cell_params[1] * cell_params[2] * ewald_zfac;
        double pref = (2.0 * kPi / vol_ext) * kFElec;
        double u = pref * mz * mz;
        double f_coeff = -2.0 * pref * mz;
        kernel_3dc_forces<<<blocks, 256>>>(d_q, n_atoms, f_coeff, d_forces);
        st = cudaDeviceSynchronize();
        cudaMemcpy(h_forces, d_forces, sizeof(double) * 3 * n_atoms, cudaMemcpyDeviceToHost);
        *h_energy = u;
        for (int k = 0; k < 9; ++k) h_virial[k] = 0.0;
        h_virial[0] = -0.5 * u;
        h_virial[4] = -0.5 * u;
        h_virial[8] =  0.5 * u;
    }
    cudaFree(d_pos); cudaFree(d_q); cudaFree(d_forces); cudaFree(d_mz); cudaFree(d_err);
    return static_cast<int>(st);
}

int dynamol_cuda_zwalls_f64(
    const double* h_pos, const double* h_sig, const double* h_eps, int n_atoms,
    double lz, int enable_bot, int enable_top, double rho, double cutoff, double r_linpot,
    double* h_forces, double* h_energy, double* h_vir_zz, uint32_t* h_err_flag
) {
    double *d_pos = nullptr, *d_sig = nullptr, *d_eps = nullptr, *d_forces = nullptr;
    double *d_energy = nullptr, *d_vzz = nullptr;
    uint32_t* d_err = nullptr;
    cudaError_t st = cudaMalloc(&d_pos, sizeof(double) * 3 * n_atoms);
    if (st != cudaSuccess) return static_cast<int>(st);
    cudaMalloc(&d_sig, sizeof(double) * n_atoms);
    cudaMalloc(&d_eps, sizeof(double) * n_atoms);
    cudaMalloc(&d_forces, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&d_energy, sizeof(double));
    cudaMalloc(&d_vzz, sizeof(double));
    cudaMalloc(&d_err, sizeof(uint32_t));

    cudaMemcpy(d_pos, h_pos, sizeof(double) * 3 * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sig, h_sig, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_eps, h_eps, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemset(d_forces, 0, sizeof(double) * 3 * n_atoms);
    cudaMemset(d_energy, 0, sizeof(double));
    cudaMemset(d_vzz, 0, sizeof(double));
    cudaMemset(d_err, 0, sizeof(uint32_t));

    kernel_zwalls<<<(n_atoms + 255) / 256, 256>>>(
        d_pos, d_sig, d_eps, n_atoms, lz, enable_bot, enable_top,
        rho, cutoff, r_linpot, d_forces, d_energy, d_vzz, d_err);
    st = cudaDeviceSynchronize();
    cudaMemcpy(h_forces, d_forces, sizeof(double) * 3 * n_atoms, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_energy, d_energy, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vir_zz, d_vzz, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_err_flag, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_pos); cudaFree(d_sig); cudaFree(d_eps); cudaFree(d_forces);
    cudaFree(d_energy); cudaFree(d_vzz); cudaFree(d_err);
    return static_cast<int>(st);
}

int dynamol_cuda_spme_recip_cufft(
    const double* h_pos, const double* h_q, int n_atoms,
    const double* cell_params, int nx, int ny, int nz, double beta,
    double* h_forces, double* h_energy_rec, double* h_virial,
    uint64_t* h_vram_used_bytes
) {
    CellMat cell{cell_params[0], cell_params[1], cell_params[2],
                 cell_params[3], cell_params[4], cell_params[5]};
    int total = nx * ny * nz;
    std::vector<double> bx_h, by_h, bz_h;
    compute_bspline4_moduli(nx, bx_h);
    compute_bspline4_moduli(ny, by_h);
    compute_bspline4_moduli(nz, bz_h);

    double *d_pos = nullptr, *d_q = nullptr, *d_forces = nullptr;
    double *d_bx = nullptr, *d_by = nullptr, *d_bz = nullptr;
    double *d_energy = nullptr, *d_virial = nullptr;
    cufftDoubleComplex* d_grid = nullptr;

    cudaError_t st = cudaMalloc(&d_pos, sizeof(double) * 3 * n_atoms);
    if (st != cudaSuccess) return static_cast<int>(st);
    cudaMalloc(&d_q, sizeof(double) * n_atoms);
    cudaMalloc(&d_forces, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&d_bx, sizeof(double) * nx);
    cudaMalloc(&d_by, sizeof(double) * ny);
    cudaMalloc(&d_bz, sizeof(double) * nz);
    cudaMalloc(&d_energy, sizeof(double));
    cudaMalloc(&d_virial, sizeof(double) * 9);
    cudaMalloc(&d_grid, sizeof(cufftDoubleComplex) * total);

    cudaMemcpy(d_pos, h_pos, sizeof(double) * 3 * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bx, bx_h.data(), sizeof(double) * nx, cudaMemcpyHostToDevice);
    cudaMemcpy(d_by, by_h.data(), sizeof(double) * ny, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bz, bz_h.data(), sizeof(double) * nz, cudaMemcpyHostToDevice);
    cudaMemset(d_forces, 0, sizeof(double) * 3 * n_atoms);
    cudaMemset(d_energy, 0, sizeof(double));
    cudaMemset(d_virial, 0, sizeof(double) * 9);
    cudaMemset(d_grid, 0, sizeof(cufftDoubleComplex) * total);

    cufftHandle plan;
    cufftResult cst = cufftPlan3d(&plan, nx, ny, nz, CUFFT_Z2Z);
    if (cst != CUFFT_SUCCESS) {
        cudaFree(d_pos); cudaFree(d_q); cudaFree(d_forces);
        cudaFree(d_bx); cudaFree(d_by); cudaFree(d_bz);
        cudaFree(d_energy); cudaFree(d_virial); cudaFree(d_grid);
        return 1000 + static_cast<int>(cst);
    }

    int atom_blocks = (n_atoms + 255) / 256;
    int grid_blocks = (total + 255) / 256;
    kernel_spme_spread<<<atom_blocks, 256>>>(d_pos, d_q, n_atoms, cell, nx, ny, nz, d_grid);
    cufftExecZ2Z(plan, d_grid, d_grid, CUFFT_FORWARD);
    kernel_spme_kspace<<<grid_blocks, 256>>>(d_grid, nx, ny, nz, d_bx, d_by, d_bz, cell, beta, d_energy, d_virial);
    cufftExecZ2Z(plan, d_grid, d_grid, CUFFT_INVERSE);
    kernel_spme_gather<<<atom_blocks, 256>>>(d_pos, d_q, n_atoms, cell, nx, ny, nz, d_grid, d_forces);
    st = cudaDeviceSynchronize();

    if (h_vram_used_bytes) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            *h_vram_used_bytes = static_cast<uint64_t>(total_b - free_b);
        }
    }

    cudaMemcpy(h_forces, d_forces, sizeof(double) * 3 * n_atoms, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_energy_rec, d_energy, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_virial, d_virial, sizeof(double) * 9, cudaMemcpyDeviceToHost);

    cufftDestroy(plan);
    cudaFree(d_pos); cudaFree(d_q); cudaFree(d_forces);
    cudaFree(d_bx); cudaFree(d_by); cudaFree(d_bz);
    cudaFree(d_energy); cudaFree(d_virial); cudaFree(d_grid);
    return static_cast<int>(st);
}

} // extern "C"
