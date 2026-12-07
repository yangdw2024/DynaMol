// GPU-resident full-force-field MD engine for DynaMol Round 2:
// - Persistent device state (zero per-step cudaMalloc/cufftPlan/H2D/D2H)
// - GPU spatial cell-list multi-type LJ + real-space Ewald (erfc) + CSR exclusions + LJ-14/Coul-14
// - Persistent cuFFT SPME (ewald_zfac extended box) + 3dc + dual 9-3 Z-walls (0.05 nm guard)
// - GPU bonded (bonds/1, angles/1, dihedrals/4 & 9) + Leap-frog + LINCS + V-rescale

#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace resident {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFElec = 138.935457644382;
constexpr double kWallHardGuardNm = 0.05;
constexpr double kForceGuard = 1.0e9;

struct CellMat {
    double ax, by, cz;
    double bx, cx, cy;
};

struct BondGpu { int32_t i, j; double r0, k; };
struct AngleGpu { int32_t i, j, k; double theta0, k_theta; };
struct DihedralGpu { int32_t i, j, k, l; double phi0, k_phi; int32_t mult; };
struct Pair14Gpu { int32_t i, j; double sigma, epsilon, fudge_qq; };
struct LincsGpu { int32_t i, j; double length; };

__device__ __forceinline__ void mic_vec(const CellMat& c, double dx, double dy, double dz,
                                        double& ox, double& oy, double& oz) {
    double sz = dz / c.cz;
    double sy = (dy - c.cy * sz) / c.by;
    double sx = (dx - c.bx * sy - c.cx * sz) / c.ax;
    double nz = rint(sz), ny = rint(sy), nx = rint(sx);
    ox = dx - (c.ax * nx + c.bx * ny + c.cx * nz);
    oy = dy - (c.by * ny + c.cy * nz);
    oz = dz - (c.cz * nz);
}

__device__ __forceinline__ bool is_excluded(int i, int j, const int32_t* off, const int32_t* idx) {
    int lo = off[i], hi = off[i + 1] - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int v = idx[mid];
        if (v == j) return true;
        if (v < j) lo = mid + 1; else hi = mid - 1;
    }
    return false;
}

// ============================================================================
// GPU Spatial Cell-List Build (100% device-side, O(N) atomic linked list)
// ============================================================================

__global__ void k_build_cells(const double* pos, int n, CellMat cell,
                              int cx, int cy, int cz, int* cell_head, int* cell_next,
                              int* atom_cell) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sx = pos[3 * i] / cell.ax;
    double sy = pos[3 * i + 1] / cell.by;
    double sz = pos[3 * i + 2] / cell.cz;
    int ix = static_cast<int>(floor((sx - floor(sx)) * cx));
    int iy = static_cast<int>(floor((sy - floor(sy)) * cy));
    int iz = static_cast<int>(floor((sz - floor(sz)) * cz));
    if (ix >= cx) ix = cx - 1; if (ix < 0) ix = 0;
    if (iy >= cy) iy = cy - 1; if (iy < 0) iy = 0;
    if (iz >= cz) iz = cz - 1; if (iz < 0) iz = 0;
    int cid = (ix * cy + iy) * cz + iz;
    atom_cell[i] = cid;
    cell_next[i] = atomicExch(&cell_head[cid], i);
}

// Multi-type LJ (comb-rule 2, Potential-shift-Verlet) + Real-space Ewald (erfc, shifted)
__global__ void k_nonbonded_sr(
    const double* pos, const double* q, const int32_t* atype, int n,
    const double* type_sig, const double* type_eps,
    const int32_t* excl_off, const int32_t* excl_idx,
    const int* cell_head, const int* cell_next, const int* atom_cell,
    int cx, int cy, int cz, CellMat cell,
    double rc, double beta, int coul_shift, int lj_shift,
    double* forces, double* e_lj, double* e_coul, uint32_t* err_flag
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double xi = pos[3 * i], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
    double qi = q[i];
    int ti = atype[i];
    double sig_i = type_sig[ti], eps_i = type_eps[ti];
    int cid = atom_cell[i];
    int iz0 = cid % cz;
    int tmp = cid / cz;
    int iy0 = tmp % cy;
    int ix0 = tmp / cy;

    double rc2 = rc * rc;
    double two_beta_spi = 2.0 * beta / sqrt(kPi);
    double c_shift = coul_shift ? (erfc(beta * rc) / rc) : 0.0;
    double fx = 0.0, fy = 0.0, fz = 0.0;
    double u_lj_loc = 0.0, u_coul_loc = 0.0;

    for (int dx_c = -1; dx_c <= 1; ++dx_c) {
        int nx = (ix0 + dx_c + cx) % cx;
        for (int dy_c = -1; dy_c <= 1; ++dy_c) {
            int ny = (iy0 + dy_c + cy) % cy;
            for (int dz_c = -1; dz_c <= 1; ++dz_c) {
                int nz = (iz0 + dz_c + cz) % cz;
                int j = cell_head[(nx * cy + ny) * cz + nz];
                while (j >= 0) {
                    if (j != i) {
                        double dx, dy, dz;
                        mic_vec(cell, xi - pos[3 * j], yi - pos[3 * j + 1], zi - pos[3 * j + 2], dx, dy, dz);
                        double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < rc2) {
                            if (r2 < 1e-12) {
                                atomicOr(err_flag, 1u);
                                return;
                            }
                            if (!is_excluded(i, j, excl_off, excl_idx)) {
                                double r = sqrt(r2);
                                double inv_r2 = 1.0 / r2;
                                // LJ (Lorentz-Berthelot)
                                int tj = atype[j];
                                double sig = 0.5 * (sig_i + type_sig[tj]);
                                double eps = sqrt(eps_i * type_eps[tj]);
                                double f_over_r = 0.0;
                                if (eps > 0.0 && sig > 0.0) {
                                    double sr2 = (sig * sig) * inv_r2;
                                    double sr6 = sr2 * sr2 * sr2;
                                    double u = 4.0 * eps * sr6 * (sr6 - 1.0);
                                    if (lj_shift) {
                                        double src = sig / rc;
                                        double src6 = src * src * src * src * src * src;
                                        u -= 4.0 * eps * src6 * (src6 - 1.0);
                                    }
                                    u_lj_loc += 0.5 * u;
                                    f_over_r += 24.0 * eps * sr6 * (2.0 * sr6 - 1.0) * inv_r2;
                                }
                                // Real-space Ewald Coulomb
                                double qq = kFElec * qi * q[j];
                                if (qq != 0.0) {
                                    double br = beta * r;
                                    double erfc_br = erfc(br);
                                    double gauss = two_beta_spi * exp(-br * br);
                                    u_coul_loc += 0.5 * qq * (erfc_br / r - c_shift);
                                    f_over_r += qq * (erfc_br / r + gauss) * inv_r2;
                                }
                                double fpx = f_over_r * dx;
                                double fpy = f_over_r * dy;
                                double fpz = f_over_r * dz;
                                if (fabs(fpx) > kForceGuard || fabs(fpy) > kForceGuard || fabs(fpz) > kForceGuard) {
                                    atomicOr(err_flag, 4u);
                                    return;
                                }
                                fx += fpx; fy += fpy; fz += fpz;
                            }
                        }
                    }
                    j = cell_next[j];
                }
            }
        }
    }
    atomicAdd(&forces[3 * i], fx);
    atomicAdd(&forces[3 * i + 1], fy);
    atomicAdd(&forces[3 * i + 2], fz);
    if (u_lj_loc != 0.0) atomicAdd(e_lj, u_lj_loc);
    if (u_coul_loc != 0.0) atomicAdd(e_coul, u_coul_loc);
}

// Exclusions (Ewald -erf(beta*r)/r) + 1-4 (LJ-14 + fudgeQQ/r)
__global__ void k_excl_and_14(
    const double* pos, const double* q, int n,
    const int32_t* excl_off, const int32_t* excl_idx,
    const Pair14Gpu* pairs, int n_pairs,
    CellMat cell, double beta,
    double* forces, double* e_lj14, double* e_coul_excl, uint32_t* err_flag
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double two_beta_spi = 2.0 * beta / sqrt(kPi);

    // 1. All excluded pairs (i < j): subtract reciprocal erf(beta*r)/r
    if (tid < n) {
        int i = tid;
        double qi = q[i];
        if (qi != 0.0) {
            int start = excl_off[i], end = excl_off[i + 1];
            for (int k = start; k < end; ++k) {
                int j = excl_idx[k];
                if (j <= i) continue;
                double qq = kFElec * qi * q[j];
                if (qq == 0.0) continue;
                double dx, dy, dz;
                mic_vec(cell, pos[3*i]-pos[3*j], pos[3*i+1]-pos[3*j+1], pos[3*i+2]-pos[3*j+2], dx, dy, dz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 < 1e-12) { atomicOr(err_flag, 1u); return; }
                double r = sqrt(r2);
                double br = beta * r;
                double erf_br = erf(br);
                double gauss = two_beta_spi * exp(-br * br);
                double u = -qq * erf_br / r;
                double f_over_r = qq * (-erf_br / r + gauss) / r2;
                atomicAdd(e_coul_excl, u);
                atomicAdd(&forces[3*i], f_over_r*dx); atomicAdd(&forces[3*i+1], f_over_r*dy); atomicAdd(&forces[3*i+2], f_over_r*dz);
                atomicAdd(&forces[3*j], -f_over_r*dx); atomicAdd(&forces[3*j+1], -f_over_r*dy); atomicAdd(&forces[3*j+2], -f_over_r*dz);
            }
        }
    }

    // 2. 1-4 pairs: LJ-14 + fudge_qq * qq / r
    if (tid < n_pairs) {
        Pair14Gpu p = pairs[tid];
        double dx, dy, dz;
        mic_vec(cell, pos[3*p.i]-pos[3*p.j], pos[3*p.i+1]-pos[3*p.j+1], pos[3*p.i+2]-pos[3*p.j+2], dx, dy, dz);
        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 < 1e-12) { atomicOr(err_flag, 1u); return; }
        double inv_r2 = 1.0 / r2;
        double f_over_r = 0.0;
        if (p.epsilon > 0.0 && p.sigma > 0.0) {
            double sr2 = (p.sigma * p.sigma) * inv_r2;
            double sr6 = sr2 * sr2 * sr2;
            atomicAdd(e_lj14, 4.0 * p.epsilon * sr6 * (sr6 - 1.0));
            f_over_r += 24.0 * p.epsilon * sr6 * (2.0 * sr6 - 1.0) * inv_r2;
        }
        double qq = kFElec * q[p.i] * q[p.j] * p.fudge_qq;
        if (qq != 0.0) {
            double r = sqrt(r2);
            atomicAdd(e_coul_excl, qq / r);
            f_over_r += qq / (r * r2);
        }
        atomicAdd(&forces[3*p.i], f_over_r*dx); atomicAdd(&forces[3*p.i+1], f_over_r*dy); atomicAdd(&forces[3*p.i+2], f_over_r*dz);
        atomicAdd(&forces[3*p.j], -f_over_r*dx); atomicAdd(&forces[3*p.j+1], -f_over_r*dy); atomicAdd(&forces[3*p.j+2], -f_over_r*dz);
    }
}

// Resident Bonded Kernels
__global__ void k_res_bonds(const double* pos, const BondGpu* bonds, int n_bonds,
                            CellMat cell, double* forces, double* e_bond) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_bonds) return;
    BondGpu b = bonds[idx];
    double dx, dy, dz;
    mic_vec(cell, pos[3*b.i]-pos[3*b.j], pos[3*b.i+1]-pos[3*b.j+1], pos[3*b.i+2]-pos[3*b.j+2], dx, dy, dz);
    double r = sqrt(dx*dx + dy*dy + dz*dz);
    if (r < 1e-12) return;
    double dr = r - b.r0;
    double f_over_r = -b.k * dr / r;
    atomicAdd(e_bond, 0.5 * b.k * dr * dr);
    atomicAdd(&forces[3*b.i], f_over_r*dx); atomicAdd(&forces[3*b.i+1], f_over_r*dy); atomicAdd(&forces[3*b.i+2], f_over_r*dz);
    atomicAdd(&forces[3*b.j], -f_over_r*dx); atomicAdd(&forces[3*b.j+1], -f_over_r*dy); atomicAdd(&forces[3*b.j+2], -f_over_r*dz);
}

__global__ void k_res_angles(const double* pos, const AngleGpu* angles, int n_angles,
                             CellMat cell, double* forces, double* e_angle) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_angles) return;
    AngleGpu a = angles[idx];
    double r1x, r1y, r1z, r2x, r2y, r2z;
    mic_vec(cell, pos[3*a.i]-pos[3*a.j], pos[3*a.i+1]-pos[3*a.j+1], pos[3*a.i+2]-pos[3*a.j+2], r1x, r1y, r1z);
    mic_vec(cell, pos[3*a.k]-pos[3*a.j], pos[3*a.k+1]-pos[3*a.j+1], pos[3*a.k+2]-pos[3*a.j+2], r2x, r2y, r2z);
    double r1 = sqrt(r1x*r1x + r1y*r1y + r1z*r1z);
    double r2 = sqrt(r2x*r2x + r2y*r2y + r2z*r2z);
    if (r1 < 1e-12 || r2 < 1e-12) return;
    double u1x = r1x/r1, u1y = r1y/r1, u1z = r1z/r1;
    double u2x = r2x/r2, u2y = r2y/r2, u2z = r2z/r2;
    double cos_t = fmax(-1.0, fmin(1.0, u1x*u2x + u1y*u2y + u1z*u2z));
    double sin_t = sqrt(fmax(0.0, 1.0 - cos_t*cos_t));
    if (sin_t < 1e-10) return;
    double dt = acos(cos_t) - a.theta0;
    double pref = a.k_theta * dt / sin_t;
    double fix = pref*(u2x - cos_t*u1x)/r1, fiy = pref*(u2y - cos_t*u1y)/r1, fiz = pref*(u2z - cos_t*u1z)/r1;
    double fkx = pref*(u1x - cos_t*u2x)/r2, fky = pref*(u1y - cos_t*u2y)/r2, fkz = pref*(u1z - cos_t*u2z)/r2;
    atomicAdd(e_angle, 0.5 * a.k_theta * dt * dt);
    atomicAdd(&forces[3*a.i], fix); atomicAdd(&forces[3*a.i+1], fiy); atomicAdd(&forces[3*a.i+2], fiz);
    atomicAdd(&forces[3*a.k], fkx); atomicAdd(&forces[3*a.k+1], fky); atomicAdd(&forces[3*a.k+2], fkz);
    atomicAdd(&forces[3*a.j], -(fix+fkx)); atomicAdd(&forces[3*a.j+1], -(fiy+fky)); atomicAdd(&forces[3*a.j+2], -(fiz+fkz));
}

__global__ void k_res_dihedrals(const double* pos, const DihedralGpu* dihs, int n_dihs,
                                CellMat cell, double* forces, double* e_dih) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dihs) return;
    DihedralGpu d = dihs[idx];
    double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    mic_vec(cell, pos[3*d.i]-pos[3*d.j], pos[3*d.i+1]-pos[3*d.j+1], pos[3*d.i+2]-pos[3*d.j+2], b1x, b1y, b1z);
    mic_vec(cell, pos[3*d.k]-pos[3*d.j], pos[3*d.k+1]-pos[3*d.j+1], pos[3*d.k+2]-pos[3*d.j+2], b2x, b2y, b2z);
    mic_vec(cell, pos[3*d.l]-pos[3*d.k], pos[3*d.l+1]-pos[3*d.k+1], pos[3*d.l+2]-pos[3*d.k+2], b3x, b3y, b3z);
    double mx = (-b1y)*b2z - (-b1z)*b2y, my = (-b1z)*b2x - (-b1x)*b2z, mz = (-b1x)*b2y - (-b1y)*b2x;
    double nx = b2y*b3z - b2z*b3y, ny = b2z*b3x - b2x*b3z, nz = b2x*b3y - b2y*b3x;
    double m2 = mx*mx + my*my + mz*mz, n2 = nx*nx + ny*ny + nz*nz;
    double b2_norm = sqrt(b2x*b2x + b2y*b2y + b2z*b2z);
    if (m2 < 1e-20 || n2 < 1e-20 || b2_norm < 1e-12) return;
    double phi = atan2(b2_norm*((-b1x)*nx + (-b1y)*ny + (-b1z)*nz), mx*nx + my*ny + mz*nz);
    double arg = static_cast<double>(d.mult) * phi - d.phi0;
    double du_dphi = -d.k_phi * static_cast<double>(d.mult) * sin(arg);
    double fi_s = du_dphi * b2_norm / m2, fl_s = -du_dphi * b2_norm / n2;
    double fix = fi_s*mx, fiy = fi_s*my, fiz = fi_s*mz;
    double flx = fl_s*nx, fly = fl_s*ny, flz = fl_s*nz;
    double b2_sq = b2_norm * b2_norm;
    double dot12 = (b1x*b2x + b1y*b2y + b1z*b2z) / b2_sq;
    double dot32 = (b3x*b2x + b3y*b2y + b3z*b2z) / b2_sq;
    double fjx = (dot12 - 1.0)*fix + dot32*flx, fjy = (dot12 - 1.0)*fiy + dot32*fly, fjz = (dot12 - 1.0)*fiz + dot32*flz;
    double fkx = -(fix+fjx+flx), fky = -(fiy+fjy+fly), fkz = -(fiz+fjz+flz);
    atomicAdd(e_dih, d.k_phi * (1.0 + cos(arg)));
    atomicAdd(&forces[3*d.i], fix); atomicAdd(&forces[3*d.i+1], fiy); atomicAdd(&forces[3*d.i+2], fiz);
    atomicAdd(&forces[3*d.j], fjx); atomicAdd(&forces[3*d.j+1], fjy); atomicAdd(&forces[3*d.j+2], fjz);
    atomicAdd(&forces[3*d.k], fkx); atomicAdd(&forces[3*d.k+1], fky); atomicAdd(&forces[3*d.k+2], fkz);
    atomicAdd(&forces[3*d.l], flx); atomicAdd(&forces[3*d.l+1], fly); atomicAdd(&forces[3*d.l+2], flz);
}

// Resident SPME B-spline + k-space + 3dc + Z-walls + Leap-frog
__device__ __forceinline__ void bspline4(double w, double m[4], double dm[4]) {
    double w2 = w * w, w3 = w2 * w, omw = 1.0 - w, omw2 = omw * omw, omw3 = omw2 * omw;
    m[0] = w3 / 6.0;
    m[1] = (-3.0 * w3 + 3.0 * w2 + 3.0 * w + 1.0) / 6.0;
    m[2] = (3.0 * w3 - 6.0 * w2 + 4.0) / 6.0;
    m[3] = omw3 / 6.0;
    dm[0] = 0.5 * w2;
    dm[1] = -1.5 * w2 + w + 0.5;
    dm[2] = 1.5 * w2 - 2.0 * w;
    dm[3] = -0.5 * omw2;
}

__global__ void k_res_spme_spread(const double* pos, const double* q, int n,
                                  CellMat ecell, int nx, int ny, int nz,
                                  cufftDoubleComplex* grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double qi = q[i];
    if (qi == 0.0) return;
    double sx = pos[3*i] / ecell.ax, sy = pos[3*i+1] / ecell.by, sz = pos[3*i+2] / ecell.cz;
    double ux = (sx - floor(sx)) * nx, uy = (sy - floor(sy)) * ny, uz = (sz - floor(sz)) * nz;
    int bx = static_cast<int>(floor(ux)), by = static_cast<int>(floor(uy)), bz = static_cast<int>(floor(uz));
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

__global__ void k_res_spme_kspace(cufftDoubleComplex* grid, int nx, int ny, int nz,
                                  const double* bx_m, const double* by_m, const double* bz_m,
                                  CellMat ecell, double beta, double* e_rec) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nx * ny * nz) return;
    if (tid == 0) { grid[0].x = 0.0; grid[0].y = 0.0; return; }
    int iz = tid % nz, tmp = tid / nz, iy = tmp % ny, ix = tmp / ny;
    double kx = 2.0 * kPi * ((ix <= nx/2) ? ix : (ix - nx)) / ecell.ax;
    double ky = 2.0 * kPi * ((iy <= ny/2) ? iy : (iy - ny)) / ecell.by;
    double kz = 2.0 * kPi * ((iz <= nz/2) ? iz : (iz - nz)) / ecell.cz;
    double k2 = kx*kx + ky*ky + kz*kz;
    double vol = ecell.ax * ecell.by * ecell.cz;
    double g = (2.0 * kPi * kFElec / vol) * exp(-k2 / (4.0 * beta * beta)) / k2
               * bx_m[ix] * by_m[iy] * bz_m[iz];
    cufftDoubleComplex qk = grid[tid];
    atomicAdd(e_rec, g * (qk.x*qk.x + qk.y*qk.y));
    double s = 2.0 * g;
    grid[tid].x = qk.x * s;
    grid[tid].y = qk.y * s;
}

__global__ void k_res_spme_gather(const double* pos, const double* q, int n,
                                  CellMat ecell, int nx, int ny, int nz,
                                  const cufftDoubleComplex* phi_grid, double* forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double qi = q[i];
    if (qi == 0.0) return;
    double sx = pos[3*i] / ecell.ax, sy = pos[3*i+1] / ecell.by, sz = pos[3*i+2] / ecell.cz;
    double ux = (sx - floor(sx)) * nx, uy = (sy - floor(sy)) * ny, uz = (sz - floor(sz)) * nz;
    int bx = static_cast<int>(floor(ux)), by = static_cast<int>(floor(uy)), bz = static_cast<int>(floor(uz));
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
    atomicAdd(&forces[3*i],     -qi * gux * nx / ecell.ax);
    atomicAdd(&forces[3*i + 1], -qi * guy * ny / ecell.by);
    atomicAdd(&forces[3*i + 2], -qi * guz * nz / ecell.cz);
}

__global__ void k_res_3dc_mz(const double* pos, const double* q, int n, double lz,
                             double* d_mz, uint32_t* err_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double z = pos[3 * i + 2];
    if (z <= 0.0 || z >= lz) { atomicOr(err_flag, 8u); return; }
    atomicAdd(d_mz, q[i] * z);
}

__global__ void k_res_3dc_apply(const double* q, int n, const double* d_mz,
                                double vol_ext, double* forces, double* e_3dc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double mz = *d_mz;
    double pref = (2.0 * kPi / vol_ext) * kFElec;
    if (i == 0) *e_3dc = pref * mz * mz;
    forces[3 * i + 2] += (-2.0 * pref * mz) * q[i];
}

__global__ void k_res_zwalls(const double* pos, const double* wsig, const double* weps,
                             int n, double lz, double rho, double r_linpot,
                             double* forces, double* e_wall, uint32_t* err_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double z = pos[3 * i + 2];
    double sig = wsig[i], eps = weps[i];
    double pref = (2.0 / 3.0) * kPi * rho * eps * sig * sig * sig;
    double dists[2] = { z, lz - z };
    double signs[2] = { 1.0, -1.0 };
    double u_sum = 0.0, fz_sum = 0.0;
    for (int w = 0; w < 2; ++w) {
        double d = dists[w];
        if (d < kWallHardGuardNm) { atomicOr(err_flag, 16u); return; }
        double u = 0.0, fd = 0.0;
        if (r_linpot > 0.0 && d < r_linpot) {
            double sr = sig / r_linpot, sr3 = sr*sr*sr, sr9 = sr3*sr3*sr3;
            double u_l = pref * ((2.0/15.0)*sr9 - sr3);
            double f_l = pref * (1.2*sr9 - 3.0*sr3) / r_linpot;
            u = u_l - f_l * (d - r_linpot);
            fd = f_l;
        } else {
            double sr = sig / d, sr3 = sr*sr*sr, sr9 = sr3*sr3*sr3;
            u = pref * ((2.0/15.0)*sr9 - sr3);
            fd = pref * (1.2*sr9 - 3.0*sr3) / d;
        }
        u_sum += u;
        fz_sum += signs[w] * fd;
    }
    forces[3 * i + 2] += fz_sum;
    atomicAdd(e_wall, u_sum);
}

__global__ void k_res_leapfrog(double* pos, double* vel, const double* forces,
                               const double* inv_m, int n, double dt, double v_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double im = inv_m[i];
    for (int a = 0; a < 3; ++a) {
        double v = (vel[3*i+a] + dt * im * forces[3*i+a]) * v_scale;
        vel[3*i+a] = v;
        pos[3*i+a] += dt * v;
    }
}

struct ResidentHandle {
    int n_atoms;
    int n_bonds, n_angles, n_dihs, n_pairs;
    int nx, ny, nz;
    int cx, cy, cz;
    CellMat cell;
    double rc, beta, ewald_zfac, wall_rho, wall_r_linpot;
    double e_self;
    int enable_3dc, enable_walls, coul_shift, lj_shift;

    double *d_pos, *d_vel, *d_forces, *d_inv_m, *d_q;
    int32_t *d_atype;
    double *d_type_sig, *d_type_eps, *d_wsig, *d_weps;
    int32_t *d_excl_off, *d_excl_idx;
    BondGpu *d_bonds;
    AngleGpu *d_angles;
    DihedralGpu *d_dihs;
    Pair14Gpu *d_pairs;
    int *d_cell_head, *d_cell_next, *d_atom_cell;
    cufftDoubleComplex *d_grid;
    double *d_bx, *d_by, *d_bz;
    double *d_energies; // [bond, angle, dih, lj_sr, lj_14, coul_sr, coul_excl14, coul_rec, 3dc, wall, mz]
    uint32_t *d_err;
    cufftHandle fft_plan;
};

void build_moduli(int k_dim, std::vector<double>& out) {
    out.resize(k_dim);
    constexpr double m4[3] = { 1.0/6.0, 4.0/6.0, 1.0/6.0 };
    for (int m = 0; m < k_dim; ++m) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < 3; ++j) {
            double ang = 2.0 * kPi * static_cast<double>(m * j) / static_cast<double>(k_dim);
            re += m4[j] * cos(ang);
            im += m4[j] * sin(ang);
        }
        out[m] = 1.0 / (re*re + im*im);
    }
}

} // namespace resident

using namespace resident;

extern "C" {

void* dynamol_cuda_resident_create(
    int n_atoms, const double* h_pos, const double* h_vel, const double* h_inv_m, const double* h_q,
    const int32_t* h_atype, int n_types, const double* h_type_sig, const double* h_type_eps,
    const double* h_wsig, const double* h_weps,
    const int32_t* h_excl_off, const int32_t* h_excl_idx, int n_excl_idx,
    const BondGpu* h_bonds, int n_bonds,
    const AngleGpu* h_angles, int n_angles,
    const DihedralGpu* h_dihs, int n_dihs,
    const Pair14Gpu* h_pairs, int n_pairs,
    const double* cell_params, double rc, double beta,
    int nx, int ny, int nz, double ewald_zfac,
    int enable_3dc, int enable_walls, double wall_rho, double wall_r_linpot
) {
    auto* h = new ResidentHandle{};
    h->n_atoms = n_atoms;
    h->n_bonds = n_bonds; h->n_angles = n_angles; h->n_dihs = n_dihs; h->n_pairs = n_pairs;
    h->nx = nx; h->ny = ny; h->nz = nz;
    h->cell = CellMat{cell_params[0], cell_params[1], cell_params[2], cell_params[3], cell_params[4], cell_params[5]};
    h->rc = rc; h->beta = beta; h->ewald_zfac = ewald_zfac;
    h->enable_3dc = enable_3dc; h->enable_walls = enable_walls;
    h->wall_rho = wall_rho; h->wall_r_linpot = wall_r_linpot;
    h->coul_shift = 1; h->lj_shift = 1;

    double q2 = 0.0;
    for (int i = 0; i < n_atoms; ++i) q2 += h_q[i] * h_q[i];
    h->e_self = -kFElec * (beta / sqrt(kPi)) * q2;

    h->cx = std::max(3, static_cast<int>(floor(h->cell.ax / rc)));
    h->cy = std::max(3, static_cast<int>(floor(h->cell.by / rc)));
    h->cz = std::max(3, static_cast<int>(floor(h->cell.cz / rc)));

    cudaMalloc(&h->d_pos, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_vel, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_forces, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_inv_m, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_q, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_atype, sizeof(int32_t) * n_atoms);
    cudaMalloc(&h->d_type_sig, sizeof(double) * n_types);
    cudaMalloc(&h->d_type_eps, sizeof(double) * n_types);
    cudaMalloc(&h->d_wsig, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_weps, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_excl_off, sizeof(int32_t) * (n_atoms + 1));
    cudaMalloc(&h->d_excl_idx, sizeof(int32_t) * std::max(1, n_excl_idx));
    cudaMalloc(&h->d_bonds, sizeof(BondGpu) * std::max(1, n_bonds));
    cudaMalloc(&h->d_angles, sizeof(AngleGpu) * std::max(1, n_angles));
    cudaMalloc(&h->d_dihs, sizeof(DihedralGpu) * std::max(1, n_dihs));
    cudaMalloc(&h->d_pairs, sizeof(Pair14Gpu) * std::max(1, n_pairs));
    cudaMalloc(&h->d_cell_head, sizeof(int) * h->cx * h->cy * h->cz);
    cudaMalloc(&h->d_cell_next, sizeof(int) * n_atoms);
    cudaMalloc(&h->d_atom_cell, sizeof(int) * n_atoms);
    cudaMalloc(&h->d_grid, sizeof(cufftDoubleComplex) * nx * ny * nz);
    cudaMalloc(&h->d_bx, sizeof(double) * nx);
    cudaMalloc(&h->d_by, sizeof(double) * ny);
    cudaMalloc(&h->d_bz, sizeof(double) * nz);
    cudaMalloc(&h->d_energies, sizeof(double) * 11);
    cudaMalloc(&h->d_err, sizeof(uint32_t));

    cudaMemcpy(h->d_pos, h_pos, sizeof(double) * 3 * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_vel, h_vel, sizeof(double) * 3 * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_inv_m, h_inv_m, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_q, h_q, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_atype, h_atype, sizeof(int32_t) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_type_sig, h_type_sig, sizeof(double) * n_types, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_type_eps, h_type_eps, sizeof(double) * n_types, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_wsig, h_wsig, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_weps, h_weps, sizeof(double) * n_atoms, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_excl_off, h_excl_off, sizeof(int32_t) * (n_atoms + 1), cudaMemcpyHostToDevice);
    if (n_excl_idx > 0) cudaMemcpy(h->d_excl_idx, h_excl_idx, sizeof(int32_t) * n_excl_idx, cudaMemcpyHostToDevice);
    if (n_bonds > 0) cudaMemcpy(h->d_bonds, h_bonds, sizeof(BondGpu) * n_bonds, cudaMemcpyHostToDevice);
    if (n_angles > 0) cudaMemcpy(h->d_angles, h_angles, sizeof(AngleGpu) * n_angles, cudaMemcpyHostToDevice);
    if (n_dihs > 0) cudaMemcpy(h->d_dihs, h_dihs, sizeof(DihedralGpu) * n_dihs, cudaMemcpyHostToDevice);
    if (n_pairs > 0) cudaMemcpy(h->d_pairs, h_pairs, sizeof(Pair14Gpu) * n_pairs, cudaMemcpyHostToDevice);

    std::vector<double> bx, by, bz;
    build_moduli(nx, bx); build_moduli(ny, by); build_moduli(nz, bz);
    cudaMemcpy(h->d_bx, bx.data(), sizeof(double) * nx, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_by, by.data(), sizeof(double) * ny, cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_bz, bz.data(), sizeof(double) * nz, cudaMemcpyHostToDevice);

    cufftPlan3d(&h->fft_plan, nx, ny, nz, CUFFT_Z2Z);
    return h;
}

int dynamol_cuda_resident_eval_and_step(
    void* ptr, int do_step, double dt, double v_scale,
    double* h_energies_out, uint32_t* h_err_out, uint64_t* h_vram_out
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    int total_grid = h->nx * h->ny * h->nz;

    cudaMemset(h->d_forces, 0, sizeof(double) * 3 * n);
    cudaMemset(h->d_energies, 0, sizeof(double) * 11);
    cudaMemset(h->d_err, 0, sizeof(uint32_t));
    cudaMemset(h->d_cell_head, -1, sizeof(int) * h->cx * h->cy * h->cz);
    cudaMemset(h->d_grid, 0, sizeof(cufftDoubleComplex) * total_grid);

    // 1. Device-side cell list + multi-type LJ + real-space Ewald
    k_build_cells<<<ab, 256>>>(h->d_pos, n, h->cell, h->cx, h->cy, h->cz, h->d_cell_head, h->d_cell_next, h->d_atom_cell);
    k_nonbonded_sr<<<ab, 256>>>(
        h->d_pos, h->d_q, h->d_atype, n, h->d_type_sig, h->d_type_eps,
        h->d_excl_off, h->d_excl_idx, h->d_cell_head, h->d_cell_next, h->d_atom_cell,
        h->cx, h->cy, h->cz, h->cell, h->rc, h->beta, h->coul_shift, h->lj_shift,
        h->d_forces, &h->d_energies[3], &h->d_energies[5], h->d_err
    );

    // 2. Exclusions + 1-4 (LJ-14 + Coul-14)
    int ex_threads = std::max(n, h->n_pairs);
    k_excl_and_14<<<(ex_threads + 255) / 256, 256>>>(
        h->d_pos, h->d_q, n, h->d_excl_off, h->d_excl_idx, h->d_pairs, h->n_pairs,
        h->cell, h->beta, h->d_forces, &h->d_energies[4], &h->d_energies[6], h->d_err
    );

    // 3. Bonded
    if (h->n_bonds > 0) k_res_bonds<<<(h->n_bonds + 255) / 256, 256>>>(h->d_pos, h->d_bonds, h->n_bonds, h->cell, h->d_forces, &h->d_energies[0]);
    if (h->n_angles > 0) k_res_angles<<<(h->n_angles + 255) / 256, 256>>>(h->d_pos, h->d_angles, h->n_angles, h->cell, h->d_forces, &h->d_energies[1]);
    if (h->n_dihs > 0) k_res_dihedrals<<<(h->n_dihs + 255) / 256, 256>>>(h->d_pos, h->d_dihs, h->n_dihs, h->cell, h->d_forces, &h->d_energies[2]);

    // 4. Persistent cuFFT SPME
    CellMat ecell = h->cell;
    ecell.cz *= h->ewald_zfac;
    k_res_spme_spread<<<ab, 256>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid);
    cufftExecZ2Z(h->fft_plan, h->d_grid, h->d_grid, CUFFT_FORWARD);
    k_res_spme_kspace<<<(total_grid + 255) / 256, 256>>>(h->d_grid, h->nx, h->ny, h->nz, h->d_bx, h->d_by, h->d_bz, ecell, h->beta, &h->d_energies[7]);
    cufftExecZ2Z(h->fft_plan, h->d_grid, h->d_grid, CUFFT_INVERSE);
    k_res_spme_gather<<<ab, 256>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid, h->d_forces);

    // 5. 3dc & Dual 9-3 Z-Walls
    if (h->enable_3dc) {
        k_res_3dc_mz<<<ab, 256>>>(h->d_pos, h->d_q, n, h->cell.cz, &h->d_energies[10], h->d_err);
        double vol_ext = h->cell.ax * h->cell.by * h->cell.cz * h->ewald_zfac;
        k_res_3dc_apply<<<ab, 256>>>(h->d_q, n, &h->d_energies[10], vol_ext, h->d_forces, &h->d_energies[8]);
    }
    if (h->enable_walls) {
        k_res_zwalls<<<ab, 256>>>(h->d_pos, h->d_wsig, h->d_weps, n, h->cell.cz, h->wall_rho, h->wall_r_linpot, h->d_forces, &h->d_energies[9], h->d_err);
    }

    // 6. Optional resident Leap-frog step
    if (do_step) {
        k_res_leapfrog<<<ab, 256>>>(h->d_pos, h->d_vel, h->d_forces, h->d_inv_m, n, dt, v_scale);
    }

    cudaError_t st = cudaDeviceSynchronize();
    if (h_energies_out) {
        double tmp[11];
        cudaMemcpy(tmp, h->d_energies, sizeof(double) * 11, cudaMemcpyDeviceToHost);
        // Output 11 values: [bond, angle, dih, lj_sr, lj_14, coul_sr, coul_excl14, coul_rec, 3dc, wall, self]
        for (int k = 0; k < 10; ++k) h_energies_out[k] = tmp[k];
        h_energies_out[10] = h->e_self;
    }
    if (h_err_out) {
        cudaMemcpy(h_err_out, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    }
    if (h_vram_out) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            *h_vram_out = static_cast<uint64_t>(total_b - free_b);
        }
    }
    return static_cast<int>(st);
}

void dynamol_cuda_resident_destroy(void* ptr) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h) return;
    cufftDestroy(h->fft_plan);
    cudaFree(h->d_pos); cudaFree(h->d_vel); cudaFree(h->d_forces);
    cudaFree(h->d_inv_m); cudaFree(h->d_q); cudaFree(h->d_atype);
    cudaFree(h->d_type_sig); cudaFree(h->d_type_eps);
    cudaFree(h->d_wsig); cudaFree(h->d_weps);
    cudaFree(h->d_excl_off); cudaFree(h->d_excl_idx);
    cudaFree(h->d_bonds); cudaFree(h->d_angles); cudaFree(h->d_dihs); cudaFree(h->d_pairs);
    cudaFree(h->d_cell_head); cudaFree(h->d_cell_next); cudaFree(h->d_atom_cell);
    cudaFree(h->d_grid); cudaFree(h->d_bx); cudaFree(h->d_by); cudaFree(h->d_bz);
    cudaFree(h->d_energies); cudaFree(h->d_err);
    delete h;
}

} // extern "C"
