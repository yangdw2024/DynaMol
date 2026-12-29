// Resident SPME (f64 CUFFT_Z2Z & FP32 CUFFT_R2C/C2R) and Beutler soft-core alchemical FEP kernels.
#pragma once

// Resident SPME (f64 CUFFT_Z2Z & FP32 CUFFT_C2C) with Block-Reduced Recip Virial
// ============================================================================

__device__ __forceinline__ void bspline4(double w, double m[4], double dm[4]) {
    double m0 = w, m1 = 1.0 - w;
    double m2 = 0.5 * (1.0 - w) * m1;
    m1 = 0.5 * ((w + 1.0) * m1 + (2.0 - w) * m0);
    m0 = 0.5 * w * m0;
    dm[0] = m0; dm[1] = m1 - m0; dm[2] = m2 - m1; dm[3] = -m2;
    m[3] = (1.0 / 3.0) * (1.0 - w) * m2;
    m[2] = (1.0 / 3.0) * ((w + 2.0) * m2 + (2.0 - w) * m1);
    m[1] = (1.0 / 3.0) * ((w + 1.0) * m1 + (3.0 - w) * m0);
    m[0] = (1.0 / 3.0) * w * m0;
}

__device__ __forceinline__ void bspline4_f(float w, float m[4], float dm[4]) {
    float m0 = w, m1 = 1.0f - w;
    float m2 = 0.5f * (1.0f - w) * m1;
    m1 = 0.5f * ((w + 1.0f) * m1 + (2.0f - w) * m0);
    m0 = 0.5f * w * m0;
    dm[0] = m0; dm[1] = m1 - m0; dm[2] = m2 - m1; dm[3] = -m2;
    m[3] = (1.0f / 3.0f) * (1.0f - w) * m2;
    m[2] = (1.0f / 3.0f) * ((w + 2.0f) * m2 + (2.0f - w) * m1);
    m[1] = (1.0f / 3.0f) * ((w + 1.0f) * m1 + (3.0f - w) * m0);
    m[0] = (1.0f / 3.0f) * w * m0;
}

__global__ void k_res_spme_spread_z(const double* pos, const double* q, int n,
                                    CellMat ecell, int nx, int ny, int nz,
                                    cufftDoubleComplex* grid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double qi = q[i];
    if (qi == 0.0) return;
    double sz = pos[3*i+2] / ecell.cz;
    double sy = (pos[3*i+1] - ecell.cy * sz) / ecell.by;
    double sx = (pos[3*i] - ecell.bx * sy - ecell.cx * sz) / ecell.ax;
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

__global__ void k_res_spme_kspace_z(cufftDoubleComplex* grid, int nx, int ny, int nz,
                                    const double* bx_m, const double* by_m, const double* bz_m,
                                    CellMat ecell, double beta, double* e_rec, double* vir6) {
    __shared__ double s_red[8][7]; // 8 warps (256 threads) x [e_rec, vxx, vyy, vzz, vxy, vxz, vyz]
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (tid < nx * ny * nz) {
        if (tid == 0) {
            grid[0].x = 0.0; grid[0].y = 0.0;
        } else {
            int iz = tid % nz, tmp = tid / nz, iy = tmp % ny, ix = tmp / ny;
            bool is_tric = (fabs(ecell.bx) > 1e-12 || fabs(ecell.cx) > 1e-12 || fabs(ecell.cy) > 1e-12);
            bool is_nyq = (((nx & 1) == 0 && ix == (nx >> 1))
                        || ((ny & 1) == 0 && iy == (ny >> 1))
                        || ((nz & 1) == 0 && iz == (nz >> 1)));
            if (is_tric && is_nyq) {
                grid[tid].x = 0.0; grid[tid].y = 0.0;
            } else {
            double mx = static_cast<double>((ix <= nx/2) ? ix : (ix - nx));
            double my = static_cast<double>((iy <= ny/2) ? iy : (iy - ny));
            double mz = static_cast<double>((iz <= nz/2) ? iz : (iz - nz));
            double h00 = 1.0 / ecell.ax, h11 = 1.0 / ecell.by, h22 = 1.0 / ecell.cz;
            double h01 = -ecell.bx / (ecell.ax * ecell.by);
            double h12 = -ecell.cy / (ecell.by * ecell.cz);
            double h02 = (ecell.bx * ecell.cy - ecell.by * ecell.cx) / (ecell.ax * ecell.by * ecell.cz);
            double kx = 2.0 * kPi * (h00 * mx);
            double ky = 2.0 * kPi * (h01 * mx + h11 * my);
            double kz = 2.0 * kPi * (h02 * mx + h12 * my + h22 * mz);
            double k2 = kx*kx + ky*ky + kz*kz;
            double vol = ecell.ax * ecell.by * ecell.cz;
            double g = (2.0 * kPi * kFElec / vol) * exp(-k2 / (4.0 * beta * beta)) / k2
                       * bx_m[ix] * by_m[iy] * bz_m[iz];
            cufftDoubleComplex qk = grid[tid];
            double e_term = g * (qk.x*qk.x + qk.y*qk.y);
            double vf = 2.0 / k2 + 1.0 / (2.0 * beta * beta);
            acc[0] = e_term;
            acc[1] = 0.5 * e_term * (vf * kx * kx - 1.0);
            acc[2] = 0.5 * e_term * (vf * ky * ky - 1.0);
            acc[3] = 0.5 * e_term * (vf * kz * kz - 1.0);
            acc[4] = 0.5 * e_term * (vf * kx * ky);
            acc[5] = 0.5 * e_term * (vf * kx * kz);
            acc[6] = 0.5 * e_term * (vf * ky * kz);
            double s = 2.0 * g;
            grid[tid].x = qk.x * s;
            grid[tid].y = qk.y * s;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        double v = acc[k];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) s_red[warp_id][k] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 7) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
        if (sum != 0.0) {
            if (lane == 0) atomicAdd(e_rec, sum);
            else atomicAdd(&vir6[lane - 1], sum);
        }
    }
}

__global__ void k_res_spme_gather_z(const double* pos, const double* q, int n,
                                    CellMat ecell, int nx, int ny, int nz,
                                    const cufftDoubleComplex* phi_grid, double* forces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double qi = q[i];
    if (qi == 0.0) return;
    double sz = pos[3*i+2] / ecell.cz;
    double sy = (pos[3*i+1] - ecell.cy * sz) / ecell.by;
    double sx = (pos[3*i] - ecell.bx * sy - ecell.cx * sz) / ecell.ax;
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
    double h00 = 1.0 / ecell.ax, h11 = 1.0 / ecell.by, h22 = 1.0 / ecell.cz;
    double h01 = -ecell.bx / (ecell.ax * ecell.by);
    double h12 = -ecell.cy / (ecell.by * ecell.cz);
    double h02 = (ecell.bx * ecell.cy - ecell.by * ecell.cx) / (ecell.ax * ecell.by * ecell.cz);
    double ds0 = gux * nx, ds1 = guy * ny, ds2 = guz * nz;
    forces[3*i]     -= qi * (h00 * ds0);
    forces[3*i + 1] -= qi * (h01 * ds0 + h11 * ds1);
    forces[3*i + 2] -= qi * (h02 * ds0 + h12 * ds1 + h22 * ds2);
}

__global__ void k_res_spme_kspace_z_weighted(
    cufftDoubleComplex* grid, int nx, int ny, int nz,
    const double* bx, const double* by, const double* bz,
    CellMat ecell, double beta, double weight, double dhdl_sign,
    double* e_rec, double* dhdl_rec, double* vir6
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nx * ny * nz;
    if (tid >= total) return;
    int iz = tid % nz;
    int iy = (tid / nz) % ny;
    int ix = tid / (ny * nz);
    if (ix == 0 && iy == 0 && iz == 0) {
        grid[0].x = 0.0; grid[0].y = 0.0;
        return;
    }
    bool is_tric = (fabs(ecell.bx) > 1e-12 || fabs(ecell.cx) > 1e-12 || fabs(ecell.cy) > 1e-12);
    bool is_nyq = (((nx & 1) == 0 && ix == (nx >> 1))
                || ((ny & 1) == 0 && iy == (ny >> 1))
                || ((nz & 1) == 0 && iz == (nz >> 1)));
    if (is_tric && is_nyq) {
        grid[tid].x = 0.0; grid[tid].y = 0.0;
        return;
    }
    int kxi = (ix <= nx / 2) ? ix : (ix - nx);
    int kyi = (iy <= ny / 2) ? iy : (iy - ny);
    int kzi = (iz <= nz / 2) ? iz : (iz - nz);
    double h00 = 1.0 / ecell.ax, h11 = 1.0 / ecell.by, h22 = 1.0 / ecell.cz;
    double h01 = -ecell.bx / (ecell.ax * ecell.by);
    double h12 = -ecell.cy / (ecell.by * ecell.cz);
    double h02 = (ecell.bx * ecell.cy - ecell.by * ecell.cx) / (ecell.ax * ecell.by * ecell.cz);
    double kx = 2.0 * kPi * (h00 * kxi);
    double ky = 2.0 * kPi * (h01 * kxi + h11 * kyi);
    double kz = 2.0 * kPi * (h02 * kxi + h12 * kyi + h22 * kzi);
    double k2 = kx * kx + ky * ky + kz * kz;
    double vol = ecell.ax * ecell.by * ecell.cz;
    double g = (2.0 * kPi * kFElec / vol) * exp(-k2 / (4.0 * beta * beta)) / k2 * bx[ix] * by[iy] * bz[iz];
    cufftDoubleComplex qk = grid[tid];
    double e_term = g * (qk.x * qk.x + qk.y * qk.y);
    if (weight != 0.0) {
        double we = weight * e_term;
        double vf = 2.0 / k2 + 1.0 / (2.0 * beta * beta);
        atomicAdd(e_rec, we);
        atomic_add_vir6(vir6,
            0.5 * we * (vf * kx * kx - 1.0),
            0.5 * we * (vf * ky * ky - 1.0),
            0.5 * we * (vf * kz * kz - 1.0),
            0.5 * we * (vf * kx * ky),
            0.5 * we * (vf * kx * kz),
            0.5 * we * (vf * ky * kz));
    }
    if (dhdl_sign != 0.0) {
        atomicAdd(dhdl_rec, dhdl_sign * e_term);
    }
    double s = 2.0 * g * weight;
    grid[tid].x = qk.x * s;
    grid[tid].y = qk.y * s;
}

__global__ void k_res_alchemical_direct_f64(
    const double* pos, const double* q_b, const double* q_a, const uint8_t* alc_mask,
    const int32_t* atype, int n, const double* pair_c6, const double* pair_c12, int n_types,
    const int32_t* excl_off, const int32_t* excl_idx,
    const int* cell_head, const int* cell_next, const int* atom_cell,
    int cx, int cy, int cz, int rx, int ry, int rz,
    CellMat cell, double rc, double beta, int coul_shift, int lj_shift,
    double lam_vdw, double lam_coul, double sc_alpha, int sc_power, double sc_sigma,
    int sc_coul, int couple_intramol, int energy_only,
    double* forces, double* e_lj, double* e_coul, double* dhdl_vdw_out, double* dhdl_coul_out,
    double* vir6, uint32_t* err_flag
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double xi = pos[3*i], yi = pos[3*i+1], zi = pos[3*i+2];
    int ti = atype[i];
    double qi_a = q_a[i];
    double qi_b = q_b[i];
    uint8_t pi = alc_mask[i];
    double one_minus_lc = 1.0 - lam_coul;
    double rc2 = rc * rc;
    double rc6 = rc2 * rc2 * rc2;
    double inv_rc6 = 1.0 / rc6;
    double two_beta_sqrt_pi = 2.0 * beta / sqrt(kPi);
    double coul_sv = (coul_shift && beta > 0.0) ? (erfc(beta * rc) / rc) : 0.0;
    double sc_sig6 = sc_sigma * sc_sigma * sc_sigma * sc_sigma * sc_sigma * sc_sigma;
    double lam_v_p = (sc_power == 1) ? lam_vdw : (lam_vdw * lam_vdw);
    double dlam_v_p = (sc_power == 1) ? 1.0 : (2.0 * lam_vdw);
    double lam_c_p = (sc_power == 1) ? lam_coul : (lam_coul * lam_coul);
    double dlam_c_p = (sc_power == 1) ? 1.0 : (2.0 * lam_coul);

    int ac = atom_cell[i];
    int cz0 = ac % cz;
    int cy0 = (ac / cz) % cy;
    int cx0 = ac / (cy * cz);
    int dx_lo = (2 * rx + 1 >= cx) ? 0 : -rx;
    int dx_hi = (2 * rx + 1 >= cx) ? (cx - 1) : rx;
    int dy_lo = (2 * ry + 1 >= cy) ? 0 : -ry;
    int dy_hi = (2 * ry + 1 >= cy) ? (cy - 1) : ry;
    int dz_lo = (2 * rz + 1 >= cz) ? 0 : -rz;
    int dz_hi = (2 * rz + 1 >= cz) ? (cz - 1) : rz;

    double fx = 0.0, fy = 0.0, fz = 0.0;
    double elj_acc = 0.0, ecoul_acc = 0.0, dv_acc = 0.0, dc_acc = 0.0;
    double vxx = 0.0, vyy = 0.0, vzz = 0.0, vxy = 0.0, vxz = 0.0, vyz = 0.0;

    for (int dx_c = dx_lo; dx_c <= dx_hi; ++dx_c) {
        int ncx = (cx0 + dx_c) % cx; if (ncx < 0) ncx += cx;
        for (int dy_c = dy_lo; dy_c <= dy_hi; ++dy_c) {
            int ncy = (cy0 + dy_c) % cy; if (ncy < 0) ncy += cy;
            for (int dz_c = dz_lo; dz_c <= dz_hi; ++dz_c) {
                int ncz = (cz0 + dz_c) % cz; if (ncz < 0) ncz += cz;
                int cid = (ncx * cy + ncy) * cz + ncz;
                for (int j = cell_head[cid]; j >= 0; j = cell_next[j]) {
                    if (j <= i) continue;
                    if (is_excluded(i, j, excl_off, excl_idx)) continue;
                    double dx, dy, dz;
                    mic_vec(cell, pos[3*j] - xi, pos[3*j+1] - yi, pos[3*j+2] - zi, dx, dy, dz);
                    double r2 = dx*dx + dy*dy + dz*dz;
                    if (r2 >= rc2) continue;
                    uint8_t pj = alc_mask[j];
                    bool is_pert = couple_intramol ? (pi || pj) : (pi != pj);
                    double c6 = pair_c6[ti * n_types + atype[j]];
                    double c12 = pair_c12[ti * n_types + atype[j]];
                    double fr_tot = 0.0;

                    if (c6 != 0.0 || c12 != 0.0) {
                        if (is_pert) {
                            double sig6 = (c6 > 0.0 && c12 > 0.0) ? (c12 / c6) : sc_sig6;
                            double soft = sc_alpha * sig6 * lam_v_p;
                            double dsoft = sc_alpha * sig6 * dlam_v_p;
                            double r4 = r2 * r2, r6 = r4 * r2;
                            double ra6 = soft + r6;
                            if (ra6 <= 1e-36) { atomicOr(err_flag, 1u); continue; }
                            double ira6 = 1.0 / ra6, ira12 = ira6 * ira6;
                            double ua = c12 * ira12 - c6 * ira6;
                            double dua = (-2.0 * c12 * ira12 + c6 * ira6) * ira6;
                            double oml = 1.0 - lam_vdw;
                            double e = oml * ua;
                            double fr = -oml * dua * 6.0 * r4;
                            double dh = -ua + oml * dua * dsoft;
                            if (lj_shift) {
                                double uca = c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6;
                                e -= oml * uca;
                                dh -= -uca;
                            }
                            elj_acc += e; dv_acc += dh; fr_tot += fr;
                        } else {
                            if (r2 <= 1e-24) { atomicOr(err_flag, 1u); continue; }
                            double ir2 = 1.0 / r2, ir6 = ir2 * ir2 * ir2, ir12 = ir6 * ir6;
                            double e = c12 * ir12 - c6 * ir6;
                            if (lj_shift) e -= c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6;
                            double fr = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir2;
                            elj_acc += e; fr_tot += fr;
                        }
                    }

                    if (beta > 0.0) {
                        double qj_a = q_a[j];
                        if (qi_a != 0.0 && qj_a != 0.0) {
                            double qj_b = q_b[j];
                            if (is_pert && sc_coul) {
                                double sig6 = (c6 > 0.0 && c12 > 0.0) ? (c12 / c6) : sc_sig6;
                                double soft = sc_alpha * sig6 * lam_c_p;
                                double dsoft = sc_alpha * sig6 * dlam_c_p;
                                double r4 = r2 * r2, r6 = r4 * r2;
                                double ra6 = soft + r6;
                                if (ra6 <= 1e-36) { atomicOr(err_flag, 1u); continue; }
                                double ra = pow(ra6, 1.0 / 6.0);
                                double ira = 1.0 / ra;
                                double br = beta * ra;
                                double gra = erfc(br) * ira;
                                double dgra = -(gra + two_beta_sqrt_pi * exp(-br * br)) * ira;
                                double dgra6 = dgra * (ra / (6.0 * ra6));
                                double qqf = kFElec * qi_a * qj_a;
                                double oml = 1.0 - lam_coul;
                                double e = oml * qqf * gra;
                                double fr = -oml * qqf * dgra6 * 6.0 * r4;
                                double dh = -qqf * gra + oml * qqf * dgra6 * dsoft;
                                if (coul_shift) {
                                    double rca6 = soft + rc6;
                                    double rca = pow(rca6, 1.0 / 6.0);
                                    double irca = 1.0 / rca;
                                    double brc = beta * rca;
                                    double grca = erfc(brc) * irca;
                                    double dgrca = -(grca + two_beta_sqrt_pi * exp(-brc * brc)) * irca;
                                    double dgrca6 = dgrca * (rca / (6.0 * rca6));
                                    e -= oml * qqf * grca;
                                    dh -= -qqf * grca + oml * qqf * dgrca6 * dsoft;
                                }
                                ecoul_acc += e; dc_acc += dh; fr_tot += fr;
                            } else if (!couple_intramol && pi && pj) {
                                double r = sqrt(r2), ir = 1.0 / r, ir2 = 1.0 / r2;
                                double br = beta * r, erfc_br = erfc(br), em = exp(-br * br);
                                double qq0 = kFElec * qi_a * qj_a;
                                double e_a = qq0 * (erfc_br * ir - coul_sv);
                                double fr_a = qq0 * (erfc_br * ir + two_beta_sqrt_pi * em) * ir2;
                                double e_b = qq0 * ir;
                                double fr_b = qq0 * ir * ir2;
                                ecoul_acc += one_minus_lc * e_a + lam_coul * e_b;
                                dc_acc += e_b - e_a;
                                fr_tot += one_minus_lc * fr_a + lam_coul * fr_b;
                            } else {
                                double r = sqrt(r2), ir = 1.0 / r, ir2 = 1.0 / r2;
                                double br = beta * r, erfc_br = erfc(br), em = exp(-br * br);
                                double qq_a = kFElec * qi_a * qj_a;
                                double qq_b = kFElec * qi_b * qj_b;
                                double qq_lin = one_minus_lc * qq_a + lam_coul * qq_b;
                                double dqq_lin = qq_b - qq_a;
                                double g = erfc_br * ir - coul_sv;
                                ecoul_acc += qq_lin * g;
                                dc_acc += dqq_lin * g;
                                fr_tot += qq_lin * (erfc_br * ir + two_beta_sqrt_pi * em) * ir2;
                            }
                        }
                    }

                    if (fr_tot != 0.0) {
                        double fax = fr_tot * dx, fay = fr_tot * dy, faz = fr_tot * dz;
                        if (!isfinite(fax) || !isfinite(fay) || !isfinite(faz)) {
                            atomicOr(err_flag, 4u);
                            continue;
                        }
                        if (fabs(fax) > kForceGuard || fabs(fay) > kForceGuard || fabs(faz) > kForceGuard) {
                            if (!energy_only) atomicOr(err_flag, 4u);
                            continue;
                        }
                        fx -= fax; fy -= fay; fz -= faz;
                        atomicAdd(&forces[3*j+0], fax);
                        atomicAdd(&forces[3*j+1], fay);
                        atomicAdd(&forces[3*j+2], faz);
                        vxx -= 0.5 * dx * fax; vyy -= 0.5 * dy * fay; vzz -= 0.5 * dz * faz;
                        vxy -= 0.5 * dx * fay; vxz -= 0.5 * dx * faz; vyz -= 0.5 * dy * faz;
                    }
                }
            }
        }
    }
    atomicAdd(&forces[3*i+0], fx);
    atomicAdd(&forces[3*i+1], fy);
    atomicAdd(&forces[3*i+2], fz);
    if (elj_acc != 0.0) atomicAdd(e_lj, elj_acc);
    if (ecoul_acc != 0.0) atomicAdd(e_coul, ecoul_acc);
    if (dv_acc != 0.0) atomicAdd(dhdl_vdw_out, dv_acc);
    if (dc_acc != 0.0) atomicAdd(dhdl_coul_out, dc_acc);
    if (vxx != 0.0 || vyy != 0.0 || vzz != 0.0) atomic_add_vir6(vir6, vxx, vyy, vzz, vxy, vxz, vyz);
}

__global__ void k_res_alchemical_excl14_f64(
    const double* pos, const double* q_b, const double* q_a, const uint8_t* alc_mask, int n,
    const int32_t* excl_off, const int32_t* excl_idx, const Pair14Gpu* pairs, int n_pairs,
    CellMat cell, double beta, double lam_vdw, double lam_coul, int couple_intramol,
    double* forces, double* e_lj14, double* e_coul_ex14, double* dhdl_vdw_out, double* dhdl_coul_out,
    double* vir6, uint32_t* err_flag
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double two_beta_sqrt_pi = 2.0 * beta / sqrt(kPi);
    double one_minus_lc = 1.0 - lam_coul;
    if (tid < n && beta > 0.0) {
        int i = tid;
        double qi_a = q_a[i], qi_b = q_b[i];
        if (qi_a != 0.0) {
            for (int k = excl_off[i]; k < excl_off[i + 1]; ++k) {
                int j = excl_idx[k];
                if (j <= i) continue;
                double qj_a = q_a[j];
                if (qj_a == 0.0) continue;
                double qj_b = q_b[j];
                double dx, dy, dz;
                mic_vec(cell, pos[3*j] - pos[3*i], pos[3*j+1] - pos[3*i+1], pos[3*j+2] - pos[3*i+2], dx, dy, dz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 <= 1e-24) { atomicOr(err_flag, 1u); return; }
                double r = sqrt(r2), ir = 1.0 / r, ir2 = 1.0 / r2;
                double br = beta * r, erf_br = erf(br), em = exp(-br * br);
                double qq_a = kFElec * qi_a * qj_a;
                double qq_b = kFElec * qi_b * qj_b;
                double qq_lin = one_minus_lc * qq_a + lam_coul * qq_b;
                double dqq_lin = qq_b - qq_a;
                atomicAdd(e_coul_ex14, -qq_lin * erf_br * ir);
                atomicAdd(dhdl_coul_out, -dqq_lin * erf_br * ir);
                double fr = -qq_lin * (erf_br * ir - two_beta_sqrt_pi * em) * ir2;
                double fax = fr * dx, fay = fr * dy, faz = fr * dz;
                atomicAdd(&forces[3*i+0], -fax); atomicAdd(&forces[3*i+1], -fay); atomicAdd(&forces[3*i+2], -faz);
                atomicAdd(&forces[3*j+0], fax); atomicAdd(&forces[3*j+1], fay); atomicAdd(&forces[3*j+2], faz);
                atomic_add_vir6(vir6, -0.5*dx*fax, -0.5*dy*fay, -0.5*dz*faz, -0.5*dx*fay, -0.5*dx*faz, -0.5*dy*faz);
            }
        }
    }
    if (tid < n_pairs) {
        Pair14Gpu p = pairs[tid];
        int i = p.i, j = p.j;
        double dx, dy, dz;
        mic_vec(cell, pos[3*j] - pos[3*i], pos[3*j+1] - pos[3*i+1], pos[3*j+2] - pos[3*i+2], dx, dy, dz);
        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= 1e-24) { atomicOr(err_flag, 1u); return; }
        double ir2 = 1.0 / r2, ir = sqrt(ir2), ir6 = ir2 * ir2 * ir2, ir12 = ir6 * ir6;
        uint8_t pi = alc_mask[i], pj = alc_mask[j];
        bool is_pert = couple_intramol ? (pi || pj) : (pi != pj);
        double fr_tot = 0.0;
        if (p.c6 != 0.0 || p.c12 != 0.0) {
            double u0 = p.c12 * ir12 - p.c6 * ir6;
            double sc = is_pert ? (1.0 - lam_vdw) : 1.0;
            atomicAdd(e_lj14, sc * u0);
            if (is_pert) atomicAdd(dhdl_vdw_out, -u0);
            fr_tot += sc * (12.0 * p.c12 * ir12 - 6.0 * p.c6 * ir6) * ir2;
        }
        if (beta > 0.0 && p.fudge_qq != 0.0) {
            double qi_a = q_a[i], qj_a = q_a[j];
            if (qi_a != 0.0 && qj_a != 0.0) {
                double qq_a = kFElec * qi_a * qj_a;
                if (is_pert) {
                    double qq_b = kFElec * q_b[i] * q_b[j];
                    double qq_lin = one_minus_lc * qq_a + lam_coul * qq_b;
                    double dqq_lin = qq_b - qq_a;
                    atomicAdd(e_coul_ex14, p.fudge_qq * qq_lin * ir);
                    atomicAdd(dhdl_coul_out, p.fudge_qq * dqq_lin * ir);
                    fr_tot += p.fudge_qq * qq_lin * ir * ir2;
                } else {
                    atomicAdd(e_coul_ex14, p.fudge_qq * qq_a * ir);
                    fr_tot += p.fudge_qq * qq_a * ir * ir2;
                }
            }
        }
        if (fr_tot != 0.0) {
            double fax = fr_tot * dx, fay = fr_tot * dy, faz = fr_tot * dz;
            atomicAdd(&forces[3*i+0], -fax); atomicAdd(&forces[3*i+1], -fay); atomicAdd(&forces[3*i+2], -faz);
            atomicAdd(&forces[3*j+0], fax); atomicAdd(&forces[3*j+1], fay); atomicAdd(&forces[3*j+2], faz);
            atomic_add_vir6(vir6, -0.5*dx*fax, -0.5*dy*fay, -0.5*dz*faz, -0.5*dx*fay, -0.5*dx*faz, -0.5*dy*faz);
        }
    }
}

__global__ void k_res_alchemical_pert_fast_f64(
    const double* pos, const double* q_b, const double* q_a, const uint8_t* alc_mask,
    const int32_t* atype, int n, const double* pair_c6, const double* pair_c12, int n_types,
    const int32_t* excl_off, const int32_t* excl_idx,
    const int* cell_head, const int* cell_next, const int* atom_cell,
    int cx, int cy, int cz, int rx, int ry, int rz,
    CellMat cell, double rc, double beta, int coul_shift, int lj_shift,
    double lam_vdw, double lam_coul, double sc_alpha, int sc_power, double sc_sigma,
    int sc_coul, int couple_intramol, int energy_only,
    float* forces_f32, double* e_lj, double* e_coul, double* dhdl_vdw_out, double* dhdl_coul_out,
    double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint8_t pi = alc_mask[i];
    if (couple_intramol && !pi) {
        // When couple_intramol=1, still need pairs where pj=1 and j>i, so keep going unless we check below.
    }
    double xi = pos[3*i], yi = pos[3*i+1], zi = pos[3*i+2];
    int ti = atype[i];
    double qi_a = q_a[i];
    double qi_b = q_b[i];
    double one_minus_lc = 1.0 - lam_coul;
    double rc2 = rc * rc;
    double rc6 = rc2 * rc2 * rc2;
    double inv_rc6 = 1.0 / rc6;
    double two_beta_sqrt_pi = 2.0 * beta / sqrt(kPi);
    double coul_sv = (coul_shift && beta > 0.0) ? (erfc(beta * rc) / rc) : 0.0;
    double sc_sig6 = sc_sigma * sc_sigma * sc_sigma * sc_sigma * sc_sigma * sc_sigma;
    double lam_v_p = (sc_power == 1) ? lam_vdw : (lam_vdw * lam_vdw);
    double dlam_v_p = (sc_power == 1) ? 1.0 : (2.0 * lam_vdw);
    double lam_c_p = (sc_power == 1) ? lam_coul : (lam_coul * lam_coul);
    double dlam_c_p = (sc_power == 1) ? 1.0 : (2.0 * lam_coul);

    int ac = atom_cell[i];
    int cz0 = ac % cz;
    int cy0 = (ac / cz) % cy;
    int cx0 = ac / (cy * cz);
    int dx_lo = (2 * rx + 1 >= cx) ? 0 : -rx;
    int dx_hi = (2 * rx + 1 >= cx) ? (cx - 1) : rx;
    int dy_lo = (2 * ry + 1 >= cy) ? 0 : -ry;
    int dy_hi = (2 * ry + 1 >= cy) ? (cy - 1) : ry;
    int dz_lo = (2 * rz + 1 >= cz) ? 0 : -rz;
    int dz_hi = (2 * rz + 1 >= cz) ? (cz - 1) : rz;

    double fx = 0.0, fy = 0.0, fz = 0.0;
    double elj_acc = 0.0, ecoul_acc = 0.0, dv_acc = 0.0, dc_acc = 0.0;
    double vxx = 0.0, vyy = 0.0, vzz = 0.0, vxy = 0.0, vxz = 0.0, vyz = 0.0;

    for (int dx_c = dx_lo; dx_c <= dx_hi; ++dx_c) {
        int ncx = (cx0 + dx_c) % cx; if (ncx < 0) ncx += cx;
        for (int dy_c = dy_lo; dy_c <= dy_hi; ++dy_c) {
            int ncy = (cy0 + dy_c) % cy; if (ncy < 0) ncy += cy;
            for (int dz_c = dz_lo; dz_c <= dz_hi; ++dz_c) {
                int ncz = (cz0 + dz_c) % cz; if (ncz < 0) ncz += cz;
                int cid = (ncx * cy + ncy) * cz + ncz;
                for (int j = cell_head[cid]; j >= 0; j = cell_next[j]) {
                    if (j <= i) continue;
                    uint8_t pj = alc_mask[j];
                    bool is_pert = couple_intramol ? (pi || pj) : (pi != pj);
                    if (!is_pert) continue;
                    if (is_excluded(i, j, excl_off, excl_idx)) continue;
                    double dx, dy, dz;
                    mic_vec(cell, pos[3*j] - xi, pos[3*j+1] - yi, pos[3*j+2] - zi, dx, dy, dz);
                    double r2 = dx*dx + dy*dy + dz*dz;
                    if (r2 >= rc2) continue;
                    double c6 = pair_c6[ti * n_types + atype[j]];
                    double c12 = pair_c12[ti * n_types + atype[j]];
                    double fr_tot = 0.0;

                    if (c6 != 0.0 || c12 != 0.0) {
                        double sig6 = (c6 > 0.0 && c12 > 0.0) ? (c12 / c6) : sc_sig6;
                        double soft = sc_alpha * sig6 * lam_v_p;
                        double dsoft = sc_alpha * sig6 * dlam_v_p;
                        double r4 = r2 * r2, r6 = r4 * r2;
                        double ra6 = soft + r6;
                        if (ra6 <= 1e-36) { atomicOr(err_flag, 1u); continue; }
                        double ira6 = 1.0 / ra6, ira12 = ira6 * ira6;
                        double ua = c12 * ira12 - c6 * ira6;
                        double dua = (-2.0 * c12 * ira12 + c6 * ira6) * ira6;
                        double oml = 1.0 - lam_vdw;
                        double e = oml * ua;
                        double fr = -oml * dua * 6.0 * r4;
                        double dh = -ua + oml * dua * dsoft;
                        if (lj_shift) {
                            double uca = c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6;
                            e -= oml * uca;
                            dh -= -uca;
                        }
                        elj_acc += e; dv_acc += dh; fr_tot += fr;
                    }

                    if (beta > 0.0) {
                        double qj_a = q_a[j];
                        if (qi_a != 0.0 && qj_a != 0.0) {
                            double qj_b = q_b[j];
                            if (sc_coul) {
                                double sig6 = (c6 > 0.0 && c12 > 0.0) ? (c12 / c6) : sc_sig6;
                                double soft = sc_alpha * sig6 * lam_c_p;
                                double dsoft = sc_alpha * sig6 * dlam_c_p;
                                double r4 = r2 * r2, r6 = r4 * r2;
                                double ra6 = soft + r6;
                                if (ra6 <= 1e-36) { atomicOr(err_flag, 1u); continue; }
                                double ra = pow(ra6, 1.0 / 6.0);
                                double ira = 1.0 / ra;
                                double br = beta * ra;
                                double gra = erfc(br) * ira;
                                double dgra = -(gra + two_beta_sqrt_pi * exp(-br * br)) * ira;
                                double dgra6 = dgra * (ra / (6.0 * ra6));
                                double qqf = kFElec * qi_a * qj_a;
                                double oml = 1.0 - lam_coul;
                                double e = oml * qqf * gra;
                                double fr = -oml * qqf * dgra6 * 6.0 * r4;
                                double dh = -qqf * gra + oml * qqf * dgra6 * dsoft;
                                if (coul_shift) {
                                    double rca6 = soft + rc6;
                                    double rca = pow(rca6, 1.0 / 6.0);
                                    double irca = 1.0 / rca;
                                    double brc = beta * rca;
                                    double grca = erfc(brc) * irca;
                                    double dgrca = -(grca + two_beta_sqrt_pi * exp(-brc * brc)) * irca;
                                    double dgrca6 = dgrca * (rca / (6.0 * rca6));
                                    e -= oml * qqf * grca;
                                    dh -= -qqf * grca + oml * qqf * dgrca6 * dsoft;
                                }
                                ecoul_acc += e; dc_acc += dh; fr_tot += fr;
                            } else {
                                double r = sqrt(r2), ir = 1.0 / r, ir2 = 1.0 / r2;
                                double br = beta * r, erfc_br = erfc(br), em = exp(-br * br);
                                double qq_a = kFElec * qi_a * qj_a;
                                double qq_b = kFElec * qi_b * qj_b;
                                double qq_lin = one_minus_lc * qq_a + lam_coul * qq_b;
                                double dqq_lin = qq_b - qq_a;
                                double g = erfc_br * ir - coul_sv;
                                ecoul_acc += qq_lin * g;
                                dc_acc += dqq_lin * g;
                                fr_tot += qq_lin * (erfc_br * ir + two_beta_sqrt_pi * em) * ir2;
                            }
                        }
                    }

                    if (fr_tot != 0.0) {
                        double fax = fr_tot * dx, fay = fr_tot * dy, faz = fr_tot * dz;
                        if (!isfinite(fax) || !isfinite(fay) || !isfinite(faz)) {
                            atomicOr(err_flag, 4u);
                            continue;
                        }
                        if (fabs(fax) > kForceGuard || fabs(fay) > kForceGuard || fabs(faz) > kForceGuard) {
                            if (!energy_only) atomicOr(err_flag, 4u);
                            continue;
                        }
                        fx -= fax; fy -= fay; fz -= faz;
                        atomicAdd(&forces_f32[3*j+0], static_cast<float>(fax));
                        atomicAdd(&forces_f32[3*j+1], static_cast<float>(fay));
                        atomicAdd(&forces_f32[3*j+2], static_cast<float>(faz));
                        vxx -= 0.5 * dx * fax; vyy -= 0.5 * dy * fay; vzz -= 0.5 * dz * faz;
                        vxy -= 0.5 * dx * fay; vxz -= 0.5 * dx * faz; vyz -= 0.5 * dy * faz;
                    }
                }
            }
        }
    }
    if (fx != 0.0) atomicAdd(&forces_f32[3*i+0], static_cast<float>(fx));
    if (fy != 0.0) atomicAdd(&forces_f32[3*i+1], static_cast<float>(fy));
    if (fz != 0.0) atomicAdd(&forces_f32[3*i+2], static_cast<float>(fz));
    if (elj_acc != 0.0) atomicAdd(e_lj, elj_acc);
    if (ecoul_acc != 0.0) atomicAdd(e_coul, ecoul_acc);
    if (dv_acc != 0.0) atomicAdd(dhdl_vdw_out, dv_acc);
    if (dc_acc != 0.0) atomicAdd(dhdl_coul_out, dc_acc);
    if (vxx != 0.0 || vyy != 0.0 || vzz != 0.0) atomic_add_vir6(vir6, vxx, vyy, vzz, vxy, vxz, vyz);
}

__global__ void k_res_alchemical_excl14_fast_f64(
    const double* pos, const double* q_b, const double* q_a, const uint8_t* alc_mask, int n,
    const int32_t* excl_off, const int32_t* excl_idx, const Pair14Gpu* pairs, int n_pairs,
    CellMat cell, double beta, double lam_vdw, double lam_coul, int couple_intramol,
    float* forces_f32, double* e_lj14, double* e_coul_ex14, double* dhdl_vdw_out, double* dhdl_coul_out,
    double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double two_beta_sqrt_pi = 2.0 * beta / sqrt(kPi);
    double one_minus_lc = 1.0 - lam_coul;
    if (tid < n && beta > 0.0) {
        int i = tid;
        double qi_a = q_a[i], qi_b = q_b[i];
        if (qi_a != 0.0) {
            for (int k = excl_off[i]; k < excl_off[i + 1]; ++k) {
                int j = excl_idx[k];
                if (j <= i) continue;
                double qj_a = q_a[j];
                if (qj_a == 0.0) continue;
                double qj_b = q_b[j];
                double dx, dy, dz;
                mic_vec(cell, pos[3*j] - pos[3*i], pos[3*j+1] - pos[3*i+1], pos[3*j+2] - pos[3*i+2], dx, dy, dz);
                double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 <= 1e-24) { atomicOr(err_flag, 1u); return; }
                double r = sqrt(r2), ir = 1.0 / r, ir2 = 1.0 / r2;
                double br = beta * r, erf_br = erf(br), em = exp(-br * br);
                double qq_a = kFElec * qi_a * qj_a;
                double qq_b = kFElec * qi_b * qj_b;
                double qq_lin = one_minus_lc * qq_a + lam_coul * qq_b;
                double dqq_lin = qq_b - qq_a;
                atomicAdd(e_coul_ex14, -qq_lin * erf_br * ir);
                atomicAdd(dhdl_coul_out, -dqq_lin * erf_br * ir);
                double fr = -qq_lin * (erf_br * ir - two_beta_sqrt_pi * em) * ir2;
                double fax = fr * dx, fay = fr * dy, faz = fr * dz;
                atomicAdd(&forces_f32[3*i+0], static_cast<float>(-fax));
                atomicAdd(&forces_f32[3*i+1], static_cast<float>(-fay));
                atomicAdd(&forces_f32[3*i+2], static_cast<float>(-faz));
                atomicAdd(&forces_f32[3*j+0], static_cast<float>(fax));
                atomicAdd(&forces_f32[3*j+1], static_cast<float>(fay));
                atomicAdd(&forces_f32[3*j+2], static_cast<float>(faz));
                atomic_add_vir6(vir6, -0.5*dx*fax, -0.5*dy*fay, -0.5*dz*faz, -0.5*dx*fay, -0.5*dx*faz, -0.5*dy*faz);
            }
        }
    }
    if (tid < n_pairs) {
        Pair14Gpu p = pairs[tid];
        int i = p.i, j = p.j;
        double dx, dy, dz;
        mic_vec(cell, pos[3*j] - pos[3*i], pos[3*j+1] - pos[3*i+1], pos[3*j+2] - pos[3*i+2], dx, dy, dz);
        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 <= 1e-24) { atomicOr(err_flag, 1u); return; }
        double ir2 = 1.0 / r2, ir = sqrt(ir2), ir6 = ir2 * ir2 * ir2, ir12 = ir6 * ir6;
        uint8_t pi = alc_mask[i], pj = alc_mask[j];
        bool is_pert = couple_intramol ? (pi || pj) : (pi != pj);
        double fr_tot = 0.0;
        if (p.c6 != 0.0 || p.c12 != 0.0) {
            double u0 = p.c12 * ir12 - p.c6 * ir6;
            double sc = is_pert ? (1.0 - lam_vdw) : 1.0;
            atomicAdd(e_lj14, sc * u0);
            if (is_pert) atomicAdd(dhdl_vdw_out, -u0);
            fr_tot += sc * (12.0 * p.c12 * ir12 - 6.0 * p.c6 * ir6) * ir2;
        }
        if (beta > 0.0 && p.fudge_qq != 0.0) {
            double qi_a = q_a[i], qj_a = q_a[j];
            if (qi_a != 0.0 && qj_a != 0.0) {
                double qq_a = kFElec * qi_a * qj_a;
                if (is_pert) {
                    double qq_b = kFElec * q_b[i] * q_b[j];
                    double qq_lin = one_minus_lc * qq_a + lam_coul * qq_b;
                    double dqq_lin = qq_b - qq_a;
                    atomicAdd(e_coul_ex14, p.fudge_qq * qq_lin * ir);
                    atomicAdd(dhdl_coul_out, p.fudge_qq * dqq_lin * ir);
                    fr_tot += p.fudge_qq * qq_lin * ir * ir2;
                } else {
                    atomicAdd(e_coul_ex14, p.fudge_qq * qq_a * ir);
                    fr_tot += p.fudge_qq * qq_a * ir * ir2;
                }
            }
        }
        if (fr_tot != 0.0) {
            double fax = fr_tot * dx, fay = fr_tot * dy, faz = fr_tot * dz;
            atomicAdd(&forces_f32[3*i+0], static_cast<float>(-fax));
            atomicAdd(&forces_f32[3*i+1], static_cast<float>(-fay));
            atomicAdd(&forces_f32[3*i+2], static_cast<float>(-faz));
            atomicAdd(&forces_f32[3*j+0], static_cast<float>(fax));
            atomicAdd(&forces_f32[3*j+1], static_cast<float>(fay));
            atomicAdd(&forces_f32[3*j+2], static_cast<float>(faz));
            atomic_add_vir6(vir6, -0.5*dx*fax, -0.5*dy*fay, -0.5*dz*faz, -0.5*dx*fay, -0.5*dx*faz, -0.5*dy*faz);
        }
    }
}

// Real-to-Complex (CUFFT_R2C / CUFFT_C2R) FP32 SPME kernels (modulo-free unrolled spread/gather!)
__global__ void k_res_spme_spread_r(const float4* __restrict__ pos_f32, int n,
                                    CellMatF ecell, int nx, int ny, int nz,
                                    float* grid_r,
                                    const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) ecell = d_gp->ecell_f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = __ldg(&pos_f32[i]);
    if (p.w == 0.0f) return;
    float sz = p.z * ecell.inv_cz;
    float sy = p.y * ecell.inv_by + p.z * ecell.h12;
    float sx = p.x * ecell.inv_ax + p.y * ecell.h01 + p.z * ecell.h02;
    sx -= floorf(sx);
    sy -= floorf(sy);
    sz -= floorf(sz);
    float ux = sx * nx, uy = sy * ny, uz = sz * nz;
    float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
    int bx = static_cast<int>(fx); if (bx >= nx) bx -= nx;
    int by = static_cast<int>(fy); if (by >= ny) by -= ny;
    int bz = static_cast<int>(fz); if (bz >= nz) bz -= nz;
    float mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4_f(ux - fx, mx, dmx);
    bspline4_f(uy - fy, my, dmy);
    bspline4_f(uz - fz, mz, dmz);
    int gx[4], gy[4], gz[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int a = bx - k; gx[k] = (a < 0) ? (a + nx) : a;
        int b = by - k; gy[k] = (b < 0) ? (b + ny) : b;
        int c = bz - k; gz[k] = (c < 0) ? (c + nz) : c;
    }
    #pragma unroll
    for (int ix = 0; ix < 4; ++ix) {
        float qx = p.w * mx[ix];
        int xbase = gx[ix] * ny;
        #pragma unroll
        for (int iy = 0; iy < 4; ++iy) {
            float qxy = qx * my[iy];
            int row = (xbase + gy[iy]) * nz;
            #pragma unroll
            for (int iz = 0; iz < 4; ++iz) {
                atomicAdd(&grid_r[row + gz[iz]], qxy * mz[iz]);
            }
        }
    }
}

// Half-spectrum Hermitian-weighted FP32 SPME k-space + templated virial
template <bool CalcEnerVir>
__global__ void k_res_spme_kspace_r2c(cufftComplex* grid_k, int nx, int ny, int nz,
                                      const float* __restrict__ bx_m, const float* __restrict__ by_m, const float* __restrict__ bz_m,
                                      CellMatF ecell, float beta,
                                      double* e_rec, double* vir6,
                                      const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) ecell = d_gp->ecell_f;
    int nz_c = (nz >> 1) + 1;
    int total_k = nx * ny * nz_c;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (tid < total_k) {
        if (tid == 0) {
            grid_k[0].x = 0.0f; grid_k[0].y = 0.0f;
        } else {
            int iz = tid % nz_c, tmp = tid / nz_c, iy = tmp % ny, ix = tmp / ny;
            bool is_tric = (fabsf(ecell.bx) > 1e-6f || fabsf(ecell.cx) > 1e-6f || fabsf(ecell.cy) > 1e-6f);
            bool is_nyq = (((nx & 1) == 0 && ix == (nx >> 1))
                        || ((ny & 1) == 0 && iy == (ny >> 1))
                        || ((nz & 1) == 0 && iz == (nz >> 1)));
            if (is_tric && is_nyq) {
                grid_k[tid].x = 0.0f; grid_k[tid].y = 0.0f;
            } else {
            float mx = static_cast<float>((ix <= nx / 2) ? ix : (ix - nx));
            float my = static_cast<float>((iy <= ny / 2) ? iy : (iy - ny));
            float mz = static_cast<float>(iz);
            float kx = (2.0f * kPiF) * (ecell.inv_ax * mx);
            float ky = (2.0f * kPiF) * (ecell.h01 * mx + ecell.inv_by * my);
            float kz = (2.0f * kPiF) * (ecell.h02 * mx + ecell.h12 * my + ecell.inv_cz * mz);
            float k2 = kx * kx + ky * ky + kz * kz;
            float inv_k2 = __fdividef(1.0f, k2);
            float vol = ecell.ax * ecell.by * ecell.cz;
            float inv_4b2 = 1.0f / (4.0f * beta * beta);
            float g = (2.0f * kPiF * kFElecF / vol) * __expf(-k2 * inv_4b2) * inv_k2
                      * __ldg(&bx_m[ix]) * __ldg(&by_m[iy]) * __ldg(&bz_m[iz]);
            cufftComplex qk = grid_k[tid];
            if constexpr (CalcEnerVir) {
                float mult = (iz == 0 || ((nz & 1) == 0 && iz == (nz >> 1))) ? 1.0f : 2.0f;
                float e_term = mult * g * (qk.x * qk.x + qk.y * qk.y);
                float vf = 2.0f * inv_k2 + 2.0f * inv_4b2;
                acc[0] = static_cast<double>(e_term);
                acc[1] = static_cast<double>(0.5f * e_term * (vf * kx * kx - 1.0f));
                acc[2] = static_cast<double>(0.5f * e_term * (vf * ky * ky - 1.0f));
                acc[3] = static_cast<double>(0.5f * e_term * (vf * kz * kz - 1.0f));
                acc[4] = static_cast<double>(0.5f * e_term * (vf * kx * ky));
                acc[5] = static_cast<double>(0.5f * e_term * (vf * kx * kz));
                acc[6] = static_cast<double>(0.5f * e_term * (vf * ky * kz));
            }
            float s = 2.0f * g;
            grid_k[tid].x = qk.x * s;
            grid_k[tid].y = qk.y * s;
            }
        }
    }
    if constexpr (CalcEnerVir) {
        __shared__ double s_red[8][7];
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            double v = acc[k];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) s_red[warp_id][k] = v;
        }
        __syncthreads();
        if (warp_id == 0 && lane < 7) {
            double sum = 0.0;
            for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
            if (sum != 0.0) {
                if (lane == 0) atomicAdd(e_rec, sum);
                else atomicAdd(&vir6[lane - 1], sum);
            }
        }
    }
}

__global__ void k_res_spme_gather_r(const float4* __restrict__ pos_f32, int n,
                                    CellMatF ecell, int nx, int ny, int nz,
                                    const float* __restrict__ phi_grid_r, float* forces_spme_f32,
                                    const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) ecell = d_gp->ecell_f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = __ldg(&pos_f32[i]);
    if (p.w == 0.0f) {
        forces_spme_f32[3*i] = 0.0f;
        forces_spme_f32[3*i + 1] = 0.0f;
        forces_spme_f32[3*i + 2] = 0.0f;
        return;
    }
    float sz = p.z * ecell.inv_cz;
    float sy = p.y * ecell.inv_by + p.z * ecell.h12;
    float sx = p.x * ecell.inv_ax + p.y * ecell.h01 + p.z * ecell.h02;
    sx -= floorf(sx);
    sy -= floorf(sy);
    sz -= floorf(sz);
    float ux = sx * nx, uy = sy * ny, uz = sz * nz;
    float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
    int bx = static_cast<int>(fx); if (bx >= nx) bx -= nx;
    int by = static_cast<int>(fy); if (by >= ny) by -= ny;
    int bz = static_cast<int>(fz); if (bz >= nz) bz -= nz;
    float mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4_f(ux - fx, mx, dmx);
    bspline4_f(uy - fy, my, dmy);
    bspline4_f(uz - fz, mz, dmz);
    int gx[4], gy[4], gz[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int a = bx - k; gx[k] = (a < 0) ? (a + nx) : a;
        int b = by - k; gy[k] = (b < 0) ? (b + ny) : b;
        int c = bz - k; gz[k] = (c < 0) ? (c + nz) : c;
    }
    float gux = 0.0f, guy = 0.0f, guz = 0.0f;
    #pragma unroll
    for (int ix = 0; ix < 4; ++ix) {
        float mxi = mx[ix], dmxi = dmx[ix];
        int xbase = gx[ix] * ny;
        #pragma unroll
        for (int iy = 0; iy < 4; ++iy) {
            float myj = my[iy], dmyj = dmy[iy];
            int row = (xbase + gy[iy]) * nz;
            float sz0 = 0.0f, sz1 = 0.0f;
            #pragma unroll
            for (int iz = 0; iz < 4; ++iz) {
                float phi = __ldg(&phi_grid_r[row + gz[iz]]);
                sz0 += mz[iz] * phi;
                sz1 += dmz[iz] * phi;
            }
            gux += dmxi * myj * sz0;
            guy += mxi * dmyj * sz0;
            guz += mxi * myj * sz1;
        }
    }
    float ds0 = gux * nx, ds1 = guy * ny, ds2 = guz * nz;
    forces_spme_f32[3*i]     = -p.w * (ecell.inv_ax * ds0);
    forces_spme_f32[3*i + 1] = -p.w * (ecell.h01 * ds0 + ecell.inv_by * ds1);
    forces_spme_f32[3*i + 2] = -p.w * (ecell.h02 * ds0 + ecell.h12 * ds1 + ecell.inv_cz * ds2);
}

__global__ void k_merge_spme_forces_f32(float* forces_f32, const float* forces_spme_f32, int n3) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n3) forces_f32[k] += forces_spme_f32[k];
}

template <bool CalcEnerVir>
__global__ void k_res_spme_kspace_r2c_weighted(
    cufftComplex* grid_k, int nx, int ny, int nz,
    const float* __restrict__ bx_m, const float* __restrict__ by_m, const float* __restrict__ bz_m,
    CellMatF ecell, float beta, float weight, float dhdl_sign,
    double* e_rec, double* dhdl_rec, double* vir6,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) ecell = d_gp->ecell_f;
    int nz_c = (nz >> 1) + 1;
    int total_k = nx * ny * nz_c;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (tid < total_k) {
        if (tid == 0) {
            grid_k[0].x = 0.0f; grid_k[0].y = 0.0f;
        } else {
            int iz = tid % nz_c, tmp = tid / nz_c, iy = tmp % ny, ix = tmp / ny;
            bool is_tric = (fabsf(ecell.bx) > 1e-6f || fabsf(ecell.cx) > 1e-6f || fabsf(ecell.cy) > 1e-6f);
            bool is_nyq = (((nx & 1) == 0 && ix == (nx >> 1))
                        || ((ny & 1) == 0 && iy == (ny >> 1))
                        || ((nz & 1) == 0 && iz == (nz >> 1)));
            if (is_tric && is_nyq) {
                grid_k[tid].x = 0.0f; grid_k[tid].y = 0.0f;
            } else {
                float mx = static_cast<float>((ix <= nx / 2) ? ix : (ix - nx));
                float my = static_cast<float>((iy <= ny / 2) ? iy : (iy - ny));
                float mz = static_cast<float>(iz);
                float kx = (2.0f * kPiF) * (ecell.inv_ax * mx);
                float ky = (2.0f * kPiF) * (ecell.h01 * mx + ecell.inv_by * my);
                float kz = (2.0f * kPiF) * (ecell.h02 * mx + ecell.h12 * my + ecell.inv_cz * mz);
                float k2 = kx * kx + ky * ky + kz * kz;
                float inv_k2 = __fdividef(1.0f, k2);
                float vol = ecell.ax * ecell.by * ecell.cz;
                float inv_4b2 = 1.0f / (4.0f * beta * beta);
                float g = (2.0f * kPiF * kFElecF / vol) * __expf(-k2 * inv_4b2) * inv_k2
                          * __ldg(&bx_m[ix]) * __ldg(&by_m[iy]) * __ldg(&bz_m[iz]);
                cufftComplex qk = grid_k[tid];
                if constexpr (CalcEnerVir) {
                    float mult = (iz == 0 || ((nz & 1) == 0 && iz == (nz >> 1))) ? 1.0f : 2.0f;
                    float e_term = mult * g * (qk.x * qk.x + qk.y * qk.y);
                    float we = weight * e_term;
                    float vf = 2.0f * inv_k2 + 2.0f * inv_4b2;
                    acc[0] = static_cast<double>(we);
                    acc[1] = static_cast<double>(0.5f * we * (vf * kx * kx - 1.0f));
                    acc[2] = static_cast<double>(0.5f * we * (vf * ky * ky - 1.0f));
                    acc[3] = static_cast<double>(0.5f * we * (vf * kz * kz - 1.0f));
                    acc[4] = static_cast<double>(0.5f * we * (vf * kx * ky));
                    acc[5] = static_cast<double>(0.5f * we * (vf * kx * kz));
                    acc[6] = static_cast<double>(0.5f * we * (vf * ky * kz));
                    acc[7] = static_cast<double>(dhdl_sign * e_term);
                }
                float s = 2.0f * g * weight;
                grid_k[tid].x = qk.x * s;
                grid_k[tid].y = qk.y * s;
            }
        }
    }
    if constexpr (CalcEnerVir) {
        __shared__ double s_red[8][8];
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double v = acc[k];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) s_red[warp_id][k] = v;
        }
        __syncthreads();
        if (warp_id == 0 && lane < 8) {
            double sum = 0.0;
            for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
            if (sum != 0.0) {
                if (lane == 0) atomicAdd(e_rec, sum);
                else if (lane == 7) { if (dhdl_rec) atomicAdd(dhdl_rec, sum); }
                else atomicAdd(&vir6[lane - 1], sum);
            }
        }
    }
}

__global__ void k_res_spme_gather_r_add(
    const float4* __restrict__ pos_f32, int n,
    CellMatF ecell, int nx, int ny, int nz,
    const float* __restrict__ phi_grid_r, float* forces_spme_f32,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) ecell = d_gp->ecell_f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = __ldg(&pos_f32[i]);
    if (p.w == 0.0f) return;
    float sz = p.z * ecell.inv_cz;
    float sy = p.y * ecell.inv_by + p.z * ecell.h12;
    float sx = p.x * ecell.inv_ax + p.y * ecell.h01 + p.z * ecell.h02;
    sx -= floorf(sx); sy -= floorf(sy); sz -= floorf(sz);
    float ux = sx * nx, uy = sy * ny, uz = sz * nz;
    float fx = floorf(ux), fy = floorf(uy), fz = floorf(uz);
    int bx = static_cast<int>(fx); if (bx >= nx) bx -= nx;
    int by = static_cast<int>(fy); if (by >= ny) by -= ny;
    int bz = static_cast<int>(fz); if (bz >= nz) bz -= nz;
    float mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4_f(ux - fx, mx, dmx);
    bspline4_f(uy - fy, my, dmy);
    bspline4_f(uz - fz, mz, dmz);
    int gx[4], gy[4], gz[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int a = bx - k; gx[k] = (a < 0) ? (a + nx) : a;
        int b = by - k; gy[k] = (b < 0) ? (b + ny) : b;
        int c = bz - k; gz[k] = (c < 0) ? (c + nz) : c;
    }
    float gux = 0.0f, guy = 0.0f, guz = 0.0f;
    #pragma unroll
    for (int ix = 0; ix < 4; ++ix) {
        float mxi = mx[ix], dmxi = dmx[ix];
        int xbase = gx[ix] * ny;
        #pragma unroll
        for (int iy = 0; iy < 4; ++iy) {
            float myj = my[iy], dmyj = dmy[iy];
            int row = (xbase + gy[iy]) * nz;
            float sz0 = 0.0f, sz1 = 0.0f;
            #pragma unroll
            for (int iz = 0; iz < 4; ++iz) {
                float phi = __ldg(&phi_grid_r[row + gz[iz]]);
                sz0 += mz[iz] * phi;
                sz1 += dmz[iz] * phi;
            }
            gux += dmxi * myj * sz0;
            guy += mxi * dmyj * sz0;
            guz += mxi * myj * sz1;
        }
    }
    float ds0 = gux * nx, ds1 = guy * ny, ds2 = guz * nz;
    forces_spme_f32[3*i]     -= p.w * (ecell.inv_ax * ds0);
    forces_spme_f32[3*i + 1] -= p.w * (ecell.h01 * ds0 + ecell.inv_by * ds1);
    forces_spme_f32[3*i + 2] -= p.w * (ecell.h02 * ds0 + ecell.h12 * ds1 + ecell.inv_cz * ds2);
}

// ============================================================================
