// 2D 3dc dipole, 9-3 Z-walls, Leap-frog, GPU LINCS/SETTLE/VSite, CMAP, Umbrella & 1D/2D WT-MetaD kernels.
#pragma once

// 3dc + Dual 9-3 Z-Walls + Virial + GPU Leap-frog + LINCS + KE Tensor
// ============================================================================

__global__ void k_res_3dc_mz(const double* pos, const double* q, int n, double lz,
                             double* d_mz, uint32_t* err_flag,
                             const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) lz = d_gp->cell.cz;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[1] = {0.0};
    if (i < n) {
        double z = pos[3 * i + 2];
        if (z <= 0.0 || z >= lz || !isfinite(z)) {
            atomicOr(err_flag, 8u);
        } else {
            acc[0] = q[i] * z;
        }
    }
    double* tgts[1] = {d_mz};
    block_reduce_add_256<1>(acc, tgts);
}

__global__ void k_res_3dc_apply(const double* q, int n, const double* d_mz,
                                double vol_ext, double* forces, double* e_3dc, double* vir6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double mz = *d_mz;
    double pref = (2.0 * kPi / vol_ext) * kFElec;
    if (i == 0) {
        double e = pref * mz * mz;
        *e_3dc = e;
        atomicAdd(&vir6[0], -0.5 * e);
        atomicAdd(&vir6[1], -0.5 * e);
        atomicAdd(&vir6[2],  0.5 * e);
    }
    forces[3 * i + 2] += (-2.0 * pref * mz) * q[i];
}

__global__ void k_res_3dc_apply_weighted(const double* q, int n, const double* d_mz,
                                         double vol_ext, double weight, double dhdl_sign,
                                         double* forces, double* e_3dc, double* dhdl_coul_out,
                                         double* vir6) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double mz = *d_mz;
    double pref = (2.0 * kPi / vol_ext) * kFElec;
    if (i == 0) {
        double e = pref * mz * mz;
        if (weight != 0.0) {
            double we = weight * e;
            atomicAdd(e_3dc, we);
            atomicAdd(&vir6[0], -0.5 * we);
            atomicAdd(&vir6[1], -0.5 * we);
            atomicAdd(&vir6[2],  0.5 * we);
        }
        if (dhdl_sign != 0.0) {
            atomicAdd(dhdl_coul_out, dhdl_sign * e);
        }
    }
    if (weight != 0.0) {
        forces[3 * i + 2] += (-2.0 * pref * mz * weight) * q[i];
    }
}

__global__ void k_res_3dc_apply_f32(const double* q, int n, const double* d_mz,
                                    double vol_ext, float* forces_f32, double* e_3dc, double* vir6,
                                    const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) vol_ext = d_gp->vol_ext;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double mz = *d_mz;
    double pref = (2.0 * kPi / vol_ext) * kFElec;
    if (i == 0) {
        double e = pref * mz * mz;
        *e_3dc = e;
        atomicAdd(&vir6[0], -0.5 * e);
        atomicAdd(&vir6[1], -0.5 * e);
        atomicAdd(&vir6[2],  0.5 * e);
    }
    forces_f32[3 * i + 2] += static_cast<float>((-2.0 * pref * mz) * q[i]);
}

__global__ void k_res_zwalls_f32(const double* pos, const double* wsig, const double* weps,
                                 int n, double lz, double rho, double r_linpot,
                                 float* forces_f32, double* e_wall, double* vir6, uint32_t* err_flag,
                                 const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) lz = d_gp->cell.cz;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[2] = {0.0, 0.0};
    if (i < n) {
        double z = pos[3 * i + 2];
        double sig = wsig[i], eps = weps[i];
        double pref = (2.0 / 3.0) * kPi * rho * eps * sig * sig * sig;
        double dists[2] = { z, lz - z };
        double signs[2] = { 1.0, -1.0 };
        double u_sum = 0.0, fz_sum = 0.0, vzz_sum = 0.0;
        bool ok = true;
        for (int w = 0; w < 2; ++w) {
            double d = dists[w];
            if (d < kWallHardGuardNm || !isfinite(d)) { atomicOr(err_flag, 16u); ok = false; break; }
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
            vzz_sum -= 0.5 * d * fd;
        }
        if (ok) {
            forces_f32[3 * i + 2] += static_cast<float>(fz_sum);
            acc[0] = u_sum;
            acc[1] = vzz_sum;
        }
    }
    double* tgts[2] = {e_wall, &vir6[2]};
    block_reduce_add_256<2>(acc, tgts);
}

__global__ void k_res_zwalls(const double* pos, const double* wsig, const double* weps,
                             int n, double lz, double rho, double r_linpot,
                             double* forces, double* e_wall, double* vir6, uint32_t* err_flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[2] = {0.0, 0.0};
    if (i < n) {
        double z = pos[3 * i + 2];
        double sig = wsig[i], eps = weps[i];
        double pref = (2.0 / 3.0) * kPi * rho * eps * sig * sig * sig;
        double dists[2] = { z, lz - z };
        double signs[2] = { 1.0, -1.0 };
        double u_sum = 0.0, fz_sum = 0.0, vzz_sum = 0.0;
        bool ok = true;
        for (int w = 0; w < 2; ++w) {
            double d = dists[w];
            if (d < kWallHardGuardNm || !isfinite(d)) { atomicOr(err_flag, 16u); ok = false; break; }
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
            vzz_sum -= 0.5 * d * fd;
        }
        if (ok) {
            forces[3 * i + 2] += fz_sum;
            acc[0] = u_sum;
            acc[1] = vzz_sum;
        }
    }
    double* tgts[2] = {e_wall, &vir6[2]};
    block_reduce_add_256<2>(acc, tgts);
}

__global__ void k_res_leapfrog_unconstr(double* pos, double* old_pos, double* vel,
                                        const double* forces, const double* inv_m,
                                        int n, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double im = inv_m[i];
    if (im <= 0.0) {
        for (int a = 0; a < 3; ++a) {
            old_pos[3*i+a] = pos[3*i+a];
            vel[3*i+a] = 0.0;
        }
        return;
    }
    for (int a = 0; a < 3; ++a) {
        double x0 = pos[3*i+a];
        old_pos[3*i+a] = x0;
        double v = vel[3*i+a] + dt * im * forces[3*i+a];
        vel[3*i+a] = v;
        pos[3*i+a] = x0 + dt * v;
    }
}

__global__ void k_res_leapfrog_unconstr_f32(double* pos, double* old_pos, double* vel,
                                            const float* forces_f32, const float* forces_spme_f32,
                                            const double* inv_m, int n, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double im = inv_m[i];
    if (im <= 0.0) {
        for (int a = 0; a < 3; ++a) {
            old_pos[3*i+a] = pos[3*i+a];
            vel[3*i+a] = 0.0;
        }
        return;
    }
    for (int a = 0; a < 3; ++a) {
        double x0 = pos[3*i+a];
        old_pos[3*i+a] = x0;
        double f = static_cast<double>(forces_f32[3*i+a]) + (forces_spme_f32 ? static_cast<double>(forces_spme_f32[3*i+a]) : 0.0);
        double v = vel[3*i+a] + dt * im * f;
        vel[3*i+a] = v;
        pos[3*i+a] = x0 + dt * v;
    }
}

// GPU Steepest-Descent capped-displacement energy minimization step (reads merged total forces)
__global__ void k_res_steep_step(double* pos, const double* forces_f64, const float* forces_f32,
                                 const double* inv_m, int fast_mode, int n, double step_nm, double max_disp_nm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || inv_m[i] <= 0.0) return;
    double fx = fast_mode ? static_cast<double>(forces_f32[3*i])     : forces_f64[3*i];
    double fy = fast_mode ? static_cast<double>(forces_f32[3*i + 1]) : forces_f64[3*i + 1];
    double fz = fast_mode ? static_cast<double>(forces_f32[3*i + 2]) : forces_f64[3*i + 2];
    double fn = sqrt(fx*fx + fy*fy + fz*fz);
    if (fn > 1e-12 && isfinite(fn)) {
        double disp = fmin(step_nm, max_disp_nm);
        double scale = disp / fn;
        pos[3*i]     += scale * fx;
        pos[3*i + 1] += scale * fy;
        pos[3*i + 2] += scale * fz;
    }
}

template <bool CalcVir>
__global__ void k_res_lincs_project(double* pos, const double* __restrict__ old_pos,
                                    const double* __restrict__ inv_m,
                                    const LincsGpu* constr, int n_constr, CellMat cell,
                                    double dt, double* vir6) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double v_acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (k < n_constr) {
        LincsGpu c = constr[k];
        double obx, oby, obz;
        mic_vec(cell, old_pos[3*c.i]-old_pos[3*c.j], old_pos[3*c.i+1]-old_pos[3*c.j+1], old_pos[3*c.i+2]-old_pos[3*c.j+2], obx, oby, obz);
        double or2 = obx*obx + oby*oby + obz*obz;
        if (or2 >= 1e-24) {
            double inv_or = rsqrt(or2);
            double bx = obx * inv_or, by = oby * inv_or, bz = obz * inv_or;
            double dx, dy, dz;
            mic_vec(cell, pos[3*c.i]-pos[3*c.j], pos[3*c.i+1]-pos[3*c.j+1], pos[3*c.i+2]-pos[3*c.j+2], dx, dy, dz);
            double d2 = dx*dx + dy*dy + dz*dz;
            double db = dx*bx + dy*by + dz*bz;
            if (fabs(db) >= 1e-12) {
                double mi = inv_m[c.i], mj = inv_m[c.j];
                double m_sum = mi + mj;
                if (m_sum > 0.0) {
                    double corr = 0.5 * (d2 - c.length * c.length) / (2.0 * db * m_sum);
                    atomicAdd(&pos[3*c.i],     -mi * corr * bx);
                    atomicAdd(&pos[3*c.i + 1], -mi * corr * by);
                    atomicAdd(&pos[3*c.i + 2], -mi * corr * bz);
                    atomicAdd(&pos[3*c.j],      mj * corr * bx);
                    atomicAdd(&pos[3*c.j + 1],  mj * corr * by);
                    atomicAdd(&pos[3*c.j + 2],  mj * corr * bz);
                    if constexpr (CalcVir) {
                        double pref = 0.5 * corr * c.length / (dt * dt);
                        v_acc[0] = pref * bx * bx;
                        v_acc[1] = pref * by * by;
                        v_acc[2] = pref * bz * bz;
                        v_acc[3] = pref * bx * by;
                        v_acc[4] = pref * bx * bz;
                        v_acc[5] = pref * by * bz;
                    }
                }
            }
        }
    }
    if constexpr (CalcVir) {
        double* tgts[6] = {&vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<6>(v_acc, tgts);
    }
}

// Register-only symplectic SHAKE/LINCS heavy-atom star along old_pos bond unit vectors b_old (0 atomics!)
template <bool CalcVir, bool UpdateVel = false, bool IsTric = true>
__global__ void k_res_lincs_star(double* pos, const double* __restrict__ old_pos,
                                 double* vel, const double* __restrict__ inv_m,
                                 const StarLincsGpu* __restrict__ stars, int n_stars, CellMat cell,
                                 double dt, double* vir6, uint32_t* err_flag,
                                 const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell = d_gp->cell;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double v_acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    [[maybe_unused]] double inv_ax = 1.0 / cell.ax, inv_by = 1.0 / cell.by, inv_cz = 1.0 / cell.cz;
    auto fast_mic = [&](double dx, double dy, double dz, double& ox, double& oy, double& oz) {
        if constexpr (IsTric) {
            mic_vec(cell, dx, dy, dz, ox, oy, oz);
        } else {
            ox = dx - cell.ax * rint(dx * inv_ax);
            oy = dy - cell.by * rint(dy * inv_by);
            oz = dz - cell.cz * rint(dz * inv_cz);
        }
    };
    if (s < n_stars) {
        StarLincsGpu st = stars[s];
        int c = st.heavy;
        double cx = pos[3*c], cy = pos[3*c+1], cz = pos[3*c+2];
        double ocx = old_pos[3*c], ocy = old_pos[3*c+1], ocz = old_pos[3*c+2];
        double imc = inv_m[c];
        double hx[4], hy[4], hz[4], imh[4];
        [[maybe_unused]] double ohx[4], ohy[4], ohz[4];
        double bx[4], by[4], bz[4];
        [[maybe_unused]] double hx0[4], hy0[4], hz0[4];
        int cnt = st.count;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                int hi = st.h[m];
                hx[m] = pos[3*hi]; hy[m] = pos[3*hi+1]; hz[m] = pos[3*hi+2];
                double oxh = old_pos[3*hi], oyh = old_pos[3*hi+1], ozh = old_pos[3*hi+2];
                if constexpr (UpdateVel) {
                    ohx[m] = oxh; ohy[m] = oyh; ohz[m] = ozh;
                }
                imh[m] = inv_m[hi];
                double obx, oby, obz;
                fast_mic(ocx - oxh, ocy - oyh, ocz - ozh, obx, oby, obz);
                double or2 = obx*obx + oby*oby + obz*obz;
                if (or2 < 1e-24 || !isfinite(or2)) {
                    atomicOr(err_flag, 32u);
                    bx[m] = 0.0; by[m] = 0.0; bz[m] = 0.0;
                } else {
                    double inv_or = rsqrt(or2);
                    bx[m] = obx * inv_or;
                    by[m] = oby * inv_or;
                    bz[m] = obz * inv_or;
                }
                if constexpr (CalcVir) {
                    hx0[m] = hx[m]; hy0[m] = hy[m]; hz0[m] = hz[m];
                }
            } else {
                hx[m] = 0.0; hy[m] = 0.0; hz[m] = 0.0; imh[m] = 0.0;
                bx[m] = 0.0; by[m] = 0.0; bz[m] = 0.0;
                if constexpr (UpdateVel) { ohx[m] = 0.0; ohy[m] = 0.0; ohz[m] = 0.0; }
                if constexpr (CalcVir) { hx0[m] = 0.0; hy0[m] = 0.0; hz0[m] = 0.0; }
            }
        }
        #pragma unroll
        for (int iter = 0; iter < 6; ++iter) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) {
                    double dx, dy, dz;
                    fast_mic(cx - hx[m], cy - hy[m], cz - hz[m], dx, dy, dz);
                    double d2 = dx*dx + dy*dy + dz*dz;
                    double db = dx * bx[m] + dy * by[m] + dz * bz[m];
                    if (fabs(db) < 1e-12 || !isfinite(db)) {
                        atomicOr(err_flag, 32u);
                    } else {
                        double l2 = st.len[m] * st.len[m];
                        double corr = (d2 - l2) / (2.0 * db * (imc + imh[m]));
                        if (!isfinite(corr)) {
                            atomicOr(err_flag, 32u);
                        } else {
                            cx    -= imc * corr * bx[m]; cy    -= imc * corr * by[m]; cz    -= imc * corr * bz[m];
                            hx[m] += imh[m] * corr * bx[m]; hy[m] += imh[m] * corr * by[m]; hz[m] += imh[m] * corr * bz[m];
                        }
                    }
                }
            }
        }
        pos[3*c] = cx; pos[3*c+1] = cy; pos[3*c+2] = cz;
        if constexpr (UpdateVel) {
            double inv_dt = 1.0 / dt;
            vel[3*c]   = (cx - ocx) * inv_dt;
            vel[3*c+1] = (cy - ocy) * inv_dt;
            vel[3*c+2] = (cz - ocz) * inv_dt;
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                int hi = st.h[m];
                double dx_fin, dy_fin, dz_fin;
                fast_mic(cx - hx[m], cy - hy[m], cz - hz[m], dx_fin, dy_fin, dz_fin);
                double r_fin = sqrt(dx_fin * dx_fin + dy_fin * dy_fin + dz_fin * dz_fin);
                if (!isfinite(r_fin) || fabs(r_fin - st.len[m]) > 1e-2 * st.len[m]) {
                    atomicOr(err_flag, 32u);
                }
                pos[3*hi] = hx[m]; pos[3*hi+1] = hy[m]; pos[3*hi+2] = hz[m];
                if constexpr (UpdateVel) {
                    double inv_dt = 1.0 / dt;
                    vel[3*hi]   = (hx[m] - ohx[m]) * inv_dt;
                    vel[3*hi+1] = (hy[m] - ohy[m]) * inv_dt;
                    vel[3*hi+2] = (hz[m] - ohz[m]) * inv_dt;
                }
                if constexpr (CalcVir) {
                    double dx = st.len[m] * bx[m];
                    double dy = st.len[m] * by[m];
                    double dz = st.len[m] * bz[m];
                    double dhx = hx[m] - hx0[m];
                    double dhy = hy[m] - hy0[m];
                    double dhz = hz[m] - hz0[m];
                    double pref = 0.5 / (imh[m] * dt * dt);
                    v_acc[0] += pref * dx * dhx;
                    v_acc[1] += pref * dy * dhy;
                    v_acc[2] += pref * dz * dhz;
                    v_acc[3] += 0.5 * pref * (dx * dhy + dy * dhx);
                    v_acc[4] += 0.5 * pref * (dx * dhz + dz * dhx);
                    v_acc[5] += 0.5 * pref * (dy * dhz + dz * dhy);
                }
            }
        }
    }
    if constexpr (CalcVir) {
        double* tgts[6] = {&vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<6>(v_acc, tgts);
    }
}

__global__ void k_lincs_setup_b_init_rhs(
    const double* __restrict__ pos, const double* __restrict__ old_pos,
    const LincsGpu* __restrict__ constr, const double* __restrict__ s_diag,
    int nc, CellMat cell,
    double* b_vec, double* rhs, double* sol, uint32_t* err_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nc) return;
    LincsGpu c = constr[k];
    double obx, oby, obz;
    mic_vec(cell, old_pos[3*c.i] - old_pos[3*c.j], old_pos[3*c.i+1] - old_pos[3*c.j+1], old_pos[3*c.i+2] - old_pos[3*c.j+2], obx, oby, obz);
    double or2 = obx * obx + oby * oby + obz * obz;
    if (!isfinite(or2) || or2 < 1e-24) {
        atomicOr(err_flag, 32u);
        b_vec[3*k] = 0.0; b_vec[3*k+1] = 0.0; b_vec[3*k+2] = 0.0;
        rhs[k] = 0.0; sol[k] = 0.0;
        return;
    }
    double inv_or = rsqrt(or2);
    double bx = obx * inv_or, by = oby * inv_or, bz = obz * inv_or;
    b_vec[3*k] = bx; b_vec[3*k+1] = by; b_vec[3*k+2] = bz;
    double dx, dy, dz;
    mic_vec(cell, pos[3*c.i] - pos[3*c.j], pos[3*c.i+1] - pos[3*c.j+1], pos[3*c.i+2] - pos[3*c.j+2], dx, dy, dz);
    double proj = dx * bx + dy * by + dz * bz;
    double r0 = s_diag[k] * (proj - c.length);
    rhs[k] = r0;
    sol[k] = r0;
}

__global__ void k_lincs_precompute_a(
    const double* __restrict__ b_vec,
    const int32_t* __restrict__ csr_off, const int32_t* __restrict__ csr_nbr,
    const double* __restrict__ csr_pref, int nc,
    double* a_val
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nc) return;
    double bkx = b_vec[3*k], bky = b_vec[3*k+1], bkz = b_vec[3*k+2];
    int s = csr_off[k], e = csr_off[k+1];
    for (int p = s; p < e; ++p) {
        int l = csr_nbr[p];
        double dot = bkx * b_vec[3*l] + bky * b_vec[3*l+1] + bkz * b_vec[3*l+2];
        a_val[p] = csr_pref[p] * dot;
    }
}

__global__ void k_lincs_neumann_step(
    const int32_t* __restrict__ csr_off, const int32_t* __restrict__ csr_nbr,
    const double* __restrict__ a_val, const double* __restrict__ rhs,
    int nc, double* tmp, double* sol
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nc) return;
    int s = csr_off[k], e = csr_off[k+1];
    double sum = 0.0;
    for (int p = s; p < e; ++p) {
        sum += a_val[p] * rhs[csr_nbr[p]];
    }
    tmp[k] = sum;
    sol[k] += sum;
}

template <bool CalcVir>
__global__ void k_lincs_apply_lambda(
    double* pos, const double* __restrict__ inv_m,
    const LincsGpu* __restrict__ constr, const double* __restrict__ s_diag,
    const double* __restrict__ b_vec, const double* __restrict__ sol,
    int nc, double dt, double* vir6
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double v_acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (k < nc) {
        LincsGpu c = constr[k];
        double lam = s_diag[k] * sol[k];
        double bx = b_vec[3*k], by = b_vec[3*k+1], bz = b_vec[3*k+2];
        double mi = inv_m[c.i], mj = inv_m[c.j];
        atomicAdd(&pos[3*c.i],     -mi * lam * bx);
        atomicAdd(&pos[3*c.i + 1], -mi * lam * by);
        atomicAdd(&pos[3*c.i + 2], -mi * lam * bz);
        atomicAdd(&pos[3*c.j],      mj * lam * bx);
        atomicAdd(&pos[3*c.j + 1],  mj * lam * by);
        atomicAdd(&pos[3*c.j + 2],  mj * lam * bz);
        if constexpr (CalcVir) {
            double pref = 0.5 * lam * c.length / (dt * dt);
            v_acc[0] = pref * bx * bx;
            v_acc[1] = pref * by * by;
            v_acc[2] = pref * bz * bz;
            v_acc[3] = pref * bx * by;
            v_acc[4] = pref * bx * bz;
            v_acc[5] = pref * by * bz;
        }
    }
    if constexpr (CalcVir) {
        double* tgts[6] = {&vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<6>(v_acc, tgts);
    }
}

__global__ void k_lincs_rot_rhs(
    const double* __restrict__ pos, const LincsGpu* __restrict__ constr,
    const double* __restrict__ s_diag, int nc, CellMat cell,
    double* rhs, double* sol, uint32_t* err_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nc) return;
    LincsGpu c = constr[k];
    double dx, dy, dz;
    mic_vec(cell, pos[3*c.i] - pos[3*c.j], pos[3*c.i+1] - pos[3*c.j+1], pos[3*c.i+2] - pos[3*c.j+2], dx, dy, dz);
    double p2 = dx * dx + dy * dy + dz * dz;
    double d2 = c.length * c.length;
    double arg = 2.0 * d2 - p2;
    if (!isfinite(arg) || arg <= 0.0) {
        atomicOr(err_flag, 32u);
        rhs[k] = 0.0;
        sol[k] = 0.0;
        return;
    }
    double r = s_diag[k] * (c.length - sqrt(arg));
    rhs[k] = r;
    sol[k] = r;
}

__global__ void k_lincs_check_residual(
    const double* __restrict__ pos, const LincsGpu* __restrict__ constr,
    int nc, CellMat cell, double tol, uint32_t flag_bit, uint32_t* err_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nc) return;
    LincsGpu c = constr[k];
    double dx, dy, dz;
    mic_vec(cell, pos[3*c.i] - pos[3*c.j], pos[3*c.i+1] - pos[3*c.j+1], pos[3*c.i+2] - pos[3*c.j+2], dx, dy, dz);
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    double rel = fabs(r - c.length) / c.length;
    if (!isfinite(rel) || rel > tol) {
        atomicOr(err_flag, flag_bit);
    }
}

struct LincsCsrGpu {
    int nc = 0;
    int nnz = 0;
    LincsGpu *d_constr = nullptr;
    double *d_s_diag = nullptr;
    int32_t *d_csr_off = nullptr;
    int32_t *d_csr_nbr = nullptr;
    double *d_csr_pref = nullptr;
    double *d_b_vec = nullptr;
    double *d_rhs = nullptr;
    double *d_sol = nullptr;
    double *d_tmp = nullptr;
    double *d_a_val = nullptr;
};

static LincsCsrGpu build_lincs_csr(
    int n_atoms,
    const double* h_inv_m,
    const LincsGpu* constr,
    int nc
) {
    LincsCsrGpu out{};
    out.nc = nc;
    if (nc <= 0) return out;
    std::vector<double> s_diag(static_cast<size_t>(nc), 0.0);
    // Atom -> (constraint index, +1 if atom == c.i else -1 if atom == c.j)
    std::vector<std::vector<std::pair<int32_t, int>>> atom_adj(static_cast<size_t>(n_atoms));
    for (int k = 0; k < nc; ++k) {
        int a = constr[k].i, b = constr[k].j;
        double sum = h_inv_m[a] + h_inv_m[b];
        s_diag[k] = (sum > 0.0) ? (1.0 / sqrt(sum)) : 0.0;
        atom_adj[a].push_back({k, +1});
        atom_adj[b].push_back({k, -1});
    }
    std::vector<int32_t> csr_off(static_cast<size_t>(nc) + 1, 0);
    std::vector<int32_t> csr_nbr;
    std::vector<double> csr_pref;
    for (int k = 0; k < nc; ++k) {
        int ends[2] = { constr[k].i, constr[k].j };
        int signs[2] = { +1, -1 };
        for (int e_idx = 0; e_idx < 2; ++e_idx) {
            int shared = ends[e_idx];
            int sk = signs[e_idx];
            for (const auto& entry : atom_adj[shared]) {
                int l = entry.first;
                if (l == k) continue;
                int sl = entry.second;
                double sign = -static_cast<double>(sk * sl);
                csr_nbr.push_back(l);
                csr_pref.push_back(sign * h_inv_m[shared] * s_diag[k] * s_diag[l]);
            }
        }
        csr_off[k + 1] = static_cast<int32_t>(csr_nbr.size());
    }
    out.nnz = static_cast<int>(csr_nbr.size());
    cudaMalloc(&out.d_constr, sizeof(LincsGpu) * static_cast<size_t>(nc));
    cudaMalloc(&out.d_s_diag, sizeof(double) * static_cast<size_t>(nc));
    cudaMalloc(&out.d_csr_off, sizeof(int32_t) * static_cast<size_t>(nc + 1));
    cudaMalloc(&out.d_csr_nbr, sizeof(int32_t) * std::max<size_t>(1, csr_nbr.size()));
    cudaMalloc(&out.d_csr_pref, sizeof(double) * std::max<size_t>(1, csr_pref.size()));
    cudaMalloc(&out.d_a_val, sizeof(double) * std::max<size_t>(1, csr_pref.size()));
    cudaMalloc(&out.d_b_vec, sizeof(double) * static_cast<size_t>(nc) * 3);
    cudaMalloc(&out.d_rhs, sizeof(double) * static_cast<size_t>(nc));
    cudaMalloc(&out.d_sol, sizeof(double) * static_cast<size_t>(nc));
    cudaMalloc(&out.d_tmp, sizeof(double) * static_cast<size_t>(nc));
    cudaMemcpy(out.d_constr, constr, sizeof(LincsGpu) * static_cast<size_t>(nc), cudaMemcpyHostToDevice);
    cudaMemcpy(out.d_s_diag, s_diag.data(), sizeof(double) * static_cast<size_t>(nc), cudaMemcpyHostToDevice);
    cudaMemcpy(out.d_csr_off, csr_off.data(), sizeof(int32_t) * static_cast<size_t>(nc + 1), cudaMemcpyHostToDevice);
    if (!csr_nbr.empty()) {
        cudaMemcpy(out.d_csr_nbr, csr_nbr.data(), sizeof(int32_t) * csr_nbr.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_csr_pref, csr_pref.data(), sizeof(double) * csr_pref.size(), cudaMemcpyHostToDevice);
    }
    return out;
}

static void destroy_lincs_csr(LincsCsrGpu& csr) {
    if (csr.d_constr) cudaFree(csr.d_constr);
    if (csr.d_s_diag) cudaFree(csr.d_s_diag);
    if (csr.d_csr_off) cudaFree(csr.d_csr_off);
    if (csr.d_csr_nbr) cudaFree(csr.d_csr_nbr);
    if (csr.d_csr_pref) cudaFree(csr.d_csr_pref);
    if (csr.d_b_vec) cudaFree(csr.d_b_vec);
    if (csr.d_rhs) cudaFree(csr.d_rhs);
    if (csr.d_sol) cudaFree(csr.d_sol);
    if (csr.d_tmp) cudaFree(csr.d_tmp);
    if (csr.d_a_val) cudaFree(csr.d_a_val);
    csr = LincsCsrGpu{};
}

template <bool CalcVir>
static void launch_lincs_csr(
    double* d_pos,
    const double* d_old_pos,
    const double* d_inv_m,
    const LincsCsrGpu& csr,
    CellMat cell,
    double dt,
    double* d_vir6,
    uint32_t* d_err,
    uint32_t* d_lincs_more,
    uint32_t* h_pinned_lincs_more,
    int order,
    int iterations,
    cudaStream_t stream
) {
    if (csr.nc <= 0) return;
    int lb = (csr.nc + 255) / 256;
    double* p_rhs = csr.d_rhs;
    double* p_tmp = csr.d_tmp;
    k_lincs_setup_b_init_rhs<<<lb, 256, 0, stream>>>(
        d_pos, d_old_pos, csr.d_constr, csr.d_s_diag, csr.nc, cell, csr.d_b_vec, p_rhs, csr.d_sol, d_err
    );
    k_lincs_precompute_a<<<lb, 256, 0, stream>>>(
        csr.d_b_vec, csr.d_csr_off, csr.d_csr_nbr, csr.d_csr_pref, csr.nc, csr.d_a_val
    );
    for (int o = 0; o < order; ++o) {
        k_lincs_neumann_step<<<lb, 256, 0, stream>>>(
            csr.d_csr_off, csr.d_csr_nbr, csr.d_a_val, p_rhs, csr.nc, p_tmp, csr.d_sol
        );
        std::swap(p_rhs, p_tmp);
    }
    k_lincs_apply_lambda<CalcVir><<<lb, 256, 0, stream>>>(
        d_pos, d_inv_m, csr.d_constr, csr.d_s_diag, csr.d_b_vec, csr.d_sol, csr.nc, dt, d_vir6
    );
    auto run_rot_iter = [&]() {
        p_rhs = csr.d_rhs;
        p_tmp = csr.d_tmp;
        k_lincs_rot_rhs<<<lb, 256, 0, stream>>>(
            d_pos, csr.d_constr, csr.d_s_diag, csr.nc, cell, p_rhs, csr.d_sol, d_err
        );
        for (int o = 0; o < order; ++o) {
            k_lincs_neumann_step<<<lb, 256, 0, stream>>>(
                csr.d_csr_off, csr.d_csr_nbr, csr.d_a_val, p_rhs, csr.nc, p_tmp, csr.d_sol
            );
            std::swap(p_rhs, p_tmp);
        }
        k_lincs_apply_lambda<CalcVir><<<lb, 256, 0, stream>>>(
            d_pos, d_inv_m, csr.d_constr, csr.d_s_diag, csr.d_b_vec, csr.d_sol, csr.nc, dt, d_vir6
        );
    };
    for (int it = 0; it < iterations; ++it) {
        run_rot_iter();
    }
    // Adaptive coupled-ring continuation matching CPU LincsSystem (up to iterations + 8)
    for (int extra = 0; extra < 8; ++extra) {
        cudaMemsetAsync(d_lincs_more, 0, sizeof(uint32_t), stream);
        k_lincs_check_residual<<<lb, 256, 0, stream>>>(d_pos, csr.d_constr, csr.nc, cell, 1e-6, 1u, d_lincs_more);
        cudaMemcpyAsync(h_pinned_lincs_more, d_lincs_more, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        if (*h_pinned_lincs_more == 0u) break;
        run_rot_iter();
    }
    k_lincs_check_residual<<<lb, 256, 0, stream>>>(d_pos, csr.d_constr, csr.nc, cell, 1e-3, 32u, d_err);
}

template <bool CalcKe>
__global__ void k_res_finalize_vel_ke_t(const double* __restrict__ pos, const double* __restrict__ old_pos,
                                        double* vel, const double* __restrict__ inv_m,
                                        int n, double dt, double v_scale,
                                        double* d_ke, double* d_ke6,
                                        const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) v_scale = d_gp->v_scale;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double kx = 0.0, ky = 0.0, kz = 0.0, kxy = 0.0, kxz = 0.0, kyz = 0.0;
    if (i < n) {
        double im = inv_m[i];
        if (im <= 0.0) {
            vel[3*i] = 0.0; vel[3*i+1] = 0.0; vel[3*i+2] = 0.0;
        } else {
            double vx, vy, vz;
            if (old_pos != nullptr) {
                double inv_dt = 1.0 / dt;
                vx = ((pos[3*i]   - old_pos[3*i])   * inv_dt) * v_scale;
                vy = ((pos[3*i+1] - old_pos[3*i+1]) * inv_dt) * v_scale;
                vz = ((pos[3*i+2] - old_pos[3*i+2]) * inv_dt) * v_scale;
            } else {
                vx = vel[3*i]   * v_scale;
                vy = vel[3*i+1] * v_scale;
                vz = vel[3*i+2] * v_scale;
            }
            vel[3*i] = vx; vel[3*i+1] = vy; vel[3*i+2] = vz;
            if constexpr (CalcKe) {
                double m = 1.0 / im;
                kx  = 0.5 * m * vx * vx;
                ky  = 0.5 * m * vy * vy;
                kz  = 0.5 * m * vz * vz;
                kxy = 0.5 * m * vx * vy;
                kxz = 0.5 * m * vx * vz;
                kyz = 0.5 * m * vy * vz;
            }
        }
    }
    if constexpr (CalcKe) {
        __shared__ double s_ke[8][6];
        int warp_id = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        double vals[6] = {kx, ky, kz, kxy, kxz, kyz};
        #pragma unroll
        for (int a = 0; a < 6; ++a) {
            double v = vals[a];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) s_ke[warp_id][a] = v;
        }
        __syncthreads();
        if (warp_id == 0 && lane < 6) {
            double sum = 0.0;
            for (int w = 0; w < 8; ++w) sum += s_ke[w][lane];
            if (sum != 0.0) {
                atomicAdd(&d_ke6[lane], sum);
                if (lane < 3) atomicAdd(d_ke, sum);
            }
        }
    }
}

__global__ void k_res_finalize_vel_ke(const double* pos, const double* old_pos, double* vel,
                                      const double* inv_m, int n, double dt, double v_scale,
                                      double* d_ke, double* d_ke6) {
    __shared__ double s_ke[8][6];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    double kx = 0.0, ky = 0.0, kz = 0.0, kxy = 0.0, kxz = 0.0, kyz = 0.0;
    if (i < n) {
        double im = inv_m[i];
        if (im <= 0.0) {
            vel[3*i] = 0.0; vel[3*i+1] = 0.0; vel[3*i+2] = 0.0;
        } else {
            double m = 1.0 / im;
            double vx, vy, vz;
            if (old_pos != nullptr) {
                double inv_dt = 1.0 / dt;
                vx = ((pos[3*i]   - old_pos[3*i])   * inv_dt) * v_scale;
                vy = ((pos[3*i+1] - old_pos[3*i+1]) * inv_dt) * v_scale;
                vz = ((pos[3*i+2] - old_pos[3*i+2]) * inv_dt) * v_scale;
            } else {
                vx = vel[3*i]   * v_scale;
                vy = vel[3*i+1] * v_scale;
                vz = vel[3*i+2] * v_scale;
            }
            vel[3*i] = vx; vel[3*i+1] = vy; vel[3*i+2] = vz;
            kx  = 0.5 * m * vx * vx;
            ky  = 0.5 * m * vy * vy;
            kz  = 0.5 * m * vz * vz;
            kxy = 0.5 * m * vx * vy;
            kxz = 0.5 * m * vx * vz;
            kyz = 0.5 * m * vy * vz;
        }
    }
    double vals[6] = {kx, ky, kz, kxy, kxz, kyz};
    #pragma unroll
    for (int a = 0; a < 6; ++a) {
        double v = vals[a];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) s_ke[warp_id][a] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 6) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += s_ke[w][lane];
        if (sum != 0.0) {
            atomicAdd(&d_ke6[lane], sum);
            if (lane < 3) atomicAdd(d_ke, sum);
        }
    }
}

__global__ void k_res_com_accum(const double* __restrict__ vel, const double* __restrict__ inv_m,
                                int n, double* d_com_p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    if (i < n && inv_m[i] > 0.0) {
        double m = 1.0 / inv_m[i];
        acc[0] = m * vel[3*i];
        acc[1] = m * vel[3*i + 1];
        acc[2] = m * vel[3*i + 2];
        acc[3] = m;
    }
    double* tgts[4] = {&d_com_p[0], &d_com_p[1], &d_com_p[2], &d_com_p[3]};
    block_reduce_add_256<4>(acc, tgts);
}

__global__ void k_res_com_sub_ke(double* vel, const double* __restrict__ inv_m,
                                 int n, const double* __restrict__ d_com_p,
                                 int com_mode, double* d_ke, double* d_ke6) {
    __shared__ double s_ke[8][6];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    double m_tot = d_com_p[3];
    double vcx = (m_tot > 0.0) ? (d_com_p[0] / m_tot) : 0.0;
    double vcy = (m_tot > 0.0) ? (d_com_p[1] / m_tot) : 0.0;
    double vcz = (com_mode == 1 && m_tot > 0.0) ? (d_com_p[2] / m_tot) : 0.0;
    double kx = 0.0, ky = 0.0, kz = 0.0, kxy = 0.0, kxz = 0.0, kyz = 0.0;
    if (i < n && inv_m[i] > 0.0) {
        double m = 1.0 / inv_m[i];
        double vx = vel[3*i]     - vcx;
        double vy = vel[3*i + 1] - vcy;
        double vz = vel[3*i + 2] - vcz;
        vel[3*i] = vx; vel[3*i + 1] = vy; vel[3*i + 2] = vz;
        kx  = 0.5 * m * vx * vx;
        ky  = 0.5 * m * vy * vy;
        kz  = 0.5 * m * vz * vz;
        kxy = 0.5 * m * vx * vy;
        kxz = 0.5 * m * vx * vz;
        kyz = 0.5 * m * vy * vz;
    }
    double vals[6] = {kx, ky, kz, kxy, kxz, kyz};
    #pragma unroll
    for (int a = 0; a < 6; ++a) {
        double v = vals[a];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) s_ke[warp_id][a] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 6) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += s_ke[w][lane];
        if (sum != 0.0) {
            atomicAdd(&d_ke6[lane], sum);
            if (lane < 3) atomicAdd(d_ke, sum);
        }
    }
}

__global__ void k_res_scale_box(double* pos, int n, double mu_xy, double mu_z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    pos[3*i]     *= mu_xy;
    pos[3*i + 1] *= mu_xy;
    pos[3*i + 2] *= mu_z;
}

__global__ void k_res_apply_thermo_baro(double* pos, double* vel, int n,
                                        double v_scale_xy, double v_scale_z, double mu_xy, double mu_z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (v_scale_xy != 1.0 || v_scale_z != 1.0) {
        vel[3*i]     *= v_scale_xy;
        vel[3*i + 1] *= v_scale_xy;
        vel[3*i + 2] *= v_scale_z;
    }
    if (mu_xy != 1.0 || mu_z != 1.0) {
        pos[3*i]     *= mu_xy;
        pos[3*i + 1] *= mu_xy;
        pos[3*i + 2] *= mu_z;
    }
}

__global__ void k_res_apply_thermo_baro_aniso(double* pos, double* vel, int n,
                                              double w00, double w11, double w22,
                                              double w01, double w02, double w12,
                                              double m00, double m11, double m22,
                                              double m01, double m02, double m12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Symplectic canonical momentum map v' = v_scale * M^-T v (lower-triangular)
    double vx = vel[3*i], vy = vel[3*i + 1], vz = vel[3*i + 2];
    vel[3*i]     = w00 * vx;
    vel[3*i + 1] = w01 * vx + w11 * vy;
    vel[3*i + 2] = w02 * vx + w12 * vy + w22 * vz;
    double x = pos[3*i], y = pos[3*i + 1], z = pos[3*i + 2];
    pos[3*i]     = m00 * x + m01 * y + m02 * z;
    pos[3*i + 1] = m11 * y + m12 * z;
    pos[3*i + 2] = m22 * z;
}

__global__ void k_res_apply_baro_ref_f32(float4* ref_pos, int n,
                                         double m00, double m11, double m22,
                                         double m01, double m02, double m12) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = ref_pos[i];
    double x = p.x, y = p.y, z = p.z;
    p.x = static_cast<float>(m00 * x + m01 * y + m02 * z);
    p.y = static_cast<float>(m11 * y + m12 * z);
    p.z = static_cast<float>(m22 * z);
    ref_pos[i] = p;
}

__global__ void k_check_disp_f32(const double* __restrict__ pos,
                                 const float4* __restrict__ ref_pos,
                                 int n, float half_skin2, int* d_nblist_flag,
                                 const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) half_skin2 = d_gp->half_skin2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool over = false;
    if (i < n) {
        float4 r = ref_pos[i];
        float dx = static_cast<float>(pos[3 * i])     - r.x;
        float dy = static_cast<float>(pos[3 * i + 1]) - r.y;
        float dz = static_cast<float>(pos[3 * i + 2]) - r.z;
        if (dx * dx + dy * dy + dz * dz > half_skin2) {
            over = true;
        }
    }
    unsigned hit = __ballot_sync(0xFFFFFFFFu, over);
    if ((threadIdx.x & 31) == 0 && hit != 0) {
        atomicExch(d_nblist_flag, 1);
    }
}

__global__ void k_probe_evap_z(const double* __restrict__ pos,
                               const double* __restrict__ inv_m,
                               const int2* __restrict__ ranges,
                               int n_mols, double z_absorb, int* d_hit) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    bool crossed = false;
    if (m < n_mols) {
        int2 rng = ranges[m];
        double m_sum = 0.0, zm_sum = 0.0;
        for (int a = rng.x; a < rng.y; ++a) {
            if (inv_m[a] <= 0.0) continue;
            double ma = 1.0 / inv_m[a];
            m_sum += ma;
            zm_sum += ma * pos[3 * a + 2];
        }
        if (m_sum <= 0.0 || !isfinite(zm_sum) || (zm_sum / m_sum) >= (z_absorb - 1e-12)) {
            crossed = true;
        }
    }
    unsigned hit = __ballot_sync(0xFFFFFFFFu, crossed);
    if ((threadIdx.x & 31) == 0 && hit != 0) {
        atomicExch(d_hit, 1);
    }
}

template <bool CalcVir>
__global__ void k_res_settle(double* pos, const double* __restrict__ old_pos,
                             const double* __restrict__ inv_m,
                             const SettleGpu* __restrict__ settles, int n_settles,
                             CellMat cell, double dt, double* vir6, uint32_t* err_flag,
                             const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell = d_gp->cell;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_settles) {
        SettleGpu s = settles[idx];
        double m_o = 1.0 / inv_m[s.ow];
        double m_h = 0.5 * (1.0 / inv_m[s.hw1] + 1.0 / inv_m[s.hw2]);
        double inv_m_tot = 1.0 / (m_o + 2.0 * m_h);
        double rc = 0.5 * s.d_hh;
        double h_sq = s.d_oh * s.d_oh - rc * rc;
        if (!(h_sq > 0.0)) {
            atomicOr(err_flag, 4u);
        } else {
            double h = sqrt(h_sq);
            double ra = h * (2.0 * m_h) * inv_m_tot;
            double rb = h - ra;

            double r_a0x = old_pos[3 * s.ow], r_a0y = old_pos[3 * s.ow + 1], r_a0z = old_pos[3 * s.ow + 2];
            double dab0x, dab0y, dab0z, dac0x, dac0y, dac0z;
            mic_vec(cell, old_pos[3 * s.hw1] - r_a0x, old_pos[3 * s.hw1 + 1] - r_a0y, old_pos[3 * s.hw1 + 2] - r_a0z, dab0x, dab0y, dab0z);
            mic_vec(cell, old_pos[3 * s.hw2] - r_a0x, old_pos[3 * s.hw2 + 1] - r_a0y, old_pos[3 * s.hw2 + 2] - r_a0z, dac0x, dac0y, dac0z);
            double dbc0x = dac0x - dab0x, dbc0y = dac0y - dab0y, dbc0z = dac0z - dab0z;
            double bc0_len = sqrt(dbc0x * dbc0x + dbc0y * dbc0y + dbc0z * dbc0z);
            double n0x = dab0y * dac0z - dab0z * dac0y;
            double n0y = dab0z * dac0x - dab0x * dac0z;
            double n0z = dab0x * dac0y - dab0y * dac0x;
            double n0_len = sqrt(n0x * n0x + n0y * n0y + n0z * n0z);
            if (!(bc0_len > 1e-12 && n0_len > 1e-14)) {
                atomicOr(err_flag, 4u);
            } else {
                double e1x = dbc0x / bc0_len, e1y = dbc0y / bc0_len, e1z = dbc0z / bc0_len;
                double e3x = n0x / n0_len,    e3y = n0y / n0_len,    e3z = n0z / n0_len;
                double e2x = e3y * e1z - e3z * e1y;
                double e2y = e3z * e1x - e3x * e1z;
                double e2z = e3x * e1y - e3y * e1x;

                double cm0x = m_h * (dab0x + dac0x) * inv_m_tot;
                double cm0y = m_h * (dab0y + dac0y) * inv_m_tot;
                double cm0z = m_h * (dab0z + dac0z) * inv_m_tot;
                double a0x = -cm0x, a0y = -cm0y, a0z = -cm0z;
                double b0x = dab0x - cm0x, b0y = dab0y - cm0y, b0z = dab0z - cm0z;
                double c0x = dac0x - cm0x, c0y = dac0y - cm0y, c0z = dac0z - cm0z;
                double x0[3] = {
                    a0x * e1x + a0y * e1y + a0z * e1z,
                    b0x * e1x + b0y * e1y + b0z * e1z,
                    c0x * e1x + c0y * e1y + c0z * e1z
                };
                double y0[3] = {
                    a0x * e2x + a0y * e2y + a0z * e2z,
                    b0x * e2x + b0y * e2y + b0z * e2z,
                    c0x * e2x + c0y * e2y + c0z * e2z
                };

                double r_apx = pos[3 * s.ow], r_apy = pos[3 * s.ow + 1], r_apz = pos[3 * s.ow + 2];
                double dabpx, dabpy, dabpz, dacpx, dacpy, dacpz;
                mic_vec(cell, pos[3 * s.hw1] - r_apx, pos[3 * s.hw1 + 1] - r_apy, pos[3 * s.hw1 + 2] - r_apz, dabpx, dabpy, dabpz);
                mic_vec(cell, pos[3 * s.hw2] - r_apx, pos[3 * s.hw2 + 1] - r_apy, pos[3 * s.hw2 + 2] - r_apz, dacpx, dacpy, dacpz);
                double cmpx = m_h * (dabpx + dacpx) * inv_m_tot;
                double cmpy = m_h * (dabpy + dacpy) * inv_m_tot;
                double cmpz = m_h * (dabpz + dacpz) * inv_m_tot;
                double a1wx = -cmpx, a1wy = -cmpy, a1wz = -cmpz;
                double b1wx = dabpx - cmpx, b1wy = dabpy - cmpy, b1wz = dabpz - cmpz;
                double c1wx = dacpx - cmpx, c1wy = dacpy - cmpy, c1wz = dacpz - cmpz;

                double x1[3] = {
                    a1wx * e1x + a1wy * e1y + a1wz * e1z,
                    b1wx * e1x + b1wy * e1y + b1wz * e1z,
                    c1wx * e1x + c1wy * e1y + c1wz * e1z
                };
                double y1[3] = {
                    a1wx * e2x + a1wy * e2y + a1wz * e2z,
                    b1wx * e2x + b1wy * e2y + b1wz * e2z,
                    c1wx * e2x + c1wy * e2y + c1wz * e2z
                };
                double za1 = a1wx * e3x + a1wy * e3y + a1wz * e3z;
                double zb1 = b1wx * e3x + b1wy * e3y + b1wz * e3z;
                double zc1 = c1wx * e3x + c1wy * e3y + c1wz * e3z;

                double sin_psi = (zb1 - zc1) / (2.0 * rc);
                if (!(fabs(sin_psi) < 1.0)) {
                    atomicOr(err_flag, 4u);
                } else {
                    double cos_psi = sqrt(1.0 - sin_psi * sin_psi);
                    double sin_phi = za1 / (ra * cos_psi);
                    if (!(fabs(sin_phi) < 1.0)) {
                        atomicOr(err_flag, 4u);
                    } else {
                        double cos_phi = sqrt(1.0 - sin_phi * sin_phi);
                        double sp_sp = sin_phi * sin_psi;
                        double xpp[3] = {
                            ra * sp_sp,
                            -rc * cos_psi - rb * sp_sp,
                            rc * cos_psi - rb * sp_sp
                        };
                        double ypp[3] = {ra * cos_phi, -rb * cos_phi, -rb * cos_phi};
                        double m_arr[3] = {m_o, m_h, m_h};
                        double alpha = 0.0, beta_s = 0.0, gamma_s = 0.0;
                        #pragma unroll
                        for (int k = 0; k < 3; ++k) {
                            alpha   += m_arr[k] * (x0[k] * ypp[k] - y0[k] * xpp[k]);
                            beta_s  += m_arr[k] * (x0[k] * xpp[k] + y0[k] * ypp[k]);
                            gamma_s += m_arr[k] * (x0[k] * y1[k]  - y0[k] * x1[k]);
                        }
                        double ab2 = alpha * alpha + beta_s * beta_s;
                        double disc = ab2 - gamma_s * gamma_s;
                        if (!(ab2 > 1e-30 && disc >= 0.0)) {
                            atomicOr(err_flag, 4u);
                        } else {
                            double root = sqrt(disc);
                            double sin_th = (gamma_s * beta_s - alpha * root) / ab2;
                            double cos_th = (beta_s * root + alpha * gamma_s) / ab2;
                            double drx[3], dry[3], drz[3];
                            #pragma unroll
                            for (int k = 0; k < 3; ++k) {
                                double x3 = xpp[k] * cos_th - ypp[k] * sin_th;
                                double y3 = xpp[k] * sin_th + ypp[k] * cos_th;
                                double dxl = x3 - x1[k];
                                double dyl = y3 - y1[k];
                                drx[k] = dxl * e1x + dyl * e2x;
                                dry[k] = dxl * e1y + dyl * e2y;
                                drz[k] = dxl * e1z + dyl * e2z;
                            }
                            pos[3 * s.ow]      += drx[0]; pos[3 * s.ow + 1]  += dry[0]; pos[3 * s.ow + 2]  += drz[0];
                            pos[3 * s.hw1]     += drx[1]; pos[3 * s.hw1 + 1] += dry[1]; pos[3 * s.hw1 + 2] += drz[1];
                            pos[3 * s.hw2]     += drx[2]; pos[3 * s.hw2 + 1] += dry[2]; pos[3 * s.hw2 + 2] += drz[2];
                            if constexpr (CalcVir) {
                                double pref = -0.25 * m_h / (dt * dt);
                                acc[0] = pref * (2.0 * dab0x * drx[1] + 2.0 * dac0x * drx[2]);
                                acc[1] = pref * (2.0 * dab0y * dry[1] + 2.0 * dac0y * dry[2]);
                                acc[2] = pref * (2.0 * dab0z * drz[1] + 2.0 * dac0z * drz[2]);
                                acc[3] = pref * (dab0x * dry[1] + dab0y * drx[1] + dac0x * dry[2] + dac0y * drx[2]);
                                acc[4] = pref * (dab0x * drz[1] + dab0z * drx[1] + dac0x * drz[2] + dac0z * drx[2]);
                                acc[5] = pref * (dab0y * drz[1] + dab0z * dry[1] + dac0y * drz[2] + dac0z * dry[2]);
                            }
                        }
                    }
                }
            }
        }
    }
    if constexpr (CalcVir) {
        double* tgts[6] = {&vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<6>(acc, tgts);
    }
}

__global__ void k_res_construct_vsites(
    double* pos, const VSiteGpu* __restrict__ vsites, int n_vsites,
    CellMat cell, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vsites) return;
    VSiteGpu s = vsites[idx];
    double rix = pos[3 * s.i], riy = pos[3 * s.i + 1], riz = pos[3 * s.i + 2];
    double rijx, rijy, rijz;
    mic_vec(cell, pos[3 * s.j] - rix, pos[3 * s.j + 1] - riy, pos[3 * s.j + 2] - riz, rijx, rijy, rijz);
    double rikx = 0.0, riky = 0.0, rikz = 0.0;
    if (s.k >= 0) {
        mic_vec(cell, pos[3 * s.k] - rix, pos[3 * s.k + 1] - riy, pos[3 * s.k + 2] - riz, rikx, riky, rikz);
    }
    double dvx = 0.0, dvy = 0.0, dvz = 0.0;
    if (s.kind == 21) {
        dvx = s.a * rijx;
        dvy = s.a * rijy;
        dvz = s.a * rijz;
    } else if (s.kind == 22) {
        double nu = sqrt(rijx * rijx + rijy * rijy + rijz * rijz);
        if (!(nu > 1e-12 && isfinite(nu))) {
            atomicOr(err_flag, 4u);
            return;
        }
        double sc = s.a / nu;
        dvx = sc * rijx; dvy = sc * rijy; dvz = sc * rijz;
    } else if (s.kind == 31) {
        dvx = s.a * rijx + s.b * rikx;
        dvy = s.a * rijy + s.b * riky;
        dvz = s.a * rijz + s.b * rikz;
    } else if (s.kind == 32) {
        double ux = (1.0 - s.a) * rijx + s.a * rikx;
        double uy = (1.0 - s.a) * rijy + s.a * riky;
        double uz = (1.0 - s.a) * rijz + s.a * rikz;
        double nu = sqrt(ux * ux + uy * uy + uz * uz);
        if (!(nu > 1e-12 && isfinite(nu))) {
            atomicOr(err_flag, 4u);
            return;
        }
        double sc = s.b / nu;
        dvx = sc * ux; dvy = sc * uy; dvz = sc * uz;
    } else if (s.kind == 34) {
        double wx = rijy * rikz - rijz * riky;
        double wy = rijz * rikx - rijx * rikz;
        double wz = rijx * riky - rijy * rikx;
        dvx = s.a * rijx + s.b * rikx + s.c * wx;
        dvy = s.a * rijy + s.b * riky + s.c * wy;
        dvz = s.a * rijz + s.b * rikz + s.c * wz;
    } else if (s.kind == 42) {
        double rilx, rily, rilz;
        mic_vec(cell, pos[3 * s.l] - rix, pos[3 * s.l + 1] - riy, pos[3 * s.l + 2] - riz, rilx, rily, rilz);
        double rjax = s.a * rikx - rijx, rjay = s.a * riky - rijy, rjaz = s.a * rikz - rijz;
        double rjbx = s.b * rilx - rijx, rjby = s.b * rily - rijy, rjbz = s.b * rilz - rijz;
        double wx = rjay * rjbz - rjaz * rjby;
        double wy = rjaz * rjbx - rjax * rjbz;
        double wz = rjax * rjby - rjay * rjbx;
        double nw = sqrt(wx * wx + wy * wy + wz * wz);
        if (!(nw > 1e-12 && isfinite(nw))) {
            atomicOr(err_flag, 4u);
            return;
        }
        double sc = s.c / nw;
        dvx = sc * wx; dvy = sc * wy; dvz = sc * wz;
    }
    pos[3 * s.vsite]     = rix + dvx;
    pos[3 * s.vsite + 1] = riy + dvy;
    pos[3 * s.vsite + 2] = riz + dvz;
}

template <bool CalcVir>
__device__ __forceinline__ void vsite_redistribute_math(
    const double* __restrict__ pos, const VSiteGpu& s, const CellMat& cell,
    double fvx, double fvy, double fvz,
    double& dfix, double& dfiy, double& dfiz,
    double& dfjx, double& dfjy, double& dfjz,
    double& dfkx, double& dfky, double& dfkz,
    double& dflx, double& dfly, double& dflz,
    double (&acc)[6], uint32_t* err_flag
) {
    double rix = pos[3 * s.i], riy = pos[3 * s.i + 1], riz = pos[3 * s.i + 2];
    double rijx, rijy, rijz;
    mic_vec(cell, pos[3 * s.j] - rix, pos[3 * s.j + 1] - riy, pos[3 * s.j + 2] - riz, rijx, rijy, rijz);
    double rikx = 0.0, riky = 0.0, rikz = 0.0;
    if (s.k >= 0) {
        mic_vec(cell, pos[3 * s.k] - rix, pos[3 * s.k + 1] - riy, pos[3 * s.k + 2] - riz, rikx, riky, rikz);
    }
    double rilx = 0.0, rily = 0.0, rilz = 0.0;
    if (s.l >= 0) {
        mic_vec(cell, pos[3 * s.l] - rix, pos[3 * s.l + 1] - riy, pos[3 * s.l + 2] - riz, rilx, rily, rilz);
    }
    dfjx = 0.0; dfjy = 0.0; dfjz = 0.0;
    dfkx = 0.0; dfky = 0.0; dfkz = 0.0;
    dflx = 0.0; dfly = 0.0; dflz = 0.0;
    [[maybe_unused]] bool has_vir = false;
    [[maybe_unused]] double dvx = 0.0, dvy = 0.0, dvz = 0.0;
    if (s.kind == 21) {
        dfjx = s.a * fvx; dfjy = s.a * fvy; dfjz = s.a * fvz;
    } else if (s.kind == 22) {
        double nu = sqrt(rijx * rijx + rijy * rijy + rijz * rijz);
        if (!(nu > 1e-12 && isfinite(nu))) {
            atomicOr(err_flag, 4u);
        } else {
            double inv_l = 1.0 / nu;
            double uhx = rijx * inv_l, uhy = rijy * inv_l, uhz = rijz * inv_l;
            double udf = uhx * fvx + uhy * fvy + uhz * fvz;
            double sc = s.a * inv_l;
            dfjx = sc * (fvx - udf * uhx);
            dfjy = sc * (fvy - udf * uhy);
            dfjz = sc * (fvz - udf * uhz);
            if constexpr (CalcVir) {
                dvx = s.a * uhx; dvy = s.a * uhy; dvz = s.a * uhz;
                has_vir = true;
            }
        }
    } else if (s.kind == 31) {
        dfjx = s.a * fvx; dfjy = s.a * fvy; dfjz = s.a * fvz;
        dfkx = s.b * fvx; dfky = s.b * fvy; dfkz = s.b * fvz;
    } else if (s.kind == 32) {
        double ux = (1.0 - s.a) * rijx + s.a * rikx;
        double uy = (1.0 - s.a) * rijy + s.a * riky;
        double uz = (1.0 - s.a) * rijz + s.a * rikz;
        double nu = sqrt(ux * ux + uy * uy + uz * uz);
        if (!(nu > 1e-12 && isfinite(nu))) {
            atomicOr(err_flag, 4u);
        } else {
            double inv_l = 1.0 / nu;
            double uhx = ux * inv_l, uhy = uy * inv_l, uhz = uz * inv_l;
            double udf = uhx * fvx + uhy * fvy + uhz * fvz;
            double sc = s.b * inv_l;
            double fux = sc * (fvx - udf * uhx);
            double fuy = sc * (fvy - udf * uhy);
            double fuz = sc * (fvz - udf * uhz);
            dfjx = (1.0 - s.a) * fux; dfjy = (1.0 - s.a) * fuy; dfjz = (1.0 - s.a) * fuz;
            dfkx = s.a * fux;         dfky = s.a * fuy;         dfkz = s.a * fuz;
            if constexpr (CalcVir) {
                dvx = s.b * uhx; dvy = s.b * uhy; dvz = s.b * uhz;
                has_vir = true;
            }
        }
    } else if (s.kind == 34) {
        if constexpr (CalcVir) {
            double wx = rijy * rikz - rijz * riky;
            double wy = rijz * rikx - rijx * rikz;
            double wz = rijx * riky - rijy * rikx;
            dvx = s.a * rijx + s.b * rikx + s.c * wx;
            dvy = s.a * rijy + s.b * riky + s.c * wy;
            dvz = s.a * rijz + s.b * rikz + s.c * wz;
            has_vir = true;
        }
        double rkxfx = riky * fvz - rikz * fvy;
        double rkxfy = rikz * fvx - rikx * fvz;
        double rkxfz = rikx * fvy - riky * fvx;
        double rjxfx = rijy * fvz - rijz * fvy;
        double rjxfy = rijz * fvx - rijx * fvz;
        double rjxfz = rijx * fvy - rijy * fvx;
        dfjx = s.a * fvx + s.c * rkxfx; dfjy = s.a * fvy + s.c * rkxfy; dfjz = s.a * fvz + s.c * rkxfz;
        dfkx = s.b * fvx - s.c * rjxfx; dfky = s.b * fvy - s.c * rjxfy; dfkz = s.b * fvz - s.c * rjxfz;
    } else if (s.kind == 42) {
        double rjax = s.a * rikx - rijx, rjay = s.a * riky - rijy, rjaz = s.a * rikz - rijz;
        double rjbx = s.b * rilx - rijx, rjby = s.b * rily - rijy, rjbz = s.b * rilz - rijz;
        double wx = rjay * rjbz - rjaz * rjby;
        double wy = rjaz * rjbx - rjax * rjbz;
        double wz = rjax * rjby - rjay * rjbx;
        double nw = sqrt(wx * wx + wy * wy + wz * wz);
        if (!(nw > 1e-12 && isfinite(nw))) {
            atomicOr(err_flag, 4u);
        } else {
            double inv_l = 1.0 / nw;
            double whx = wx * inv_l, why = wy * inv_l, whz = wz * inv_l;
            double wdf = whx * fvx + why * fvy + whz * fvz;
            double sc = s.c * inv_l;
            double gx = sc * (fvx - wdf * whx);
            double gy = sc * (fvy - wdf * why);
            double gz = sc * (fvz - wdf * whz);
            double fjax = rjby * gz - rjbz * gy;
            double fjay = rjbz * gx - rjbx * gz;
            double fjaz = rjbx * gy - rjby * gx;
            double fjbx = gy * rjaz - gz * rjay;
            double fjby = gz * rjax - gx * rjaz;
            double fjbz = gx * rjay - gy * rjax;
            dfjx = -(fjax + fjbx); dfjy = -(fjay + fjby); dfjz = -(fjaz + fjbz);
            dfkx = s.a * fjax;     dfky = s.a * fjay;     dfkz = s.a * fjaz;
            dflx = s.b * fjbx;     dfly = s.b * fjby;     dflz = s.b * fjbz;
            if constexpr (CalcVir) {
                dvx = s.c * whx; dvy = s.c * why; dvz = s.c * whz;
                has_vir = true;
            }
        }
    }
    dfix = fvx - dfjx - dfkx - dflx;
    dfiy = fvy - dfjy - dfky - dfly;
    dfiz = fvz - dfjz - dfkz - dflz;
    if constexpr (CalcVir) {
        if (has_vir) {
            double t00 = -dvx * fvx + rijx * dfjx + rikx * dfkx + rilx * dflx;
            double t11 = -dvy * fvy + rijy * dfjy + riky * dfky + rily * dfly;
            double t22 = -dvz * fvz + rijz * dfjz + rikz * dfkz + rilz * dflz;
            double t01 = 0.5 * ((-dvx * fvy + rijx * dfjy + rikx * dfky + rilx * dfly) + (-dvy * fvx + rijy * dfjx + riky * dfkx + rily * dflx));
            double t02 = 0.5 * ((-dvx * fvz + rijx * dfjz + rikx * dfkz + rilx * dflz) + (-dvz * fvx + rijz * dfjx + rikz * dfkx + rilz * dflx));
            double t12 = 0.5 * ((-dvy * fvz + rijy * dfjz + riky * dfkz + rily * dflz) + (-dvz * fvy + rijz * dfjy + rikz * dfky + rilz * dfly));
            acc[0] = -0.5 * t00; acc[1] = -0.5 * t11; acc[2] = -0.5 * t22;
            acc[3] = -0.5 * t01; acc[4] = -0.5 * t02; acc[5] = -0.5 * t12;
        }
    }
}

template <bool CalcVir>
__global__ void k_res_vsite_redistribute_f64(
    const double* __restrict__ pos, const VSiteGpu* __restrict__ vsites, int n_vsites,
    CellMat cell, double* forces, double* vir6, uint32_t* err_flag
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_vsites) {
        VSiteGpu s = vsites[idx];
        double fvx = forces[3 * s.vsite];
        double fvy = forces[3 * s.vsite + 1];
        double fvz = forces[3 * s.vsite + 2];
        forces[3 * s.vsite] = 0.0;
        forces[3 * s.vsite + 1] = 0.0;
        forces[3 * s.vsite + 2] = 0.0;
        double dfix, dfiy, dfiz, dfjx, dfjy, dfjz, dfkx, dfky, dfkz, dflx, dfly, dflz;
        vsite_redistribute_math<CalcVir>(
            pos, s, cell, fvx, fvy, fvz,
            dfix, dfiy, dfiz, dfjx, dfjy, dfjz, dfkx, dfky, dfkz, dflx, dfly, dflz, acc, err_flag
        );
        bool f_bad = !isfinite(dfix) || !isfinite(dfiy) || !isfinite(dfiz)
            || !isfinite(dfjx) || !isfinite(dfjy) || !isfinite(dfjz)
            || !isfinite(dfkx) || !isfinite(dfky) || !isfinite(dfkz)
            || !isfinite(dflx) || !isfinite(dfly) || !isfinite(dflz)
            || fabs(dfix) > kForceGuard || fabs(dfiy) > kForceGuard || fabs(dfiz) > kForceGuard
            || fabs(dfjx) > kForceGuard || fabs(dfjy) > kForceGuard || fabs(dfjz) > kForceGuard
            || fabs(dfkx) > kForceGuard || fabs(dfky) > kForceGuard || fabs(dfkz) > kForceGuard
            || fabs(dflx) > kForceGuard || fabs(dfly) > kForceGuard || fabs(dflz) > kForceGuard;
        if (f_bad) {
            atomicOr(err_flag, 4u);
            for (int a = 0; a < 6; ++a) acc[a] = 0.0;
        } else {
            atomicAdd(&forces[3 * s.i],     dfix);
            atomicAdd(&forces[3 * s.i + 1], dfiy);
            atomicAdd(&forces[3 * s.i + 2], dfiz);
            atomicAdd(&forces[3 * s.j],     dfjx);
            atomicAdd(&forces[3 * s.j + 1], dfjy);
            atomicAdd(&forces[3 * s.j + 2], dfjz);
            if (s.k >= 0) {
                atomicAdd(&forces[3 * s.k],     dfkx);
                atomicAdd(&forces[3 * s.k + 1], dfky);
                atomicAdd(&forces[3 * s.k + 2], dfkz);
            }
            if (s.l >= 0) {
                atomicAdd(&forces[3 * s.l],     dflx);
                atomicAdd(&forces[3 * s.l + 1], dfly);
                atomicAdd(&forces[3 * s.l + 2], dflz);
            }
        }
    }
    if constexpr (CalcVir) {
        double* tgts[6] = {&vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<6>(acc, tgts);
    }
}

template <bool CalcVir, bool ReadMerged>
__global__ void k_res_vsite_redistribute_f32(
    const double* __restrict__ pos, const VSiteGpu* __restrict__ vsites, int n_vsites,
    CellMat cell, float* forces_f32, float* forces_spme_f32, double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_vsites) {
        VSiteGpu s = vsites[idx];
        double fvx, fvy, fvz;
        if constexpr (ReadMerged) {
            fvx = static_cast<double>(forces_f32[3 * s.vsite]);
            fvy = static_cast<double>(forces_f32[3 * s.vsite + 1]);
            fvz = static_cast<double>(forces_f32[3 * s.vsite + 2]);
            forces_f32[3 * s.vsite] = 0.0f;
            forces_f32[3 * s.vsite + 1] = 0.0f;
            forces_f32[3 * s.vsite + 2] = 0.0f;
        } else {
            fvx = static_cast<double>(forces_f32[3 * s.vsite])     + static_cast<double>(forces_spme_f32[3 * s.vsite]);
            fvy = static_cast<double>(forces_f32[3 * s.vsite + 1]) + static_cast<double>(forces_spme_f32[3 * s.vsite + 1]);
            fvz = static_cast<double>(forces_f32[3 * s.vsite + 2]) + static_cast<double>(forces_spme_f32[3 * s.vsite + 2]);
            forces_f32[3 * s.vsite] = 0.0f;      forces_f32[3 * s.vsite + 1] = 0.0f;      forces_f32[3 * s.vsite + 2] = 0.0f;
            forces_spme_f32[3 * s.vsite] = 0.0f; forces_spme_f32[3 * s.vsite + 1] = 0.0f; forces_spme_f32[3 * s.vsite + 2] = 0.0f;
        }
        double dfix, dfiy, dfiz, dfjx, dfjy, dfjz, dfkx, dfky, dfkz, dflx, dfly, dflz;
        vsite_redistribute_math<CalcVir>(
            pos, s, cell, fvx, fvy, fvz,
            dfix, dfiy, dfiz, dfjx, dfjy, dfjz, dfkx, dfky, dfkz, dflx, dfly, dflz, acc, err_flag
        );
        bool f_bad = !isfinite(dfix) || !isfinite(dfiy) || !isfinite(dfiz)
            || !isfinite(dfjx) || !isfinite(dfjy) || !isfinite(dfjz)
            || !isfinite(dfkx) || !isfinite(dfky) || !isfinite(dfkz)
            || !isfinite(dflx) || !isfinite(dfly) || !isfinite(dflz)
            || fabs(dfix) > kForceGuard || fabs(dfiy) > kForceGuard || fabs(dfiz) > kForceGuard
            || fabs(dfjx) > kForceGuard || fabs(dfjy) > kForceGuard || fabs(dfjz) > kForceGuard
            || fabs(dfkx) > kForceGuard || fabs(dfky) > kForceGuard || fabs(dfkz) > kForceGuard
            || fabs(dflx) > kForceGuard || fabs(dfly) > kForceGuard || fabs(dflz) > kForceGuard;
        if (f_bad) {
            atomicOr(err_flag, 4u);
            for (int a = 0; a < 6; ++a) acc[a] = 0.0;
        } else {
            atomicAdd(&forces_f32[3 * s.i],     static_cast<float>(dfix));
            atomicAdd(&forces_f32[3 * s.i + 1], static_cast<float>(dfiy));
            atomicAdd(&forces_f32[3 * s.i + 2], static_cast<float>(dfiz));
            atomicAdd(&forces_f32[3 * s.j],     static_cast<float>(dfjx));
            atomicAdd(&forces_f32[3 * s.j + 1], static_cast<float>(dfjy));
            atomicAdd(&forces_f32[3 * s.j + 2], static_cast<float>(dfjz));
            if (s.k >= 0) {
                atomicAdd(&forces_f32[3 * s.k],     static_cast<float>(dfkx));
                atomicAdd(&forces_f32[3 * s.k + 1], static_cast<float>(dfky));
                atomicAdd(&forces_f32[3 * s.k + 2], static_cast<float>(dfkz));
            }
            if (s.l >= 0) {
                atomicAdd(&forces_f32[3 * s.l],     static_cast<float>(dflx));
                atomicAdd(&forces_f32[3 * s.l + 1], static_cast<float>(dfly));
                atomicAdd(&forces_f32[3 * s.l + 2], static_cast<float>(dflz));
            }
        }
    }
    if constexpr (CalcVir) {
        double* tgts[6] = {&vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<6>(acc, tgts);
    }
}

template <bool CalcVir>
__global__ void k_res_posres_f64(
    const double* __restrict__ pos, const PosResGpu* __restrict__ posres, int n_posres,
    CellMat cell, double* forces, double* e_out, double* vir6, uint32_t* err_flag
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_posres) {
        PosResGpu pr = posres[idx];
        double dx, dy, dz;
        mic_vec(cell, pos[3 * pr.atom] - pr.ref_x, pos[3 * pr.atom + 1] - pr.ref_y, pos[3 * pr.atom + 2] - pr.ref_z, dx, dy, dz);
        double fx = -pr.fc_x * dx;
        double fy = -pr.fc_y * dy;
        double fz = -pr.fc_z * dz;
        if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)
            || fabs(fx) > kForceGuard || fabs(fy) > kForceGuard || fabs(fz) > kForceGuard) {
            atomicOr(err_flag, 4u);
        } else {
            atomicAdd(&forces[3 * pr.atom],     fx);
            atomicAdd(&forces[3 * pr.atom + 1], fy);
            atomicAdd(&forces[3 * pr.atom + 2], fz);
            if constexpr (CalcVir) {
                double rx = pr.ref_x + dx, ry = pr.ref_y + dy, rz = pr.ref_z + dz;
                acc[0] = 0.5 * (pr.fc_x * dx * dx + pr.fc_y * dy * dy + pr.fc_z * dz * dz);
                acc[1] = -0.5 * rx * fx;
                acc[2] = -0.5 * ry * fy;
                acc[3] = -0.5 * rz * fz;
                acc[4] = -0.25 * (rx * fy + ry * fx);
                acc[5] = -0.25 * (rx * fz + rz * fx);
                acc[6] = -0.25 * (ry * fz + rz * fy);
            }
        }
    }
    if constexpr (CalcVir) {
        double* tgts[7] = {e_out, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcVir>
__global__ void k_res_posres_f32(
    const double* __restrict__ pos, const PosResGpu* __restrict__ posres, int n_posres,
    CellMat cell, float* forces_f32, double* e_out, double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_posres) {
        PosResGpu pr = posres[idx];
        double dx, dy, dz;
        mic_vec(cell, pos[3 * pr.atom] - pr.ref_x, pos[3 * pr.atom + 1] - pr.ref_y, pos[3 * pr.atom + 2] - pr.ref_z, dx, dy, dz);
        double fx = -pr.fc_x * dx;
        double fy = -pr.fc_y * dy;
        double fz = -pr.fc_z * dz;
        if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)
            || fabs(fx) > kForceGuard || fabs(fy) > kForceGuard || fabs(fz) > kForceGuard) {
            atomicOr(err_flag, 4u);
        } else {
            atomicAdd(&forces_f32[3 * pr.atom],     static_cast<float>(fx));
            atomicAdd(&forces_f32[3 * pr.atom + 1], static_cast<float>(fy));
            atomicAdd(&forces_f32[3 * pr.atom + 2], static_cast<float>(fz));
            if constexpr (CalcVir) {
                double rx = pr.ref_x + dx, ry = pr.ref_y + dy, rz = pr.ref_z + dz;
                acc[0] = 0.5 * (pr.fc_x * dx * dx + pr.fc_y * dy * dy + pr.fc_z * dz * dz);
                acc[1] = -0.5 * rx * fx;
                acc[2] = -0.5 * ry * fy;
                acc[3] = -0.5 * rz * fz;
                acc[4] = -0.25 * (rx * fy + ry * fx);
                acc[5] = -0.25 * (rx * fz + rz * fx);
                acc[6] = -0.25 * (ry * fz + rz * fy);
            }
        }
    }
    if constexpr (CalcVir) {
        double* tgts[7] = {e_out, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

__device__ __forceinline__ void cmap_dihedral_geom(
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double& phi, double& x, double& y, double& len_b,
    double& n1x, double& n1y, double& n1z,
    double& n2x, double& n2y, double& n2z,
    double& ncx, double& ncy, double& ncz,
    bool& ok
) {
    n1x = ay * bz - az * by; n1y = az * bx - ax * bz; n1z = ax * by - ay * bx;
    n2x = by * cz - bz * cy; n2y = bz * cx - bx * cz; n2z = bx * cy - by * cx;
    double n1sq = n1x*n1x + n1y*n1y + n1z*n1z;
    double n2sq = n2x*n2x + n2y*n2y + n2z*n2z;
    double b2 = bx*bx + by*by + bz*bz;
    if (!(n1sq >= 1e-24 && n2sq >= 1e-24 && b2 >= 1e-24)) { ok = false; return; }
    len_b = sqrt(b2);
    ncx = n1y * n2z - n1z * n2y;
    ncy = n1z * n2x - n1x * n2z;
    ncz = n1x * n2y - n1y * n2x;
    x = n1x * n2x + n1y * n2y + n1z * n2z;
    y = (ncx * bx + ncy * by + ncz * bz) / len_b;
    phi = atan2(y, x);
    ok = isfinite(phi) && (x * x + y * y >= 1e-24);
}

__device__ __forceinline__ void cmap_link_grads(
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double x, double y, double len_b,
    double n1x, double n1y, double n1z,
    double n2x, double n2y, double n2z,
    double ncx, double ncy, double ncz,
    double dphi,
    double& gax, double& gay, double& gaz,
    double& gbx, double& gby, double& gbz,
    double& gcx, double& gcy, double& gcz
) {
    double denom = x * x + y * y;
    double gx = -dphi * y / denom;
    double gy = dphi * x / denom;
    double n2xb_x = n2y * bz - n2z * by, n2xb_y = n2z * bx - n2x * bz, n2xb_z = n2x * by - n2y * bx;
    double bxn1_x = by * n1z - bz * n1y, bxn1_y = bz * n1x - bx * n1z, bxn1_z = bx * n1y - by * n1x;
    double inv_b = 1.0 / len_b;
    double gn1x = gx * n2x + gy * inv_b * n2xb_x;
    double gn1y = gx * n2y + gy * inv_b * n2xb_y;
    double gn1z = gx * n2z + gy * inv_b * n2xb_z;
    double gn2x = gx * n1x + gy * inv_b * bxn1_x;
    double gn2y = gx * n1y + gy * inv_b * bxn1_y;
    double gn2z = gx * n1z + gy * inv_b * bxn1_z;
    gax = by * gn1z - bz * gn1y; gay = bz * gn1x - bx * gn1z; gaz = bx * gn1y - by * gn1x;
    gcx = gn2y * bz - gn2z * by; gcy = gn2z * bx - gn2x * bz; gcz = gn2x * by - gn2y * bx;
    double inv_b2 = inv_b * inv_b;
    double dir_x = gy * (ncx * inv_b - y * inv_b2 * bx);
    double dir_y = gy * (ncy * inv_b - y * inv_b2 * by);
    double dir_z = gy * (ncz * inv_b - y * inv_b2 * bz);
    double g1xa_x = gn1y * az - gn1z * ay, g1xa_y = gn1z * ax - gn1x * az, g1xa_z = gn1x * ay - gn1y * ax;
    double cxg2_x = cy * gn2z - cz * gn2y, cxg2_y = cz * gn2x - cx * gn2z, cxg2_z = cx * gn2y - cy * gn2x;
    gbx = dir_x + g1xa_x + cxg2_x;
    gby = dir_y + g1xa_y + cxg2_y;
    gbz = dir_z + g1xa_z + cxg2_z;
}

template <bool CalcEnerVir, bool IsF32, typename ForceT>
__global__ void k_res_cmap_impl(
    const double* __restrict__ pos, const CmapGpu* __restrict__ cmaps,
    const double* __restrict__ coeffs, int n_cmaps,
    CellMat cell, ForceT* forces, double* e_dih, double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_cmaps) {
        CmapGpu cm = cmaps[idx];
        double l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z, l3x, l3y, l3z;
        mic_vec(cell, pos[3*cm.j]-pos[3*cm.i], pos[3*cm.j+1]-pos[3*cm.i+1], pos[3*cm.j+2]-pos[3*cm.i+2], l0x, l0y, l0z);
        mic_vec(cell, pos[3*cm.k]-pos[3*cm.j], pos[3*cm.k+1]-pos[3*cm.j+1], pos[3*cm.k+2]-pos[3*cm.j+2], l1x, l1y, l1z);
        mic_vec(cell, pos[3*cm.l]-pos[3*cm.k], pos[3*cm.l+1]-pos[3*cm.k+1], pos[3*cm.l+2]-pos[3*cm.k+2], l2x, l2y, l2z);
        mic_vec(cell, pos[3*cm.m]-pos[3*cm.l], pos[3*cm.m+1]-pos[3*cm.l+1], pos[3*cm.m+2]-pos[3*cm.l+2], l3x, l3y, l3z);

        double phi, x1, y1, lb1, n11x, n11y, n11z, n12x, n12y, n12z, nc1x, nc1y, nc1z;
        double psi, x2, y2, lb2, n21x, n21y, n21z, n22x, n22y, n22z, nc2x, nc2y, nc2z;
        bool ok1 = false, ok2 = false;
        cmap_dihedral_geom(l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z, phi, x1, y1, lb1, n11x, n11y, n11z, n12x, n12y, n12z, nc1x, nc1y, nc1z, ok1);
        cmap_dihedral_geom(l1x, l1y, l1z, l2x, l2y, l2z, l3x, l3y, l3z, psi, x2, y2, lb2, n21x, n21y, n21z, n22x, n22y, n22z, nc2x, nc2y, nc2z, ok2);
        if (!ok1 || !ok2) {
            if (!isfinite(l0x) || !isfinite(l1x) || !isfinite(l2x) || !isfinite(l3x)) {
                atomicOr(err_flag, 4u);
            }
        } else {
            constexpr double two_pi = 2.0 * kPi;
            double inv_dphi = static_cast<double>(cm.n_phi) / two_pi;
            double inv_dpsi = static_cast<double>(cm.n_psi) / two_pi;
            double wp = fmod(phi + kPi, two_pi); if (wp < 0.0) wp += two_pi;
            double wq = fmod(psi + kPi, two_pi); if (wq < 0.0) wq += two_pi;
            double fp = wp * inv_dphi;
            double fq = wq * inv_dpsi;
            int ip = min(max(static_cast<int>(floor(fp)), 0), cm.n_phi - 1);
            int iq = min(max(static_cast<int>(floor(fq)), 0), cm.n_psi - 1);
            double t = fp - ip;
            double u = fq - iq;
            const double* c = &coeffs[static_cast<size_t>(cm.grid_offset + ip * cm.n_psi + iq) * 16];
            double e = 0.0, dt = 0.0, du = 0.0;
            for (int r = 3; r >= 0; --r) {
                int row = r * 4;
                double pu = ((c[row + 3] * u + c[row + 2]) * u + c[row + 1]) * u + c[row];
                double dpu = (3.0 * c[row + 3] * u + 2.0 * c[row + 2]) * u + c[row + 1];
                e = e * t + pu;
                du = du * t + dpu;
                if (r > 0) dt = dt * t + static_cast<double>(r) * pu;
            }
            double dphi = dt * inv_dphi;
            double dpsi = du * inv_dpsi;

            double ga1x, ga1y, ga1z, gb1x, gb1y, gb1z, gc1x, gc1y, gc1z;
            double ga2x, ga2y, ga2z, gb2x, gb2y, gb2z, gc2x, gc2y, gc2z;
            cmap_link_grads(l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z, x1, y1, lb1, n11x, n11y, n11z, n12x, n12y, n12z, nc1x, nc1y, nc1z, dphi, ga1x, ga1y, ga1z, gb1x, gb1y, gb1z, gc1x, gc1y, gc1z);
            cmap_link_grads(l1x, l1y, l1z, l2x, l2y, l2z, l3x, l3y, l3z, x2, y2, lb2, n21x, n21y, n21z, n22x, n22y, n22z, nc2x, nc2y, nc2z, dpsi, ga2x, ga2y, ga2z, gb2x, gb2y, gb2z, gc2x, gc2y, gc2z);

            double g0x = ga1x, g0y = ga1y, g0z = ga1z;
            double g1x = gb1x + ga2x, g1y = gb1y + ga2y, g1z = gb1z + ga2z;
            double g2x = gc1x + gb2x, g2y = gc1y + gb2y, g2z = gc1z + gb2z;
            double g3x = gc2x, g3y = gc2y, g3z = gc2z;

            double f0x = g0x, f0y = g0y, f0z = g0z;
            double f1x = g1x - g0x, f1y = g1y - g0y, f1z = g1z - g0z;
            double f2x = g2x - g1x, f2y = g2y - g1y, f2z = g2z - g1z;
            double f3x = g3x - g2x, f3y = g3y - g2y, f3z = g3z - g2z;
            double f4x = -g3x, f4y = -g3y, f4z = -g3z;

            auto f_ok = [&](double fx, double fy, double fz) {
                return isfinite(fx) && isfinite(fy) && isfinite(fz)
                    && fabs(fx) <= kForceGuard && fabs(fy) <= kForceGuard && fabs(fz) <= kForceGuard;
            };
            if (!isfinite(e) || !f_ok(f0x, f0y, f0z) || !f_ok(f1x, f1y, f1z)
                || !f_ok(f2x, f2y, f2z) || !f_ok(f3x, f3y, f3z) || !f_ok(f4x, f4y, f4z)) {
                atomicOr(err_flag, 4u);
            } else {
                auto add_f = [&](int at, double fx, double fy, double fz) {
                    atomicAdd(&forces[3*at],     static_cast<ForceT>(fx));
                    atomicAdd(&forces[3*at + 1], static_cast<ForceT>(fy));
                    atomicAdd(&forces[3*at + 2], static_cast<ForceT>(fz));
                };
                add_f(cm.i, f0x, f0y, f0z);
                add_f(cm.j, f1x, f1y, f1z);
                add_f(cm.k, f2x, f2y, f2z);
                add_f(cm.l, f3x, f3y, f3z);
                add_f(cm.m, f4x, f4y, f4z);

                if constexpr (CalcEnerVir) {
                    acc[0] = e;
                    acc[1] = 0.5 * (l0x*g0x + l1x*g1x + l2x*g2x + l3x*g3x);
                    acc[2] = 0.5 * (l0y*g0y + l1y*g1y + l2y*g2y + l3y*g3y);
                    acc[3] = 0.5 * (l0z*g0z + l1z*g1z + l2z*g2z + l3z*g3z);
                    acc[4] = 0.5 * (l0x*g0y + l1x*g1y + l2x*g2y + l3x*g3y);
                    acc[5] = 0.5 * (l0x*g0z + l1x*g1z + l2x*g2z + l3x*g3z);
                    acc[6] = 0.5 * (l0y*g0z + l1y*g1z + l2y*g2z + l3y*g3z);
                }
            }
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_dih, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcEnerVir, typename ForceT>
__global__ void k_res_umbrella_impl(
    const double* __restrict__ pos,
    const int32_t* __restrict__ umb_a, const double* __restrict__ umb_wa, int n_a,
    const int32_t* __restrict__ umb_b, const double* __restrict__ umb_wb, int n_b,
    double z0, double k_umb, CellMat cell,
    ForceT* forces, double* e_umb, double* vir6, double* last_cv, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) {
        cell = d_gp->cell;
        z0 = d_gp->umb_z0;
        k_umb = d_gp->umb_k;
    }
    __shared__ double s_za[256];
    __shared__ double s_zb[256];
    __shared__ double s_ftot;
    __shared__ int s_bad;
    int tid = threadIdx.x;
    double lz = cell.cz;
    double r0ax = (n_a > 0) ? pos[3 * umb_a[0] + 0] : 0.0;
    double r0ay = (n_a > 0) ? pos[3 * umb_a[0] + 1] : 0.0;
    double r0az = (n_a > 0) ? pos[3 * umb_a[0] + 2] : 0.0;
    double r0bx = (n_b > 0) ? pos[3 * umb_b[0] + 0] : 0.0;
    double r0by = (n_b > 0) ? pos[3 * umb_b[0] + 1] : 0.0;
    double r0bz = (n_b > 0) ? pos[3 * umb_b[0] + 2] : 0.0;
    double za_loc = 0.0;
    for (int i = tid; i < n_a; i += blockDim.x) {
        int ia = umb_a[i];
        double dx, dy, dz;
        mic_vec(cell, pos[3 * ia + 0] - r0ax, pos[3 * ia + 1] - r0ay, pos[3 * ia + 2] - r0az, dx, dy, dz);
        za_loc += dz * umb_wa[i];
    }
    double zb_loc = 0.0;
    for (int i = tid; i < n_b; i += blockDim.x) {
        int ib = umb_b[i];
        double dx, dy, dz;
        mic_vec(cell, pos[3 * ib + 0] - r0bx, pos[3 * ib + 1] - r0by, pos[3 * ib + 2] - r0bz, dx, dy, dz);
        zb_loc += dz * umb_wb[i];
    }
    s_za[tid] = za_loc;
    s_zb[tid] = zb_loc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_za[tid] += s_za[tid + s];
            s_zb[tid] += s_zb[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double z_a = (n_a > 0) ? (r0az + s_za[0]) : 0.0;
        double z_b = (n_b > 0) ? (r0bz + s_zb[0]) : 0.0;
        double raw_cv = (n_b == 0) ? z_a : (z_a - z_b);
        if (last_cv) *last_cv = raw_cv;
        double dz = raw_cv - z0;
        if (lz > 0.0) dz -= lz * rint(dz / lz);
        [[maybe_unused]] double rz_vir = z0 + dz;
        double f_tot = -k_umb * dz;
        if (!isfinite(z_a) || (n_b > 0 && !isfinite(z_b)) || !isfinite(f_tot) || fabs(f_tot) > kForceGuard) {
            s_bad = 1;
            s_ftot = 0.0;
            if (err_flag) atomicOr(err_flag, 4u);
        } else {
            s_bad = 0;
            s_ftot = f_tot;
            if constexpr (CalcEnerVir) {
                if (e_umb) atomicAdd(e_umb, 0.5 * k_umb * dz * dz);
                if (vir6) atomicAdd(&vir6[2], -0.5 * rz_vir * f_tot);
            }
        }
    }
    __syncthreads();
    if (s_bad) return;
    if (!forces) return;
    double f_tot = s_ftot;
    for (int i = tid; i < n_a; i += blockDim.x) {
        atomicAdd(&forces[3 * umb_a[i] + 2], static_cast<ForceT>(f_tot * umb_wa[i]));
    }
    for (int i = tid; i < n_b; i += blockDim.x) {
        atomicAdd(&forces[3 * umb_b[i] + 2], static_cast<ForceT>(-f_tot * umb_wb[i]));
    }
}

template <bool CalcEnerVir, typename ForceT>
__global__ void k_res_metad_impl(
    const double* __restrict__ pos,
    int cv_kind, int periodic,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    const int32_t* __restrict__ grp_a, const double* __restrict__ wa, int n_a,
    const int32_t* __restrict__ grp_b, const double* __restrict__ wb, int n_b,
    const double* __restrict__ hills, int n_hills,
    CellMat cell,
    ForceT* forces, double* e_metad, double* vir6, double* last_cv, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    __shared__ double s_ax[256], s_ay[256], s_az[256];
    __shared__ double s_bx[256], s_by[256], s_bz[256];
    __shared__ double s_v_part[256], s_dv_part[256];
    __shared__ double s_cv, s_dv, s_dx, s_dy, s_dz, s_r;
    __shared__ int s_bad;
    int tid = threadIdx.x;

    // 1. Compute CV value (parallel reduction for COM CVs, thread 0 for Angle/Dihedral)
    if (cv_kind == 1 || cv_kind == 2) {
        double r0ax = pos[3 * grp_a[0] + 0];
        double r0ay = pos[3 * grp_a[0] + 1];
        double r0az = pos[3 * grp_a[0] + 2];
        double ax = 0.0, ay = 0.0, az = 0.0;
        for (int i = tid; i < n_a; i += blockDim.x) {
            int idx = grp_a[i];
            double dx, dy, dz;
            mic_vec(cell, pos[3 * idx + 0] - r0ax, pos[3 * idx + 1] - r0ay, pos[3 * idx + 2] - r0az, dx, dy, dz);
            double w = wa[i];
            ax += dx * w; ay += dy * w; az += dz * w;
        }
        double bx = 0.0, by = 0.0, bz = 0.0;
        if (n_b > 0) {
            double r0bx = pos[3 * grp_b[0] + 0];
            double r0by = pos[3 * grp_b[0] + 1];
            double r0bz = pos[3 * grp_b[0] + 2];
            for (int i = tid; i < n_b; i += blockDim.x) {
                int idx = grp_b[i];
                double dx, dy, dz;
                mic_vec(cell, pos[3 * idx + 0] - r0bx, pos[3 * idx + 1] - r0by, pos[3 * idx + 2] - r0bz, dx, dy, dz);
                double w = wb[i];
                bx += dx * w; by += dy * w; bz += dz * w;
            }
        }
        s_ax[tid] = ax; s_ay[tid] = ay; s_az[tid] = az;
        s_bx[tid] = bx; s_by[tid] = by; s_bz[tid] = bz;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                s_ax[tid] += s_ax[tid + s]; s_ay[tid] += s_ay[tid + s]; s_az[tid] += s_az[tid + s];
                s_bx[tid] += s_bx[tid + s]; s_by[tid] += s_by[tid + s]; s_bz[tid] += s_bz[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_bad = 0;
            double com_ax = pos[3 * grp_a[0] + 0] + s_ax[0];
            double com_ay = pos[3 * grp_a[0] + 1] + s_ay[0];
            double com_az = pos[3 * grp_a[0] + 2] + s_az[0];
            if (cv_kind == 1) {
                double cv = com_az;
                if (n_b > 0) {
                    double com_bz = pos[3 * grp_b[0] + 2] + s_bz[0];
                    cv = com_az - com_bz;
                    if (periodic && cell.cz > 0.0) cv -= cell.cz * rint(cv / cell.cz);
                }
                s_cv = cv;
                if (!isfinite(cv)) { s_bad = 1; atomicOr(err_flag, 4u); }
            } else {
                double com_bx = pos[3 * grp_b[0] + 0] + s_bx[0];
                double com_by = pos[3 * grp_b[0] + 1] + s_by[0];
                double com_bz = pos[3 * grp_b[0] + 2] + s_bz[0];
                double dx, dy, dz;
                mic_vec(cell, com_ax - com_bx, com_ay - com_by, com_az - com_bz, dx, dy, dz);
                double r = sqrt(dx * dx + dy * dy + dz * dz);
                s_dx = dx; s_dy = dy; s_dz = dz; s_r = r; s_cv = r;
                if (!isfinite(r) || r <= 1e-12) { s_bad = 1; atomicOr(err_flag, 4u); }
            }
        }
    } else if (tid == 0) {
        s_bad = 0;
        if (cv_kind == 3) {
            double l0x, l0y, l0z, l1x, l1y, l1z;
            mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
            mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
            double ux = -l0x, uy = -l0y, uz = -l0z;
            double vx = l1x, vy = l1y, vz = l1z;
            double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
            double sn = sqrt(nx * nx + ny * ny + nz * nz);
            double c = ux * vx + uy * vy + uz * vz;
            if (!isfinite(sn) || sn <= 1e-14) { s_bad = 1; atomicOr(err_flag, 4u); }
            else { s_cv = atan2(sn, c); }
        } else if (cv_kind == 4) {
            double l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z;
            mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
            mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
            mic_vec(cell, pos[3*a3]-pos[3*a2], pos[3*a3+1]-pos[3*a2+1], pos[3*a3+2]-pos[3*a2+2], l2x, l2y, l2z);
            double n1x = l0y * l1z - l0z * l1y, n1y = l0z * l1x - l0x * l1z, n1z = l0x * l1y - l0y * l1x;
            double n2x = l1y * l2z - l1z * l2y, n2y = l1z * l2x - l1x * l2z, n2z = l1x * l2y - l1y * l2x;
            double n1s = n1x*n1x + n1y*n1y + n1z*n1z;
            double n2s = n2x*n2x + n2y*n2y + n2z*n2z;
            if (n1s <= 0.0 || n2s <= 0.0) { s_bad = 1; atomicOr(err_flag, 4u); }
            else {
                double blen = sqrt(l1x*l1x + l1y*l1y + l1z*l1z);
                double cx = n1y*n2z - n1z*n2y, cy = n1z*n2x - n1x*n2z, cz = n1x*n2y - n1y*n2x;
                double x = n1x*n2x + n1y*n2y + n1z*n2z;
                double y = (cx*l1x + cy*l1y + cz*l1z) / blen;
                s_cv = atan2(y, x);
            }
        }
    }
    __syncthreads();
    if (s_bad) return;

    // 2. Parallel sum over Gaussian hills
    double period = 0.0;
    if (cv_kind == 1 && periodic && cell.cz > 0.0) period = cell.cz;
    else if (cv_kind == 4) period = 6.28318530717958647692;
    double cv = s_cv;
    double v_loc = 0.0, dv_loc = 0.0;
    for (int k = tid; k < n_hills; k += blockDim.x) {
        double hc = hills[3 * k + 0];
        double hh = hills[3 * k + 1];
        double hs = hills[3 * k + 2];
        double ds = cv - hc;
        if (period > 0.0) ds -= period * rint(ds / period);
        double inv_s2 = 1.0 / (hs * hs);
        double arg = -0.5 * ds * ds * inv_s2;
        if (arg > -50.0) {
            double g = hh * exp(arg);
            v_loc += g;
            dv_loc += -ds * inv_s2 * g;
        }
    }
    s_v_part[tid] = v_loc;
    s_dv_part[tid] = dv_loc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_v_part[tid] += s_v_part[tid + s];
            s_dv_part[tid] += s_dv_part[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (last_cv) *last_cv = cv;
        s_dv = s_dv_part[0];
        if (!isfinite(s_v_part[0]) || !isfinite(s_dv) || fabs(s_dv) > kForceGuard) {
            s_bad = 1;
            atomicOr(err_flag, 4u);
        } else if constexpr (CalcEnerVir) {
            atomicAdd(e_metad, s_v_part[0]);
        }
    }
    __syncthreads();
    if (s_bad || n_hills == 0) return;

    double dv = s_dv;
    // 3. Apply forces & virial
    if (cv_kind == 1) {
        double f_tot = -dv;
        for (int i = tid; i < n_a; i += blockDim.x) {
            atomicAdd(&forces[3 * grp_a[i] + 2], static_cast<ForceT>(f_tot * wa[i]));
        }
        for (int i = tid; i < n_b; i += blockDim.x) {
            atomicAdd(&forces[3 * grp_b[i] + 2], static_cast<ForceT>(-f_tot * wb[i]));
        }
        if (tid == 0) {
            if constexpr (CalcEnerVir) atomicAdd(&vir6[2], -0.5 * cv * f_tot);
        }
    } else if (cv_kind == 2) {
        double sc = dv / s_r;
        double gx = s_dx * sc, gy = s_dy * sc, gz = s_dz * sc;
        for (int i = tid; i < n_a; i += blockDim.x) {
            int idx = grp_a[i]; double w = wa[i];
            atomicAdd(&forces[3 * idx + 0], static_cast<ForceT>(-w * gx));
            atomicAdd(&forces[3 * idx + 1], static_cast<ForceT>(-w * gy));
            atomicAdd(&forces[3 * idx + 2], static_cast<ForceT>(-w * gz));
        }
        for (int i = tid; i < n_b; i += blockDim.x) {
            int idx = grp_b[i]; double w = wb[i];
            atomicAdd(&forces[3 * idx + 0], static_cast<ForceT>(w * gx));
            atomicAdd(&forces[3 * idx + 1], static_cast<ForceT>(w * gy));
            atomicAdd(&forces[3 * idx + 2], static_cast<ForceT>(w * gz));
        }
        if (tid == 0) {
            if constexpr (CalcEnerVir) {
                atomic_add_vir6(vir6,
                    0.5 * s_dx * gx, 0.5 * s_dy * gy, 0.5 * s_dz * gz,
                    0.5 * s_dx * gy, 0.5 * s_dx * gz, 0.5 * s_dy * gz);
            }
        }
    } else if (tid == 0 && cv_kind == 3) {
        double l0x, l0y, l0z, l1x, l1y, l1z;
        mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
        mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
        double ux = -l0x, uy = -l0y, uz = -l0z;
        double vx = l1x, vy = l1y, vz = l1z;
        double u2 = ux*ux + uy*uy + uz*uz;
        double v2 = vx*vx + vy*vy + vz*vz;
        double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        double sn = sqrt(nx * nx + ny * ny + nz * nz);
        double c = ux * vx + uy * vy + uz * vz;
        double gf = dv / sn;
        double g0x = -((ux * (c / u2) - vx) * gf), g0y = -((uy * (c / u2) - vy) * gf), g0z = -((uz * (c / u2) - vz) * gf);
        double g1x = (vx * (c / v2) - ux) * gf, g1y = (vy * (c / v2) - uy) * gf, g1z = (vz * (c / v2) - uz) * gf;
        atomicAdd(&forces[3*a0+0], static_cast<ForceT>(g0x)); atomicAdd(&forces[3*a0+1], static_cast<ForceT>(g0y)); atomicAdd(&forces[3*a0+2], static_cast<ForceT>(g0z));
        atomicAdd(&forces[3*a1+0], static_cast<ForceT>(g1x - g0x)); atomicAdd(&forces[3*a1+1], static_cast<ForceT>(g1y - g0y)); atomicAdd(&forces[3*a1+2], static_cast<ForceT>(g1z - g0z));
        atomicAdd(&forces[3*a2+0], static_cast<ForceT>(-g1x)); atomicAdd(&forces[3*a2+1], static_cast<ForceT>(-g1y)); atomicAdd(&forces[3*a2+2], static_cast<ForceT>(-g1z));
        if constexpr (CalcEnerVir) {
            double vxx = 0.5 * (l0x * g0x + l1x * g1x);
            double vyy = 0.5 * (l0y * g0y + l1y * g1y);
            double vzz = 0.5 * (l0z * g0z + l1z * g1z);
            double vxy = 0.25 * (l0x * g0y + l0y * g0x + l1x * g1y + l1y * g1x);
            double vxz = 0.25 * (l0x * g0z + l0z * g0x + l1x * g1z + l1z * g1x);
            double vyz = 0.25 * (l0y * g0z + l0z * g0y + l1y * g1z + l1z * g1y);
            atomic_add_vir6(vir6, vxx, vyy, vzz, vxy, vxz, vyz);
        }
    } else if (tid == 0 && cv_kind == 4) {
        double l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z;
        mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
        mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
        mic_vec(cell, pos[3*a3]-pos[3*a2], pos[3*a3+1]-pos[3*a2+1], pos[3*a3+2]-pos[3*a2+2], l2x, l2y, l2z);
        double n1x = l0y*l1z - l0z*l1y, n1y = l0z*l1x - l0x*l1z, n1z = l0x*l1y - l0y*l1x;
        double n2x = l1y*l2z - l1z*l2y, n2y = l1z*l2x - l1x*l2z, n2z = l1x*l2y - l1y*l2x;
        double blen = sqrt(l1x*l1x + l1y*l1y + l1z*l1z);
        double ncx = n1y*n2z - n1z*n2y, ncy = n1z*n2x - n1x*n2z, ncz = n1x*n2y - n1y*n2x;
        double x = n1x*n2x + n1y*n2y + n1z*n2z;
        double y = (ncx*l1x + ncy*l1y + ncz*l1z) / blen;
        double denom = x*x + y*y;
        if (!isfinite(denom) || denom <= 1e-24) { atomicOr(err_flag, 4u); return; }
        double gx = -dv * y / denom;
        double gy = dv * x / denom;
        double y_scale = gy / blen;
        // gn1 = gx * n2 + y_scale * cross(n2, l1)
        double gn1x = gx*n2x + y_scale*(n2y*l1z - n2z*l1y);
        double gn1y = gx*n2y + y_scale*(n2z*l1x - n2x*l1z);
        double gn1z = gx*n2z + y_scale*(n2x*l1y - n2y*l1x);
        // gn2 = gx * n1 + y_scale * cross(l1, n1)
        double gn2x = gx*n1x + y_scale*(l1y*n1z - l1z*n1y);
        double gn2y = gx*n1y + y_scale*(l1z*n1x - l1x*n1z);
        double gn2z = gx*n1z + y_scale*(l1x*n1y - l1y*n1x);
        // ga = cross(l1, gn1)
        double g0x = l1y*gn1z - l1z*gn1y, g0y = l1z*gn1x - l1x*gn1z, g0z = l1x*gn1y - l1y*gn1x;
        // gb = cross(gn1, l0) + cross(l2, gn2) + y_scale * nc - (gy * y / (blen*blen)) * l1
        double yb2 = gy * y / (blen * blen);
        double g1x = (gn1y*l0z - gn1z*l0y) + (l2y*gn2z - l2z*gn2y) + y_scale*ncx - yb2*l1x;
        double g1y = (gn1z*l0x - gn1x*l0z) + (l2z*gn2x - l2x*gn2z) + y_scale*ncy - yb2*l1y;
        double g1z = (gn1x*l0y - gn1y*l0x) + (l2x*gn2y - l2y*gn2x) + y_scale*ncz - yb2*l1z;
        // gc = cross(gn2, l1)
        double g2x = gn2y*l1z - gn2z*l1y, g2y = gn2z*l1x - gn2x*l1z, g2z = gn2x*l1y - gn2y*l1x;
        atomicAdd(&forces[3*a0+0], static_cast<ForceT>(g0x)); atomicAdd(&forces[3*a0+1], static_cast<ForceT>(g0y)); atomicAdd(&forces[3*a0+2], static_cast<ForceT>(g0z));
        atomicAdd(&forces[3*a1+0], static_cast<ForceT>(g1x - g0x)); atomicAdd(&forces[3*a1+1], static_cast<ForceT>(g1y - g0y)); atomicAdd(&forces[3*a1+2], static_cast<ForceT>(g1z - g0z));
        atomicAdd(&forces[3*a2+0], static_cast<ForceT>(g2x - g1x)); atomicAdd(&forces[3*a2+1], static_cast<ForceT>(g2y - g1y)); atomicAdd(&forces[3*a2+2], static_cast<ForceT>(g2z - g1z));
        atomicAdd(&forces[3*a3+0], static_cast<ForceT>(-g2x)); atomicAdd(&forces[3*a3+1], static_cast<ForceT>(-g2y)); atomicAdd(&forces[3*a3+2], static_cast<ForceT>(-g2z));
        if constexpr (CalcEnerVir) {
            double vxx = 0.5 * (l0x*g0x + l1x*g1x + l2x*g2x);
            double vyy = 0.5 * (l0y*g0y + l1y*g1y + l2y*g2y);
            double vzz = 0.5 * (l0z*g0z + l1z*g1z + l2z*g2z);
            double vxy = 0.25 * (l0x*g0y + l0y*g0x + l1x*g1y + l1y*g1x + l2x*g2y + l2y*g2x);
            double vxz = 0.25 * (l0x*g0z + l0z*g0x + l1x*g1z + l1z*g1x + l2x*g2z + l2z*g2x);
            double vyz = 0.25 * (l0y*g0z + l0z*g0y + l1y*g1z + l1z*g1y + l2y*g2z + l2z*g2y);
            atomic_add_vir6(vir6, vxx, vyy, vzz, vxy, vxz, vyz);
        }
    }
}

template <bool CalcEnerVir, typename ForceT>
__global__ void k_res_metad2d_impl(
    const double* __restrict__ pos,
    int cv_kind0, int periodic0,
    int32_t a00, int32_t a01, int32_t a02, int32_t a03,
    const int32_t* __restrict__ grp_a0, const double* __restrict__ wa0, int n_a0,
    const int32_t* __restrict__ grp_b0, const double* __restrict__ wb0, int n_b0,
    int cv_kind1, int periodic1,
    int32_t a10, int32_t a11, int32_t a12, int32_t a13,
    const int32_t* __restrict__ grp_a1, const double* __restrict__ wa1, int n_a1,
    const int32_t* __restrict__ grp_b1, const double* __restrict__ wb1, int n_b1,
    const double* __restrict__ hills5, int n_hills,
    CellMat cell,
    ForceT* forces, double* e_metad, double* vir6, double* last_cv2, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell;
    __shared__ double s_ax[256], s_ay[256], s_az[256];
    __shared__ double s_bx[256], s_by[256], s_bz[256];
    __shared__ double s_v_part[256], s_dv0_part[256], s_dv1_part[256];
    __shared__ double s_cv[2], s_dv[2], s_dx[2], s_dy[2], s_dz[2], s_r[2];
    __shared__ int s_bad;
    int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int cv_kinds[2] = {cv_kind0, cv_kind1};
    int periodics[2] = {periodic0, periodic1};
    int32_t atoms[2][4] = {{a00, a01, a02, a03}, {a10, a11, a12, a13}};
    const int32_t* grps_a[2] = {grp_a0, grp_a1};
    const double* ws_a[2] = {wa0, wa1};
    int ns_a[2] = {n_a0, n_a1};
    const int32_t* grps_b[2] = {grp_b0, grp_b1};
    const double* ws_b[2] = {wb0, wb1};
    int ns_b[2] = {n_b0, n_b1};

    // 1. Evaluate both CVs
    for (int d = 0; d < 2; ++d) {
        int ck = cv_kinds[d];
        int per = periodics[d];
        int32_t a0 = atoms[d][0], a1 = atoms[d][1], a2 = atoms[d][2], a3 = atoms[d][3];
        const int32_t* ga = grps_a[d]; const double* wa = ws_a[d]; int na = ns_a[d];
        const int32_t* gb = grps_b[d]; const double* wb = ws_b[d]; int nb = ns_b[d];
        if (ck == 1 || ck == 2) {
            double r0ax = pos[3 * ga[0] + 0], r0ay = pos[3 * ga[0] + 1], r0az = pos[3 * ga[0] + 2];
            double ax = 0.0, ay = 0.0, az = 0.0;
            for (int i = tid; i < na; i += blockDim.x) {
                int idx = ga[i];
                double dx, dy, dz;
                mic_vec(cell, pos[3 * idx + 0] - r0ax, pos[3 * idx + 1] - r0ay, pos[3 * idx + 2] - r0az, dx, dy, dz);
                double w = wa[i];
                ax += dx * w; ay += dy * w; az += dz * w;
            }
            double bx = 0.0, by = 0.0, bz = 0.0;
            if (nb > 0) {
                double r0bx = pos[3 * gb[0] + 0], r0by = pos[3 * gb[0] + 1], r0bz = pos[3 * gb[0] + 2];
                for (int i = tid; i < nb; i += blockDim.x) {
                    int idx = gb[i];
                    double dx, dy, dz;
                    mic_vec(cell, pos[3 * idx + 0] - r0bx, pos[3 * idx + 1] - r0by, pos[3 * idx + 2] - r0bz, dx, dy, dz);
                    double w = wb[i];
                    bx += dx * w; by += dy * w; bz += dz * w;
                }
            }
            s_ax[tid] = ax; s_ay[tid] = ay; s_az[tid] = az;
            s_bx[tid] = bx; s_by[tid] = by; s_bz[tid] = bz;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    s_ax[tid] += s_ax[tid + s]; s_ay[tid] += s_ay[tid + s]; s_az[tid] += s_az[tid + s];
                    s_bx[tid] += s_bx[tid + s]; s_by[tid] += s_by[tid + s]; s_bz[tid] += s_bz[tid + s];
                }
                __syncthreads();
            }
            if (tid == 0) {
                double com_ax = pos[3 * ga[0] + 0] + s_ax[0];
                double com_ay = pos[3 * ga[0] + 1] + s_ay[0];
                double com_az = pos[3 * ga[0] + 2] + s_az[0];
                if (ck == 1) {
                    double cv = com_az;
                    if (nb > 0) {
                        double com_bz = pos[3 * gb[0] + 2] + s_bz[0];
                        cv = com_az - com_bz;
                        if (per && cell.cz > 0.0) cv -= cell.cz * rint(cv / cell.cz);
                    }
                    s_cv[d] = cv;
                    if (!isfinite(cv)) { s_bad = 1; atomicOr(err_flag, 4u); }
                } else {
                    double com_bx = pos[3 * gb[0] + 0] + s_bx[0];
                    double com_by = pos[3 * gb[0] + 1] + s_by[0];
                    double com_bz = pos[3 * gb[0] + 2] + s_bz[0];
                    double dx, dy, dz;
                    mic_vec(cell, com_ax - com_bx, com_ay - com_by, com_az - com_bz, dx, dy, dz);
                    double r = sqrt(dx * dx + dy * dy + dz * dz);
                    s_dx[d] = dx; s_dy[d] = dy; s_dz[d] = dz; s_r[d] = r; s_cv[d] = r;
                    if (!isfinite(r) || r <= 1e-12) { s_bad = 1; atomicOr(err_flag, 4u); }
                }
            }
        } else if (tid == 0) {
            if (ck == 3) {
                double l0x, l0y, l0z, l1x, l1y, l1z;
                mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
                mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
                double ux = -l0x, uy = -l0y, uz = -l0z;
                double vx = l1x, vy = l1y, vz = l1z;
                double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                double sn = sqrt(nx * nx + ny * ny + nz * nz);
                double c = ux * vx + uy * vy + uz * vz;
                if (!isfinite(sn) || sn <= 1e-14) { s_bad = 1; atomicOr(err_flag, 4u); }
                else { s_cv[d] = atan2(sn, c); }
            } else if (ck == 4) {
                double l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z;
                mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
                mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
                mic_vec(cell, pos[3*a3]-pos[3*a2], pos[3*a3+1]-pos[3*a2+1], pos[3*a3+2]-pos[3*a2+2], l2x, l2y, l2z);
                double n1x = l0y*l1z - l0z*l1y, n1y = l0z*l1x - l0x*l1z, n1z = l0x*l1y - l0y*l1x;
                double n2x = l1y*l2z - l1z*l2y, n2y = l1z*l2x - l1x*l2z, n2z = l1x*l2y - l1y*l2x;
                double n1s = n1x*n1x + n1y*n1y + n1z*n1z;
                double n2s = n2x*n2x + n2y*n2y + n2z*n2z;
                if (n1s <= 0.0 || n2s <= 0.0) { s_bad = 1; atomicOr(err_flag, 4u); }
                else {
                    double blen = sqrt(l1x*l1x + l1y*l1y + l1z*l1z);
                    double cx = n1y*n2z - n1z*n2y, cy = n1z*n2x - n1x*n2z, cz = n1x*n2y - n1y*n2x;
                    double x = n1x*n2x + n1y*n2y + n1z*n2z;
                    double y = (cx*l1x + cy*l1y + cz*l1z) / blen;
                    s_cv[d] = atan2(y, x);
                }
            }
        }
        __syncthreads();
        if (s_bad) return;
    }

    // 2. Parallel sum over 2D Gaussian hills: [c0, c1, height, sigma0, sigma1]
    double period0 = (cv_kind0 == 1 && periodic0 && cell.cz > 0.0) ? cell.cz : ((cv_kind0 == 4) ? 6.28318530717958647692 : 0.0);
    double period1 = (cv_kind1 == 1 && periodic1 && cell.cz > 0.0) ? cell.cz : ((cv_kind1 == 4) ? 6.28318530717958647692 : 0.0);
    double cv0 = s_cv[0], cv1 = s_cv[1];
    double v_loc = 0.0, dv0_loc = 0.0, dv1_loc = 0.0;
    for (int k = tid; k < n_hills; k += blockDim.x) {
        double hc0 = hills5[5 * k + 0];
        double hc1 = hills5[5 * k + 1];
        double hh  = hills5[5 * k + 2];
        double hs0 = hills5[5 * k + 3];
        double hs1 = hills5[5 * k + 4];
        double ds0 = cv0 - hc0;
        if (period0 > 0.0) ds0 -= period0 * rint(ds0 / period0);
        double ds1 = cv1 - hc1;
        if (period1 > 0.0) ds1 -= period1 * rint(ds1 / period1);
        double inv_s0_2 = 1.0 / (hs0 * hs0);
        double inv_s1_2 = 1.0 / (hs1 * hs1);
        double arg = -0.5 * (ds0 * ds0 * inv_s0_2 + ds1 * ds1 * inv_s1_2);
        if (arg > -50.0) {
            double g = hh * exp(arg);
            v_loc += g;
            dv0_loc += -ds0 * inv_s0_2 * g;
            dv1_loc += -ds1 * inv_s1_2 * g;
        }
    }
    s_v_part[tid] = v_loc;
    s_dv0_part[tid] = dv0_loc;
    s_dv1_part[tid] = dv1_loc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_v_part[tid] += s_v_part[tid + s];
            s_dv0_part[tid] += s_dv0_part[tid + s];
            s_dv1_part[tid] += s_dv1_part[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (last_cv2) { last_cv2[0] = cv0; last_cv2[1] = cv1; }
        s_dv[0] = s_dv0_part[0];
        s_dv[1] = s_dv1_part[0];
        if (!isfinite(s_v_part[0]) || !isfinite(s_dv[0]) || !isfinite(s_dv[1])
            || fabs(s_dv[0]) > kForceGuard || fabs(s_dv[1]) > kForceGuard) {
            s_bad = 1;
            atomicOr(err_flag, 4u);
        } else if constexpr (CalcEnerVir) {
            atomicAdd(e_metad, s_v_part[0]);
        }
    }
    __syncthreads();
    if (s_bad || n_hills == 0) return;

    // 3. Apply chain-rule forces & affine-strain virial for both CVs
    for (int d = 0; d < 2; ++d) {
        int ck = cv_kinds[d];
        double dv = s_dv[d];
        int32_t a0 = atoms[d][0], a1 = atoms[d][1], a2 = atoms[d][2], a3 = atoms[d][3];
        const int32_t* ga = grps_a[d]; const double* wa = ws_a[d]; int na = ns_a[d];
        const int32_t* gb = grps_b[d]; const double* wb = ws_b[d]; int nb = ns_b[d];
        if (ck == 1) {
            double f_tot = -dv;
            for (int i = tid; i < na; i += blockDim.x) {
                atomicAdd(&forces[3 * ga[i] + 2], static_cast<ForceT>(f_tot * wa[i]));
            }
            for (int i = tid; i < nb; i += blockDim.x) {
                atomicAdd(&forces[3 * gb[i] + 2], static_cast<ForceT>(-f_tot * wb[i]));
            }
            if (tid == 0) {
                if constexpr (CalcEnerVir) atomicAdd(&vir6[2], -0.5 * s_cv[d] * f_tot);
            }
        } else if (ck == 2) {
            double sc = dv / s_r[d];
            double gx = s_dx[d] * sc, gy = s_dy[d] * sc, gz = s_dz[d] * sc;
            for (int i = tid; i < na; i += blockDim.x) {
                int idx = ga[i]; double w = wa[i];
                atomicAdd(&forces[3 * idx + 0], static_cast<ForceT>(-w * gx));
                atomicAdd(&forces[3 * idx + 1], static_cast<ForceT>(-w * gy));
                atomicAdd(&forces[3 * idx + 2], static_cast<ForceT>(-w * gz));
            }
            for (int i = tid; i < nb; i += blockDim.x) {
                int idx = gb[i]; double w = wb[i];
                atomicAdd(&forces[3 * idx + 0], static_cast<ForceT>(w * gx));
                atomicAdd(&forces[3 * idx + 1], static_cast<ForceT>(w * gy));
                atomicAdd(&forces[3 * idx + 2], static_cast<ForceT>(w * gz));
            }
            if (tid == 0) {
                if constexpr (CalcEnerVir) {
                    atomic_add_vir6(vir6,
                        0.5 * s_dx[d] * gx, 0.5 * s_dy[d] * gy, 0.5 * s_dz[d] * gz,
                        0.5 * s_dx[d] * gy, 0.5 * s_dx[d] * gz, 0.5 * s_dy[d] * gz);
                }
            }
        } else if (tid == 0 && ck == 3) {
            double l0x, l0y, l0z, l1x, l1y, l1z;
            mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
            mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
            double ux = -l0x, uy = -l0y, uz = -l0z;
            double vx = l1x, vy = l1y, vz = l1z;
            double u2 = ux*ux + uy*uy + uz*uz;
            double v2 = vx*vx + vy*vy + vz*vz;
            double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
            double sn = sqrt(nx * nx + ny * ny + nz * nz);
            double c = ux * vx + uy * vy + uz * vz;
            double gf = dv / sn;
            double g0x = -((ux * (c / u2) - vx) * gf), g0y = -((uy * (c / u2) - vy) * gf), g0z = -((uz * (c / u2) - vz) * gf);
            double g1x = (vx * (c / v2) - ux) * gf, g1y = (vy * (c / v2) - uy) * gf, g1z = (vz * (c / v2) - uz) * gf;
            atomicAdd(&forces[3*a0+0], static_cast<ForceT>(g0x)); atomicAdd(&forces[3*a0+1], static_cast<ForceT>(g0y)); atomicAdd(&forces[3*a0+2], static_cast<ForceT>(g0z));
            atomicAdd(&forces[3*a1+0], static_cast<ForceT>(g1x - g0x)); atomicAdd(&forces[3*a1+1], static_cast<ForceT>(g1y - g0y)); atomicAdd(&forces[3*a1+2], static_cast<ForceT>(g1z - g0z));
            atomicAdd(&forces[3*a2+0], static_cast<ForceT>(-g1x)); atomicAdd(&forces[3*a2+1], static_cast<ForceT>(-g1y)); atomicAdd(&forces[3*a2+2], static_cast<ForceT>(-g1z));
            if constexpr (CalcEnerVir) {
                double vxx = 0.5 * (l0x * g0x + l1x * g1x);
                double vyy = 0.5 * (l0y * g0y + l1y * g1y);
                double vzz = 0.5 * (l0z * g0z + l1z * g1z);
                double vxy = 0.25 * (l0x * g0y + l0y * g0x + l1x * g1y + l1y * g1x);
                double vxz = 0.25 * (l0x * g0z + l0z * g0x + l1x * g1z + l1z * g1x);
                double vyz = 0.25 * (l0y * g0z + l0z * g0y + l1y * g1z + l1z * g1y);
                atomic_add_vir6(vir6, vxx, vyy, vzz, vxy, vxz, vyz);
            }
        } else if (tid == 0 && ck == 4) {
            double l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z;
            mic_vec(cell, pos[3*a1]-pos[3*a0], pos[3*a1+1]-pos[3*a0+1], pos[3*a1+2]-pos[3*a0+2], l0x, l0y, l0z);
            mic_vec(cell, pos[3*a2]-pos[3*a1], pos[3*a2+1]-pos[3*a1+1], pos[3*a2+2]-pos[3*a1+2], l1x, l1y, l1z);
            mic_vec(cell, pos[3*a3]-pos[3*a2], pos[3*a3+1]-pos[3*a2+1], pos[3*a3+2]-pos[3*a2+2], l2x, l2y, l2z);
            double n1x = l0y*l1z - l0z*l1y, n1y = l0z*l1x - l0x*l1z, n1z = l0x*l1y - l0y*l1x;
            double n2x = l1y*l2z - l1z*l2y, n2y = l1z*l2x - l1x*l2z, n2z = l1x*l2y - l1y*l2x;
            double blen = sqrt(l1x*l1x + l1y*l1y + l1z*l1z);
            double ncx = n1y*n2z - n1z*n2y, ncy = n1z*n2x - n1x*n2z, ncz = n1x*n2y - n1y*n2x;
            double x = n1x*n2x + n1y*n2y + n1z*n2z;
            double y = (ncx*l1x + ncy*l1y + ncz*l1z) / blen;
            double denom = x*x + y*y;
            if (!isfinite(denom) || denom <= 1e-24) {
                s_bad = 1;
                atomicOr(err_flag, 4u);
            } else {
                double gx = -dv * y / denom;
                double gy = dv * x / denom;
                double y_scale = gy / blen;
                double gn1x = gx*n2x + y_scale*(n2y*l1z - n2z*l1y);
                double gn1y = gx*n2y + y_scale*(n2z*l1x - n2x*l1z);
                double gn1z = gx*n2z + y_scale*(n2x*l1y - n2y*l1x);
                double gn2x = gx*n1x + y_scale*(l1y*n1z - l1z*n1y);
                double gn2y = gx*n1y + y_scale*(l1z*n1x - l1x*n1z);
                double gn2z = gx*n1z + y_scale*(l1x*n1y - l1y*n1x);
                double g0x = l1y*gn1z - l1z*gn1y, g0y = l1z*gn1x - l1x*gn1z, g0z = l1x*gn1y - l1y*gn1x;
                double yb2 = gy * y / (blen * blen);
                double g1x = (gn1y*l0z - gn1z*l0y) + (l2y*gn2z - l2z*gn2y) + y_scale*ncx - yb2*l1x;
                double g1y = (gn1z*l0x - gn1x*l0z) + (l2z*gn2x - l2x*gn2z) + y_scale*ncy - yb2*l1y;
                double g1z = (gn1x*l0y - gn1y*l0x) + (l2x*gn2y - l2y*gn2x) + y_scale*ncz - yb2*l1z;
                double g2x = gn2y*l1z - gn2z*l1y, g2y = gn2z*l1x - gn2x*l1z, g2z = gn2x*l1y - gn2y*l1x;
                atomicAdd(&forces[3*a0+0], static_cast<ForceT>(g0x)); atomicAdd(&forces[3*a0+1], static_cast<ForceT>(g0y)); atomicAdd(&forces[3*a0+2], static_cast<ForceT>(g0z));
                atomicAdd(&forces[3*a1+0], static_cast<ForceT>(g1x - g0x)); atomicAdd(&forces[3*a1+1], static_cast<ForceT>(g1y - g0y)); atomicAdd(&forces[3*a1+2], static_cast<ForceT>(g1z - g0z));
                atomicAdd(&forces[3*a2+0], static_cast<ForceT>(g2x - g1x)); atomicAdd(&forces[3*a2+1], static_cast<ForceT>(g2y - g1y)); atomicAdd(&forces[3*a2+2], static_cast<ForceT>(g2z - g1z));
                atomicAdd(&forces[3*a3+0], static_cast<ForceT>(-g2x)); atomicAdd(&forces[3*a3+1], static_cast<ForceT>(-g2y)); atomicAdd(&forces[3*a3+2], static_cast<ForceT>(-g2z));
                if constexpr (CalcEnerVir) {
                    double vxx = 0.5 * (l0x*g0x + l1x*g1x + l2x*g2x);
                    double vyy = 0.5 * (l0y*g0y + l1y*g1y + l2y*g2y);
                    double vzz = 0.5 * (l0z*g0z + l1z*g1z + l2z*g2z);
                    double vxy = 0.25 * (l0x*g0y + l0y*g0x + l1x*g1y + l1y*g1x + l2x*g2y + l2y*g2x);
                    double vxz = 0.25 * (l0x*g0z + l0z*g0x + l1x*g1z + l1z*g1x + l2x*g2z + l2z*g2x);
                    double vyz = 0.25 * (l0y*g0z + l0z*g0y + l1y*g1z + l1z*g1y + l2y*g2z + l2z*g2y);
                    atomic_add_vir6(vir6, vxx, vyy, vzz, vxy, vxz, vyz);
                }
            }
        }
        __syncthreads();
        if (s_bad) return;
    }
}

struct Rest2StateSlot {
    double *d_q = nullptr;
    double *d_pair_c6 = nullptr;
    double *d_pair_c12 = nullptr;
    float4 *d_lj_table = nullptr;
    float2 *d_lj_fsw_table = nullptr;
    BondGpu *d_bonds = nullptr;
    AngleGpu *d_angles = nullptr;
    UbAngleGpu *d_ub_angles = nullptr;
    DihedralGpu *d_dihs = nullptr;
    RbDihedralGpu *d_rb_dihs = nullptr;
    HarmonicImproperGpu *d_harm_imps = nullptr;
    Pair14Gpu *d_pairs = nullptr;
    double e_self = 0.0;
    int populated = 0;
};

