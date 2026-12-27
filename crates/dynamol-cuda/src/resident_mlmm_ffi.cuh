// Hybrid PME-ML/MM environment gathering, reciprocal backreaction & multi-GPU device FFI.
#pragma once

__global__ void k_res_gather_subset_pos(const double* __restrict__ pos,
                                        const int32_t* __restrict__ idx, int n_sub, int n_atoms,
                                        double* __restrict__ out_pos,
                                        uint32_t* __restrict__ err_flag) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sub) return;
    int a = idx[k];
    if (a < 0 || a >= n_atoms) {
        if (err_flag) atomicOr(err_flag, 4u);
        return;
    }
    out_pos[3 * k + 0] = pos[3 * a + 0];
    out_pos[3 * k + 1] = pos[3 * a + 1];
    out_pos[3 * k + 2] = pos[3 * a + 2];
}

__global__ void k_res_add_subset_forces_f64(const int32_t* __restrict__ idx, int n_sub, int n_atoms,
                                            const double* __restrict__ in_frc,
                                            double* __restrict__ forces,
                                            const double* __restrict__ vir6_in,
                                            double* __restrict__ vir6_dev,
                                            uint32_t* __restrict__ err_flag) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_sub) {
        int a = idx[k];
        if (a < 0 || a >= n_atoms) {
            if (err_flag) atomicOr(err_flag, 4u);
        } else {
            double fx = in_frc[3 * k + 0];
            double fy = in_frc[3 * k + 1];
            double fz = in_frc[3 * k + 2];
            if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) ||
                fabs(fx) > kForceGuard || fabs(fy) > kForceGuard || fabs(fz) > kForceGuard) {
                if (err_flag) atomicOr(err_flag, 4u);
            } else {
                atomicAdd(&forces[3 * a + 0], fx);
                atomicAdd(&forces[3 * a + 1], fy);
                atomicAdd(&forces[3 * a + 2], fz);
            }
        }
    }
    if (k == 0 && vir6_in && vir6_dev) {
        for (int m = 0; m < 6; ++m) {
            atomicAdd(&vir6_dev[m], vir6_in[m]);
        }
    }
}

__global__ void k_res_add_subset_forces_f32(const int32_t* __restrict__ idx, int n_sub, int n_atoms,
                                            const double* __restrict__ in_frc,
                                            float* __restrict__ forces_f32,
                                            const double* __restrict__ vir6_in,
                                            double* __restrict__ vir6_dev,
                                            uint32_t* __restrict__ err_flag) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_sub) {
        int a = idx[k];
        if (a < 0 || a >= n_atoms) {
            if (err_flag) atomicOr(err_flag, 4u);
        } else {
            double fx = in_frc[3 * k + 0];
            double fy = in_frc[3 * k + 1];
            double fz = in_frc[3 * k + 2];
            if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) ||
                fabs(fx) > kForceGuard || fabs(fy) > kForceGuard || fabs(fz) > kForceGuard) {
                if (err_flag) atomicOr(err_flag, 4u);
            } else {
                atomicAdd(&forces_f32[3 * a + 0], static_cast<float>(fx));
                atomicAdd(&forces_f32[3 * a + 1], static_cast<float>(fy));
                atomicAdd(&forces_f32[3 * a + 2], static_cast<float>(fz));
            }
        }
    }
    if (k == 0 && vir6_in && vir6_dev) {
        for (int m = 0; m < 6; ++m) {
            atomicAdd(&vir6_dev[m], vir6_in[m]);
        }
    }
}

int dynamol_cuda_resident_gather_subset_pos(
    void* ptr, const int32_t* h_subset_idx, int n_subset,
    double* h_pos_out, double* h_cell6_out
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (n_subset <= 0 || !h_subset_idx || !h_pos_out) return 0;
    if (n_subset > h->ext_cap) {
        if (h->d_ext_idx) { cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; }
        if (h->d_ext_buf) { cudaFree(h->d_ext_buf); h->d_ext_buf = nullptr; }
        h->ext_cap = 0;
        int cap = std::max(n_subset, 64);
        cudaError_t st1 = cudaMalloc(&h->d_ext_idx, sizeof(int32_t) * cap);
        if (st1 != cudaSuccess) { h->d_ext_idx = nullptr; return static_cast<int>(st1); }
        cudaError_t st2 = cudaMalloc(&h->d_ext_buf, sizeof(double) * (4 * cap + 6));
        if (st2 != cudaSuccess) {
            cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; h->d_ext_buf = nullptr;
            return static_cast<int>(st2);
        }
        h->ext_cap = cap;
    }
    cudaStream_t snb = h->stream_nb;
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
    cudaError_t st = cudaMemcpyAsync(h->d_ext_idx, h_subset_idx, sizeof(int32_t) * n_subset, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    k_res_gather_subset_pos<<<(n_subset + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_ext_idx, n_subset, h->n_atoms, h->d_ext_buf, h->d_err);
    uint32_t err0 = 0;
    cudaMemcpyAsync(&err0, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
    st = cudaMemcpyAsync(h_pos_out, h->d_ext_buf, sizeof(double) * 3 * n_subset, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaStreamSynchronize(snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    if (err0 != 0) return 4;
    if (h_cell6_out) {
        h_cell6_out[0] = h->cell.ax; h_cell6_out[1] = h->cell.by; h_cell6_out[2] = h->cell.cz;
        h_cell6_out[3] = h->cell.bx; h_cell6_out[4] = h->cell.cx; h_cell6_out[5] = h->cell.cy;
    }
    return 0;
}

__global__ void k_res_spme_gather_subset_phi_f64(
    const double* __restrict__ pos, const int32_t* __restrict__ idx, int n_sub, int n_atoms,
    CellMat ecell, int nx, int ny, int nz,
    const cufftDoubleComplex* __restrict__ phi_grid,
    double* __restrict__ out_phi, double* __restrict__ out_efield,
    uint32_t* __restrict__ err_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sub) return;
    int i = idx[k];
    if (i < 0 || i >= n_atoms) {
        if (err_flag) atomicOr(err_flag, 4u);
        return;
    }
    double sz = pos[3 * i + 2] / ecell.cz;
    double sy = (pos[3 * i + 1] - ecell.cy * sz) / ecell.by;
    double sx = (pos[3 * i] - ecell.bx * sy - ecell.cx * sz) / ecell.ax;
    double ux = (sx - floor(sx)) * nx, uy = (sy - floor(sy)) * ny, uz = (sz - floor(sz)) * nz;
    int bx = static_cast<int>(floor(ux)), by = static_cast<int>(floor(uy)), bz = static_cast<int>(floor(uz));
    double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4(ux - floor(ux), mx, dmx);
    bspline4(uy - floor(uy), my, dmy);
    bspline4(uz - floor(uz), mz, dmz);
    double phi_val = 0.0, gux = 0.0, guy = 0.0, guz = 0.0;
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        for (int iy = 0; iy < 4; ++iy) {
            int gy = (by - iy) % ny; if (gy < 0) gy += ny;
            int row = (gx * ny + gy) * nz;
            for (int iz = 0; iz < 4; ++iz) {
                int gz = (bz - iz) % nz; if (gz < 0) gz += nz;
                double phi = phi_grid[row + gz].x;
                phi_val += mx[ix] * my[iy] * mz[iz] * phi;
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
    out_phi[k] = phi_val;
    out_efield[3 * k + 0] = -(h00 * ds0);
    out_efield[3 * k + 1] = -(h01 * ds0 + h11 * ds1);
    out_efield[3 * k + 2] = -(h02 * ds0 + h12 * ds1 + h22 * ds2);
}

__global__ void k_res_spme_gather_subset_phi_f32(
    const double* __restrict__ pos, const int32_t* __restrict__ idx, int n_sub, int n_atoms,
    CellMat ecell, int nx, int ny, int nz,
    const float* __restrict__ phi_grid_r,
    double* __restrict__ out_phi, double* __restrict__ out_efield,
    uint32_t* __restrict__ err_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sub) return;
    int i = idx[k];
    if (i < 0 || i >= n_atoms) {
        if (err_flag) atomicOr(err_flag, 4u);
        return;
    }
    double sz = pos[3 * i + 2] / ecell.cz;
    double sy = (pos[3 * i + 1] - ecell.cy * sz) / ecell.by;
    double sx = (pos[3 * i] - ecell.bx * sy - ecell.cx * sz) / ecell.ax;
    double ux = (sx - floor(sx)) * nx, uy = (sy - floor(sy)) * ny, uz = (sz - floor(sz)) * nz;
    int bx = static_cast<int>(floor(ux)), by = static_cast<int>(floor(uy)), bz = static_cast<int>(floor(uz));
    double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4(ux - floor(ux), mx, dmx);
    bspline4(uy - floor(uy), my, dmy);
    bspline4(uz - floor(uz), mz, dmz);
    double phi_val = 0.0, gux = 0.0, guy = 0.0, guz = 0.0;
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        for (int iy = 0; iy < 4; ++iy) {
            int gy = (by - iy) % ny; if (gy < 0) gy += ny;
            int row = (gx * ny + gy) * nz;
            for (int iz = 0; iz < 4; ++iz) {
                int gz = (bz - iz) % nz; if (gz < 0) gz += nz;
                double phi = static_cast<double>(phi_grid_r[row + gz]);
                phi_val += mx[ix] * my[iy] * mz[iz] * phi;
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
    out_phi[k] = phi_val;
    out_efield[3 * k + 0] = -(h00 * ds0);
    out_efield[3 * k + 1] = -(h01 * ds0 + h11 * ds1);
    out_efield[3 * k + 2] = -(h02 * ds0 + h12 * ds1 + h22 * ds2);
}

int dynamol_cuda_resident_gather_pme_potential(
    void* ptr, const int32_t* h_subset_idx, int n_subset,
    double* h_phi_out, double* h_efield_out
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (n_subset <= 0 || !h_subset_idx || !h_phi_out || !h_efield_out) return 0;
    if (h->beta <= 0.0) {
        std::fill_n(h_phi_out, n_subset, 0.0);
        std::fill_n(h_efield_out, 3 * n_subset, 0.0);
        return 0;
    }
    if (n_subset > h->ext_cap) {
        if (h->d_ext_idx) { cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; }
        if (h->d_ext_buf) { cudaFree(h->d_ext_buf); h->d_ext_buf = nullptr; }
        h->ext_cap = 0;
        int cap = std::max(n_subset, 64);
        cudaError_t st1 = cudaMalloc(&h->d_ext_idx, sizeof(int32_t) * cap);
        if (st1 != cudaSuccess) { h->d_ext_idx = nullptr; return static_cast<int>(st1); }
        cudaError_t st2 = cudaMalloc(&h->d_ext_buf, sizeof(double) * (4 * cap + 6));
        if (st2 != cudaSuccess) {
            cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; h->d_ext_buf = nullptr;
            return static_cast<int>(st2);
        }
        h->ext_cap = cap;
    }
    cudaStream_t snb = h->stream_nb;
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
    cudaError_t st = cudaMemcpyAsync(h->d_ext_idx, h_subset_idx, sizeof(int32_t) * n_subset, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    CellMat ecell = h->cell;
    ecell.cz *= h->ewald_zfac;
    double* d_phi = h->d_ext_buf;
    double* d_ef = h->d_ext_buf + n_subset;
    if (h->fast_mode) {
        k_res_spme_gather_subset_phi_f32<<<(n_subset + 255) / 256, 256, 0, snb>>>(
            h->d_pos, h->d_ext_idx, n_subset, h->n_atoms, ecell, h->nx, h->ny, h->nz,
            h->d_grid_r, d_phi, d_ef, h->d_err);
    } else {
        k_res_spme_gather_subset_phi_f64<<<(n_subset + 255) / 256, 256, 0, snb>>>(
            h->d_pos, h->d_ext_idx, n_subset, h->n_atoms, ecell, h->nx, h->ny, h->nz,
            h->d_grid_z, d_phi, d_ef, h->d_err);
    }
    uint32_t err0 = 0;
    cudaMemcpyAsync(&err0, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
    st = cudaMemcpyAsync(h_phi_out, d_phi, sizeof(double) * n_subset, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h_efield_out, d_ef, sizeof(double) * 3 * n_subset, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaStreamSynchronize(snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    return (err0 != 0) ? 4 : 0;
}

__global__ void k_mark_subset_mask(const int32_t* __restrict__ idx, int n_sub, int n_atoms, uint8_t* __restrict__ mask) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_sub) {
        int a = idx[k];
        if (a >= 0 && a < n_atoms) mask[a] = 1;
    }
}

int dynamol_cuda_resident_set_charges(void* ptr, const double* h_q, int n_atoms) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || !h_q || n_atoms != h->n_atoms) return 1;
    double q2 = 0.0, q_tot = 0.0;
    for (int i = 0; i < n_atoms; ++i) {
        q2 += h_q[i] * h_q[i];
        q_tot += h_q[i];
    }
    if (h->enable_3dc && (!std::isfinite(q_tot) || std::fabs(q_tot) > 1e-4)) {
        return 3;
    }
    h->e_self = -kFElec * (h->beta / sqrt(kPi)) * q2;
    cudaStream_t snb = h->stream_nb;
    cudaError_t st = cudaMemcpyAsync(h->d_q, h_q, sizeof(double) * n_atoms, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    if (h->fast_mode) {
        int ab = (n_atoms + 255) / 256;
        k_pack_pos_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n_atoms, h->d_pos_f32);
    }
    return static_cast<int>(cudaStreamSynchronize(snb));
}

int dynamol_cuda_resident_set_spme_zero_net_force(void* ptr, int enabled) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h) return 1;
    int val = enabled ? 1 : 0;
    if (h->spme_zero_net_force != val) {
        clear_graph_cache(h);
        h->spme_zero_net_force = val;
    }
    return 0;
}

int dynamol_cuda_resident_zero_net_force(void* ptr) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h) return 1;
    // Preserve total restraint/wall/bias forces whenever external bias or walls are active
    if (h->enable_walls || h->n_posres > 0 || h->n_umb_a > 0 || h->metad_cv_kind > 0
        || h->metad2d_cv_kind[0] > 0 || h->metad2d_cv_kind[1] > 0) {
        return 0;
    }
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    cudaStream_t snb = h->stream_nb;
    if (h->n_vsites > 0) {
        int vb = (h->n_vsites + 255) / 256;
        if (h->fast_mode) {
            k_res_vsite_redistribute_f32<false, true><<<vb, 256, 0, snb>>>(
                h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces_f32, h->d_forces_spme_f32,
                &h->d_energies[kVirOff], h->d_err);
        } else {
            k_res_vsite_redistribute_f64<false><<<vb, 256, 0, snb>>>(
                h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces,
                &h->d_energies[kVirOff], h->d_err);
        }
    }
    cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
    if (h->fast_mode) {
        k_res_net_force_accum_f32<<<ab, 256, 0, snb>>>(h->d_forces_f32, h->d_inv_m, n, h->d_com_p);
        k_res_net_force_sub_f32<<<ab, 256, 0, snb>>>(h->d_forces_f32, h->d_inv_m, n, h->d_com_p);
        cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
        k_res_net_force_accum_f32<<<ab, 256, 0, snb>>>(h->d_forces_spme_f32, h->d_inv_m, n, h->d_com_p);
        k_res_net_force_sub_f32<<<ab, 256, 0, snb>>>(h->d_forces_spme_f32, h->d_inv_m, n, h->d_com_p);
    } else {
        k_res_net_force_accum_f64<<<ab, 256, 0, snb>>>(h->d_forces, h->d_inv_m, n, h->d_com_p);
        k_res_net_force_sub_f64<<<ab, 256, 0, snb>>>(h->d_forces, h->d_inv_m, n, h->d_com_p);
    }
    return static_cast<int>(cudaStreamSynchronize(snb));
}

int dynamol_cuda_resident_apply_pme_ml_backreaction(
    void* ptr, const int32_t* h_subset_idx, const double* h_ml_charges, int n_subset
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || n_subset <= 0 || !h_subset_idx || !h_ml_charges) return 0;
    if (h->beta <= 0.0) return 0;
    bool any_nonzero = false;
    for (int k = 0; k < n_subset; ++k) {
        if (h_ml_charges[k] != 0.0) { any_nonzero = true; break; }
    }
    if (!any_nonzero) return 0;
    int n = h->n_atoms;
    if (n_subset > h->ext_cap) {
        if (h->d_ext_idx) { cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; }
        if (h->d_ext_buf) { cudaFree(h->d_ext_buf); h->d_ext_buf = nullptr; }
        h->ext_cap = 0;
        int cap = std::max(n_subset, 64);
        cudaError_t st1 = cudaMalloc(&h->d_ext_idx, sizeof(int32_t) * cap);
        if (st1 != cudaSuccess) { h->d_ext_idx = nullptr; return static_cast<int>(st1); }
        cudaError_t st2 = cudaMalloc(&h->d_ext_buf, sizeof(double) * (4 * cap + 6));
        if (st2 != cudaSuccess) {
            cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; h->d_ext_buf = nullptr;
            return static_cast<int>(st2);
        }
        h->ext_cap = cap;
    }
    if (!h->d_env_sub_mask) {
        cudaError_t st = cudaMalloc(&h->d_env_sub_mask, sizeof(uint8_t) * n);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    cudaStream_t snb = h->stream_nb;
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
    cudaError_t st = cudaMemcpyAsync(h->d_ext_idx, h_subset_idx, sizeof(int32_t) * n_subset, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h->d_ext_buf, h_ml_charges, sizeof(double) * n_subset, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    cudaMemsetAsync(h->d_env_sub_mask, 0, sizeof(uint8_t) * n, snb);
    k_mark_subset_mask<<<(n_subset + 255) / 256, 256, 0, snb>>>(h->d_ext_idx, n_subset, n, h->d_env_sub_mask);

    CellMat ecell = h->cell;
    ecell.cz *= h->ewald_zfac;
    int total_grid = h->nx * h->ny * h->nz;
    int ab = (n + 255) / 256;
    if (h->fast_mode) {
        cudaStream_t ssp = h->stream_spme;
        int nz_c = (h->nz >> 1) + 1;
        int total_k = h->nx * h->ny * nz_c;
        if (!h->d_grid_ml_mm_k) {
            cudaError_t alloc_st = cudaMalloc(&h->d_grid_ml_mm_k, sizeof(cufftComplex) * total_k);
            if (alloc_st != cudaSuccess) { h->d_grid_ml_mm_k = nullptr; return static_cast<int>(alloc_st); }
        }
        cudaEventRecord(h->ev_pos_ready, snb);
        cudaStreamWaitEvent(ssp, h->ev_pos_ready, 0);
        CellMatF ecell_f = make_cell_f(ecell);
        k_pack_pos_f32<<<ab, 256, 0, ssp>>>(h->d_pos, h->d_q, n, h->d_pos_f32);
        cudaMemsetAsync(h->d_grid_r, 0, sizeof(float) * total_grid, ssp);
        k_res_spme_spread_r<<<ab, 256, 0, ssp>>>(h->d_pos_f32, n, ecell_f, h->nx, h->ny, h->nz, h->d_grid_r);
        cufftExecR2C(h->fft_plan_r2c, h->d_grid_r, h->d_grid_ml_mm_k);
        cudaMemsetAsync(h->d_grid_r, 0, sizeof(float) * total_grid, ssp);
        k_res_spme_spread_subset_r<<<(n_subset + 255) / 256, 256, 0, ssp>>>(
            h->d_pos, h->d_ext_idx, h->d_ext_buf, n_subset, n,
            ecell_f, h->nx, h->ny, h->nz, h->d_grid_r, h->d_err);
        cufftExecR2C(h->fft_plan_r2c, h->d_grid_r, h->d_grid_k);
        k_res_spme_kspace_ml_r2c<<<(total_k + 255) / 256, 256, 0, ssp>>>(
            h->d_grid_k, h->d_grid_ml_mm_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f,
            ecell_f, static_cast<float>(h->beta), &h->d_energies[kVirOff]);
        cufftExecC2R(h->fft_plan_c2r, h->d_grid_k, h->d_grid_r);
        k_res_spme_gather_mm_only_r<<<ab, 256, 0, ssp>>>(
            h->d_pos_f32, h->d_env_sub_mask, n, ecell_f, h->nx, h->ny, h->nz,
            h->d_grid_r, h->d_forces_f32);
        cudaEventRecord(h->ev_spme_done, ssp);
        cudaStreamWaitEvent(snb, h->ev_spme_done, 0);
    } else {
        if (!h->d_grid_ml_mm_z) {
            cudaError_t alloc_st = cudaMalloc(&h->d_grid_ml_mm_z, sizeof(cufftDoubleComplex) * total_grid);
            if (alloc_st != cudaSuccess) { h->d_grid_ml_mm_z = nullptr; return static_cast<int>(alloc_st); }
        }
        cudaMemsetAsync(h->d_grid_ml_mm_z, 0, sizeof(cufftDoubleComplex) * total_grid, snb);
        k_res_spme_spread_z<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid_ml_mm_z);
        cufftExecZ2Z(h->fft_plan_z, h->d_grid_ml_mm_z, h->d_grid_ml_mm_z, CUFFT_FORWARD);
        cudaMemsetAsync(h->d_grid_z, 0, sizeof(cufftDoubleComplex) * total_grid, snb);
        k_res_spme_spread_subset_z<<<(n_subset + 255) / 256, 256, 0, snb>>>(
            h->d_pos, h->d_ext_idx, h->d_ext_buf, n_subset, n,
            ecell, h->nx, h->ny, h->nz, h->d_grid_z, h->d_err);
        cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_FORWARD);
        k_res_spme_kspace_ml_z<<<(total_grid + 255) / 256, 256, 0, snb>>>(
            h->d_grid_z, h->d_grid_ml_mm_z, h->nx, h->ny, h->nz, h->d_bx, h->d_by, h->d_bz,
            ecell, h->beta, &h->d_energies[kVirOff]);
        cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_INVERSE);
        k_res_spme_gather_mm_only_z<<<ab, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_env_sub_mask, n, ecell, h->nx, h->ny, h->nz,
            h->d_grid_z, h->d_forces);
    }
    uint32_t err0 = 0;
    cudaMemcpyAsync(&err0, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
    st = cudaStreamSynchronize(snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    return (err0 != 0) ? 4 : 0;
}

__device__ __forceinline__ void mic_vec_exact(
    const CellMat& c, double dx, double dy, double dz,
    double& ox, double& oy, double& oz
) {
    double nz = rint(dz / c.cz);
    double tx = dx - c.cx * nz;
    double ty = dy - c.cy * nz;
    double tz = dz - c.cz * nz;
    double ny = rint(ty / c.by);
    tx -= c.bx * ny;
    ty -= c.by * ny;
    double nx = rint(tx / c.ax);
    tx -= c.ax * nx;
    if (fabs(c.bx) > 1e-12 || fabs(c.cx) > 1e-12 || fabs(c.cy) > 1e-12) {
        double best_sq = tx * tx + ty * ty + tz * tz;
        double bx0 = tx, by0 = ty, bz0 = tz;
        for (int ix = -1; ix <= 1; ++ix) {
            for (int iy = -1; iy <= 1; ++iy) {
                for (int iz = -1; iz <= 1; ++iz) {
                    if (ix == 0 && iy == 0 && iz == 0) continue;
                    double vx = tx - (c.ax * ix + c.bx * iy + c.cx * iz);
                    double vy = ty - (c.by * iy + c.cy * iz);
                    double vz = tz - (c.cz * iz);
                    double sq = vx * vx + vy * vy + vz * vz;
                    if (sq < best_sq) { best_sq = sq; bx0 = vx; by0 = vy; bz0 = vz; }
                }
            }
        }
        tx = bx0; ty = by0; tz = bz0;
    }
    ox = tx; oy = ty; oz = tz;
}

__global__ void k_gather_env_atoms(
    const double* __restrict__ pos,
    const double* __restrict__ q,
    const double* __restrict__ sub_pos,
    const uint8_t* __restrict__ sub_mask,
    int n_atoms,
    int n_sub,
    CellMat cell,
    double rc2,
    int use_cut,
    int env_cap,
    int* __restrict__ env_count,
    int32_t* __restrict__ env_idx,
    double* __restrict__ env_pos,
    double* __restrict__ env_q
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_atoms) return;
    if (sub_mask[j] != 0) return;
    double xj = pos[3 * j + 0];
    double yj = pos[3 * j + 1];
    double zj = pos[3 * j + 2];
    bool hit = !use_cut;
    if (use_cut) {
        for (int k = 0; k < n_sub; ++k) {
            double dx, dy, dz;
            mic_vec_exact(
                cell,
                xj - sub_pos[3 * k + 0],
                yj - sub_pos[3 * k + 1],
                zj - sub_pos[3 * k + 2],
                dx, dy, dz
            );
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < rc2) {
                hit = true;
                break;
            }
        }
    }
    if (hit) {
        int slot = atomicAdd(env_count, 1);
        if (slot < env_cap) {
            env_idx[slot] = j;
            env_pos[3 * slot + 0] = xj;
            env_pos[3 * slot + 1] = yj;
            env_pos[3 * slot + 2] = zj;
            env_q[slot] = q[j];
        }
    }
}

int dynamol_cuda_resident_gather_env_atoms(
    void* ptr,
    const int32_t* h_subset_idx,
    int n_subset,
    double env_cutoff_nm,
    double* h_sub_pos_out,
    double* h_cell6_out,
    int* h_n_env_out,
    int32_t* h_env_idx_out,
    double* h_env_pos_out,
    double* h_env_q_out,
    int out_cap
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || n_subset <= 0 || !h_subset_idx || !h_sub_pos_out || !h_n_env_out) return 1;
    int n = h->n_atoms;
    if (n_subset > h->ext_cap) {
        if (h->d_ext_idx) { cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; }
        if (h->d_ext_buf) { cudaFree(h->d_ext_buf); h->d_ext_buf = nullptr; }
        h->ext_cap = 0;
        int cap = std::max(n_subset, 64);
        cudaError_t st1 = cudaMalloc(&h->d_ext_idx, sizeof(int32_t) * cap);
        if (st1 != cudaSuccess) { h->d_ext_idx = nullptr; return static_cast<int>(st1); }
        cudaError_t st2 = cudaMalloc(&h->d_ext_buf, sizeof(double) * (4 * cap + 6));
        if (st2 != cudaSuccess) {
            cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; h->d_ext_buf = nullptr;
            return static_cast<int>(st2);
        }
        h->ext_cap = cap;
    }
    if (!h->d_env_sub_mask) {
        cudaError_t st = cudaMalloc(&h->d_env_sub_mask, sizeof(uint8_t) * n);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (!h->d_env_count) {
        cudaError_t st = cudaMalloc(&h->d_env_count, sizeof(int));
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    int use_cut = (std::isfinite(env_cutoff_nm) && env_cutoff_nm > 0.0) ? 1 : 0;
    int init_cap = use_cut ? std::min(n, std::max(out_cap, 4096)) : n;
    if (h->env_cap < init_cap) {
        if (h->d_env_idx) { cudaFree(h->d_env_idx); h->d_env_idx = nullptr; }
        if (h->d_env_pos) { cudaFree(h->d_env_pos); h->d_env_pos = nullptr; }
        if (h->d_env_q) { cudaFree(h->d_env_q); h->d_env_q = nullptr; }
        h->env_cap = 0;
        cudaError_t s1 = cudaMalloc(&h->d_env_idx, sizeof(int32_t) * init_cap);
        if (s1 != cudaSuccess) return static_cast<int>(s1);
        cudaError_t s2 = cudaMalloc(&h->d_env_pos, sizeof(double) * 3 * init_cap);
        if (s2 != cudaSuccess) { cudaFree(h->d_env_idx); h->d_env_idx = nullptr; return static_cast<int>(s2); }
        cudaError_t s3 = cudaMalloc(&h->d_env_q, sizeof(double) * init_cap);
        if (s3 != cudaSuccess) {
            cudaFree(h->d_env_idx); cudaFree(h->d_env_pos);
            h->d_env_idx = nullptr; h->d_env_pos = nullptr;
            return static_cast<int>(s3);
        }
        h->env_cap = init_cap;
    }

    cudaStream_t snb = h->stream_nb;
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
    cudaError_t st = cudaMemcpyAsync(h->d_ext_idx, h_subset_idx, sizeof(int32_t) * n_subset, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    k_res_gather_subset_pos<<<(n_subset + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_ext_idx, n_subset, n, h->d_ext_buf, h->d_err);
    cudaMemcpyAsync(h_sub_pos_out, h->d_ext_buf, sizeof(double) * 3 * n_subset, cudaMemcpyDeviceToHost, snb);

    cudaMemsetAsync(h->d_env_sub_mask, 0, sizeof(uint8_t) * n, snb);
    k_mark_subset_mask<<<(n_subset + 255) / 256, 256, 0, snb>>>(h->d_ext_idx, n_subset, n, h->d_env_sub_mask);

    int ab = (n + 255) / 256;
    double rc2 = use_cut ? (env_cutoff_nm * env_cutoff_nm) : 0.0;

    cudaMemsetAsync(h->d_env_count, 0, sizeof(int), snb);
    k_gather_env_atoms<<<ab, 256, 0, snb>>>(
        h->d_pos, h->d_q, h->d_ext_buf, h->d_env_sub_mask, n, n_subset,
        h->cell, rc2, use_cut, h->env_cap,
        h->d_env_count, h->d_env_idx, h->d_env_pos, h->d_env_q
    );
    cudaMemcpyAsync(h->h_pinned_env_count, h->d_env_count, sizeof(int), cudaMemcpyDeviceToHost, snb);
    uint32_t err0 = 0;
    cudaMemcpyAsync(&err0, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
    st = cudaStreamSynchronize(snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    if (err0 != 0) return 4;

    int n_env = *h->h_pinned_env_count;
    if (n_env > h->env_cap) {
        if (h->d_env_idx) { cudaFree(h->d_env_idx); h->d_env_idx = nullptr; }
        if (h->d_env_pos) { cudaFree(h->d_env_pos); h->d_env_pos = nullptr; }
        if (h->d_env_q) { cudaFree(h->d_env_q); h->d_env_q = nullptr; }
        h->env_cap = 0;
        int new_cap = std::min(n, n_env);
        cudaError_t s1 = cudaMalloc(&h->d_env_idx, sizeof(int32_t) * new_cap);
        if (s1 != cudaSuccess) return static_cast<int>(s1);
        cudaError_t s2 = cudaMalloc(&h->d_env_pos, sizeof(double) * 3 * new_cap);
        if (s2 != cudaSuccess) { cudaFree(h->d_env_idx); h->d_env_idx = nullptr; return static_cast<int>(s2); }
        cudaError_t s3 = cudaMalloc(&h->d_env_q, sizeof(double) * new_cap);
        if (s3 != cudaSuccess) {
            cudaFree(h->d_env_idx); cudaFree(h->d_env_pos);
            h->d_env_idx = nullptr; h->d_env_pos = nullptr;
            return static_cast<int>(s3);
        }
        h->env_cap = new_cap;
        cudaMemsetAsync(h->d_env_count, 0, sizeof(int), snb);
        k_gather_env_atoms<<<ab, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_ext_buf, h->d_env_sub_mask, n, n_subset,
            h->cell, rc2, use_cut, h->env_cap,
            h->d_env_count, h->d_env_idx, h->d_env_pos, h->d_env_q
        );
        cudaMemcpyAsync(h->h_pinned_env_count, h->d_env_count, sizeof(int), cudaMemcpyDeviceToHost, snb);
        st = cudaStreamSynchronize(snb);
        if (st != cudaSuccess) return static_cast<int>(st);
        n_env = *h->h_pinned_env_count;
    }

    *h_n_env_out = n_env;
    if (h_cell6_out) {
        h_cell6_out[0] = h->cell.ax; h_cell6_out[1] = h->cell.by; h_cell6_out[2] = h->cell.cz;
        h_cell6_out[3] = h->cell.bx; h_cell6_out[4] = h->cell.cx; h_cell6_out[5] = h->cell.cy;
    }
    if (n_env > 0 && n_env <= out_cap && h_env_idx_out && h_env_pos_out && h_env_q_out) {
        cudaMemcpyAsync(h_env_idx_out, h->d_env_idx, sizeof(int32_t) * n_env, cudaMemcpyDeviceToHost, snb);
        cudaMemcpyAsync(h_env_pos_out, h->d_env_pos, sizeof(double) * 3 * n_env, cudaMemcpyDeviceToHost, snb);
        cudaMemcpyAsync(h_env_q_out, h->d_env_q, sizeof(double) * n_env, cudaMemcpyDeviceToHost, snb);
        st = cudaStreamSynchronize(snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    return 0;
}

int dynamol_cuda_resident_read_gathered_env(
    void* ptr,
    int n_env,
    int32_t* h_env_idx_out,
    double* h_env_pos_out,
    double* h_env_q_out
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || n_env < 0 || n_env > h->env_cap) return 1;
    if (n_env == 0) return 0;
    if (!h_env_idx_out || !h_env_pos_out || !h_env_q_out) return 1;
    cudaStream_t snb = h->stream_nb;
    cudaError_t st = cudaMemcpyAsync(h_env_idx_out, h->d_env_idx, sizeof(int32_t) * n_env, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h_env_pos_out, h->d_env_pos, sizeof(double) * 3 * n_env, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h_env_q_out, h->d_env_q, sizeof(double) * n_env, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    return static_cast<int>(cudaStreamSynchronize(snb));
}

int dynamol_cuda_resident_add_subset_forces(
    void* ptr, const int32_t* h_subset_idx, int n_subset,
    const double* h_forces_in, const double* h_vir6_in
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (n_subset <= 0 || !h_subset_idx || !h_forces_in) return 0;
    if (n_subset > h->ext_cap) {
        if (h->d_ext_idx) { cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; }
        if (h->d_ext_buf) { cudaFree(h->d_ext_buf); h->d_ext_buf = nullptr; }
        h->ext_cap = 0;
        int cap = std::max(n_subset, 64);
        cudaError_t st1 = cudaMalloc(&h->d_ext_idx, sizeof(int32_t) * cap);
        if (st1 != cudaSuccess) { h->d_ext_idx = nullptr; return static_cast<int>(st1); }
        cudaError_t st2 = cudaMalloc(&h->d_ext_buf, sizeof(double) * (4 * cap + 6));
        if (st2 != cudaSuccess) {
            cudaFree(h->d_ext_idx); h->d_ext_idx = nullptr; h->d_ext_buf = nullptr;
            return static_cast<int>(st2);
        }
        h->ext_cap = cap;
    }
    cudaStream_t snb = h->stream_nb;
    cudaError_t st = cudaMemcpyAsync(h->d_ext_idx, h_subset_idx, sizeof(int32_t) * n_subset, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h->d_ext_buf, h_forces_in, sizeof(double) * 3 * n_subset, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    double* d_vir_tmp = nullptr;
    if (h_vir6_in) {
        d_vir_tmp = h->d_ext_buf + 3 * n_subset;
        st = cudaMemcpyAsync(d_vir_tmp, h_vir6_in, sizeof(double) * 6, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (h->fast_mode) {
        k_res_add_subset_forces_f32<<<(n_subset + 255) / 256, 256, 0, snb>>>(
            h->d_ext_idx, n_subset, h->n_atoms, h->d_ext_buf, h->d_forces_f32, d_vir_tmp, &h->d_energies[kVirOff], h->d_err);
    } else {
        k_res_add_subset_forces_f64<<<(n_subset + 255) / 256, 256, 0, snb>>>(
            h->d_ext_idx, n_subset, h->n_atoms, h->d_ext_buf, h->d_forces, d_vir_tmp, &h->d_energies[kVirOff], h->d_err);
    }
    st = cudaStreamSynchronize(snb);
    return static_cast<int>(st);
}

int dynamol_cuda_resident_integrate_f64(
    void* ptr, double dt, double v_scale, double mu_xy, double mu_z,
    double* h_ke_out, double* h_virial6_out, double* h_ke_diag3_out, uint32_t* h_err_out
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    double* d_vir6 = &h->d_energies[kVirOff];
    cudaStream_t snb = h->stream_nb;
    if (h->fast_mode) {
        if (h->n_vsites > 0) {
            k_res_vsite_redistribute_f32<true, true><<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(
                h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces_f32, nullptr, d_vir6, h->d_err);
        }
        k_res_leapfrog_unconstr_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_forces_f32, nullptr, h->d_inv_m, n, dt);
        if (h->n_lincs_stars > 0) {
            int sb = (h->n_lincs_stars + 255) / 256;
            k_res_lincs_star<true, true, false><<<sb, 256, 0, snb>>>(
                h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, h->d_lincs_stars, h->n_lincs_stars, h->cell, dt, d_vir6, h->d_err, nullptr);
        }
        if (h->lincs_csr_rem.nc > 0) {
            launch_lincs_csr<true>(h->d_pos, h->d_old_pos, h->d_inv_m, h->lincs_csr_rem, h->cell, dt, d_vir6, h->d_err, h->d_lincs_more, h->h_pinned_lincs_more, h->lincs_order, h->lincs_iter, snb);
        }
        if (h->n_settles > 0) {
            int sb = (h->n_settles + 255) / 256;
            k_res_settle<true><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_inv_m, h->d_settles, h->n_settles, h->cell, dt, d_vir6, h->d_err);
        }
        if (h->n_vsites > 0) {
            k_res_construct_vsites<<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_err);
        }
        const double* vel_old_pos = (h->n_lincs_stars > 0 || h->lincs_csr_rem.nc > 0 || h->n_settles > 0) ? h->d_old_pos : nullptr;
        if (h->remove_com_mode > 0) {
            k_res_finalize_vel_ke_t<false><<<ab, 256, 0, snb>>>(h->d_pos, vel_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff], nullptr);
            cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
            k_res_com_accum<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p);
            k_res_com_sub_ke<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p, h->remove_com_mode, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
        } else {
            k_res_finalize_vel_ke_t<true><<<ab, 256, 0, snb>>>(h->d_pos, vel_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff], nullptr);
        }
        if (mu_xy != 1.0 || mu_z != 1.0) {
            k_res_scale_box<<<ab, 256, 0, snb>>>(h->d_pos, n, mu_xy, mu_z);
            k_res_apply_baro_ref_f32<<<ab, 256, 0, snb>>>(h->d_nblist_ref_pos, n, mu_xy, mu_xy, mu_z, 0.0, 0.0, 0.0);
            h->cell.ax *= mu_xy;
            h->cell.by *= mu_xy;
            h->cell.cz *= mu_z;
            h->cell.bx *= mu_xy;
            h->cell.cx *= mu_xy;
            h->cell.cy *= mu_xy;
            if (h->n_vsites > 0) {
                k_res_construct_vsites<<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_err);
            }
            h->nb_min_scale *= std::min(mu_xy, mu_z);
            if (std::fabs(mu_xy - 1.0) > 1e-3 || std::fabs(mu_z - 1.0) > 1e-3) {
                h->nblist_dirty = 1;
            }
        }
        h->step_counter++;
        h->steps_since_rebuild++;
        if (h->steps_since_rebuild < h->nstlist && !h->nblist_dirty) {
            double eff_skin = h->nb_min_scale * h->nb_build_rlist - h->rc;
            if (eff_skin <= 0.0) {
                h->nblist_dirty = 1;
            } else {
                float half_skin = 0.5f * static_cast<float>(eff_skin);
                k_check_disp_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_nblist_ref_pos, n, half_skin * half_skin, h->d_nblist_flag);
            }
        }
    } else {
        if (h->n_vsites > 0) {
            k_res_vsite_redistribute_f64<true><<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces, d_vir6, h->d_err);
        }
        k_res_leapfrog_unconstr<<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_forces, h->d_inv_m, n, dt);
        if (h->lincs_csr_f64.nc > 0) {
            launch_lincs_csr<true>(h->d_pos, h->d_old_pos, h->d_inv_m, h->lincs_csr_f64, h->cell, dt, d_vir6, h->d_err, h->d_lincs_more, h->h_pinned_lincs_more, h->lincs_order, h->lincs_iter, snb);
        }
        if (h->n_settles > 0) {
            int sb = (h->n_settles + 255) / 256;
            k_res_settle<true><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_inv_m, h->d_settles, h->n_settles, h->cell, dt, d_vir6, h->d_err);
        }
        if (h->n_vsites > 0) {
            k_res_construct_vsites<<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_err);
        }
        const double* vel_old_pos = (h->lincs_csr_f64.nc > 0 || h->n_settles > 0) ? h->d_old_pos : nullptr;
        if (h->remove_com_mode > 0) {
            k_res_finalize_vel_ke_t<false><<<ab, 256, 0, snb>>>(h->d_pos, vel_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
            cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
            k_res_com_accum<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p);
            k_res_com_sub_ke<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p, h->remove_com_mode, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
        } else {
            k_res_finalize_vel_ke<<<ab, 256, 0, snb>>>(h->d_pos, vel_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
        }
        if (mu_xy != 1.0 || mu_z != 1.0) {
            k_res_scale_box<<<ab, 256, 0, snb>>>(h->d_pos, n, mu_xy, mu_z);
            h->cell.ax *= mu_xy;
            h->cell.by *= mu_xy;
            h->cell.cz *= mu_z;
            h->cell.bx *= mu_xy;
            h->cell.cx *= mu_xy;
            h->cell.cy *= mu_xy;
            if (h->n_vsites > 0) {
                k_res_construct_vsites<<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_err);
            }
        }
        h->step_counter++;
    }
    if (h_ke_out || h_virial6_out || h_ke_diag3_out) {
        cudaMemcpyAsync(h->h_pinned_energies, h->d_energies, sizeof(double) * kNumEnergySlots, cudaMemcpyDeviceToHost, snb);
    }
    if (h_err_out) {
        cudaMemcpyAsync(h->h_pinned_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
    }
    cudaError_t st = cudaStreamSynchronize(snb);
    if (h_ke_out || h_virial6_out || h_ke_diag3_out) {
        const double* tmp = h->h_pinned_energies;
        if (h_ke_out) *h_ke_out = tmp[11];
        if (h_virial6_out) {
            for (int k = 0; k < 6; ++k) h_virial6_out[k] = tmp[kVirOff + k];
        }
        if (h_ke_diag3_out) {
            for (int k = 0; k < 6; ++k) h_ke_diag3_out[k] = tmp[kKeDiagOff + k];
        }
    }
    if (h_err_out) {
        *h_err_out = *h->h_pinned_err;
    }
    return static_cast<int>(st);
}

int dynamol_cuda_resident_get_forces(void* ptr, double* h_forces_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    cudaStream_t snb = h->stream_nb;
    if (h->fast_mode) {
        std::vector<float> tmp(static_cast<size_t>(3) * h->n_atoms);
        cudaError_t st = cudaMemcpyAsync(tmp.data(), h->d_forces_f32, sizeof(float) * 3 * h->n_atoms, cudaMemcpyDeviceToHost, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
        st = cudaStreamSynchronize(snb);
        if (st != cudaSuccess) return static_cast<int>(st);
        for (size_t k = 0; k < tmp.size(); ++k) h_forces_out[k] = static_cast<double>(tmp[k]);
        return 0;
    }
    cudaError_t st = cudaMemcpyAsync(h_forces_out, h->d_forces, sizeof(double) * 3 * h->n_atoms, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    return static_cast<int>(cudaStreamSynchronize(snb));
}

int dynamol_cuda_resident_get_state(void* ptr, double* h_pos_out, double* h_vel_out, double* h_cell_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    cudaStream_t snb = h->stream_nb;
    cudaError_t st = cudaMemcpyAsync(h_pos_out, h->d_pos, sizeof(double) * 3 * h->n_atoms, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h_vel_out, h->d_vel, sizeof(double) * 3 * h->n_atoms, cudaMemcpyDeviceToHost, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaStreamSynchronize(snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    if (h_cell_out) {
        h_cell_out[0] = h->cell.ax;
        h_cell_out[1] = h->cell.by;
        h_cell_out[2] = h->cell.cz;
        h_cell_out[3] = h->cell.bx;
        h_cell_out[4] = h->cell.cx;
        h_cell_out[5] = h->cell.cy;
    }
    return 0;
}

static int launch_vsites_and_sync(ResidentHandle* h, cudaStream_t stream) {
    cudaStream_t strm = stream ? stream : h->stream_nb;
    cudaError_t st = cudaSuccess;
    if (h->n_vsites > 0) {
        cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), strm);
        k_res_construct_vsites<<<(h->n_vsites + 255) / 256, 256, 0, strm>>>(
            h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_err
        );
        uint32_t err0 = 0;
        cudaMemcpyAsync(h->h_pinned_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, strm);
        st = cudaStreamSynchronize(strm);
        if (st != cudaSuccess) return static_cast<int>(st);
        err0 = *h->h_pinned_err;
        if (err0 != 0) return 900 + static_cast<int>(err0);
        return 0;
    }
    st = cudaStreamSynchronize(strm);
    return static_cast<int>(st);
}

int dynamol_cuda_resident_apply_thermo_baro(
    void* ptr, double v_scale, double mu_xy, double mu_z, int scale_vel
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (v_scale == 1.0 && mu_xy == 1.0 && mu_z == 1.0) {
        return 0;
    }
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    double v_scale_xy = scale_vel ? (v_scale / mu_xy) : v_scale;
    double v_scale_z  = scale_vel ? (v_scale / mu_z)  : v_scale;
    if (h->fast_mode) {
        k_res_apply_thermo_baro<<<ab, 256, 0, h->stream_nb>>>(
            h->d_pos, h->d_vel, n, v_scale_xy, v_scale_z, mu_xy, mu_z
        );
        if (mu_xy != 1.0 || mu_z != 1.0) {
            k_res_apply_baro_ref_f32<<<ab, 256, 0, h->stream_nb>>>(
                h->d_nblist_ref_pos, n, mu_xy, mu_xy, mu_z, 0.0, 0.0, 0.0
            );
            h->cell.ax *= mu_xy;
            h->cell.by *= mu_xy;
            h->cell.cz *= mu_z;
            h->cell.bx *= mu_xy;
            h->cell.cx *= mu_xy;
            h->cell.cy *= mu_xy;
            h->nb_min_scale *= std::min(mu_xy, mu_z);
            if (std::fabs(mu_xy - 1.0) > 1e-3 || std::fabs(mu_z - 1.0) > 1e-3) {
                h->nblist_dirty = 1;
            }
            return launch_vsites_and_sync(h, h->stream_nb);
        }
        return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
    } else {
        k_res_apply_thermo_baro<<<ab, 256, 0, h->stream_nb>>>(
            h->d_pos, h->d_vel, n, v_scale_xy, v_scale_z, mu_xy, mu_z
        );
        if (mu_xy != 1.0 || mu_z != 1.0) {
            h->cell.ax *= mu_xy;
            h->cell.by *= mu_xy;
            h->cell.cz *= mu_z;
            h->cell.bx *= mu_xy;
            h->cell.cx *= mu_xy;
            h->cell.cy *= mu_xy;
            if (std::fabs(mu_xy - 1.0) > 1e-3 || std::fabs(mu_z - 1.0) > 1e-3) {
                h->nblist_dirty = 1;
            }
            return launch_vsites_and_sync(h, h->stream_nb);
        }
        return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
    }
}

int dynamol_cuda_resident_apply_thermo_baro_aniso(
    void* ptr, double v_scale, const double* mat6, int scale_vel
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    double m00 = mat6[0], m11 = mat6[1], m22 = mat6[2];
    double m01 = mat6[3], m02 = mat6[4], m12 = mat6[5];
    bool has_box = (m00 != 1.0 || m11 != 1.0 || m22 != 1.0 || m01 != 0.0 || m02 != 0.0 || m12 != 0.0);
    if (v_scale == 1.0 && !has_box) {
        return 0;
    }
    double w00 = v_scale, w11 = v_scale, w22 = v_scale, w01 = 0.0, w02 = 0.0, w12 = 0.0;
    if (scale_vel && has_box) {
        double i00 = 1.0 / m00, i11 = 1.0 / m11, i22 = 1.0 / m22;
        w00 = v_scale * i00;
        w11 = v_scale * i11;
        w22 = v_scale * i22;
        w01 = v_scale * (-m01 * i00 * i11);
        w12 = v_scale * (-m12 * i11 * i22);
        w02 = v_scale * ((m01 * m12 - m02 * m11) * i00 * i11 * i22);
    }
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    auto update_cell = [&]() {
        if (!has_box) return;
        double ax = h->cell.ax, by = h->cell.by, cz = h->cell.cz;
        double bx = h->cell.bx, cx = h->cell.cx, cy = h->cell.cy;
        h->cell.ax = m00 * ax;
        h->cell.by = m11 * by;
        h->cell.cz = m22 * cz;
        h->cell.bx = m00 * bx + m01 * by;
        h->cell.cx = m00 * cx + m01 * cy + m02 * cz;
        h->cell.cy = m11 * cy + m12 * cz;
        // Mirror host Cell::reduced() order (bx, then cy, then cx) and strict > 0.5*diag guard
        bool tilt_shifted = false;
        if (std::fabs(h->cell.bx) > 0.5 * h->cell.ax) {
            double k_bx = std::round(h->cell.bx / h->cell.ax);
            if (k_bx != 0.0) {
                h->cell.bx -= k_bx * h->cell.ax;
                tilt_shifted = true;
            }
        }
        if (std::fabs(h->cell.cy) > 0.5 * h->cell.by) {
            double k_cy = std::round(h->cell.cy / h->cell.by);
            if (k_cy != 0.0) {
                h->cell.cy -= k_cy * h->cell.by;
                h->cell.cx -= k_cy * h->cell.bx;
                tilt_shifted = true;
            }
        }
        if (std::fabs(h->cell.cx) > 0.5 * h->cell.ax) {
            double k_cx = std::round(h->cell.cx / h->cell.ax);
            if (k_cx != 0.0) {
                h->cell.cx -= k_cx * h->cell.ax;
                tilt_shifted = true;
            }
        }
        h->nb_min_scale *= std::min({m00, m11, m22});
        if (tilt_shifted || m01 != 0.0 || m02 != 0.0 || m12 != 0.0
            || std::fabs(m00 - 1.0) > 1e-3 || std::fabs(m11 - 1.0) > 1e-3 || std::fabs(m22 - 1.0) > 1e-3) {
            h->nblist_dirty = 1;
        }
    };
    if (h->fast_mode) {
        k_res_apply_thermo_baro_aniso<<<ab, 256, 0, h->stream_nb>>>(
            h->d_pos, h->d_vel, n, w00, w11, w22, w01, w02, w12, m00, m11, m22, m01, m02, m12
        );
        if (has_box) {
            k_res_apply_baro_ref_f32<<<ab, 256, 0, h->stream_nb>>>(
                h->d_nblist_ref_pos, n, m00, m11, m22, m01, m02, m12
            );
        }
        update_cell();
        if (has_box) {
            return launch_vsites_and_sync(h, h->stream_nb);
        }
        return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
    } else {
        k_res_apply_thermo_baro_aniso<<<ab, 256, 0, h->stream_nb>>>(
            h->d_pos, h->d_vel, n, w00, w11, w22, w01, w02, w12, m00, m11, m22, m01, m02, m12
        );
        update_cell();
        if (has_box) {
            return launch_vsites_and_sync(h, h->stream_nb);
        }
        return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
    }
}

int dynamol_cuda_resident_minimize_step(void* ptr, double step_nm, double max_disp_nm) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    cudaStream_t snb = h->stream_nb;
    double* d_vir6 = &h->d_energies[kVirOff];
    if (h->fast_mode) {
        if (h->n_vsites > 0) {
            k_res_vsite_redistribute_f32<true, true><<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(
                h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces_f32, h->d_forces_spme_f32, d_vir6, h->d_err
            );
        }
        k_res_steep_step<<<ab, 256, 0, snb>>>(
            h->d_pos, h->d_forces, h->d_forces_f32, h->d_inv_m, 1, n, step_nm, max_disp_nm
        );
        h->nblist_dirty = 1;
        h->step_counter++;
        return launch_vsites_and_sync(h, snb);
    } else {
        if (h->n_vsites > 0) {
            k_res_vsite_redistribute_f64<true><<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(
                h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces, d_vir6, h->d_err
            );
        }
        k_res_steep_step<<<ab, 256, 0, snb>>>(
            h->d_pos, h->d_forces, nullptr, h->d_inv_m, 0, n, step_nm, max_disp_nm
        );
        h->nblist_dirty = 1;
        h->step_counter++;
        return launch_vsites_and_sync(h, snb);
    }
}

int dynamol_cuda_resident_set_evap_watch(
    void* ptr, const int32_t* h_mol_ranges_flat, int n_mols, double z_absorb_nm
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    h->n_evap_mols = std::max(0, n_mols);
    h->evap_z_absorb = z_absorb_nm;
    if (h->n_evap_mols <= 0) {
        return 0;
    }
    if (h->n_evap_mols > h->evap_capacity) {
        if (h->d_evap_ranges) {
            cudaFree(h->d_evap_ranges);
            h->d_evap_ranges = nullptr;
            h->evap_capacity = 0;
        }
        cudaError_t st = cudaMalloc(&h->d_evap_ranges, sizeof(int2) * h->n_evap_mols);
        if (st != cudaSuccess) return static_cast<int>(st);
        h->evap_capacity = h->n_evap_mols;
    }
    std::vector<int2> host_r(h->n_evap_mols);
    for (int i = 0; i < h->n_evap_mols; ++i) {
        host_r[i] = make_int2(h_mol_ranges_flat[2 * i], h_mol_ranges_flat[2 * i + 1]);
    }
    cudaError_t st = cudaMemcpyAsync(
        h->d_evap_ranges, host_r.data(), sizeof(int2) * h->n_evap_mols, cudaMemcpyHostToDevice, h->stream_nb
    );
    if (st != cudaSuccess) return static_cast<int>(st);
    return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
}

int dynamol_cuda_resident_probe_evap(void* ptr, int* h_hit_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (h->n_evap_mols <= 0) {
        if (h_hit_out) *h_hit_out = 0;
        return 0;
    }
    cudaStream_t strm = h->stream_nb;
    *h->h_pinned_evap_hit = 0;
    cudaMemsetAsync(h->d_evap_hit, 0, sizeof(int), strm);
    int mb = (h->n_evap_mols + 255) / 256;
    k_probe_evap_z<<<mb, 256, 0, strm>>>(
        h->d_pos, h->d_inv_m, h->d_evap_ranges, h->n_evap_mols, h->evap_z_absorb, h->d_evap_hit
    );
    cudaMemcpyAsync(h->h_pinned_evap_hit, h->d_evap_hit, sizeof(int), cudaMemcpyDeviceToHost, strm);
    cudaError_t st = cudaStreamSynchronize(strm);
    if (h_hit_out) *h_hit_out = *h->h_pinned_evap_hit;
    return static_cast<int>(st);
}

void dynamol_cuda_resident_get_nb_stats(void* ptr, uint64_t* total_out, uint64_t* disp_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (total_out) *total_out = h->nb_total_rebuilds;
    if (disp_out) *disp_out = h->nb_disp_rebuilds;
}

int dynamol_cuda_resident_set_posres(void* ptr, const PosResGpu* h_posres, int n_posres) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    h->n_posres = std::max(0, n_posres);
    if (h->n_posres <= 0) return 0;
    if (h->n_posres > h->posres_capacity) {
        if (h->d_posres) {
            cudaFree(h->d_posres);
            h->d_posres = nullptr;
            h->posres_capacity = 0;
        }
        cudaError_t st = cudaMalloc(&h->d_posres, sizeof(PosResGpu) * h->n_posres);
        if (st != cudaSuccess) return static_cast<int>(st);
        h->posres_capacity = h->n_posres;
    }
    cudaError_t st = cudaMemcpyAsync(
        h->d_posres, h_posres, sizeof(PosResGpu) * h->n_posres, cudaMemcpyHostToDevice, h->stream_nb
    );
    if (st != cudaSuccess) return static_cast<int>(st);
    return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
}

int dynamol_cuda_resident_set_cmaps(
    void* ptr, const CmapGpu* h_cmaps, int n_cmaps, const double* h_coeffs, int n_coeffs_doubles
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    int nc = std::max(0, n_cmaps);
    CmapGpu* new_cmaps = nullptr;
    double* new_coeffs = nullptr;
    if (nc > 0 && n_coeffs_doubles > 0) {
        cudaError_t st = cudaMalloc(&new_cmaps, sizeof(CmapGpu) * nc);
        if (st != cudaSuccess) return static_cast<int>(st);
        st = cudaMalloc(&new_coeffs, sizeof(double) * n_coeffs_doubles);
        if (st != cudaSuccess) { cudaFree(new_cmaps); return static_cast<int>(st); }
        st = cudaMemcpyAsync(new_cmaps, h_cmaps, sizeof(CmapGpu) * nc, cudaMemcpyHostToDevice, h->stream_nb);
        if (st != cudaSuccess) { cudaFree(new_cmaps); cudaFree(new_coeffs); return static_cast<int>(st); }
        st = cudaMemcpyAsync(new_coeffs, h_coeffs, sizeof(double) * n_coeffs_doubles, cudaMemcpyHostToDevice, h->stream_nb);
        if (st != cudaSuccess) { cudaFree(new_cmaps); cudaFree(new_coeffs); return static_cast<int>(st); }
        st = cudaStreamSynchronize(h->stream_nb);
        if (st != cudaSuccess) { cudaFree(new_cmaps); cudaFree(new_coeffs); return static_cast<int>(st); }
    }
    if (h->d_cmaps) cudaFree(h->d_cmaps);
    if (h->d_cmap_coeffs) cudaFree(h->d_cmap_coeffs);
    h->d_cmaps = new_cmaps;
    h->d_cmap_coeffs = new_coeffs;
    h->n_cmaps = (new_cmaps && new_coeffs) ? nc : 0;
    return 0;
}

int dynamol_cuda_resident_set_umbrella(
    void* ptr, const int32_t* h_a, const double* h_wa, int n_a,
    const int32_t* h_b, const double* h_wb, int n_b, double z0, double k_umb
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    int na = std::max(0, n_a);
    int nb = std::max(0, n_b);
    int32_t *new_a = nullptr, *new_b = nullptr;
    double *new_wa = nullptr, *new_wb = nullptr;
    auto cleanup_new = [&]() {
        if (new_a) cudaFree(new_a);
        if (new_wa) cudaFree(new_wa);
        if (new_b) cudaFree(new_b);
        if (new_wb) cudaFree(new_wb);
    };
    if (na > 0) {
        cudaError_t st = cudaMalloc(&new_a, sizeof(int32_t) * na);
        if (st != cudaSuccess) return static_cast<int>(st);
        st = cudaMalloc(&new_wa, sizeof(double) * na);
        if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
        st = cudaMemcpyAsync(new_a, h_a, sizeof(int32_t) * na, cudaMemcpyHostToDevice, h->stream_nb);
        if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
        st = cudaMemcpyAsync(new_wa, h_wa, sizeof(double) * na, cudaMemcpyHostToDevice, h->stream_nb);
        if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
        if (nb > 0) {
            st = cudaMalloc(&new_b, sizeof(int32_t) * nb);
            if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
            st = cudaMalloc(&new_wb, sizeof(double) * nb);
            if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
            st = cudaMemcpyAsync(new_b, h_b, sizeof(int32_t) * nb, cudaMemcpyHostToDevice, h->stream_nb);
            if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
            st = cudaMemcpyAsync(new_wb, h_wb, sizeof(double) * nb, cudaMemcpyHostToDevice, h->stream_nb);
            if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
        }
        st = cudaStreamSynchronize(h->stream_nb);
        if (st != cudaSuccess) { cleanup_new(); return static_cast<int>(st); }
    }
    if (h->d_umb_a) cudaFree(h->d_umb_a);
    if (h->d_umb_wa) cudaFree(h->d_umb_wa);
    if (h->d_umb_b) cudaFree(h->d_umb_b);
    if (h->d_umb_wb) cudaFree(h->d_umb_wb);
    if (h->d_umb_last_cv) cudaFree(h->d_umb_last_cv);
    h->d_umb_a = new_a; h->d_umb_wa = new_wa;
    h->d_umb_b = new_b; h->d_umb_wb = new_wb;
    h->n_umb_a = na; h->n_umb_b = (na > 0) ? nb : 0;
    h->umb_z0 = z0; h->umb_k = k_umb;
    if (na > 0 && !h->d_umb_last_cv) {
        cudaError_t st = cudaMalloc(&h->d_umb_last_cv, sizeof(double));
        if (st != cudaSuccess) return static_cast<int>(st);
        cudaMemsetAsync(h->d_umb_last_cv, 0, sizeof(double), h->stream_nb);
    }
    return 0;
}

int dynamol_cuda_resident_set_umbrella_params(void* ptr, double z0, double k_umb) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h) return 1;
    h->umb_z0 = z0;
    h->umb_k = k_umb;
    return 0;
}

int dynamol_cuda_resident_get_umbrella_cv(void* ptr, double* h_cv_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || !h_cv_out) return 1;
    if (h->n_umb_a <= 0) { *h_cv_out = 0.0; return 0; }
    if (!h->d_umb_last_cv) return 1;
    cudaStream_t strm = h->stream_nb;
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), strm);
    k_res_umbrella_impl<false, double><<<1, 256, 0, strm>>>(
        h->d_pos, h->d_umb_a, h->d_umb_wa, h->n_umb_a,
        h->d_umb_b, h->d_umb_wb, h->n_umb_b,
        h->umb_z0, h->umb_k, h->cell,
        nullptr, nullptr, nullptr, h->d_umb_last_cv, h->d_err, nullptr
    );
    uint32_t cv_err = 0;
    cudaError_t est = cudaMemcpyAsync(&cv_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, strm);
    if (est != cudaSuccess) return static_cast<int>(est);
    cudaError_t cst = cudaMemcpyAsync(h_cv_out, h->d_umb_last_cv, sizeof(double), cudaMemcpyDeviceToHost, strm);
    if (cst != cudaSuccess) return static_cast<int>(cst);
    cudaError_t sst = cudaStreamSynchronize(strm);
    if (sst != cudaSuccess) return static_cast<int>(sst);
    if (cv_err != 0) return 4;
    return 0;
}

int dynamol_cuda_resident_set_metad(
    void* ptr, int cv_kind, int periodic,
    const int32_t* h_atoms4,
    const int32_t* h_a, const double* h_wa, int n_a,
    const int32_t* h_b, const double* h_wb, int n_b,
    const double* h_hills3, int n_hills
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    int na = std::max(0, n_a);
    int nb = std::max(0, n_b);
    int nh = std::max(0, n_hills);
    if (h->d_metad_a) { cudaFree(h->d_metad_a); h->d_metad_a = nullptr; }
    if (h->d_metad_wa) { cudaFree(h->d_metad_wa); h->d_metad_wa = nullptr; }
    if (h->d_metad_b) { cudaFree(h->d_metad_b); h->d_metad_b = nullptr; }
    if (h->d_metad_wb) { cudaFree(h->d_metad_wb); h->d_metad_wb = nullptr; }
    h->n_metad_a = 0; h->n_metad_b = 0;
    if (!h->d_metad_last_cv) {
        cudaError_t st = cudaMalloc(&h->d_metad_last_cv, sizeof(double));
        if (st != cudaSuccess) return static_cast<int>(st);
        cudaMemsetAsync(h->d_metad_last_cv, 0, sizeof(double), h->stream_nb);
    }
    if (na > 0) {
        cudaError_t st = cudaMalloc(&h->d_metad_a, sizeof(int32_t) * na);
        if (st != cudaSuccess) return static_cast<int>(st);
        st = cudaMalloc(&h->d_metad_wa, sizeof(double) * na);
        if (st != cudaSuccess) return static_cast<int>(st);
        cudaMemcpyAsync(h->d_metad_a, h_a, sizeof(int32_t) * na, cudaMemcpyHostToDevice, h->stream_nb);
        cudaMemcpyAsync(h->d_metad_wa, h_wa, sizeof(double) * na, cudaMemcpyHostToDevice, h->stream_nb);
        h->n_metad_a = na;
    }
    if (nb > 0) {
        cudaError_t st = cudaMalloc(&h->d_metad_b, sizeof(int32_t) * nb);
        if (st != cudaSuccess) return static_cast<int>(st);
        st = cudaMalloc(&h->d_metad_wb, sizeof(double) * nb);
        if (st != cudaSuccess) return static_cast<int>(st);
        cudaMemcpyAsync(h->d_metad_b, h_b, sizeof(int32_t) * nb, cudaMemcpyHostToDevice, h->stream_nb);
        cudaMemcpyAsync(h->d_metad_wb, h_wb, sizeof(double) * nb, cudaMemcpyHostToDevice, h->stream_nb);
        h->n_metad_b = nb;
    }
    if (nh > h->metad_hills_cap) {
        if (h->d_metad_hills) cudaFree(h->d_metad_hills);
        int cap = std::max(nh, std::max(1024, h->metad_hills_cap * 2));
        cudaError_t st = cudaMalloc(&h->d_metad_hills, sizeof(double) * 3 * cap);
        if (st != cudaSuccess) { h->d_metad_hills = nullptr; h->metad_hills_cap = 0; return static_cast<int>(st); }
        h->metad_hills_cap = cap;
    }
    if (nh > 0 && h_hills3) {
        cudaMemcpyAsync(h->d_metad_hills, h_hills3, sizeof(double) * 3 * nh, cudaMemcpyHostToDevice, h->stream_nb);
    }
    h->n_metad_hills = nh;
    h->metad_cv_kind = cv_kind;
    h->metad_periodic = periodic;
    for (int k = 0; k < 4; ++k) h->metad_atoms[k] = h_atoms4 ? h_atoms4[k] : 0;
    return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
}

int dynamol_cuda_resident_set_metad_hills(void* ptr, const double* h_hills3, int n_hills) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    int nh = std::max(0, n_hills);
    if (nh > h->metad_hills_cap) {
        if (h->d_metad_hills) cudaFree(h->d_metad_hills);
        int cap = std::max(nh, std::max(1024, h->metad_hills_cap * 2));
        cudaError_t st = cudaMalloc(&h->d_metad_hills, sizeof(double) * 3 * cap);
        if (st != cudaSuccess) { h->d_metad_hills = nullptr; h->metad_hills_cap = 0; return static_cast<int>(st); }
        h->metad_hills_cap = cap;
    }
    if (nh > 0 && h_hills3) {
        cudaMemcpyAsync(h->d_metad_hills, h_hills3, sizeof(double) * 3 * nh, cudaMemcpyHostToDevice, h->stream_nb);
        cudaError_t sst = cudaStreamSynchronize(h->stream_nb);
        if (sst != cudaSuccess) return static_cast<int>(sst);
    }
    h->n_metad_hills = nh;
    return 0;
}

int dynamol_cuda_resident_get_metad_cv(void* ptr, double* h_cv_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h->d_metad_last_cv || !h_cv_out) return 0;
    cudaStream_t strm = h->stream_nb;
    if (h->metad_cv_kind > 0) {
        cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), strm);
        // Re-evaluate CV on the current (post-integration) d_pos so CUDA hill deposition
        // timing matches CPU exactly (n_hills = 0 => CV-only, zero force/energy mutation).
        k_res_metad_impl<false, double><<<1, 256, 0, strm>>>(
            h->d_pos, h->metad_cv_kind, h->metad_periodic,
            h->metad_atoms[0], h->metad_atoms[1], h->metad_atoms[2], h->metad_atoms[3],
            h->d_metad_a, h->d_metad_wa, h->n_metad_a,
            h->d_metad_b, h->d_metad_wb, h->n_metad_b,
            nullptr, 0, h->cell,
            nullptr, nullptr, nullptr, h->d_metad_last_cv, h->d_err);
        uint32_t cv_err = 0;
        cudaError_t est = cudaMemcpyAsync(&cv_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, strm);
        if (est != cudaSuccess) return static_cast<int>(est);
        cudaError_t cst = cudaMemcpyAsync(h_cv_out, h->d_metad_last_cv, sizeof(double), cudaMemcpyDeviceToHost, strm);
        if (cst != cudaSuccess) return static_cast<int>(cst);
        cudaError_t sst = cudaStreamSynchronize(strm);
        if (sst != cudaSuccess) return static_cast<int>(sst);
        if (cv_err != 0) return 4;
        return 0;
    }
    cudaError_t st = cudaMemcpyAsync(h_cv_out, h->d_metad_last_cv, sizeof(double), cudaMemcpyDeviceToHost, strm);
    if (st != cudaSuccess) return static_cast<int>(st);
    return static_cast<int>(cudaStreamSynchronize(strm));
}

int dynamol_cuda_resident_set_metad2d(
    void* ptr,
    int cv_kind0, int periodic0, const int32_t* h_atoms0_4,
    const int32_t* h_a0, const double* h_wa0, int n_a0,
    const int32_t* h_b0, const double* h_wb0, int n_b0,
    int cv_kind1, int periodic1, const int32_t* h_atoms1_4,
    const int32_t* h_a1, const double* h_wa1, int n_a1,
    const int32_t* h_b1, const double* h_wb1, int n_b1,
    const double* h_hills5, int n_hills
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    const int32_t* ha[2] = {h_a0, h_a1};
    const double* hwa[2] = {h_wa0, h_wa1};
    int na[2] = {std::max(0, n_a0), std::max(0, n_a1)};
    const int32_t* hb[2] = {h_b0, h_b1};
    const double* hwb[2] = {h_wb0, h_wb1};
    int nb[2] = {std::max(0, n_b0), std::max(0, n_b1)};
    const int32_t* hatoms[2] = {h_atoms0_4, h_atoms1_4};
    int ck[2] = {cv_kind0, cv_kind1};
    int per[2] = {periodic0, periodic1};

    if (!h->d_metad2d_last_cv) {
        cudaError_t st = cudaMalloc(&h->d_metad2d_last_cv, sizeof(double) * 2);
        if (st != cudaSuccess) return static_cast<int>(st);
        cudaMemsetAsync(h->d_metad2d_last_cv, 0, sizeof(double) * 2, h->stream_nb);
    }
    for (int d = 0; d < 2; ++d) {
        if (h->d_metad2d_a[d]) { cudaFree(h->d_metad2d_a[d]); h->d_metad2d_a[d] = nullptr; }
        if (h->d_metad2d_wa[d]) { cudaFree(h->d_metad2d_wa[d]); h->d_metad2d_wa[d] = nullptr; }
        if (h->d_metad2d_b[d]) { cudaFree(h->d_metad2d_b[d]); h->d_metad2d_b[d] = nullptr; }
        if (h->d_metad2d_wb[d]) { cudaFree(h->d_metad2d_wb[d]); h->d_metad2d_wb[d] = nullptr; }
        h->n_metad2d_a[d] = 0; h->n_metad2d_b[d] = 0;
        if (na[d] > 0) {
            cudaError_t st = cudaMalloc(&h->d_metad2d_a[d], sizeof(int32_t) * na[d]);
            if (st != cudaSuccess) return static_cast<int>(st);
            st = cudaMalloc(&h->d_metad2d_wa[d], sizeof(double) * na[d]);
            if (st != cudaSuccess) return static_cast<int>(st);
            cudaMemcpyAsync(h->d_metad2d_a[d], ha[d], sizeof(int32_t) * na[d], cudaMemcpyHostToDevice, h->stream_nb);
            cudaMemcpyAsync(h->d_metad2d_wa[d], hwa[d], sizeof(double) * na[d], cudaMemcpyHostToDevice, h->stream_nb);
            h->n_metad2d_a[d] = na[d];
        }
        if (nb[d] > 0) {
            cudaError_t st = cudaMalloc(&h->d_metad2d_b[d], sizeof(int32_t) * nb[d]);
            if (st != cudaSuccess) return static_cast<int>(st);
            st = cudaMalloc(&h->d_metad2d_wb[d], sizeof(double) * nb[d]);
            if (st != cudaSuccess) return static_cast<int>(st);
            cudaMemcpyAsync(h->d_metad2d_b[d], hb[d], sizeof(int32_t) * nb[d], cudaMemcpyHostToDevice, h->stream_nb);
            cudaMemcpyAsync(h->d_metad2d_wb[d], hwb[d], sizeof(double) * nb[d], cudaMemcpyHostToDevice, h->stream_nb);
            h->n_metad2d_b[d] = nb[d];
        }
        h->metad2d_cv_kind[d] = ck[d];
        h->metad2d_periodic[d] = per[d];
        for (int k = 0; k < 4; ++k) h->metad2d_atoms[d][k] = hatoms[d] ? hatoms[d][k] : 0;
    }
    int nh = std::max(0, n_hills);
    if (nh > h->metad2d_hills_cap) {
        if (h->d_metad2d_hills) cudaFree(h->d_metad2d_hills);
        int cap = std::max(nh, std::max(1024, h->metad2d_hills_cap * 2));
        cudaError_t st = cudaMalloc(&h->d_metad2d_hills, sizeof(double) * 5 * cap);
        if (st != cudaSuccess) { h->d_metad2d_hills = nullptr; h->metad2d_hills_cap = 0; return static_cast<int>(st); }
        h->metad2d_hills_cap = cap;
    }
    if (nh > 0 && h_hills5) {
        cudaMemcpyAsync(h->d_metad2d_hills, h_hills5, sizeof(double) * 5 * nh, cudaMemcpyHostToDevice, h->stream_nb);
    }
    h->n_metad2d_hills = nh;
    return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
}

int dynamol_cuda_resident_set_metad2d_hills(void* ptr, const double* h_hills5, int n_hills) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    int nh = std::max(0, n_hills);
    if (nh > h->metad2d_hills_cap) {
        if (h->d_metad2d_hills) cudaFree(h->d_metad2d_hills);
        int cap = std::max(nh, std::max(1024, h->metad2d_hills_cap * 2));
        cudaError_t st = cudaMalloc(&h->d_metad2d_hills, sizeof(double) * 5 * cap);
        if (st != cudaSuccess) { h->d_metad2d_hills = nullptr; h->metad2d_hills_cap = 0; return static_cast<int>(st); }
        h->metad2d_hills_cap = cap;
    }
    if (nh > 0 && h_hills5) {
        cudaMemcpyAsync(h->d_metad2d_hills, h_hills5, sizeof(double) * 5 * nh, cudaMemcpyHostToDevice, h->stream_nb);
        cudaError_t sst = cudaStreamSynchronize(h->stream_nb);
        if (sst != cudaSuccess) return static_cast<int>(sst);
    }
    h->n_metad2d_hills = nh;
    return 0;
}

int dynamol_cuda_resident_get_metad2d_cv(void* ptr, double* h_cv2_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h->d_metad2d_last_cv || !h_cv2_out) return 0;
    cudaStream_t strm = h->stream_nb;
    if (h->metad2d_cv_kind[0] > 0 && h->metad2d_cv_kind[1] > 0) {
        cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), strm);
        k_res_metad2d_impl<false, double><<<1, 256, 0, strm>>>(
            h->d_pos,
            h->metad2d_cv_kind[0], h->metad2d_periodic[0], h->metad2d_atoms[0][0], h->metad2d_atoms[0][1], h->metad2d_atoms[0][2], h->metad2d_atoms[0][3],
            h->d_metad2d_a[0], h->d_metad2d_wa[0], h->n_metad2d_a[0], h->d_metad2d_b[0], h->d_metad2d_wb[0], h->n_metad2d_b[0],
            h->metad2d_cv_kind[1], h->metad2d_periodic[1], h->metad2d_atoms[1][0], h->metad2d_atoms[1][1], h->metad2d_atoms[1][2], h->metad2d_atoms[1][3],
            h->d_metad2d_a[1], h->d_metad2d_wa[1], h->n_metad2d_a[1], h->d_metad2d_b[1], h->d_metad2d_wb[1], h->n_metad2d_b[1],
            nullptr, 0, h->cell, nullptr, nullptr, nullptr, h->d_metad2d_last_cv, h->d_err);
        uint32_t cv_err = 0;
        cudaError_t est = cudaMemcpyAsync(&cv_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, strm);
        if (est != cudaSuccess) return static_cast<int>(est);
        cudaError_t cst = cudaMemcpyAsync(h_cv2_out, h->d_metad2d_last_cv, sizeof(double) * 2, cudaMemcpyDeviceToHost, strm);
        if (cst != cudaSuccess) return static_cast<int>(cst);
        cudaError_t sst = cudaStreamSynchronize(strm);
        if (sst != cudaSuccess) return static_cast<int>(sst);
        if (cv_err != 0) return 4;
        return 0;
    }
    cudaError_t st = cudaMemcpyAsync(h_cv2_out, h->d_metad2d_last_cv, sizeof(double) * 2, cudaMemcpyDeviceToHost, strm);
    if (st != cudaSuccess) return static_cast<int>(st);
    return static_cast<int>(cudaStreamSynchronize(strm));
}

int dynamol_cuda_resident_set_alchemical(
    void* ptr, const uint8_t* h_mask, const double* h_q_orig, int n_atoms,
    double lambda_vdw, double lambda_coul, double sc_alpha, int sc_power, double sc_sigma,
    int sc_coul, int couple_intramol
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    clear_graph_cache(h);
    if (n_atoms != h->n_atoms) return 1;
    if (h->fast_mode && !h->d_pos_b_f32) {
        cudaError_t st = cudaMalloc(&h->d_pos_b_f32, sizeof(float4) * n_atoms);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    std::vector<double> q_b(n_atoms);
    double q2_a = 0.0, q2_b = 0.0, q_tot_b = 0.0;
    for (int i = 0; i < n_atoms; ++i) {
        double qa = h_q_orig[i];
        double qb = h_mask[i] ? 0.0 : qa;
        q_b[i] = qb;
        q2_a += qa * qa;
        q2_b += qb * qb;
        q_tot_b += qb;
    }
    if (h->enable_3dc && (!std::isfinite(q_tot_b) || std::fabs(q_tot_b) > 1e-4)) {
        return 3;
    }
    if (!h->d_alc_mask) {
        cudaError_t st = cudaMalloc(&h->d_alc_mask, sizeof(uint8_t) * n_atoms);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (!h->d_q_orig) {
        cudaError_t st = cudaMalloc(&h->d_q_orig, sizeof(double) * n_atoms);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    cudaStream_t snb = h->stream_nb;
    cudaMemcpyAsync(h->d_alc_mask, h_mask, sizeof(uint8_t) * n_atoms, cudaMemcpyHostToDevice, snb);
    cudaMemcpyAsync(h->d_q_orig, h_q_orig, sizeof(double) * n_atoms, cudaMemcpyHostToDevice, snb);
    cudaError_t st_q = cudaMemcpyAsync(h->d_q, q_b.data(), sizeof(double) * n_atoms, cudaMemcpyHostToDevice, snb);
    if (st_q != cudaSuccess) return static_cast<int>(st_q);
    st_q = cudaStreamSynchronize(snb);
    if (st_q != cudaSuccess) return static_cast<int>(st_q);
    double self_fac = (h->beta > 0.0) ? (-kFElec * h->beta / sqrt(kPi)) : 0.0;
    double e_self_a = self_fac * q2_a;
    double e_self_b = self_fac * q2_b;
    h->e_self = (1.0 - lambda_coul) * e_self_a + lambda_coul * e_self_b;
    h->alc_dhdl_self = e_self_b - e_self_a;
    h->alc_lambda_vdw = lambda_vdw;
    h->alc_lambda_coul = lambda_coul;
    h->alc_sc_alpha = sc_alpha;
    h->alc_sc_power = sc_power;
    h->alc_sc_sigma = sc_sigma;
    h->alc_sc_coul = sc_coul;
    h->alc_couple_intramol = couple_intramol;
    h->alchemical_active = 1;
    return 0;
}

static void cleanup_io_handles(ResidentHandle* h) {
    if (h->stream_io) {
        cudaStreamSynchronize(h->stream_io);
        cudaStreamDestroy(h->stream_io);
        h->stream_io = nullptr;
    }
    if (h->ev_step_ready) {
        cudaEventDestroy(h->ev_step_ready);
        h->ev_step_ready = nullptr;
    }
    for (int k = 0; k < 2; ++k) {
        if (h->ev_io_done[k]) {
            cudaEventDestroy(h->ev_io_done[k]);
            h->ev_io_done[k] = nullptr;
        }
        if (h->h_pinned_pos[k]) {
            cudaFreeHost(h->h_pinned_pos[k]);
            h->h_pinned_pos[k] = nullptr;
        }
        if (h->d_pos_stage[k]) {
            cudaFree(h->d_pos_stage[k]);
            h->d_pos_stage[k] = nullptr;
        }
    }
    h->io_prepared = 0;
}

int dynamol_cuda_resident_prepare_io(void* ptr) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (h->io_prepared) return 0;
    size_t pos_bytes = sizeof(double) * 3 * static_cast<size_t>(h->n_atoms);
    cudaError_t st = cudaSuccess;
    for (int k = 0; k < 2; ++k) {
        st = cudaMalloc(&h->d_pos_stage[k], pos_bytes);
        if (st != cudaSuccess) { cleanup_io_handles(h); return static_cast<int>(st); }
        st = cudaHostAlloc(&h->h_pinned_pos[k], pos_bytes, cudaHostAllocDefault);
        if (st != cudaSuccess) { cleanup_io_handles(h); return static_cast<int>(st); }
        st = cudaEventCreateWithFlags(&h->ev_io_done[k], cudaEventDisableTiming);
        if (st != cudaSuccess) { cleanup_io_handles(h); return static_cast<int>(st); }
        h->io_cell_snap[k] = h->cell;
    }
    st = cudaEventCreateWithFlags(&h->ev_step_ready, cudaEventDisableTiming);
    if (st != cudaSuccess) { cleanup_io_handles(h); return static_cast<int>(st); }
    st = cudaStreamCreateWithFlags(&h->stream_io, cudaStreamNonBlocking);
    if (st != cudaSuccess) { cleanup_io_handles(h); return static_cast<int>(st); }
    h->io_prepared = 1;
    return 0;
}

int dynamol_cuda_resident_queue_pos_copy(void* ptr, int slot) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h->io_prepared) {
        int prep = dynamol_cuda_resident_prepare_io(ptr);
        if (prep != 0) return prep;
    }
    int s = slot & 1;
    size_t pos_bytes = sizeof(double) * 3 * static_cast<size_t>(h->n_atoms);
    cudaStream_t comp = h->stream_nb;
    cudaError_t st = cudaStreamWaitEvent(comp, h->ev_io_done[s], 0);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h->d_pos_stage[s], h->d_pos, pos_bytes, cudaMemcpyDeviceToDevice, comp);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaEventRecord(h->ev_step_ready, comp);
    if (st != cudaSuccess) return static_cast<int>(st);
    h->io_cell_snap[s] = h->cell;
    st = cudaStreamWaitEvent(h->stream_io, h->ev_step_ready, 0);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h->h_pinned_pos[s], h->d_pos_stage[s], pos_bytes, cudaMemcpyDeviceToHost, h->stream_io);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaEventRecord(h->ev_io_done[s], h->stream_io);
    return static_cast<int>(st);
}

int dynamol_cuda_resident_collect_pos_copy(void* ptr, int slot, double* h_pos_out, double* h_cell_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h->io_prepared) return 1;
    int s = slot & 1;
    cudaError_t st = cudaEventSynchronize(h->ev_io_done[s]);
    if (st != cudaSuccess) return static_cast<int>(st);
    std::memcpy(h_pos_out, h->h_pinned_pos[s], sizeof(double) * 3 * static_cast<size_t>(h->n_atoms));
    if (h_cell_out) {
        h_cell_out[0] = h->io_cell_snap[s].ax;
        h_cell_out[1] = h->io_cell_snap[s].by;
        h_cell_out[2] = h->io_cell_snap[s].cz;
        h_cell_out[3] = h->io_cell_snap[s].bx;
        h_cell_out[4] = h->io_cell_snap[s].cx;
        h_cell_out[5] = h->io_cell_snap[s].cy;
    }
    return 0;
}

static void free_rest2_slot(Rest2StateSlot& s) {
    if (s.d_q) cudaFree(s.d_q);
    if (s.d_pair_c6) cudaFree(s.d_pair_c6);
    if (s.d_pair_c12) cudaFree(s.d_pair_c12);
    if (s.d_lj_table) cudaFree(s.d_lj_table);
    if (s.d_lj_fsw_table) cudaFree(s.d_lj_fsw_table);
    if (s.d_bonds) cudaFree(s.d_bonds);
    if (s.d_angles) cudaFree(s.d_angles);
    if (s.d_ub_angles) cudaFree(s.d_ub_angles);
    if (s.d_dihs) cudaFree(s.d_dihs);
    if (s.d_rb_dihs) cudaFree(s.d_rb_dihs);
    if (s.d_harm_imps) cudaFree(s.d_harm_imps);
    if (s.d_pairs) cudaFree(s.d_pairs);
    s = Rest2StateSlot{};
}

int dynamol_cuda_resident_set_pair_matrix(void* ptr, const double* h_pair_c6, const double* h_pair_c12) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || !h_pair_c6 || !h_pair_c12) return 1;
    clear_graph_cache(h);
    h->d_q = h->orig_d_q;
    h->d_pair_c6 = h->orig_d_pair_c6;
    h->d_pair_c12 = h->orig_d_pair_c12;
    h->d_lj_table = h->orig_d_lj_table;
    h->d_lj_fsw_table = h->orig_d_lj_fsw_table;
    h->d_bonds = h->orig_d_bonds;
    h->d_angles = h->orig_d_angles;
    h->d_ub_angles = h->orig_d_ub_angles;
    h->d_dihs = h->orig_d_dihs;
    h->d_rb_dihs = h->orig_d_rb_dihs;
    h->d_harm_imps = h->orig_d_harm_imps;
    h->d_pairs = h->orig_d_pairs;
    h->active_state_id = 0;
    for (auto& slot : h->rest2_states) {
        free_rest2_slot(slot);
    }
    h->rest2_states.clear();
    h->alchemical_states.clear();
    size_t count = static_cast<size_t>(h->n_types) * h->n_types;
    cudaStream_t snb = h->stream_nb;
    cudaError_t st = cudaMemcpyAsync(h->d_pair_c6, h_pair_c6, sizeof(double) * count, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpyAsync(h->d_pair_c12, h_pair_c12, sizeof(double) * count, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    if (h->fast_mode) {
        std::vector<float4> lj_tbl(count);
        std::vector<float2> lj_fsw_tbl(count);
        double rc = h->rc;
        double rc3 = rc * rc * rc;
        double rc6 = rc3 * rc3;
        for (size_t idx_p = 0; idx_p < count; ++idx_p) {
            double c6 = h_pair_c6[idx_p];
            double c12 = h_pair_c12[idx_p];
            double u_sh = 0.0, a_sw = 0.0, b_sw = 0.0;
            if (c6 > 0.0 || c12 > 0.0) {
                double u12 = c12 / (rc6 * rc6);
                double u6 = -c6 / rc6;
                if (h->lj_rswitch > 0.0) {
                    double w = rc - h->lj_rswitch;
                    double f12 = 12.0 * u12 / rc, s12 = -13.0 * f12 / rc;
                    double f6  = 6.0 * u6 / rc,   s6  = -7.0 * f6 / rc;
                    a_sw = ((w * s12 - 3.0 * f12) + (w * s6 - 3.0 * f6)) / (w * w);
                    b_sw = ((2.0 * f12 - w * s12) + (2.0 * f6 - w * s6)) / (w * w * w);
                    u_sh = (u12 + u6) - a_sw * (w * w * w) / 3.0 - b_sw * (w * w * w * w) / 4.0;
                } else if (h->lj_shift) {
                    u_sh = u12 + u6;
                }
            }
            lj_tbl[idx_p] = make_float4(static_cast<float>(6.0 * c6), static_cast<float>(12.0 * c12), static_cast<float>(u_sh), 0.0f);
            lj_fsw_tbl[idx_p] = make_float2(static_cast<float>(a_sw), static_cast<float>(b_sw));
        }
        st = cudaMemcpyAsync(h->d_lj_table, lj_tbl.data(), sizeof(float4) * count, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
        st = cudaMemcpyAsync(h->d_lj_fsw_table, lj_fsw_tbl.data(), sizeof(float2) * count, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    return static_cast<int>(cudaStreamSynchronize(snb));
}

int dynamol_cuda_resident_set_rest2_params(
    void* ptr,
    const double* h_q, int n_atoms,
    const double* h_pair_c6, const double* h_pair_c12,
    const BondGpu* h_bonds, int n_bonds,
    const AngleGpu* h_angles, int n_angles,
    const UbAngleGpu* h_ub_angles, int n_ub_angles,
    const DihedralGpu* h_dihs, int n_dihs,
    const RbDihedralGpu* h_rb_dihs, int n_rb_dihs,
    const HarmonicImproperGpu* h_harm_imps, int n_harm_imps,
    const Pair14Gpu* h_pairs, int n_pairs
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || n_atoms != h->n_atoms) return 1;
    clear_graph_cache(h);
    h->active_state_id = -1;
    h->d_q = h->orig_d_q;
    h->d_pair_c6 = h->orig_d_pair_c6;
    h->d_pair_c12 = h->orig_d_pair_c12;
    h->d_lj_table = h->orig_d_lj_table;
    h->d_lj_fsw_table = h->orig_d_lj_fsw_table;
    h->d_bonds = h->orig_d_bonds;
    h->d_angles = h->orig_d_angles;
    h->d_ub_angles = h->orig_d_ub_angles;
    h->d_dihs = h->orig_d_dihs;
    h->d_rb_dihs = h->orig_d_rb_dihs;
    h->d_harm_imps = h->orig_d_harm_imps;
    h->d_pairs = h->orig_d_pairs;
    cudaStream_t snb = h->stream_nb;
    cudaError_t st = cudaMemcpyAsync(h->d_q, h_q, sizeof(double) * n_atoms, cudaMemcpyHostToDevice, snb);
    if (st != cudaSuccess) return static_cast<int>(st);
    double q2 = 0.0;
    for (int i = 0; i < n_atoms; ++i) q2 += h_q[i] * h_q[i];
    h->e_self = -kFElec * (h->beta / sqrt(kPi)) * q2;

    if (n_bonds > 0 && h_bonds) {
        st = cudaMemcpyAsync(h->d_bonds, h_bonds, sizeof(BondGpu) * n_bonds, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (n_angles > 0 && h_angles) {
        st = cudaMemcpyAsync(h->d_angles, h_angles, sizeof(AngleGpu) * n_angles, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (n_ub_angles > 0 && h_ub_angles) {
        st = cudaMemcpyAsync(h->d_ub_angles, h_ub_angles, sizeof(UbAngleGpu) * n_ub_angles, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (n_dihs > 0 && h_dihs) {
        st = cudaMemcpyAsync(h->d_dihs, h_dihs, sizeof(DihedralGpu) * n_dihs, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (n_rb_dihs > 0 && h_rb_dihs) {
        st = cudaMemcpyAsync(h->d_rb_dihs, h_rb_dihs, sizeof(RbDihedralGpu) * n_rb_dihs, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (n_harm_imps > 0 && h_harm_imps) {
        st = cudaMemcpyAsync(h->d_harm_imps, h_harm_imps, sizeof(HarmonicImproperGpu) * n_harm_imps, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (n_pairs > 0 && h_pairs) {
        st = cudaMemcpyAsync(h->d_pairs, h_pairs, sizeof(Pair14Gpu) * n_pairs, cudaMemcpyHostToDevice, snb);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    return dynamol_cuda_resident_set_pair_matrix(ptr, h_pair_c6, h_pair_c12);
}

int dynamol_cuda_resident_register_rest2_state(
    void* ptr, int state_id,
    const double* h_q, int n_atoms,
    const double* h_pair_c6, const double* h_pair_c12,
    const BondGpu* h_bonds, int n_bonds,
    const AngleGpu* h_angles, int n_angles,
    const UbAngleGpu* h_ub_angles, int n_ub_angles,
    const DihedralGpu* h_dihs, int n_dihs,
    const RbDihedralGpu* h_rb_dihs, int n_rb_dihs,
    const HarmonicImproperGpu* h_harm_imps, int n_harm_imps,
    const Pair14Gpu* h_pairs, int n_pairs
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || n_atoms != h->n_atoms || state_id < 0 || state_id >= 256) return 1;
    clear_graph_cache(h);
    if (static_cast<size_t>(state_id) >= h->rest2_states.size()) {
        h->rest2_states.resize(static_cast<size_t>(state_id) + 1);
    }
    Rest2StateSlot& slot = h->rest2_states[static_cast<size_t>(state_id)];
    if (slot.populated) {
        free_rest2_slot(slot);
    }
    size_t n_pair_mat = static_cast<size_t>(h->n_types) * h->n_types;
    auto alloc_err = [&](cudaError_t st) -> int {
        free_rest2_slot(slot);
        return static_cast<int>(st);
    };
    cudaError_t st = cudaMalloc(&slot.d_q, sizeof(double) * n_atoms);
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_pair_c6, sizeof(double) * n_pair_mat);
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_pair_c12, sizeof(double) * n_pair_mat);
    if (st != cudaSuccess) return alloc_err(st);
    if (h->fast_mode) {
        st = cudaMalloc(&slot.d_lj_table, sizeof(float4) * n_pair_mat);
        if (st != cudaSuccess) return alloc_err(st);
        st = cudaMalloc(&slot.d_lj_fsw_table, sizeof(float2) * n_pair_mat);
        if (st != cudaSuccess) return alloc_err(st);
    }
    st = cudaMalloc(&slot.d_bonds, sizeof(BondGpu) * std::max(1, n_bonds));
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_angles, sizeof(AngleGpu) * std::max(1, n_angles));
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_ub_angles, sizeof(UbAngleGpu) * std::max(1, n_ub_angles));
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_dihs, sizeof(DihedralGpu) * std::max(1, n_dihs));
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_rb_dihs, sizeof(RbDihedralGpu) * std::max(1, n_rb_dihs));
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_harm_imps, sizeof(HarmonicImproperGpu) * std::max(1, n_harm_imps));
    if (st != cudaSuccess) return alloc_err(st);
    st = cudaMalloc(&slot.d_pairs, sizeof(Pair14Gpu) * std::max(1, n_pairs));
    if (st != cudaSuccess) return alloc_err(st);

    cudaStream_t snb = h->stream_nb;
    cudaMemcpyAsync(slot.d_q, h_q, sizeof(double) * n_atoms, cudaMemcpyHostToDevice, snb);
    double q2 = 0.0;
    for (int i = 0; i < n_atoms; ++i) q2 += h_q[i] * h_q[i];
    slot.e_self = -kFElec * (h->beta / sqrt(kPi)) * q2;
    cudaMemcpyAsync(slot.d_pair_c6, h_pair_c6, sizeof(double) * n_pair_mat, cudaMemcpyHostToDevice, snb);
    cudaMemcpyAsync(slot.d_pair_c12, h_pair_c12, sizeof(double) * n_pair_mat, cudaMemcpyHostToDevice, snb);
    if (h->fast_mode) {
        std::vector<float4> lj_tbl(n_pair_mat);
        std::vector<float2> lj_fsw_tbl(n_pair_mat);
        double rc = h->rc;
        double rc3 = rc * rc * rc;
        double rc6 = rc3 * rc3;
        for (size_t idx_p = 0; idx_p < n_pair_mat; ++idx_p) {
            double c6 = h_pair_c6[idx_p];
            double c12 = h_pair_c12[idx_p];
            double u_sh = 0.0, a_sw = 0.0, b_sw = 0.0;
            if (c6 > 0.0 || c12 > 0.0) {
                double u12 = c12 / (rc6 * rc6);
                double u6 = -c6 / rc6;
                if (h->lj_rswitch > 0.0) {
                    double w = rc - h->lj_rswitch;
                    double f12 = 12.0 * u12 / rc, s12 = -13.0 * f12 / rc;
                    double f6  = 6.0 * u6 / rc,   s6  = -7.0 * f6 / rc;
                    a_sw = ((w * s12 - 3.0 * f12) + (w * s6 - 3.0 * f6)) / (w * w);
                    b_sw = ((2.0 * f12 - w * s12) + (2.0 * f6 - w * s6)) / (w * w * w);
                    u_sh = (u12 + u6) - a_sw * (w * w * w) / 3.0 - b_sw * (w * w * w * w) / 4.0;
                } else if (h->lj_shift) {
                    u_sh = u12 + u6;
                }
            }
            lj_tbl[idx_p] = make_float4(static_cast<float>(6.0 * c6), static_cast<float>(12.0 * c12), static_cast<float>(u_sh), 0.0f);
            lj_fsw_tbl[idx_p] = make_float2(static_cast<float>(a_sw), static_cast<float>(b_sw));
        }
        cudaMemcpyAsync(slot.d_lj_table, lj_tbl.data(), sizeof(float4) * n_pair_mat, cudaMemcpyHostToDevice, snb);
        cudaMemcpyAsync(slot.d_lj_fsw_table, lj_fsw_tbl.data(), sizeof(float2) * n_pair_mat, cudaMemcpyHostToDevice, snb);
    }
    if (n_bonds > 0 && h_bonds) cudaMemcpyAsync(slot.d_bonds, h_bonds, sizeof(BondGpu) * n_bonds, cudaMemcpyHostToDevice, snb);
    if (n_angles > 0 && h_angles) cudaMemcpyAsync(slot.d_angles, h_angles, sizeof(AngleGpu) * n_angles, cudaMemcpyHostToDevice, snb);
    if (n_ub_angles > 0 && h_ub_angles) cudaMemcpyAsync(slot.d_ub_angles, h_ub_angles, sizeof(UbAngleGpu) * n_ub_angles, cudaMemcpyHostToDevice, snb);
    if (n_dihs > 0 && h_dihs) cudaMemcpyAsync(slot.d_dihs, h_dihs, sizeof(DihedralGpu) * n_dihs, cudaMemcpyHostToDevice, snb);
    if (n_rb_dihs > 0 && h_rb_dihs) cudaMemcpyAsync(slot.d_rb_dihs, h_rb_dihs, sizeof(RbDihedralGpu) * n_rb_dihs, cudaMemcpyHostToDevice, snb);
    if (n_harm_imps > 0 && h_harm_imps) cudaMemcpyAsync(slot.d_harm_imps, h_harm_imps, sizeof(HarmonicImproperGpu) * n_harm_imps, cudaMemcpyHostToDevice, snb);
    if (n_pairs > 0 && h_pairs) cudaMemcpyAsync(slot.d_pairs, h_pairs, sizeof(Pair14Gpu) * n_pairs, cudaMemcpyHostToDevice, snb);
    st = cudaStreamSynchronize(snb);
    if (st != cudaSuccess) return alloc_err(st);
    slot.populated = 1;
    return 0;
}

int dynamol_cuda_resident_select_rest2_state(void* ptr, int state_id) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || state_id < 0 || static_cast<size_t>(state_id) >= h->rest2_states.size()) return 1;
    const Rest2StateSlot& slot = h->rest2_states[static_cast<size_t>(state_id)];
    if (!slot.populated) return 1;
    h->d_q = slot.d_q;
    h->d_pair_c6 = slot.d_pair_c6;
    h->d_pair_c12 = slot.d_pair_c12;
    if (h->fast_mode) {
        h->d_lj_table = slot.d_lj_table;
        h->d_lj_fsw_table = slot.d_lj_fsw_table;
    }
    h->d_bonds = slot.d_bonds;
    h->d_angles = slot.d_angles;
    h->d_ub_angles = slot.d_ub_angles;
    h->d_dihs = slot.d_dihs;
    h->d_rb_dihs = slot.d_rb_dihs;
    h->d_harm_imps = slot.d_harm_imps;
    h->d_pairs = slot.d_pairs;
    h->e_self = slot.e_self;
    h->active_state_id = state_id;
    return 0;
}

int dynamol_cuda_resident_select_alchemical_state(void* ptr, int state_id);

int dynamol_cuda_resident_register_alchemical_states(
    void* ptr, const uint8_t* h_mask, const double* h_q_orig, int n_atoms,
    const double* h_lam_vdw, const double* h_lam_coul, int n_states,
    double sc_alpha, int sc_power, double sc_sigma, int sc_coul, int couple_intramol
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || !h_mask || !h_q_orig || !h_lam_vdw || !h_lam_coul) return 1;
    if (n_atoms != h->n_atoms || n_states <= 0 || n_states >= 256) return 1;
    clear_graph_cache(h);
    if (h->fast_mode && !h->d_pos_b_f32) {
        cudaError_t st = cudaMalloc(&h->d_pos_b_f32, sizeof(float4) * n_atoms);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    std::vector<double> q_b(n_atoms);
    double q2_a = 0.0, q2_b = 0.0, q_tot_b = 0.0;
    for (int i = 0; i < n_atoms; ++i) {
        double qa = h_q_orig[i];
        double qb = h_mask[i] ? 0.0 : qa;
        q_b[i] = qb;
        q2_a += qa * qa;
        q2_b += qb * qb;
        q_tot_b += qb;
    }
    if (h->enable_3dc && (!std::isfinite(q_tot_b) || std::fabs(q_tot_b) > 1e-4)) {
        return 3;
    }
    if (!h->d_alc_mask) {
        cudaError_t st = cudaMalloc(&h->d_alc_mask, sizeof(uint8_t) * n_atoms);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    if (!h->d_q_orig) {
        cudaError_t st = cudaMalloc(&h->d_q_orig, sizeof(double) * n_atoms);
        if (st != cudaSuccess) return static_cast<int>(st);
    }
    cudaStream_t snb = h->stream_nb;
    cudaMemcpyAsync(h->d_alc_mask, h_mask, sizeof(uint8_t) * n_atoms, cudaMemcpyHostToDevice, snb);
    cudaMemcpyAsync(h->d_q_orig, h_q_orig, sizeof(double) * n_atoms, cudaMemcpyHostToDevice, snb);
    cudaError_t st_q = cudaMemcpyAsync(h->d_q, q_b.data(), sizeof(double) * n_atoms, cudaMemcpyHostToDevice, snb);
    if (st_q != cudaSuccess) return static_cast<int>(st_q);
    st_q = cudaStreamSynchronize(snb);
    if (st_q != cudaSuccess) return static_cast<int>(st_q);

    double self_fac = (h->beta > 0.0) ? (-kFElec * h->beta / sqrt(kPi)) : 0.0;
    double e_self_a = self_fac * q2_a;
    double e_self_b = self_fac * q2_b;
    h->alchemical_states.resize(static_cast<size_t>(n_states));
    for (int k = 0; k < n_states; ++k) {
        AlchemicalStateSlot& slot = h->alchemical_states[static_cast<size_t>(k)];
        slot.lambda_vdw = h_lam_vdw[k];
        slot.lambda_coul = h_lam_coul[k];
        slot.e_self = (1.0 - h_lam_coul[k]) * e_self_a + h_lam_coul[k] * e_self_b;
        slot.alc_dhdl_self = e_self_b - e_self_a;
        slot.populated = 1;
    }
    h->alc_sc_alpha = sc_alpha;
    h->alc_sc_power = sc_power;
    h->alc_sc_sigma = sc_sigma;
    h->alc_sc_coul = sc_coul;
    h->alc_couple_intramol = couple_intramol;
    h->alchemical_active = 1;
    return dynamol_cuda_resident_select_alchemical_state(ptr, 0);
}

int dynamol_cuda_resident_select_alchemical_state(void* ptr, int state_id) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || state_id < 0 || static_cast<size_t>(state_id) >= h->alchemical_states.size()) return 1;
    const AlchemicalStateSlot& slot = h->alchemical_states[static_cast<size_t>(state_id)];
    if (!slot.populated) return 1;
    h->alc_lambda_vdw = slot.lambda_vdw;
    h->alc_lambda_coul = slot.lambda_coul;
    h->e_self = slot.e_self;
    h->alc_dhdl_self = slot.alc_dhdl_self;
    h->active_state_id = state_id;
    h->alchemical_active = 1;
    return 0;
}

int dynamol_cuda_resident_graph_stats(void* ptr, uint64_t* out_captures, uint64_t* out_launches) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h) return 1;
    if (out_captures) *out_captures = h->graph_captures;
    if (out_launches) *out_launches = h->graph_launches;
    return 0;
}

int dynamol_cuda_resident_set_lincs_params(void* ptr, int order, int iterations) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || order < 1 || order > 12 || iterations < 1) return 1;
    h->lincs_order = order;
    h->lincs_iter = iterations;
    return 0;
}

int dynamol_cuda_resident_set_frame(void* ptr, const double* h_pos, const double* cell_params) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h || !h_pos || !cell_params) return 1;
    if ((h->enable_3dc || h->enable_walls) && (std::fabs(cell_params[4]) > 1e-12 || std::fabs(cell_params[5]) > 1e-12)) {
        return 1;
    }
    h->cell = CellMat{cell_params[0], cell_params[1], cell_params[2], cell_params[3], cell_params[4], cell_params[5]};
    cudaStream_t stream = h->stream_nb;
    cudaError_t st = cudaMemcpyAsync(h->d_pos, h_pos, sizeof(double) * 3 * static_cast<size_t>(h->n_atoms), cudaMemcpyHostToDevice, stream);
    if (st != cudaSuccess) return static_cast<int>(st);
    h->nblist_dirty = 1;
    return launch_vsites_and_sync(h, stream);
}

void dynamol_cuda_resident_destroy(void* ptr) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h) return;
    if (h->profile_mode && h->prof_steps > 0) {
        double inv = 1.0 / h->prof_steps;
        fprintf(stderr,
            "[CUDA PROFILE over %d steps (ms/step)] nblist=%.3f nb8x8=%.3f unpack=%.3f excl14=%.3f bonds=%.3f angles=%.3f dihs=%.3f integ=%.3f | spme_own=%.3f | sum_nb_stream=%.3f\n",
            h->prof_steps,
            h->prof_ms[0]*inv, h->prof_ms[1]*inv, h->prof_ms[2]*inv, h->prof_ms[3]*inv,
            h->prof_ms[4]*inv, h->prof_ms[5]*inv, h->prof_ms[6]*inv, h->prof_ms[7]*inv,
            h->prof_ms[9]*inv,
            (h->prof_ms[0]+h->prof_ms[1]+h->prof_ms[2]+h->prof_ms[3]+h->prof_ms[4]+h->prof_ms[5]+h->prof_ms[6]+h->prof_ms[7])*inv
        );
    }
    h->d_q = h->orig_d_q;
    h->d_pair_c6 = h->orig_d_pair_c6;
    h->d_pair_c12 = h->orig_d_pair_c12;
    h->d_lj_table = h->orig_d_lj_table;
    h->d_lj_fsw_table = h->orig_d_lj_fsw_table;
    h->d_bonds = h->orig_d_bonds;
    h->d_angles = h->orig_d_angles;
    h->d_ub_angles = h->orig_d_ub_angles;
    h->d_dihs = h->orig_d_dihs;
    h->d_rb_dihs = h->orig_d_rb_dihs;
    h->d_harm_imps = h->orig_d_harm_imps;
    h->d_pairs = h->orig_d_pairs;
    for (auto& slot : h->rest2_states) {
        free_rest2_slot(slot);
    }
    h->rest2_states.clear();
    h->alchemical_states.clear();
    if (h->fast_mode) {
        clear_graph_cache(h);
        if (h->d_graph_params) cudaFree(h->d_graph_params);
        if (h->h_pinned_gp) cudaFreeHost(h->h_pinned_gp);
        cufftDestroy(h->fft_plan_r2c);
        cufftDestroy(h->fft_plan_c2r);
        cudaStreamDestroy(h->stream_nb);
        cudaStreamDestroy(h->stream_spme);
        cudaEventDestroy(h->ev_pos_ready);
        cudaEventDestroy(h->ev_spme_done);
        cudaFree(h->d_forces_f32); cudaFree(h->d_forces_spme_f32);
        cudaFree(h->d_pos_f32); cudaFree(h->d_nblist_ref_pos);
        cudaFree(h->d_lj_table); cudaFree(h->d_lj_fsw_table); cudaFree(h->d_ewald_tab);
        cudaFree(h->d_excl_u_off); cudaFree(h->d_excl_u_idx);
        cudaFree(h->d_lincs_stars);
        if (h->d_lincs_rem) cudaFree(h->d_lincs_rem);
        destroy_lincs_csr(h->lincs_csr_rem);
        cudaFree(h->d_cell_count); cudaFree(h->d_cell_cl_start);
        cudaFree(h->d_cell_cl_count); cudaFree(h->d_cell_write_pos);
        cudaFree(h->d_n_clusters); cudaFree(h->d_cl_orig); cudaFree(h->d_cl_cell);
        cudaFree(h->d_cl_atype); cudaFree(h->d_cl_pos);
        cudaFree(h->d_cl_bb_min); cudaFree(h->d_cl_bb_max);
        cudaFree(h->d_cl_orig_mm); cudaFree(h->d_cl_pad_mask);
        cudaFree(h->d_cj_count); cudaFree(h->d_cj_list); cudaFree(h->d_cj_excl);
        cudaFree(h->d_grid_r); cudaFree(h->d_grid_k); cudaFree(h->d_bx_f); cudaFree(h->d_by_f); cudaFree(h->d_bz_f);
        if (h->d_grid_ml_mm_k) cudaFree(h->d_grid_ml_mm_k);
    } else {
        cufftDestroy(h->fft_plan_z);
        if (h->stream_nb) cudaStreamDestroy(h->stream_nb);
        cudaFree(h->d_grid_z); cudaFree(h->d_bx); cudaFree(h->d_by); cudaFree(h->d_bz);
        if (h->d_grid_ml_mm_z) cudaFree(h->d_grid_ml_mm_z);
    }
    if (h->d_forces_spme_f64) cudaFree(h->d_forces_spme_f64);
    cudaFree(h->d_pos); cudaFree(h->d_old_pos); cudaFree(h->d_vel); cudaFree(h->d_forces);
    cudaFree(h->d_inv_m); cudaFree(h->d_q); cudaFree(h->d_atype);
    cudaFree(h->d_type_sig); cudaFree(h->d_type_eps);
    cudaFree(h->d_pair_c6); cudaFree(h->d_pair_c12);
    cudaFree(h->d_wsig); cudaFree(h->d_weps);
    cudaFree(h->d_excl_off); cudaFree(h->d_excl_idx);
    cudaFree(h->d_bonds); cudaFree(h->d_angles); cudaFree(h->d_ub_angles); cudaFree(h->d_dihs);
    cudaFree(h->d_rb_dihs); cudaFree(h->d_harm_imps);
    destroy_lincs_csr(h->lincs_csr_f64);
    cudaFree(h->d_pairs); cudaFree(h->d_lincs); cudaFree(h->d_settles); cudaFree(h->d_vsites);
    cudaFree(h->d_cell_head); cudaFree(h->d_cell_next); cudaFree(h->d_atom_cell);
    cudaFree(h->d_energies); cudaFree(h->d_com_p); cudaFree(h->d_err); cudaFree(h->d_lincs_more);
    cudaFree(h->d_nblist_flag); cudaFree(h->d_evap_hit);
    if (h->d_evap_ranges) cudaFree(h->d_evap_ranges);
    if (h->d_posres) cudaFree(h->d_posres);
    if (h->d_cmaps) cudaFree(h->d_cmaps);
    if (h->d_cmap_coeffs) cudaFree(h->d_cmap_coeffs);
    if (h->d_umb_a) cudaFree(h->d_umb_a);
    if (h->d_umb_wa) cudaFree(h->d_umb_wa);
    if (h->d_umb_b) cudaFree(h->d_umb_b);
    if (h->d_umb_wb) cudaFree(h->d_umb_wb);
    if (h->d_umb_last_cv) cudaFree(h->d_umb_last_cv);
    if (h->d_metad_a) cudaFree(h->d_metad_a);
    if (h->d_metad_wa) cudaFree(h->d_metad_wa);
    if (h->d_metad_b) cudaFree(h->d_metad_b);
    if (h->d_metad_wb) cudaFree(h->d_metad_wb);
    if (h->d_metad_hills) cudaFree(h->d_metad_hills);
    if (h->d_metad_last_cv) cudaFree(h->d_metad_last_cv);
    for (int d = 0; d < 2; ++d) {
        if (h->d_metad2d_a[d]) cudaFree(h->d_metad2d_a[d]);
        if (h->d_metad2d_wa[d]) cudaFree(h->d_metad2d_wa[d]);
        if (h->d_metad2d_b[d]) cudaFree(h->d_metad2d_b[d]);
        if (h->d_metad2d_wb[d]) cudaFree(h->d_metad2d_wb[d]);
    }
    if (h->d_metad2d_hills) cudaFree(h->d_metad2d_hills);
    if (h->d_metad2d_last_cv) cudaFree(h->d_metad2d_last_cv);
    if (h->d_alc_mask) cudaFree(h->d_alc_mask);
    if (h->d_q_orig) cudaFree(h->d_q_orig);
    if (h->d_pos_b_f32) cudaFree(h->d_pos_b_f32);
    if (h->d_ext_idx) cudaFree(h->d_ext_idx);
    if (h->d_ext_buf) cudaFree(h->d_ext_buf);
    if (h->d_env_sub_mask) cudaFree(h->d_env_sub_mask);
    if (h->d_env_count) cudaFree(h->d_env_count);
    if (h->d_env_idx) cudaFree(h->d_env_idx);
    if (h->d_env_pos) cudaFree(h->d_env_pos);
    if (h->d_env_q) cudaFree(h->d_env_q);
    cleanup_io_handles(h);
    cudaFreeHost(h->h_pinned_energies); cudaFreeHost(h->h_pinned_err); cudaFreeHost(h->h_pinned_lincs_more);
    cudaFreeHost(h->h_pinned_nb_flag); cudaFreeHost(h->h_pinned_evap_hit); cudaFreeHost(h->h_pinned_env_count);
    delete h;
}

} // extern "C"


extern "C" int dynamol_cuda_get_device_count(int32_t* count_out) {
    if (!count_out) return 1;
    int cnt = 0;
    cudaError_t st = cudaGetDeviceCount(&cnt);
    if (st != cudaSuccess) {
        *count_out = 0;
        return static_cast<int>(st);
    }
    *count_out = static_cast<int32_t>(cnt);
    return 0;
}

extern "C" int dynamol_cuda_set_device(int32_t device_id) {
    if (device_id < 0) return 1;
    cudaError_t st = cudaSetDevice(static_cast<int>(device_id));
    return static_cast<int>(st);
}
