// Spatial 8x8 cluster neighbor list, nonbonded LJ/Ewald, 1-4 & bonded GPU kernels.
#pragma once

__global__ void k_pack_pos_f32(const double* pos, const double* q, int n, float4* pos_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    pos_f32[i] = make_float4(static_cast<float>(pos[3*i]),
                             static_cast<float>(pos[3*i+1]),
                             static_cast<float>(pos[3*i+2]),
                             static_cast<float>(q[i]));
}

__global__ void k_build_cells(const double* pos, int n, CellMat cell,
                              int cx, int cy, int cz, int* cell_head, int* cell_next,
                              int* atom_cell) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sz = pos[3 * i + 2] / cell.cz;
    double sy = (pos[3 * i + 1] - cell.cy * sz) / cell.by;
    double sx = (pos[3 * i] - cell.bx * sy - cell.cx * sz) / cell.ax;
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

// Step 1 of cluster build (fast_mode): count atoms per fine (ix, iy, iz) Z-slice bucket from pos_f32
__global__ void k_count_cells_f32(const float4* __restrict__ pos_f32, int n,
                                  CellMatF cell,
                                  int cx, int cy, int cz, int* cell_count, int* atom_cell) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pos_f32[i];
    float sz = p.z * cell.inv_cz;
    float sy = p.y * cell.inv_by + p.z * cell.h12;
    float sx = p.x * cell.inv_ax + p.y * cell.h01 + p.z * cell.h02;
    sx -= floorf(sx);
    sy -= floorf(sy);
    sz -= floorf(sz);
    int ix = static_cast<int>(sx * cx); if (ix >= cx) ix = cx - 1; if (ix < 0) ix = 0;
    int iy = static_cast<int>(sy * cy); if (iy >= cy) iy = cy - 1; if (iy < 0) iy = 0;
    int iz = static_cast<int>(sz * cz); if (iz >= cz) iz = cz - 1; if (iz < 0) iz = 0;
    int cid = (ix * cy + iy) * cz + iz;
    atom_cell[i] = cid;
    atomicAdd(&cell_count[cid], 1);
}

// Step 2: Parallel 2D column packing (256 threads in 1 block)
__global__ void k_prefix_cols_to_clusters(const int* cell_count, int n_cols, int cz,
                                          int* col_cl_start, int* col_cl_count,
                                          int* cell_write_pos, int* d_n_clusters) {
    for (int col = threadIdx.x; col < n_cols; col += blockDim.x) {
        int base_c = col * cz;
        int col_atoms = 0;
        for (int iz = 0; iz < cz; ++iz) {
            col_atoms += cell_count[base_c + iz];
        }
        col_cl_count[col] = (col_atoms + 7) >> 3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int cl_off = 0;
        for (int col = 0; col < n_cols; ++col) {
            col_cl_start[col] = cl_off;
            cl_off += col_cl_count[col];
        }
        *d_n_clusters = cl_off;
    }
    __syncthreads();
    for (int col = threadIdx.x; col < n_cols; col += blockDim.x) {
        int base_c = col * cz;
        int slot_base = col_cl_start[col] * 8;
        int col_atoms = 0;
        for (int iz = 0; iz < cz; ++iz) {
            cell_write_pos[base_c + iz] = slot_base + col_atoms;
            col_atoms += cell_count[base_c + iz];
        }
    }
}

// Step 3: Scatter atom indices into contiguous Z-ordered column cluster slots
__global__ void k_scatter_clusters(const int* atom_cell, int n, int cz, int* cell_write_pos,
                                   int32_t* cl_orig, int32_t* cl_cell) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cid = atom_cell[i];
    int slot = atomicAdd(&cell_write_pos[cid], 1);
    cl_orig[slot] = i;
    cl_cell[slot >> 3] = cid / cz; // 2D column id (ix * cy + iy)
}

// Step 4a: Rebuild-time pack of cluster coords, types, tight AABB, AND [min_orig, max_orig] + pad_mask
__global__ void k_pack_clusters_bb(
    const float4* __restrict__ pos_f32, const int32_t* __restrict__ atype,
    const int32_t* __restrict__ cl_orig, const int* d_n_clusters,
    CellMatF cell,
    float4* cl_pos, int32_t* cl_atype,
    float4* cl_bb_min, float4* cl_bb_max, int2* cl_orig_mm, uint8_t* cl_pad_mask
) {
    int n_cl = *d_n_clusters;
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= n_cl) return;
    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
    int min_o = 0x7FFFFFFF, max_o = -1;
    uint8_t pad = 0;
    int base = ci * 8;
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane) {
        int orig = cl_orig[base + lane];
        if (orig >= 0) {
            float4 p = __ldg(&pos_f32[orig]);
            float x, y, z;
            wrap_pos_f(cell, p.x, p.y, p.z, x, y, z);
            cl_pos[base + lane] = make_float4(x, y, z, p.w);
            cl_atype[base + lane] = atype[orig];
            if (x < minx) minx = x; if (x > maxx) maxx = x;
            if (y < miny) miny = y; if (y > maxy) maxy = y;
            if (z < minz) minz = z; if (z > maxz) maxz = z;
            if (orig < min_o) min_o = orig;
            if (orig > max_o) max_o = orig;
        } else {
            cl_pos[base + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            cl_atype[base + lane] = -1;
            pad |= static_cast<uint8_t>(1u << lane);
        }
    }
    // Store precomputed AABB center + half-extent:
    // cl_bb_min[ci] = (cx, cy, cz, hz)  -> single float4 load for fast Z-rejection!
    // cl_bb_max[ci] = (hx, hy, 0, 0)
    cl_bb_min[ci] = make_float4(0.5f * (minx + maxx), 0.5f * (miny + maxy), 0.5f * (minz + maxz), 0.5f * (maxz - minz));
    cl_bb_max[ci] = make_float4(0.5f * (maxx - minx), 0.5f * (maxy - miny), 0.0f, 0.0f);
    cl_orig_mm[ci] = make_int2(min_o, max_o);
    cl_pad_mask[ci] = pad;
}

// Step 4b: Non-rebuild fast per-slot parallel position refresh (8x wider parallelism, fully coalesced!)
__global__ void k_pack_clusters_pos_fast(
    const float4* __restrict__ pos_f32, const int32_t* __restrict__ cl_orig,
    const int* d_n_clusters, CellMatF cell, float4* cl_pos,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell_f;
    int n_slots = (*d_n_clusters) * 8;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_slots) return;
    int orig = cl_orig[s];
    if (orig >= 0) {
        float4 p = __ldg(&pos_f32[orig]);
        float x, y, z;
        wrap_pos_f(cell, p.x, p.y, p.z, x, y, z);
        cl_pos[s] = make_float4(x, y, z, p.w);
    } else {
        cl_pos[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Step 5: Warp-per-cluster parallel checkerboard HALF-LIST cluster-pair NB list with O(1) exclusion bypass
__global__ void k_build_cluster_nblist(
    const int* d_n_clusters,
    const int32_t* __restrict__ cl_orig, const int32_t* __restrict__ cl_col,
    const float4* __restrict__ cl_bb_min, const float4* __restrict__ cl_bb_max,
    const int2* __restrict__ cl_orig_mm, const uint8_t* __restrict__ cl_pad_mask,
    const int* __restrict__ col_cl_start, const int* __restrict__ col_cl_count,
    const int32_t* __restrict__ excl_off, const int32_t* __restrict__ excl_idx,
    int cx, int cy, int rx, int ry,
    CellMatF cell, int is_triclinic, float rlist, float rlist2,
    int32_t* cj_count, int32_t* cj_list, uint64_t* cj_excl, uint32_t* err_flag
) {
    int n_cl = *d_n_clusters;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ci = blockIdx.x * kWarpsPerBlock + warp_in_blk;
    if (ci >= n_cl) return;

    int col0 = cl_col[ci];
    int iy0 = col0 % cy;
    int ix0 = col0 / cy;

    float4 ac = __ldg(&cl_bb_min[ci]), ah = __ldg(&cl_bb_max[ci]);
    float cax = ac.x, cay = ac.y, caz = ac.z, haz = ac.w;
    float hax = ah.x, hay = ah.y;
    int orig_i[8], emin_i[8], emax_i[8];
    int cl_emin = 0x7FFFFFFF, cl_emax = -1;
    uint64_t pad_rows_i = 0ULL;
    for (int a = 0; a < 8; ++a) {
        int oi = __ldg(&cl_orig[ci * 8 + a]);
        orig_i[a] = oi;
        if (oi >= 0) {
            int off0 = __ldg(&excl_off[oi]);
            int off1 = __ldg(&excl_off[oi + 1]);
            if (off0 < off1) {
                int lo = __ldg(&excl_idx[off0]);
                int hi = __ldg(&excl_idx[off1 - 1]);
                emin_i[a] = lo; emax_i[a] = hi;
                if (lo < cl_emin) cl_emin = lo;
                if (hi > cl_emax) cl_emax = hi;
            } else {
                emin_i[a] = 1; emax_i[a] = 0;
            }
        } else {
            emin_i[a] = 1; emax_i[a] = 0;
            pad_rows_i |= (0xFFULL << (a * 8));
        }
    }

    int cnt = 0;
    int base = ci * kMaxCjPerCluster;
    bool full_x = (2 * rx + 1 >= cx);
    bool full_y = (2 * ry + 1 >= cy);
    int dx_lo = full_x ? 0 : -rx, dx_hi = full_x ? (cx - 1) : rx;
    int dy_lo = full_y ? 0 : -ry, dy_hi = full_y ? (cy - 1) : ry;

    for (int dx_c = dx_lo; dx_c <= dx_hi; ++dx_c) {
        int nx = full_x ? dx_c : ((ix0 + dx_c + cx) % cx);
        for (int dy_c = dy_lo; dy_c <= dy_hi; ++dy_c) {
            int ny = full_y ? dy_c : ((iy0 + dy_c + cy) % cy);
            int ncol = nx * cy + ny;
            int c_start = __ldg(&col_cl_start[ncol]);
            int c_end = c_start + __ldg(&col_cl_count[ncol]);
            for (int cj_base = c_start; cj_base < c_end; cj_base += 32) {
                int cj = cj_base + lane;
                bool pass = (cj < c_end);
                // Checkerboard half-list: every unordered pair {ci, cj} visited once with uniform warp balance
                if (pass && cj != ci && (((cj > ci) ^ ((ci + cj) & 1)) != 0)) {
                    pass = false;
                }
                if (pass) {
                    float4 bc = __ldg(&cl_bb_min[cj]); // (cbx, cby, cbz, hbz)
                    float dz_raw = fabsf(caz - bc.z - cell.cz * rintf((caz - bc.z) * cell.inv_cz)) - (haz + bc.w);
                    float dz = (dz_raw > 0.0f) ? dz_raw : 0.0f;
                    float dz2 = dz * dz;
                    if (dz2 >= rlist2) {
                        pass = false;
                    } else {
                        float4 bh = __ldg(&cl_bb_max[cj]); // (hbx, hby, 0, 0)
                        if (!is_triclinic) {
                            float dx_raw = fabsf(cax - bc.x - cell.ax * rintf((cax - bc.x) * cell.inv_ax)) - (hax + bh.x);
                            float dy_raw = fabsf(cay - bc.y - cell.by * rintf((cay - bc.y) * cell.inv_by)) - (hay + bh.y);
                            float dx = (dx_raw > 0.0f) ? dx_raw : 0.0f;
                            float dy = (dy_raw > 0.0f) ? dy_raw : 0.0f;
                            if (dx * dx + dy * dy + dz2 >= rlist2) pass = false;
                        } else {
                            float sx_h = hax + bh.x, sy_h = hay + bh.y, sz_h = haz + bc.w;
                            if (rlist + sx_h < 0.5f * cell.ax && rlist + sy_h < 0.5f * cell.by && rlist + sz_h < 0.5f * cell.cz) {
                                float dcx, dcy, dcz;
                                mic_vec_f(cell, cax - bc.x, cay - bc.y, caz - bc.z, dcx, dcy, dcz);
                                float dx = fmaxf(0.0f, fabsf(dcx) - sx_h);
                                float dy = fmaxf(0.0f, fabsf(dcy) - sy_h);
                                float dzt = fmaxf(0.0f, fabsf(dcz) - sz_h);
                                if (dx * dx + dy * dy + dzt * dzt >= rlist2) pass = false;
                            }
                        }
                    }
                }

                uint64_t mask = pad_rows_i;
                if (pass) {
                    uint8_t pad_j = __ldg(&cl_pad_mask[cj]);
                    if (pad_j) {
                        mask |= static_cast<uint64_t>(pad_j) * 0x0101010101010101ULL;
                    }
                    int2 jmm = __ldg(&cl_orig_mm[cj]);
                    if (cj == ci || (jmm.y >= cl_emin && jmm.x <= cl_emax)) {
                        for (int a = 0; a < 8; ++a) {
                            int oi = orig_i[a];
                            if (oi < 0) continue;
                            int lo_e = emin_i[a], hi_e = emax_i[a];
                            for (int b = 0; b < 8; ++b) {
                                if (cj == ci && b <= a) {
                                    mask |= (1ULL << (a * 8 + b));
                                    continue;
                                }
                                if ((pad_j >> b) & 1u) continue;
                                int oj = __ldg(&cl_orig[cj * 8 + b]);
                                if (oi == oj || (oj >= lo_e && oj <= hi_e && is_excluded(oi, oj, excl_off, excl_idx))) {
                                    mask |= (1ULL << (a * 8 + b));
                                }
                            }
                        }
                    }
                    if (mask == ~0ULL) pass = false;
                }

                unsigned keep_mask = __ballot_sync(0xFFFFFFFFu, pass);
                int added = __popc(keep_mask);
                if (added > 0) {
                    if (pass) {
                        int off = __popc(keep_mask & ((1u << lane) - 1));
                        if (cnt + off < kMaxCjPerCluster) {
                            cj_list[base + cnt + off] = cj;
                            cj_excl[base + cnt + off] = mask;
                        }
                    }
                    if (cnt + added > kMaxCjPerCluster && lane == 0) {
                        atomicOr(err_flag, 64u);
                    }
                    int room = kMaxCjPerCluster - cnt;
                    cnt += (added < room) ? added : ((room > 0) ? room : 0);
                }
            }
        }
    }
    if (lane == 0) cj_count[ci] = cnt;
}

// ============================================================================
// High-Throughput Checkerboard Half-List 8x8 Warp-Shuffle NB Kernel
// - Newton's 3rd law half-list with warp-reduced fj atomicAdd & zero shared memory
// - L1/LDG cached LJ table & 2048-pt Ewald lookup table
// ============================================================================

template <bool CalcEnerVir, bool IsTriclinic, bool HasForceSwitch, bool IsAlchemical = false>
__global__ void k_nb_cluster_8x8_f32(
    const int* d_n_clusters,
    const int32_t* __restrict__ cl_orig,
    const float4* __restrict__ cl_pos, const int32_t* __restrict__ cl_atype,
    const float4* __restrict__ lj_table, const float2* __restrict__ lj_fsw_table, int n_types,
    const float4* __restrict__ ewald_tab,
    const int32_t* __restrict__ cj_count, const int32_t* __restrict__ cj_list, const uint64_t* __restrict__ cj_excl,
    CellMatF cell,
    float rc2, float lj_rswitch, float tab_scale,
    float* forces_f32,
    double* e_lj, double* e_coul, double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr,
    const uint8_t* __restrict__ alc_mask = nullptr,
    int couple_intramol = 0
) {
    if (d_gp) cell = d_gp->cell_f;
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ci = blockIdx.x * kWarpsPerBlock + warp_in_blk;
    int n_cl = *d_n_clusters;

    int j_lane = lane & 7;      // 0..7
    int i_grp = lane >> 3;      // 0..3

    float fix[2] = {0.0f, 0.0f}, fiy[2] = {0.0f, 0.0f}, fiz[2] = {0.0f, 0.0f};
    [[maybe_unused]] float u_lj_loc = 0.0f, u_coul_loc = 0.0f;
    [[maybe_unused]] float vxx = 0.0f, vyy = 0.0f, vzz = 0.0f;
    [[maybe_unused]] float vxy = 0.0f, vxz = 0.0f, vyz = 0.0f;

    if (ci < n_cl) {
        float4 pi[2];
        int ti_row[2];
        [[maybe_unused]] uint8_t pi_alc[2] = {0, 0};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int ia = i_grp * 2 + k;
            pi[k] = cl_pos[ci * 8 + ia];
            int ti = cl_atype[ci * 8 + ia];
            ti_row[k] = (ti >= 0) ? (ti * n_types) : 0;
            if constexpr (IsAlchemical) {
                int orig_i = cl_orig[ci * 8 + ia];
                pi_alc[k] = (orig_i >= 0 && alc_mask) ? __ldg(&alc_mask[orig_i]) : 0;
            }
        }

        int cnt = cj_count[ci];
        int base = ci * kMaxCjPerCluster;

        for (int idx = 0; idx < cnt; ++idx) {
            int cj = cj_list[base + idx];
            uint64_t mask = cj_excl[base + idx];
            float pjx_raw = 0.0f, pjy_raw = 0.0f, pjz_raw = 0.0f, pjq_raw = 0.0f;
            int tj_raw = 0;
            uint8_t pj_alc_raw = 0;
            if (lane < 8) {
                float4 tmp_p = __ldg(&cl_pos[cj * 8 + lane]);
                pjx_raw = tmp_p.x; pjy_raw = tmp_p.y; pjz_raw = tmp_p.z; pjq_raw = tmp_p.w;
                tj_raw = __ldg(&cl_atype[cj * 8 + lane]);
                if constexpr (IsAlchemical) {
                    int orig_j = __ldg(&cl_orig[cj * 8 + lane]);
                    pj_alc_raw = (orig_j >= 0 && alc_mask) ? __ldg(&alc_mask[orig_j]) : 0;
                }
            }
            float4 pj;
            pj.x = __shfl_sync(0xFFFFFFFFu, pjx_raw, j_lane);
            pj.y = __shfl_sync(0xFFFFFFFFu, pjy_raw, j_lane);
            pj.z = __shfl_sync(0xFFFFFFFFu, pjz_raw, j_lane);
            pj.w = __shfl_sync(0xFFFFFFFFu, pjq_raw, j_lane);
            int tj = __shfl_sync(0xFFFFFFFFu, tj_raw, j_lane);
            uint8_t pj_alc = static_cast<uint8_t>(__shfl_sync(0xFFFFFFFFu, static_cast<int>(pj_alc_raw), j_lane));

            float fjx = 0.0f, fjy = 0.0f, fjz = 0.0f;

            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int ia = i_grp * 2 + k;
                if ((mask >> (ia * 8 + j_lane)) & 1ULL) continue;
                if constexpr (IsAlchemical) {
                    bool is_pert = couple_intramol ? (pi_alc[k] || pj_alc) : (pi_alc[k] != pj_alc);
                    if (is_pert) continue;
                }
                float dx, dy, dz;
                if constexpr (IsTriclinic) {
                    mic_vec_f(cell, pi[k].x - pj.x, pi[k].y - pj.y, pi[k].z - pj.z, dx, dy, dz);
                } else {
                    dx = pi[k].x - pj.x; dx -= cell.ax * rintf(dx * cell.inv_ax);
                    dy = pi[k].y - pj.y; dy -= cell.by * rintf(dy * cell.inv_by);
                    dz = pi[k].z - pj.z; dz -= cell.cz * rintf(dz * cell.inv_cz);
                }
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= rc2) continue;
                if (r2 < 1e-10f) { atomicOr(err_flag, 1u); continue; }

                float inv_r = rsqrtf(r2);
                float inv_r2 = inv_r * inv_r;
                float4 ljp = __ldg(&lj_table[ti_row[k] + tj]);
                float f_over_r = 0.0f;
                if (ljp.x > 0.0f || ljp.y > 0.0f) {
                    float inv_r6 = inv_r2 * inv_r2 * inv_r2;
                    if constexpr (CalcEnerVir) {
                        u_lj_loc += ((1.0f / 12.0f) * ljp.y * inv_r6 - (1.0f / 6.0f) * ljp.x) * inv_r6 - ljp.z;
                    }
                    f_over_r += (ljp.y * inv_r6 - ljp.x) * inv_r6 * inv_r2;
                    if constexpr (HasForceSwitch) {
                        float r_f = r2 * inv_r;
                        float x = r_f - lj_rswitch;
                        if (x > 0.0f) {
                            float2 fsw = __ldg(&lj_fsw_table[ti_row[k] + tj]);
                            float x2 = x * x;
                            if constexpr (CalcEnerVir) {
                                u_lj_loc -= x2 * x * (fsw.x * (1.0f / 3.0f) + x * fsw.y * 0.25f);
                            }
                            f_over_r += x2 * (fsw.x + x * fsw.y) * inv_r;
                        }
                    }
                }
                float qq = kFElecF * pi[k].w * pj.w;
                if (qq != 0.0f) {
                    float r = r2 * inv_r;
                    float pos_t = r * tab_scale;
                    int ti_e = static_cast<int>(pos_t);
                    float frac = pos_t - static_cast<float>(ti_e);
                    float4 et = __ldg(&ewald_tab[ti_e]);
                    float g_f = fmaf(frac, et.z, et.x);
                    f_over_r += qq * g_f * inv_r * inv_r2;
                    if constexpr (CalcEnerVir) {
                        float g_u = fmaf(frac, et.w, et.y);
                        u_coul_loc += qq * g_u * inv_r;
                    }
                }
                float fpx = f_over_r * dx;
                float fpy = f_over_r * dy;
                float fpz = f_over_r * dz;
                fix[k] += fpx; fiy[k] += fpy; fiz[k] += fpz;
                fjx -= fpx; fjy -= fpy; fjz -= fpz;
                if constexpr (CalcEnerVir) {
                    vxx -= 0.5f * dx * fpx;
                    vyy -= 0.5f * dy * fpy;
                    vzz -= 0.5f * dz * fpz;
                    vxy -= 0.5f * dx * fpy;
                    vxz -= 0.5f * dx * fpz;
                    vyz -= 0.5f * dy * fpz;
                }
            }

            // Reduce fj across the 4 i_grp rows -> 8 coalesced atomicAdds per cj cluster
            fjx += __shfl_down_sync(0xFFFFFFFFu, fjx, 16);
            fjy += __shfl_down_sync(0xFFFFFFFFu, fjy, 16);
            fjz += __shfl_down_sync(0xFFFFFFFFu, fjz, 16);
            fjx += __shfl_down_sync(0xFFFFFFFFu, fjx, 8);
            fjy += __shfl_down_sync(0xFFFFFFFFu, fjy, 8);
            fjz += __shfl_down_sync(0xFFFFFFFFu, fjz, 8);
            if (lane < 8) {
                int orig_j = __ldg(&cl_orig[cj * 8 + lane]);
                if (orig_j >= 0) {
                    if (fabsf(fjx) > 1.0e9f || fabsf(fjy) > 1.0e9f || fabsf(fjz) > 1.0e9f
                        || !isfinite(fjx) || !isfinite(fjy) || !isfinite(fjz)) {
                        atomicOr(err_flag, 4u);
                    } else {
                        if (fjx != 0.0f) atomicAdd(&forces_f32[3 * orig_j],     fjx);
                        if (fjy != 0.0f) atomicAdd(&forces_f32[3 * orig_j + 1], fjy);
                        if (fjz != 0.0f) atomicAdd(&forces_f32[3 * orig_j + 2], fjz);
                    }
                }
            }
        }

        // Reduce fi across the 8 j-lanes -> atomicAdd to forces_f32
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float sx = fix[k], sy = fiy[k], sz = fiz[k];
            sx += __shfl_down_sync(0xFFFFFFFFu, sx, 4);
            sy += __shfl_down_sync(0xFFFFFFFFu, sy, 4);
            sz += __shfl_down_sync(0xFFFFFFFFu, sz, 4);
            sx += __shfl_down_sync(0xFFFFFFFFu, sx, 2);
            sy += __shfl_down_sync(0xFFFFFFFFu, sy, 2);
            sz += __shfl_down_sync(0xFFFFFFFFu, sz, 2);
            sx += __shfl_down_sync(0xFFFFFFFFu, sx, 1);
            sy += __shfl_down_sync(0xFFFFFFFFu, sy, 1);
            sz += __shfl_down_sync(0xFFFFFFFFu, sz, 1);
            if (j_lane == 0) {
                int orig = cl_orig[ci * 8 + i_grp * 2 + k];
                if (orig >= 0) {
                    if (fabsf(sx) > 1.0e9f || fabsf(sy) > 1.0e9f || fabsf(sz) > 1.0e9f
                        || !isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
                        atomicOr(err_flag, 4u);
                    } else {
                        if (sx != 0.0f) atomicAdd(&forces_f32[3 * orig],     sx);
                        if (sy != 0.0f) atomicAdd(&forces_f32[3 * orig + 1], sy);
                        if (sz != 0.0f) atomicAdd(&forces_f32[3 * orig + 2], sz);
                    }
                }
            }
        }
    }

    if constexpr (CalcEnerVir) {
        __shared__ double s_red[kWarpsPerBlock][8];
        double acc[8] = {
            static_cast<double>(u_lj_loc), static_cast<double>(u_coul_loc),
            static_cast<double>(vxx), static_cast<double>(vyy), static_cast<double>(vzz),
            static_cast<double>(vxy), static_cast<double>(vxz), static_cast<double>(vyz)
        };
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            double v = acc[k];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) s_red[warp_in_blk][k] = v;
        }
        __syncthreads();
        if (warp_in_blk == 0 && lane < 8) {
            double sum = 0.0;
            for (int w = 0; w < kWarpsPerBlock; ++w) sum += s_red[w][lane];
            if (sum != 0.0) {
                if (lane == 0) atomicAdd(e_lj, sum);
                else if (lane == 1) atomicAdd(e_coul, sum);
                else atomicAdd(&vir6[lane - 2], sum);
            }
        }
    }
}

// Golden f64 multi-type LJ (pairwise C6/C12 matrix) + real-space Ewald + exact f64 virial
__global__ void k_nonbonded_sr_f64(
    const double* pos, const double* q, const int32_t* atype, int n,
    const double* pair_c6, const double* pair_c12, int n_types,
    const int32_t* excl_off, const int32_t* excl_idx,
    const int* cell_head, const int* cell_next, const int* atom_cell,
    int cx, int cy, int cz, int rx, int ry, int rz, CellMat cell,
    double rc, double beta, int coul_shift, int lj_shift, double lj_rswitch,
    double* forces, double* e_lj, double* e_coul, double* vir6, uint32_t* err_flag
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double xi = pos[3 * i], yi = pos[3 * i + 1], zi = pos[3 * i + 2];
    double qi = q[i];
    int ti_row = atype[i] * n_types;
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
    double vxx = 0.0, vyy = 0.0, vzz = 0.0, vxy = 0.0, vxz = 0.0, vyz = 0.0;

    bool full_x = (2 * rx + 1 >= cx);
    bool full_y = (2 * ry + 1 >= cy);
    bool full_z = (2 * rz + 1 >= cz);
    int dx_lo = full_x ? 0 : -rx, dx_hi = full_x ? (cx - 1) : rx;
    int dy_lo = full_y ? 0 : -ry, dy_hi = full_y ? (cy - 1) : ry;
    int dz_lo = full_z ? 0 : -rz, dz_hi = full_z ? (cz - 1) : rz;

    for (int dx_c = dx_lo; dx_c <= dx_hi; ++dx_c) {
        int nx = full_x ? dx_c : ((ix0 + dx_c % cx + cx) % cx);
        for (int dy_c = dy_lo; dy_c <= dy_hi; ++dy_c) {
            int ny = full_y ? dy_c : ((iy0 + dy_c % cy + cy) % cy);
            for (int dz_c = dz_lo; dz_c <= dz_hi; ++dz_c) {
                int nz = full_z ? dz_c : ((iz0 + dz_c % cz + cz) % cz);
                int j = cell_head[(nx * cy + ny) * cz + nz];
                while (j >= 0) {
                    if (j != i) {
                        double dx, dy, dz;
                        mic_vec(cell, xi - pos[3 * j], yi - pos[3 * j + 1], zi - pos[3 * j + 2], dx, dy, dz);
                        double r2 = dx * dx + dy * dy + dz * dz;
                        if (r2 < rc2) {
                            if (!is_excluded(i, j, excl_off, excl_idx)) {
                                if (r2 < 1e-12) { atomicOr(err_flag, 1u); return; }
                                double r = sqrt(r2);
                                double inv_r2 = 1.0 / r2;
                                int pidx = ti_row + atype[j];
                                double c6 = pair_c6[pidx];
                                double c12 = pair_c12[pidx];
                                double f_over_r = 0.0;
                                if (c6 > 0.0 || c12 > 0.0) {
                                    double inv_r6 = inv_r2 * inv_r2 * inv_r2;
                                    double u = (c12 * inv_r6 - c6) * inv_r6;
                                    double f_lj = (12.0 * c12 * inv_r6 - 6.0 * c6) * inv_r6 * inv_r2;
                                    if (lj_rswitch > 0.0) {
                                        double rc6 = rc * rc * rc;
                                        rc6 *= rc6;
                                        double w = rc - lj_rswitch;
                                        double u12 = c12 / (rc6 * rc6);
                                        double u6 = -c6 / rc6;
                                        double f12 = 12.0 * u12 / rc, s12 = -13.0 * f12 / rc;
                                        double f6  = 6.0 * u6 / rc,   s6  = -7.0 * f6 / rc;
                                        double a_sw = ((w * s12 - 3.0 * f12) + (w * s6 - 3.0 * f6)) / (w * w);
                                        double b_sw = ((2.0 * f12 - w * s12) + (2.0 * f6 - w * s6)) / (w * w * w);
                                        double sh = (u12 + u6) - a_sw * (w * w * w) / 3.0 - b_sw * (w * w * w * w) / 4.0;
                                        double x = fmax(0.0, r - lj_rswitch);
                                        u -= sh + (x * x * x) * (a_sw / 3.0 + x * b_sw / 4.0);
                                        f_lj += (x * x) * (a_sw + x * b_sw) / r;
                                    } else if (lj_shift) {
                                        double rc6 = rc * rc * rc;
                                        rc6 *= rc6;
                                        u -= c12 / (rc6 * rc6) - c6 / rc6;
                                    }
                                    u_lj_loc += 0.5 * u;
                                    f_over_r += f_lj;
                                }
                                double qq = kFElec * qi * q[j];
                                if (qq != 0.0) {
                                    double br = beta * r;
                                    double erfc_br = erfc(br);
                                    double gauss = two_beta_spi * exp(-br * br);
                                    u_coul_loc += 0.5 * qq * (erfc_br / r - c_shift);
                                    f_over_r += qq * (erfc_br / r + gauss) * inv_r2;
                                }
                                double fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
                                if (fabs(fpx) > kForceGuard || fabs(fpy) > kForceGuard || fabs(fpz) > kForceGuard
                                    || !isfinite(fpx) || !isfinite(fpy) || !isfinite(fpz)) {
                                    atomicOr(err_flag, 4u); return;
                                }
                                fx += fpx; fy += fpy; fz += fpz;
                                vxx -= 0.25 * dx * fpx; vyy -= 0.25 * dy * fpy; vzz -= 0.25 * dz * fpz;
                                vxy -= 0.25 * dx * fpy; vxz -= 0.25 * dx * fpz; vyz -= 0.25 * dy * fpz;
                            }
                        }
                    }
                    j = cell_next[j];
                }
            }
        }
    }
    forces[3 * i]     += fx;
    forces[3 * i + 1] += fy;
    forces[3 * i + 2] += fz;
    if (u_lj_loc != 0.0) atomicAdd(e_lj, u_lj_loc);
    if (u_coul_loc != 0.0) atomicAdd(e_coul, u_coul_loc);
    atomic_add_vir6(vir6, vxx, vyy, vzz, vxy, vxz, vyz);
}

// Fast FP32 Exclusions + 1-4 + Bonded + Film + Leapfrog (using float* forces_f32!)
template <bool CalcEnerVir>
__global__ void k_excl_f32(
    const float4* __restrict__ pos_f32, int n,
    const int32_t* __restrict__ excl_u_off, const int32_t* __restrict__ excl_u_idx,
    CellMatF cell, float beta,
    float* forces_f32, double* e_coul_excl, double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell_f;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float two_beta_spi = 2.0f * beta / sqrtf(kPiF);
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (i < n) {
        int start = excl_u_off[i], end = excl_u_off[i + 1];
        if (start < end) {
            float4 pi = __ldg(&pos_f32[i]);
            float fix = 0.0f, fiy = 0.0f, fiz = 0.0f;
            for (int k = start; k < end; ++k) {
                int j = excl_u_idx[k];
                float4 pj = __ldg(&pos_f32[j]);
                float qq = kFElecF * pi.w * pj.w;
                float dx, dy, dz;
                mic_vec_f(cell, pi.x - pj.x, pi.y - pj.y, pi.z - pj.z, dx, dy, dz);
                float r2 = dx*dx + dy*dy + dz*dz;
                if (r2 < 1e-10f) { atomicOr(err_flag, 1u); break; }
                float inv_r = rsqrtf(r2);
                float r = r2 * inv_r;
                float br = beta * r;
                float exp_m = __expf(-br * br);
                float t = __fdividef(1.0f, 1.0f + 0.3275911f * br);
                float erfc_br = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * exp_m;
                float erf_br = 1.0f - erfc_br;
                float gauss = two_beta_spi * exp_m;
                float f_over_r = qq * (-erf_br * inv_r + gauss) * (inv_r * inv_r);
                float fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
                fix += fpx; fiy += fpy; fiz += fpz;
                atomicAdd(&forces_f32[3*j], -fpx);
                atomicAdd(&forces_f32[3*j+1], -fpy);
                atomicAdd(&forces_f32[3*j+2], -fpz);
                if constexpr (CalcEnerVir) {
                    acc[0] += static_cast<double>(-qq * erf_br * inv_r);
                    acc[1] -= 0.5 * dx * fpx; acc[2] -= 0.5 * dy * fpy; acc[3] -= 0.5 * dz * fpz;
                    acc[4] -= 0.5 * dx * fpy; acc[5] -= 0.5 * dx * fpz; acc[6] -= 0.5 * dy * fpz;
                }
            }
            atomicAdd(&forces_f32[3*i], fix);
            atomicAdd(&forces_f32[3*i+1], fiy);
            atomicAdd(&forces_f32[3*i+2], fiz);
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_coul_excl, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcEnerVir>
__global__ void k_pairs14_f32(
    const float4* __restrict__ pos_f32,
    const Pair14Gpu* __restrict__ pairs, int n_pairs,
    CellMatF cell,
    float* forces_f32, double* e_lj14, double* e_coul_excl, double* vir6, uint32_t* err_flag,
    const GraphStepParams* __restrict__ d_gp = nullptr
) {
    if (d_gp) cell = d_gp->cell_f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (tid < n_pairs) {
        Pair14Gpu p = pairs[tid];
        float4 pi = __ldg(&pos_f32[p.i]), pj = __ldg(&pos_f32[p.j]);
        float dx, dy, dz;
        mic_vec_f(cell, pi.x - pj.x, pi.y - pj.y, pi.z - pj.z, dx, dy, dz);
        float r2 = dx*dx + dy*dy + dz*dz;
        if (r2 < 1e-10f) {
            atomicOr(err_flag, 1u);
        } else {
            float inv_r = rsqrtf(r2);
            float inv_r2 = inv_r * inv_r;
            float f_over_r = 0.0f;
            float c6 = static_cast<float>(p.c6), c12 = static_cast<float>(p.c12);
            if (c6 > 0.0f || c12 > 0.0f) {
                float inv_r6 = inv_r2 * inv_r2 * inv_r2;
                if constexpr (CalcEnerVir) acc[0] += static_cast<double>((c12 * inv_r6 - c6) * inv_r6);
                f_over_r += (12.0f * c12 * inv_r6 - 6.0f * c6) * inv_r6 * inv_r2;
            }
            float qq = kFElecF * pi.w * pj.w * static_cast<float>(p.fudge_qq);
            if (qq != 0.0f) {
                if constexpr (CalcEnerVir) acc[1] += static_cast<double>(qq * inv_r);
                f_over_r += qq * inv_r * inv_r2;
            }
            float fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
            atomicAdd(&forces_f32[3*p.i], fpx); atomicAdd(&forces_f32[3*p.i+1], fpy); atomicAdd(&forces_f32[3*p.i+2], fpz);
            atomicAdd(&forces_f32[3*p.j], -fpx); atomicAdd(&forces_f32[3*p.j+1], -fpy); atomicAdd(&forces_f32[3*p.j+2], -fpz);
            if constexpr (CalcEnerVir) {
                acc[2] -= 0.5 * dx * fpx; acc[3] -= 0.5 * dy * fpy; acc[4] -= 0.5 * dz * fpz;
                acc[5] -= 0.5 * dx * fpy; acc[6] -= 0.5 * dx * fpz; acc[7] -= 0.5 * dy * fpz;
            }
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[8] = {e_lj14, e_coul_excl, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<8>(acc, tgts);
    }
}

template <bool CalcEnerVir>
__global__ void k_res_bonds_f32(const double* __restrict__ pos, const BondGpu* __restrict__ bonds, int n_bonds,
                                CellMat cell,
                                float* forces_f32, double* e_bond, double* vir6,
                                const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell = d_gp->cell;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_bonds) {
        BondGpu b = bonds[idx];
        double dx, dy, dz;
        mic_vec(cell, pos[3*b.i] - pos[3*b.j], pos[3*b.i+1] - pos[3*b.j+1], pos[3*b.i+2] - pos[3*b.j+2], dx, dy, dz);
        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 >= 1e-12) {
            double r = sqrt(r2);
            double dr = r - b.r0;
            double f_over_r = -b.k * dr / r;
            float fpx = static_cast<float>(f_over_r * dx);
            float fpy = static_cast<float>(f_over_r * dy);
            float fpz = static_cast<float>(f_over_r * dz);
            atomicAdd(&forces_f32[3*b.i], fpx); atomicAdd(&forces_f32[3*b.i+1], fpy); atomicAdd(&forces_f32[3*b.i+2], fpz);
            atomicAdd(&forces_f32[3*b.j], -fpx); atomicAdd(&forces_f32[3*b.j+1], -fpy); atomicAdd(&forces_f32[3*b.j+2], -fpz);
            if constexpr (CalcEnerVir) {
                acc[0] = 0.5 * b.k * dr * dr;
                acc[1] = -0.5*dx*fpx; acc[2] = -0.5*dy*fpy; acc[3] = -0.5*dz*fpz;
                acc[4] = -0.5*dx*fpy; acc[5] = -0.5*dx*fpz; acc[6] = -0.5*dy*fpz;
            }
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_bond, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcEnerVir>
__global__ void k_res_angles_f32(const double* __restrict__ pos, const AngleGpu* __restrict__ angles, int n_angles,
                                 CellMatF cell,
                                 float* forces_f32, double* e_angle, double* vir6,
                                 const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell = d_gp->cell_f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_angles) {
        AngleGpu a = angles[idx];
        float r1x, r1y, r1z, r2x, r2y, r2z;
        mic_vec_f(cell,
                  static_cast<float>(pos[3*a.i] - pos[3*a.j]),
                  static_cast<float>(pos[3*a.i+1] - pos[3*a.j+1]),
                  static_cast<float>(pos[3*a.i+2] - pos[3*a.j+2]), r1x, r1y, r1z);
        mic_vec_f(cell,
                  static_cast<float>(pos[3*a.k] - pos[3*a.j]),
                  static_cast<float>(pos[3*a.k+1] - pos[3*a.j+1]),
                  static_cast<float>(pos[3*a.k+2] - pos[3*a.j+2]), r2x, r2y, r2z);
        float r1_2 = r1x*r1x + r1y*r1y + r1z*r1z;
        float r2_2 = r2x*r2x + r2y*r2y + r2z*r2z;
        if (r1_2 >= 1e-12f && r2_2 >= 1e-12f) {
            float inv_r1 = rsqrtf(r1_2), inv_r2 = rsqrtf(r2_2);
            float u1x = r1x*inv_r1, u1y = r1y*inv_r1, u1z = r1z*inv_r1;
            float u2x = r2x*inv_r2, u2y = r2y*inv_r2, u2z = r2z*inv_r2;
            float cos_t = fmaxf(-1.0f, fminf(1.0f, u1x*u2x + u1y*u2y + u1z*u2z));
            float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t*cos_t));
            if (sin_t >= 1e-6f) {
                float dt = acosf(cos_t) - static_cast<float>(a.theta0);
                float kt = static_cast<float>(a.k_theta);
                float pref = kt * dt / sin_t;
                float fix = pref*(u2x - cos_t*u1x)*inv_r1, fiy = pref*(u2y - cos_t*u1y)*inv_r1, fiz = pref*(u2z - cos_t*u1z)*inv_r1;
                float fkx = pref*(u1x - cos_t*u2x)*inv_r2, fky = pref*(u1y - cos_t*u2y)*inv_r2, fkz = pref*(u1z - cos_t*u2z)*inv_r2;
                atomicAdd(&forces_f32[3*a.i], fix); atomicAdd(&forces_f32[3*a.i+1], fiy); atomicAdd(&forces_f32[3*a.i+2], fiz);
                atomicAdd(&forces_f32[3*a.k], fkx); atomicAdd(&forces_f32[3*a.k+1], fky); atomicAdd(&forces_f32[3*a.k+2], fkz);
                atomicAdd(&forces_f32[3*a.j], -(fix+fkx)); atomicAdd(&forces_f32[3*a.j+1], -(fiy+fky)); atomicAdd(&forces_f32[3*a.j+2], -(fiz+fkz));
                if constexpr (CalcEnerVir) {
                    acc[0] = 0.5 * static_cast<double>(kt) * dt * dt;
                    acc[1] = -0.5*(r1x*fix + r2x*fkx); acc[2] = -0.5*(r1y*fiy + r2y*fky); acc[3] = -0.5*(r1z*fiz + r2z*fkz);
                    acc[4] = -0.5*(r1x*fiy + r2x*fky); acc[5] = -0.5*(r1x*fiz + r2x*fkz); acc[6] = -0.5*(r1y*fiz + r2y*fkz);
                }
            }
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_angle, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcEnerVir>
__global__ void k_res_ub_angles_f32(const double* __restrict__ pos, const UbAngleGpu* __restrict__ ub_angles,
                                    int n_ub, CellMat cell_d,
                                    float* forces_f32, double* e_angle, double* vir6,
                                    const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell_d = d_gp->cell;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_ub) {
        UbAngleGpu a = ub_angles[idx];
        double r1x, r1y, r1z, r2x, r2y, r2z;
        mic_vec(cell_d, pos[3*a.i]-pos[3*a.j], pos[3*a.i+1]-pos[3*a.j+1], pos[3*a.i+2]-pos[3*a.j+2], r1x, r1y, r1z);
        mic_vec(cell_d, pos[3*a.k]-pos[3*a.j], pos[3*a.k+1]-pos[3*a.j+1], pos[3*a.k+2]-pos[3*a.j+2], r2x, r2y, r2z);
        double fix = 0.0, fiy = 0.0, fiz = 0.0;
        double fkx = 0.0, fky = 0.0, fkz = 0.0;
        double u_loc = 0.0;
        if (a.k_theta != 0.0) {
            double r1_2 = r1x*r1x + r1y*r1y + r1z*r1z;
            double r2_2 = r2x*r2x + r2y*r2y + r2z*r2z;
            if (r1_2 >= 1e-24 && r2_2 >= 1e-24) {
                double inv_r1 = rsqrt(r1_2), inv_r2 = rsqrt(r2_2);
                double u1x = r1x*inv_r1, u1y = r1y*inv_r1, u1z = r1z*inv_r1;
                double u2x = r2x*inv_r2, u2y = r2y*inv_r2, u2z = r2z*inv_r2;
                double cos_t = fmax(-1.0, fmin(1.0, u1x*u2x + u1y*u2y + u1z*u2z));
                double sin_t = sqrt(fmax(0.0, 1.0 - cos_t*cos_t));
                if (sin_t >= 1e-10) {
                    double dt = acos(cos_t) - a.theta0;
                    double pref = a.k_theta * dt / sin_t;
                    fix += pref*(u2x - cos_t*u1x)*inv_r1;
                    fiy += pref*(u2y - cos_t*u1y)*inv_r1;
                    fiz += pref*(u2z - cos_t*u1z)*inv_r1;
                    fkx += pref*(u1x - cos_t*u2x)*inv_r2;
                    fky += pref*(u1y - cos_t*u2y)*inv_r2;
                    fkz += pref*(u1z - cos_t*u2z)*inv_r2;
                    u_loc += 0.5 * a.k_theta * dt * dt;
                }
            }
        }
        if (a.k_ub != 0.0) {
            double rik_x = r2x - r1x, rik_y = r2y - r1y, rik_z = r2z - r1z;
            double r13 = sqrt(rik_x*rik_x + rik_y*rik_y + rik_z*rik_z);
            if (r13 >= 1e-12) {
                double d13 = r13 - a.r13_0;
                double pref_ub = a.k_ub * d13 / r13;
                double fx_ub = pref_ub * rik_x, fy_ub = pref_ub * rik_y, fz_ub = pref_ub * rik_z;
                fix += fx_ub; fiy += fy_ub; fiz += fz_ub;
                fkx -= fx_ub; fky -= fy_ub; fkz -= fz_ub;
                u_loc += 0.5 * a.k_ub * d13 * d13;
            }
        }
        atomicAdd(&forces_f32[3*a.i], static_cast<float>(fix));
        atomicAdd(&forces_f32[3*a.i+1], static_cast<float>(fiy));
        atomicAdd(&forces_f32[3*a.i+2], static_cast<float>(fiz));
        atomicAdd(&forces_f32[3*a.k], static_cast<float>(fkx));
        atomicAdd(&forces_f32[3*a.k+1], static_cast<float>(fky));
        atomicAdd(&forces_f32[3*a.k+2], static_cast<float>(fkz));
        atomicAdd(&forces_f32[3*a.j], static_cast<float>(-(fix + fkx)));
        atomicAdd(&forces_f32[3*a.j+1], static_cast<float>(-(fiy + fky)));
        atomicAdd(&forces_f32[3*a.j+2], static_cast<float>(-(fiz + fkz)));
        if constexpr (CalcEnerVir) {
            acc[0] = u_loc;
            acc[1] = -0.5*(r1x*fix + r2x*fkx); acc[2] = -0.5*(r1y*fiy + r2y*fky); acc[3] = -0.5*(r1z*fiz + r2z*fkz);
            acc[4] = -0.5*(r1x*fiy + r2x*fky); acc[5] = -0.5*(r1x*fiz + r2x*fkz); acc[6] = -0.5*(r1y*fiz + r2y*fkz);
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_angle, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcEnerVir>
__global__ void k_res_dihedrals_f32(const double* __restrict__ pos, const DihedralGpu* __restrict__ dihs, int n_dihs,
                                    CellMatF cell,
                                    float* forces_f32, double* e_dih, double* vir6,
                                    const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell = d_gp->cell_f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_dihs) {
        DihedralGpu d = dihs[idx];
        float b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.i] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.i+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.i+2] - pos[3*d.j+2]), b1x, b1y, b1z);
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.k] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.k+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.k+2] - pos[3*d.j+2]), b2x, b2y, b2z);
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.l] - pos[3*d.k]),
                  static_cast<float>(pos[3*d.l+1] - pos[3*d.k+1]),
                  static_cast<float>(pos[3*d.l+2] - pos[3*d.k+2]), b3x, b3y, b3z);
        float mx = (-b1y)*b2z - (-b1z)*b2y, my = (-b1z)*b2x - (-b1x)*b2z, mz = (-b1x)*b2y - (-b1y)*b2x;
        float nx = b2y*b3z - b2z*b3y, ny = b2z*b3x - b2x*b3z, nz = b2x*b3y - b2y*b3x;
        float m2 = mx*mx + my*my + mz*mz, n2 = nx*nx + ny*ny + nz*nz, b2_2 = b2x*b2x + b2y*b2y + b2z*b2z;
        if (m2 >= 1e-16f && n2 >= 1e-16f && b2_2 >= 1e-16f) {
            float b2_len = sqrtf(b2_2);
            float phi = atan2f(b2_len * ((-b1x)*nx + (-b1y)*ny + (-b1z)*nz), mx*nx + my*ny + mz*nz);
            float arg = static_cast<float>(d.mult) * phi - static_cast<float>(d.phi0);
            float kp = static_cast<float>(d.k_phi);
            float sa, ca;
            __sincosf(arg, &sa, &ca);
            float du_dphi = -kp * static_cast<float>(d.mult) * sa;
            float fi_c = du_dphi * b2_len / m2;
            float fl_c = -du_dphi * b2_len / n2;
            float fix = fi_c*mx, fiy = fi_c*my, fiz = fi_c*mz;
            float flx = fl_c*nx, fly = fl_c*ny, flz = fl_c*nz;
            float c1 = ((-b1x)*b2x + (-b1y)*b2y + (-b1z)*b2z) / b2_2;
            float c2 = (b3x*b2x + b3y*b2y + b3z*b2z) / b2_2;
            float fjx = (-c1 - 1.0f)*fix + c2*flx, fjy = (-c1 - 1.0f)*fiy + c2*fly, fjz = (-c1 - 1.0f)*fiz + c2*flz;
            float fkx = -fix - fjx - flx, fky = -fiy - fjy - fly, fkz = -fiz - fjz - flz;
            atomicAdd(&forces_f32[3*d.i], fix); atomicAdd(&forces_f32[3*d.i+1], fiy); atomicAdd(&forces_f32[3*d.i+2], fiz);
            atomicAdd(&forces_f32[3*d.j], fjx); atomicAdd(&forces_f32[3*d.j+1], fjy); atomicAdd(&forces_f32[3*d.j+2], fjz);
            atomicAdd(&forces_f32[3*d.k], fkx); atomicAdd(&forces_f32[3*d.k+1], fky); atomicAdd(&forces_f32[3*d.k+2], fkz);
            atomicAdd(&forces_f32[3*d.l], flx); atomicAdd(&forces_f32[3*d.l+1], fly); atomicAdd(&forces_f32[3*d.l+2], flz);
            if constexpr (CalcEnerVir) {
                acc[0] = static_cast<double>(kp * (1.0f + ca));
                float rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
                acc[1] = -0.5*(b1x*fix + b2x*fkx + rlx*flx); acc[2] = -0.5*(b1y*fiy + b2y*fky + rly*fly); acc[3] = -0.5*(b1z*fiz + b2z*fkz + rlz*flz);
                acc[4] = -0.5*(b1x*fiy + b2x*fky + rlx*fly); acc[5] = -0.5*(b1x*fiz + b2x*fkz + rlx*flz); acc[6] = -0.5*(b1y*fiz + b2y*fkz + rly*flz);
            }
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_dih, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcEnerVir>
__global__ void k_res_rb_dihedrals_f32(const double* __restrict__ pos, const RbDihedralGpu* __restrict__ dihs, int n_dihs,
                                       CellMatF cell,
                                       float* forces_f32, double* e_dih, double* vir6,
                                       const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell = d_gp->cell_f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_dihs) {
        RbDihedralGpu d = dihs[idx];
        float b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.i] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.i+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.i+2] - pos[3*d.j+2]), b1x, b1y, b1z);
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.k] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.k+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.k+2] - pos[3*d.j+2]), b2x, b2y, b2z);
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.l] - pos[3*d.k]),
                  static_cast<float>(pos[3*d.l+1] - pos[3*d.k+1]),
                  static_cast<float>(pos[3*d.l+2] - pos[3*d.k+2]), b3x, b3y, b3z);
        float mx = (-b1y)*b2z - (-b1z)*b2y, my = (-b1z)*b2x - (-b1x)*b2z, mz = (-b1x)*b2y - (-b1y)*b2x;
        float nx = b2y*b3z - b2z*b3y, ny = b2z*b3x - b2x*b3z, nz = b2x*b3y - b2y*b3x;
        float m2 = mx*mx + my*my + mz*mz, n2 = nx*nx + ny*ny + nz*nz, b2_2 = b2x*b2x + b2y*b2y + b2z*b2z;
        if (m2 >= 1e-16f && n2 >= 1e-16f && b2_2 >= 1e-16f) {
            float b2_len = sqrtf(b2_2);
            float phi = atan2f(b2_len * ((-b1x)*nx + (-b1y)*ny + (-b1z)*nz), mx*nx + my*ny + mz*nz);
            float sphi, cphi;
            __sincosf(phi, &sphi, &cphi);
            float u = -cphi;
            float c1 = static_cast<float>(d.c[1]);
            float c2 = static_cast<float>(d.c[2]), c3 = static_cast<float>(d.c[3]);
            float c4 = static_cast<float>(d.c[4]), c5 = static_cast<float>(d.c[5]);
            float dv_du = c1 + u * (2.0f * c2 + u * (3.0f * c3 + u * (4.0f * c4 + 5.0f * u * c5)));
            float du_dphi = dv_du * sphi;
            float fi_c = du_dphi * b2_len / m2;
            float fl_c = -du_dphi * b2_len / n2;
            float fix = fi_c*mx, fiy = fi_c*my, fiz = fi_c*mz;
            float flx = fl_c*nx, fly = fl_c*ny, flz = fl_c*nz;
            float k1 = ((-b1x)*b2x + (-b1y)*b2y + (-b1z)*b2z) / b2_2;
            float k2 = (b3x*b2x + b3y*b2y + b3z*b2z) / b2_2;
            float fjx = (-k1 - 1.0f)*fix + k2*flx, fjy = (-k1 - 1.0f)*fiy + k2*fly, fjz = (-k1 - 1.0f)*fiz + k2*flz;
            float fkx = -fix - fjx - flx, fky = -fiy - fjy - fly, fkz = -fiz - fjz - flz;
            atomicAdd(&forces_f32[3*d.i], fix); atomicAdd(&forces_f32[3*d.i+1], fiy); atomicAdd(&forces_f32[3*d.i+2], fiz);
            atomicAdd(&forces_f32[3*d.j], fjx); atomicAdd(&forces_f32[3*d.j+1], fjy); atomicAdd(&forces_f32[3*d.j+2], fjz);
            atomicAdd(&forces_f32[3*d.k], fkx); atomicAdd(&forces_f32[3*d.k+1], fky); atomicAdd(&forces_f32[3*d.k+2], fkz);
            atomicAdd(&forces_f32[3*d.l], flx); atomicAdd(&forces_f32[3*d.l+1], fly); atomicAdd(&forces_f32[3*d.l+2], flz);
            if constexpr (CalcEnerVir) {
                float c0 = static_cast<float>(d.c[0]);
                float val = c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))));
                acc[0] = static_cast<double>(val);
                float rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
                acc[1] = -0.5*(b1x*fix + b2x*fkx + rlx*flx); acc[2] = -0.5*(b1y*fiy + b2y*fky + rly*fly); acc[3] = -0.5*(b1z*fiz + b2z*fkz + rlz*flz);
                acc[4] = -0.5*(b1x*fiy + b2x*fky + rlx*fly); acc[5] = -0.5*(b1x*fiz + b2x*fkz + rlx*flz); acc[6] = -0.5*(b1y*fiz + b2y*fkz + rly*flz);
            }
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_dih, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

template <bool CalcEnerVir>
__global__ void k_res_harm_impropers_f32(const double* __restrict__ pos, const HarmonicImproperGpu* __restrict__ imps, int n_imps,
                                         CellMatF cell,
                                         float* forces_f32, double* e_dih, double* vir6,
                                         const GraphStepParams* __restrict__ d_gp = nullptr) {
    if (d_gp) cell = d_gp->cell_f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    [[maybe_unused]] double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_imps) {
        HarmonicImproperGpu d = imps[idx];
        float b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.i] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.i+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.i+2] - pos[3*d.j+2]), b1x, b1y, b1z);
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.k] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.k+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.k+2] - pos[3*d.j+2]), b2x, b2y, b2z);
        mic_vec_f(cell,
                  static_cast<float>(pos[3*d.l] - pos[3*d.k]),
                  static_cast<float>(pos[3*d.l+1] - pos[3*d.k+1]),
                  static_cast<float>(pos[3*d.l+2] - pos[3*d.k+2]), b3x, b3y, b3z);
        float mx = (-b1y)*b2z - (-b1z)*b2y, my = (-b1z)*b2x - (-b1x)*b2z, mz = (-b1x)*b2y - (-b1y)*b2x;
        float nx = b2y*b3z - b2z*b3y, ny = b2z*b3x - b2x*b3z, nz = b2x*b3y - b2y*b3x;
        float m2 = mx*mx + my*my + mz*mz, n2 = nx*nx + ny*ny + nz*nz, b2_2 = b2x*b2x + b2y*b2y + b2z*b2z;
        if (m2 >= 1e-16f && n2 >= 1e-16f && b2_2 >= 1e-16f) {
            float b2_len = sqrtf(b2_2);
            float phi = atan2f(b2_len * ((-b1x)*nx + (-b1y)*ny + (-b1z)*nz), mx*nx + my*ny + mz*nz);
            float dxi = phi - static_cast<float>(d.xi0);
            const float two_pi_f = 2.0f * static_cast<float>(kPi);
            dxi -= two_pi_f * rintf(dxi / two_pi_f);
            float kx = static_cast<float>(d.k_xi);
            float du_dphi = kx * dxi;
            float fi_c = du_dphi * b2_len / m2;
            float fl_c = -du_dphi * b2_len / n2;
            float fix = fi_c*mx, fiy = fi_c*my, fiz = fi_c*mz;
            float flx = fl_c*nx, fly = fl_c*ny, flz = fl_c*nz;
            float k1 = ((-b1x)*b2x + (-b1y)*b2y + (-b1z)*b2z) / b2_2;
            float k2 = (b3x*b2x + b3y*b2y + b3z*b2z) / b2_2;
            float fjx = (-k1 - 1.0f)*fix + k2*flx, fjy = (-k1 - 1.0f)*fiy + k2*fly, fjz = (-k1 - 1.0f)*fiz + k2*flz;
            float fkx = -fix - fjx - flx, fky = -fiy - fjy - fly, fkz = -fiz - fjz - flz;
            atomicAdd(&forces_f32[3*d.i], fix); atomicAdd(&forces_f32[3*d.i+1], fiy); atomicAdd(&forces_f32[3*d.i+2], fiz);
            atomicAdd(&forces_f32[3*d.j], fjx); atomicAdd(&forces_f32[3*d.j+1], fjy); atomicAdd(&forces_f32[3*d.j+2], fjz);
            atomicAdd(&forces_f32[3*d.k], fkx); atomicAdd(&forces_f32[3*d.k+1], fky); atomicAdd(&forces_f32[3*d.k+2], fkz);
            atomicAdd(&forces_f32[3*d.l], flx); atomicAdd(&forces_f32[3*d.l+1], fly); atomicAdd(&forces_f32[3*d.l+2], flz);
            if constexpr (CalcEnerVir) {
                acc[0] = 0.5 * static_cast<double>(kx * dxi * dxi);
                float rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
                acc[1] = -0.5*(b1x*fix + b2x*fkx + rlx*flx); acc[2] = -0.5*(b1y*fiy + b2y*fky + rly*fly); acc[3] = -0.5*(b1z*fiz + b2z*fkz + rlz*flz);
                acc[4] = -0.5*(b1x*fiy + b2x*fky + rlx*fly); acc[5] = -0.5*(b1x*fiz + b2x*fkz + rlx*flz); acc[6] = -0.5*(b1y*fiz + b2y*fkz + rly*flz);
            }
        }
    }
    if constexpr (CalcEnerVir) {
        double* tgts[7] = {e_dih, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

// Exclusions + 1-4 (LJ-14 + Coul-14) + block-reduced exact virial (golden f64)
__global__ void k_excl_and_14(
    const double* pos, const double* q, int n,
    const int32_t* excl_off, const int32_t* excl_idx,
    const Pair14Gpu* pairs, int n_pairs,
    CellMat cell, double beta,
    double* forces, double* e_lj14, double* e_coul_excl, double* vir6, uint32_t* err_flag
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    double two_beta_spi = 2.0 * beta / sqrt(kPi);
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // [e_lj14, e_coul_excl, vxx..vyz]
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
                if (r2 < 1e-12) { atomicOr(err_flag, 1u); break; }
                double r = sqrt(r2);
                double br = beta * r;
                double erf_br = erf(br);
                double gauss = two_beta_spi * exp(-br * br);
                double f_over_r = qq * (-erf_br / r + gauss) / r2;
                double fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
                acc[1] += -qq * erf_br / r;
                atomicAdd(&forces[3*i], fpx); atomicAdd(&forces[3*i+1], fpy); atomicAdd(&forces[3*i+2], fpz);
                atomicAdd(&forces[3*j], -fpx); atomicAdd(&forces[3*j+1], -fpy); atomicAdd(&forces[3*j+2], -fpz);
                acc[2] -= 0.5 * dx * fpx; acc[3] -= 0.5 * dy * fpy; acc[4] -= 0.5 * dz * fpz;
                acc[5] -= 0.5 * dx * fpy; acc[6] -= 0.5 * dx * fpz; acc[7] -= 0.5 * dy * fpz;
            }
        }
    }
    if (tid < n_pairs) {
        Pair14Gpu p = pairs[tid];
        double dx, dy, dz;
        mic_vec(cell, pos[3*p.i]-pos[3*p.j], pos[3*p.i+1]-pos[3*p.j+1], pos[3*p.i+2]-pos[3*p.j+2], dx, dy, dz);
        double r2 = dx*dx + dy*dy + dz*dz;
        if (r2 < 1e-12) {
            atomicOr(err_flag, 1u);
        } else {
            double inv_r2 = 1.0 / r2;
            double f_over_r = 0.0;
            if (p.c6 > 0.0 || p.c12 > 0.0) {
                double inv_r6 = inv_r2 * inv_r2 * inv_r2;
                acc[0] += (p.c12 * inv_r6 - p.c6) * inv_r6;
                f_over_r += (12.0 * p.c12 * inv_r6 - 6.0 * p.c6) * inv_r6 * inv_r2;
            }
            double qq = kFElec * q[p.i] * q[p.j] * p.fudge_qq;
            if (qq != 0.0) {
                double r = sqrt(r2);
                acc[1] += qq / r;
                f_over_r += qq / (r * r2);
            }
            double fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
            atomicAdd(&forces[3*p.i], fpx); atomicAdd(&forces[3*p.i+1], fpy); atomicAdd(&forces[3*p.i+2], fpz);
            atomicAdd(&forces[3*p.j], -fpx); atomicAdd(&forces[3*p.j+1], -fpy); atomicAdd(&forces[3*p.j+2], -fpz);
            acc[2] -= 0.5 * dx * fpx; acc[3] -= 0.5 * dy * fpy; acc[4] -= 0.5 * dz * fpz;
            acc[5] -= 0.5 * dx * fpy; acc[6] -= 0.5 * dx * fpz; acc[7] -= 0.5 * dy * fpz;
        }
    }
    double* tgts[8] = {e_lj14, e_coul_excl, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
    block_reduce_add_256<8>(acc, tgts);
}

// Resident Bonded Kernels + block-reduced exact virial
__global__ void k_res_bonds(const double* pos, const BondGpu* bonds, int n_bonds,
                            CellMat cell, double* forces, double* e_bond, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_bonds) {
        BondGpu b = bonds[idx];
        double dx, dy, dz;
        mic_vec(cell, pos[3*b.i]-pos[3*b.j], pos[3*b.i+1]-pos[3*b.j+1], pos[3*b.i+2]-pos[3*b.j+2], dx, dy, dz);
        double r = sqrt(dx*dx + dy*dy + dz*dz);
        if (r >= 1e-12) {
            double dr = r - b.r0;
            double f_over_r = -b.k * dr / r;
            double fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
            acc[0] = 0.5 * b.k * dr * dr;
            atomicAdd(&forces[3*b.i], fpx); atomicAdd(&forces[3*b.i+1], fpy); atomicAdd(&forces[3*b.i+2], fpz);
            atomicAdd(&forces[3*b.j], -fpx); atomicAdd(&forces[3*b.j+1], -fpy); atomicAdd(&forces[3*b.j+2], -fpz);
            acc[1] = -0.5*dx*fpx; acc[2] = -0.5*dy*fpy; acc[3] = -0.5*dz*fpz;
            acc[4] = -0.5*dx*fpy; acc[5] = -0.5*dx*fpz; acc[6] = -0.5*dy*fpz;
        }
    }
    double* tgts[7] = {e_bond, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
    block_reduce_add_256<7>(acc, tgts);
}

__global__ void k_res_angles(const double* pos, const AngleGpu* angles, int n_angles,
                             CellMat cell, double* forces, double* e_angle, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_angles) {
        AngleGpu a = angles[idx];
        double r1x, r1y, r1z, r2x, r2y, r2z;
        mic_vec(cell, pos[3*a.i]-pos[3*a.j], pos[3*a.i+1]-pos[3*a.j+1], pos[3*a.i+2]-pos[3*a.j+2], r1x, r1y, r1z);
        mic_vec(cell, pos[3*a.k]-pos[3*a.j], pos[3*a.k+1]-pos[3*a.j+1], pos[3*a.k+2]-pos[3*a.j+2], r2x, r2y, r2z);
        double r1 = sqrt(r1x*r1x + r1y*r1y + r1z*r1z);
        double r2 = sqrt(r2x*r2x + r2y*r2y + r2z*r2z);
        if (r1 >= 1e-12 && r2 >= 1e-12) {
            double u1x = r1x/r1, u1y = r1y/r1, u1z = r1z/r1;
            double u2x = r2x/r2, u2y = r2y/r2, u2z = r2z/r2;
            double cos_t = fmax(-1.0, fmin(1.0, u1x*u2x + u1y*u2y + u1z*u2z));
            double sin_t = sqrt(fmax(0.0, 1.0 - cos_t*cos_t));
            if (sin_t >= 1e-10) {
                double dt = acos(cos_t) - a.theta0;
                double pref = a.k_theta * dt / sin_t;
                double fix = pref*(u2x - cos_t*u1x)/r1, fiy = pref*(u2y - cos_t*u1y)/r1, fiz = pref*(u2z - cos_t*u1z)/r1;
                double fkx = pref*(u1x - cos_t*u2x)/r2, fky = pref*(u1y - cos_t*u2y)/r2, fkz = pref*(u1z - cos_t*u2z)/r2;
                acc[0] = 0.5 * a.k_theta * dt * dt;
                atomicAdd(&forces[3*a.i], fix); atomicAdd(&forces[3*a.i+1], fiy); atomicAdd(&forces[3*a.i+2], fiz);
                atomicAdd(&forces[3*a.k], fkx); atomicAdd(&forces[3*a.k+1], fky); atomicAdd(&forces[3*a.k+2], fkz);
                atomicAdd(&forces[3*a.j], -(fix+fkx)); atomicAdd(&forces[3*a.j+1], -(fiy+fky)); atomicAdd(&forces[3*a.j+2], -(fiz+fkz));
                acc[1] = -0.5*(r1x*fix + r2x*fkx); acc[2] = -0.5*(r1y*fiy + r2y*fky); acc[3] = -0.5*(r1z*fiz + r2z*fkz);
                acc[4] = -0.5*(r1x*fiy + r2x*fky); acc[5] = -0.5*(r1x*fiz + r2x*fkz); acc[6] = -0.5*(r1y*fiz + r2y*fkz);
            }
        }
    }
    double* tgts[7] = {e_angle, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
    block_reduce_add_256<7>(acc, tgts);
}

__global__ void k_res_ub_angles(const double* pos, const UbAngleGpu* ub_angles, int n_ub,
                                CellMat cell, double* forces, double* e_angle, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_ub) {
        UbAngleGpu a = ub_angles[idx];
        double r1x, r1y, r1z, r2x, r2y, r2z;
        mic_vec(cell, pos[3*a.i]-pos[3*a.j], pos[3*a.i+1]-pos[3*a.j+1], pos[3*a.i+2]-pos[3*a.j+2], r1x, r1y, r1z);
        mic_vec(cell, pos[3*a.k]-pos[3*a.j], pos[3*a.k+1]-pos[3*a.j+1], pos[3*a.k+2]-pos[3*a.j+2], r2x, r2y, r2z);
        double fix = 0.0, fiy = 0.0, fiz = 0.0;
        double fkx = 0.0, fky = 0.0, fkz = 0.0;
        double u_loc = 0.0;
        if (a.k_theta != 0.0) {
            double r1 = sqrt(r1x*r1x + r1y*r1y + r1z*r1z);
            double r2 = sqrt(r2x*r2x + r2y*r2y + r2z*r2z);
            if (r1 >= 1e-12 && r2 >= 1e-12) {
                double u1x = r1x/r1, u1y = r1y/r1, u1z = r1z/r1;
                double u2x = r2x/r2, u2y = r2y/r2, u2z = r2z/r2;
                double cos_t = fmax(-1.0, fmin(1.0, u1x*u2x + u1y*u2y + u1z*u2z));
                double sin_t = sqrt(fmax(0.0, 1.0 - cos_t*cos_t));
                if (sin_t >= 1e-10) {
                    double dt = acos(cos_t) - a.theta0;
                    double pref = a.k_theta * dt / sin_t;
                    fix += pref*(u2x - cos_t*u1x)/r1;
                    fiy += pref*(u2y - cos_t*u1y)/r1;
                    fiz += pref*(u2z - cos_t*u1z)/r1;
                    fkx += pref*(u1x - cos_t*u2x)/r2;
                    fky += pref*(u1y - cos_t*u2y)/r2;
                    fkz += pref*(u1z - cos_t*u2z)/r2;
                    u_loc += 0.5 * a.k_theta * dt * dt;
                }
            }
        }
        if (a.k_ub != 0.0) {
            double rik_x = r2x - r1x, rik_y = r2y - r1y, rik_z = r2z - r1z;
            double r13 = sqrt(rik_x*rik_x + rik_y*rik_y + rik_z*rik_z);
            if (r13 >= 1e-12) {
                double d13 = r13 - a.r13_0;
                double pref_ub = a.k_ub * d13 / r13;
                double fx_ub = pref_ub * rik_x, fy_ub = pref_ub * rik_y, fz_ub = pref_ub * rik_z;
                fix += fx_ub; fiy += fy_ub; fiz += fz_ub;
                fkx -= fx_ub; fky -= fy_ub; fkz -= fz_ub;
                u_loc += 0.5 * a.k_ub * d13 * d13;
            }
        }
        acc[0] = u_loc;
        atomicAdd(&forces[3*a.i], fix); atomicAdd(&forces[3*a.i+1], fiy); atomicAdd(&forces[3*a.i+2], fiz);
        atomicAdd(&forces[3*a.k], fkx); atomicAdd(&forces[3*a.k+1], fky); atomicAdd(&forces[3*a.k+2], fkz);
        atomicAdd(&forces[3*a.j], -(fix+fkx)); atomicAdd(&forces[3*a.j+1], -(fiy+fky)); atomicAdd(&forces[3*a.j+2], -(fiz+fkz));
        acc[1] = -0.5*(r1x*fix + r2x*fkx); acc[2] = -0.5*(r1y*fiy + r2y*fky); acc[3] = -0.5*(r1z*fiz + r2z*fkz);
        acc[4] = -0.5*(r1x*fiy + r2x*fky); acc[5] = -0.5*(r1x*fiz + r2x*fkz); acc[6] = -0.5*(r1y*fiz + r2y*fkz);
    }
    double* tgts[7] = {e_angle, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
    block_reduce_add_256<7>(acc, tgts);
}

__global__ void k_res_dihedrals(const double* pos, const DihedralGpu* dihs, int n_dihs,
                                CellMat cell, double* forces, double* e_dih, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_dihs) {
        DihedralGpu d = dihs[idx];
        double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        mic_vec(cell, pos[3*d.i]-pos[3*d.j], pos[3*d.i+1]-pos[3*d.j+1], pos[3*d.i+2]-pos[3*d.j+2], b1x, b1y, b1z);
        mic_vec(cell, pos[3*d.k]-pos[3*d.j], pos[3*d.k+1]-pos[3*d.j+1], pos[3*d.k+2]-pos[3*d.j+2], b2x, b2y, b2z);
        mic_vec(cell, pos[3*d.l]-pos[3*d.k], pos[3*d.l+1]-pos[3*d.k+1], pos[3*d.l+2]-pos[3*d.k+2], b3x, b3y, b3z);
        double mx = (-b1y)*b2z - (-b1z)*b2y, my = (-b1z)*b2x - (-b1x)*b2z, mz = (-b1x)*b2y - (-b1y)*b2x;
        double nx = b2y*b3z - b2z*b3y, ny = b2z*b3x - b2x*b3z, nz = b2x*b3y - b2y*b3x;
        double m2 = mx*mx + my*my + mz*mz, n2 = nx*nx + ny*ny + nz*nz, b2_2 = b2x*b2x + b2y*b2y + b2z*b2z;
        if (m2 >= 1e-20 && n2 >= 1e-20 && b2_2 >= 1e-20) {
            double b2_len = sqrt(b2_2);
            double phi = atan2(b2_len * ((-b1x)*nx + (-b1y)*ny + (-b1z)*nz), mx*nx + my*ny + mz*nz);
            double arg = static_cast<double>(d.mult) * phi - d.phi0;
            acc[0] = d.k_phi * (1.0 + cos(arg));
            double du_dphi = -d.k_phi * static_cast<double>(d.mult) * sin(arg);
            double fi_c = du_dphi * b2_len / m2;
            double fl_c = -du_dphi * b2_len / n2;
            double fix = fi_c*mx, fiy = fi_c*my, fiz = fi_c*mz;
            double flx = fl_c*nx, fly = fl_c*ny, flz = fl_c*nz;
            double c1 = ((-b1x)*b2x + (-b1y)*b2y + (-b1z)*b2z) / b2_2;
            double c2 = (b3x*b2x + b3y*b2y + b3z*b2z) / b2_2;
            double fjx = (-c1 - 1.0)*fix + c2*flx, fjy = (-c1 - 1.0)*fiy + c2*fly, fjz = (-c1 - 1.0)*fiz + c2*flz;
            double fkx = -fix - fjx - flx, fky = -fiy - fjy - fly, fkz = -fiz - fjz - flz;
            atomicAdd(&forces[3*d.i], fix); atomicAdd(&forces[3*d.i+1], fiy); atomicAdd(&forces[3*d.i+2], fiz);
            atomicAdd(&forces[3*d.j], fjx); atomicAdd(&forces[3*d.j+1], fjy); atomicAdd(&forces[3*d.j+2], fjz);
            atomicAdd(&forces[3*d.k], fkx); atomicAdd(&forces[3*d.k+1], fky); atomicAdd(&forces[3*d.k+2], fkz);
            atomicAdd(&forces[3*d.l], flx); atomicAdd(&forces[3*d.l+1], fly); atomicAdd(&forces[3*d.l+2], flz);
            double rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
            acc[1] = -0.5*(b1x*fix + b2x*fkx + rlx*flx); acc[2] = -0.5*(b1y*fiy + b2y*fky + rly*fly); acc[3] = -0.5*(b1z*fiz + b2z*fkz + rlz*flz);
            acc[4] = -0.5*(b1x*fiy + b2x*fky + rlx*fly); acc[5] = -0.5*(b1x*fiz + b2x*fkz + rlx*flz); acc[6] = -0.5*(b1y*fiz + b2y*fkz + rly*flz);
        }
    }
    double* tgts[7] = {e_dih, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
    block_reduce_add_256<7>(acc, tgts);
}

__global__ void k_res_rb_dihedrals(const double* pos, const RbDihedralGpu* dihs, int n_dihs,
                                   CellMat cell, double* forces, double* e_dih, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_dihs) {
        RbDihedralGpu d = dihs[idx];
        double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        mic_vec(cell, pos[3*d.i]-pos[3*d.j], pos[3*d.i+1]-pos[3*d.j+1], pos[3*d.i+2]-pos[3*d.j+2], b1x, b1y, b1z);
        mic_vec(cell, pos[3*d.k]-pos[3*d.j], pos[3*d.k+1]-pos[3*d.j+1], pos[3*d.k+2]-pos[3*d.j+2], b2x, b2y, b2z);
        mic_vec(cell, pos[3*d.l]-pos[3*d.k], pos[3*d.l+1]-pos[3*d.k+1], pos[3*d.l+2]-pos[3*d.k+2], b3x, b3y, b3z);
        double mx = (-b1y)*b2z - (-b1z)*b2y, my = (-b1z)*b2x - (-b1x)*b2z, mz = (-b1x)*b2y - (-b1y)*b2x;
        double nx = b2y*b3z - b2z*b3y, ny = b2z*b3x - b2x*b3z, nz = b2x*b3y - b2y*b3x;
        double m2 = mx*mx + my*my + mz*mz, n2 = nx*nx + ny*ny + nz*nz, b2_2 = b2x*b2x + b2y*b2y + b2z*b2z;
        if (m2 >= 1e-20 && n2 >= 1e-20 && b2_2 >= 1e-20) {
            double b2_len = sqrt(b2_2);
            double phi = atan2(b2_len * ((-b1x)*nx + (-b1y)*ny + (-b1z)*nz), mx*nx + my*ny + mz*nz);
            double u = -cos(phi);
            acc[0] = d.c[0] + u * (d.c[1] + u * (d.c[2] + u * (d.c[3] + u * (d.c[4] + u * d.c[5]))));
            double dv_du = d.c[1] + u * (2.0 * d.c[2] + u * (3.0 * d.c[3] + u * (4.0 * d.c[4] + 5.0 * u * d.c[5])));
            double du_dphi = dv_du * sin(phi);
            double fi_c = du_dphi * b2_len / m2;
            double fl_c = -du_dphi * b2_len / n2;
            double fix = fi_c*mx, fiy = fi_c*my, fiz = fi_c*mz;
            double flx = fl_c*nx, fly = fl_c*ny, flz = fl_c*nz;
            double k1 = ((-b1x)*b2x + (-b1y)*b2y + (-b1z)*b2z) / b2_2;
            double k2 = (b3x*b2x + b3y*b2y + b3z*b2z) / b2_2;
            double fjx = (-k1 - 1.0)*fix + k2*flx, fjy = (-k1 - 1.0)*fiy + k2*fly, fjz = (-k1 - 1.0)*fiz + k2*flz;
            double fkx = -fix - fjx - flx, fky = -fiy - fjy - fly, fkz = -fiz - fjz - flz;
            atomicAdd(&forces[3*d.i], fix); atomicAdd(&forces[3*d.i+1], fiy); atomicAdd(&forces[3*d.i+2], fiz);
            atomicAdd(&forces[3*d.j], fjx); atomicAdd(&forces[3*d.j+1], fjy); atomicAdd(&forces[3*d.j+2], fjz);
            atomicAdd(&forces[3*d.k], fkx); atomicAdd(&forces[3*d.k+1], fky); atomicAdd(&forces[3*d.k+2], fkz);
            atomicAdd(&forces[3*d.l], flx); atomicAdd(&forces[3*d.l+1], fly); atomicAdd(&forces[3*d.l+2], flz);
            double rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
            acc[1] = -0.5*(b1x*fix + b2x*fkx + rlx*flx); acc[2] = -0.5*(b1y*fiy + b2y*fky + rly*fly); acc[3] = -0.5*(b1z*fiz + b2z*fkz + rlz*flz);
            acc[4] = -0.5*(b1x*fiy + b2x*fky + rlx*fly); acc[5] = -0.5*(b1x*fiz + b2x*fkz + rlx*flz); acc[6] = -0.5*(b1y*fiz + b2y*fkz + rly*flz);
        }
    }
    double* tgts[7] = {e_dih, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
    block_reduce_add_256<7>(acc, tgts);
}

__global__ void k_res_harm_impropers(const double* pos, const HarmonicImproperGpu* imps, int n_imps,
                                     CellMat cell, double* forces, double* e_dih, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_imps) {
        HarmonicImproperGpu d = imps[idx];
        double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        mic_vec(cell, pos[3*d.i]-pos[3*d.j], pos[3*d.i+1]-pos[3*d.j+1], pos[3*d.i+2]-pos[3*d.j+2], b1x, b1y, b1z);
        mic_vec(cell, pos[3*d.k]-pos[3*d.j], pos[3*d.k+1]-pos[3*d.j+1], pos[3*d.k+2]-pos[3*d.j+2], b2x, b2y, b2z);
        mic_vec(cell, pos[3*d.l]-pos[3*d.k], pos[3*d.l+1]-pos[3*d.k+1], pos[3*d.l+2]-pos[3*d.k+2], b3x, b3y, b3z);
        double mx = (-b1y)*b2z - (-b1z)*b2y, my = (-b1z)*b2x - (-b1x)*b2z, mz = (-b1x)*b2y - (-b1y)*b2x;
        double nx = b2y*b3z - b2z*b3y, ny = b2z*b3x - b2x*b3z, nz = b2x*b3y - b2y*b3x;
        double m2 = mx*mx + my*my + mz*mz, n2 = nx*nx + ny*ny + nz*nz, b2_2 = b2x*b2x + b2y*b2y + b2z*b2z;
        if (m2 >= 1e-20 && n2 >= 1e-20 && b2_2 >= 1e-20) {
            double b2_len = sqrt(b2_2);
            double phi = atan2(b2_len * ((-b1x)*nx + (-b1y)*ny + (-b1z)*nz), mx*nx + my*ny + mz*nz);
            double dxi = phi - d.xi0;
            const double two_pi = 2.0 * kPi;
            dxi -= two_pi * rint(dxi / two_pi);
            acc[0] = 0.5 * d.k_xi * dxi * dxi;
            double du_dphi = d.k_xi * dxi;
            double fi_c = du_dphi * b2_len / m2;
            double fl_c = -du_dphi * b2_len / n2;
            double fix = fi_c*mx, fiy = fi_c*my, fiz = fi_c*mz;
            double flx = fl_c*nx, fly = fl_c*ny, flz = fl_c*nz;
            double k1 = ((-b1x)*b2x + (-b1y)*b2y + (-b1z)*b2z) / b2_2;
            double k2 = (b3x*b2x + b3y*b2y + b3z*b2z) / b2_2;
            double fjx = (-k1 - 1.0)*fix + k2*flx, fjy = (-k1 - 1.0)*fiy + k2*fly, fjz = (-k1 - 1.0)*fiz + k2*flz;
            double fkx = -fix - fjx - flx, fky = -fiy - fjy - fly, fkz = -fiz - fjz - flz;
            atomicAdd(&forces[3*d.i], fix); atomicAdd(&forces[3*d.i+1], fiy); atomicAdd(&forces[3*d.i+2], fiz);
            atomicAdd(&forces[3*d.j], fjx); atomicAdd(&forces[3*d.j+1], fjy); atomicAdd(&forces[3*d.j+2], fjz);
            atomicAdd(&forces[3*d.k], fkx); atomicAdd(&forces[3*d.k+1], fky); atomicAdd(&forces[3*d.k+2], fkz);
            atomicAdd(&forces[3*d.l], flx); atomicAdd(&forces[3*d.l+1], fly); atomicAdd(&forces[3*d.l+2], flz);
            double rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
            acc[1] = -0.5*(b1x*fix + b2x*fkx + rlx*flx); acc[2] = -0.5*(b1y*fiy + b2y*fky + rly*fly); acc[3] = -0.5*(b1z*fiz + b2z*fkz + rlz*flz);
            acc[4] = -0.5*(b1x*fiy + b2x*fky + rlx*fly); acc[5] = -0.5*(b1x*fiz + b2x*fkz + rlx*flz); acc[6] = -0.5*(b1y*fiz + b2y*fkz + rly*flz);
        }
    }
    double* tgts[7] = {e_dih, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
    block_reduce_add_256<7>(acc, tgts);
}

// ============================================================================
