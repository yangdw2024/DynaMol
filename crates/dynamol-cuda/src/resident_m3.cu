// GPU-resident full-force-field MD engine for DynaMol v1.2:
// - Dual precision modes:
//   * fast_mode = 0: Pure f64 golden accuracy (CUFFT_Z2Z + f64 nonbonded + exact f64 virial,
//                    matches gmx_d energies to ~1e-7 kJ/mol and virial to ~1e-5 kJ/mol)
//   * fast_mode = 1: High-throughput 8x8 Spatial Cluster-Tiled Mixed FP32/f64 production mode:
//                    per-cell 8-atom spatial clusters, AABB cluster-pair neighbor list with
//                    64-bit exclusion/padding bitmask, precomputed LJ pair table, shared-memory
//                    warp-tiled fused LJ + erfcf Ewald + virial kernel, block-reduced CUFFT_C2C SPME
// - Exact GPU virial tensor (NB + Excl/1-4 + Bonded + SPME recip + 3dc + Dual 9-3 Z-walls)
//   and directional kinetic energy (ke_xx, ke_yy, ke_zz) for exact C-rescale barostat
// - Hardware guards: ERR_OVERLAP(1), ERR_FORCE_OVERFLOW(4), ERR_SLAB_CROSS(8),
//                    ERR_WALL_PENETRATION(16), ERR_NBLIST_OVERFLOW(64)

#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

namespace resident {

constexpr double kPi = 3.14159265358979323846;
constexpr float kPiF = 3.14159265358979323846f;
constexpr double kFElec = 138.935457644382;
constexpr float kFElecF = 138.935457644382f;
constexpr double kWallHardGuardNm = 0.05;
constexpr double kForceGuard = 1.0e9;
constexpr int kMaxCjPerCluster = 512;
constexpr int kWarpsPerBlock = 8; // 256 threads/block for higher Blackwell SM occupancy

// Layout of d_energies (21 doubles):
//   [0]=bond, [1]=angle, [2]=dihedral, [3]=lj_sr, [4]=lj_14,
//   [5]=coul_sr, [6]=coul_excl_14, [7]=coul_recip, [8]=slab_3dc, [9]=z_walls,
//   [10]=mz, [11]=ke,
//   [12..17]=virial [xx, yy, zz, xy, xz, yz],
//   [18..20]=ke_diag [ke_xx, ke_yy, ke_zz]
constexpr int kNumEnergySlots = 21;
constexpr int kVirOff = 12;
constexpr int kKeDiagOff = 18;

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

__device__ __forceinline__ void atomic_add_vir6(double* vir, double xx, double yy, double zz,
                                                double xy, double xz, double yz) {
    atomicAdd(&vir[0], xx);
    atomicAdd(&vir[1], yy);
    atomicAdd(&vir[2], zz);
    atomicAdd(&vir[3], xy);
    atomicAdd(&vir[4], xz);
    atomicAdd(&vir[5], yz);
}

// Block-level reduction for 256-thread blocks (8 warps) over N_CH channels
template <int N_CH>
__device__ __forceinline__ void block_reduce_add_256(double acc[N_CH], double* targets[N_CH]) {
    __shared__ double s_red[8][N_CH];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int k = 0; k < N_CH; ++k) {
        double v = acc[k];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) s_red[warp_id][k] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < N_CH) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
        if (sum != 0.0 && targets[lane] != nullptr) {
            atomicAdd(targets[lane], sum);
        }
    }
}

// ============================================================================
// Spatial Cell-List & 8x8 Cluster Formation (Strict Per-Cell Clusters)
// ============================================================================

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

// Step 1 of cluster build: count atoms per cell
__global__ void k_count_cells(const double* pos, int n, CellMat cell,
                              int cx, int cy, int cz, int* cell_count, int* atom_cell) {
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
    atomicAdd(&cell_count[cid], 1);
}

// Step 2: Single-thread prefix sum over n_cells (n_cells is typically 30..4000, < 0.02 ms)
__global__ void k_prefix_cells_to_clusters(const int* cell_count, int n_cells,
                                           int* cell_cl_start, int* cell_cl_count,
                                           int* cell_write_pos, int* d_n_clusters) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int cl_off = 0;
    for (int c = 0; c < n_cells; ++c) {
        int cnt = cell_count[c];
        int ncl = (cnt + 7) >> 3;
        cell_cl_start[c] = cl_off;
        cell_cl_count[c] = ncl;
        cell_write_pos[c] = cl_off * 8;
        cl_off += ncl;
    }
    *d_n_clusters = cl_off;
}

// Step 3: Scatter atom indices into per-cell padded cluster slots
__global__ void k_scatter_clusters(const int* atom_cell, int n, int* cell_write_pos,
                                   int32_t* cl_orig, int32_t* cl_cell) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int cid = atom_cell[i];
    int slot = atomicAdd(&cell_write_pos[cid], 1);
    cl_orig[slot] = i;
    cl_cell[slot >> 3] = cid;
}

// Step 4: Pack cluster coordinates, types, and AABB bounding boxes (also run every step for pos)
__global__ void k_pack_clusters_pos_and_bb(
    const double* pos, const double* q, const int32_t* atype,
    const int32_t* cl_orig, const int* d_n_clusters,
    float ax, float by, float cz_box,
    float4* cl_pos, int32_t* cl_atype,
    float4* cl_bb_min, float4* cl_bb_max, int update_bb
) {
    int n_cl = *d_n_clusters;
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= n_cl) return;
    float inv_ax = 1.0f / ax, inv_by = 1.0f / by, inv_cz = 1.0f / cz_box;
    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
    int base = ci * 8;
    for (int lane = 0; lane < 8; ++lane) {
        int orig = cl_orig[base + lane];
        if (orig >= 0) {
            float x = static_cast<float>(pos[3 * orig]);
            float y = static_cast<float>(pos[3 * orig + 1]);
            float z = static_cast<float>(pos[3 * orig + 2]);
            // Wrap into [0, L) so cluster AABB is tight inside its cell
            x -= ax * floorf(x * inv_ax);
            y -= by * floorf(y * inv_by);
            z -= cz_box * floorf(z * inv_cz);
            cl_pos[base + lane] = make_float4(x, y, z, static_cast<float>(q[orig]));
            if (update_bb) {
                cl_atype[base + lane] = atype[orig];
                if (x < minx) minx = x; if (x > maxx) maxx = x;
                if (y < miny) miny = y; if (y > maxy) maxy = y;
                if (z < minz) minz = z; if (z > maxz) maxz = z;
            }
        } else {
            cl_pos[base + lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (update_bb) cl_atype[base + lane] = -1;
        }
    }
    if (update_bb) {
        cl_bb_min[ci] = make_float4(minx, miny, minz, 0.0f);
        cl_bb_max[ci] = make_float4(maxx, maxy, maxz, 0.0f);
    }
}

__device__ __forceinline__ float aabb_periodic_dist_1d(float amin, float amax,
                                                       float bmin, float bmax,
                                                       float L, float inv_L) {
    float ca = 0.5f * (amin + amax), ha = 0.5f * (amax - amin);
    float cb = 0.5f * (bmin + bmax), hb = 0.5f * (bmax - bmin);
    float d = fabsf(ca - cb - L * rintf((ca - cb) * inv_L)) - (ha + hb);
    return (d > 0.0f) ? d : 0.0f;
}

// Step 5: Build HALF-LIST (cj >= ci) cluster-pair neighbor list + 64-bit exclusion/padding bitmask
__global__ void k_build_cluster_nblist(
    const int* d_n_clusters,
    const int32_t* cl_orig, const int32_t* cl_cell,
    const float4* cl_bb_min, const float4* cl_bb_max,
    const int* cell_cl_start, const int* cell_cl_count,
    const int32_t* excl_off, const int32_t* excl_idx,
    int cx, int cy, int cz, int rx, int ry, int rz,
    float ax, float by, float cz_box, float rlist2,
    int32_t* cj_count, int32_t* cj_list, uint64_t* cj_excl, uint32_t* err_flag
) {
    int n_cl = *d_n_clusters;
    int ci = blockIdx.x * blockDim.x + threadIdx.x;
    if (ci >= n_cl) return;
    int cid = cl_cell[ci];
    int iz0 = cid % cz;
    int tmp = cid / cz;
    int iy0 = tmp % cy;
    int ix0 = tmp / cy;
    float inv_ax = 1.0f / ax, inv_by = 1.0f / by, inv_cz = 1.0f / cz_box;

    float4 amin = cl_bb_min[ci], amax = cl_bb_max[ci];
    int orig_i[8], emin_i[8], emax_i[8];
    for (int a = 0; a < 8; ++a) {
        int oi = cl_orig[ci * 8 + a];
        orig_i[a] = oi;
        if (oi >= 0 && excl_off[oi] < excl_off[oi + 1]) {
            emin_i[a] = excl_idx[excl_off[oi]];
            emax_i[a] = excl_idx[excl_off[oi + 1] - 1];
        } else {
            emin_i[a] = 1;
            emax_i[a] = 0;
        }
    }

    int cnt = 0;
    int base = ci * kMaxCjPerCluster;

    for (int dx_c = -rx; dx_c <= rx; ++dx_c) {
        int nx = (ix0 + dx_c + cx) % cx;
        for (int dy_c = -ry; dy_c <= ry; ++dy_c) {
            int ny = (iy0 + dy_c + cy) % cy;
            for (int dz_c = -rz; dz_c <= rz; ++dz_c) {
                int nz = (iz0 + dz_c + cz) % cz;
                int ncid = (nx * cy + ny) * cz + nz;
                int c_start = cell_cl_start[ncid];
                int c_end = c_start + cell_cl_count[ncid];
                for (int cj = c_start; cj < c_end; ++cj) {
                    if (cj < ci) continue; // Half-list Newton's 3rd law!
                    float4 bmin = cl_bb_min[cj], bmax = cl_bb_max[cj];
                    float dx = aabb_periodic_dist_1d(amin.x, amax.x, bmin.x, bmax.x, ax, inv_ax);
                    float dy = aabb_periodic_dist_1d(amin.y, amax.y, bmin.y, bmax.y, by, inv_by);
                    float dz = aabb_periodic_dist_1d(amin.z, amax.z, bmin.z, bmax.z, cz_box, inv_cz);
                    if (dx * dx + dy * dy + dz * dz >= rlist2) continue;

                    uint64_t mask = 0ULL;
                    for (int a = 0; a < 8; ++a) {
                        int oi = orig_i[a];
                        if (oi < 0) {
                            mask |= (0xFFULL << (a * 8));
                            continue;
                        }
                        int lo_e = emin_i[a], hi_e = emax_i[a];
                        for (int b = 0; b < 8; ++b) {
                            if (cj == ci && b <= a) {
                                mask |= (1ULL << (a * 8 + b));
                                continue;
                            }
                            int oj = cl_orig[cj * 8 + b];
                            if (oj < 0 || oi == oj || (oj >= lo_e && oj <= hi_e && is_excluded(oi, oj, excl_off, excl_idx))) {
                                mask |= (1ULL << (a * 8 + b));
                            }
                        }
                    }
                    if (mask == ~0ULL) continue;
                    if (cnt < kMaxCjPerCluster) {
                        cj_list[base + cnt] = cj;
                        cj_excl[base + cnt] = mask;
                        cnt++;
                    } else {
                        atomicOr(err_flag, 64u);
                    }
                }
            }
        }
    }
    cj_count[ci] = cnt;
}

// ============================================================================
// High-Throughput Half-List 8x8 Warp-Tiled Shared-Memory NB + Virial Kernel
// 1 warp (32 threads) = 1 i-cluster: 4 i-groups (2 i-atoms each) x 8 j-lanes
// ============================================================================

template <bool CalcEnerVir>
__global__ void k_nb_cluster_8x8_f32(
    const int* d_n_clusters,
    const float4* cl_pos, const int32_t* cl_atype,
    const float4* lj_table, int n_types,
    const int32_t* cj_count, const int32_t* cj_list, const uint64_t* cj_excl,
    float ax, float by, float cz_box,
    float rc2, float beta, float two_beta_spi, float c_shift,
    float* cl_forces_f32, double* e_lj, double* e_coul, double* vir6, uint32_t* err_flag
) {
    __shared__ float4 s_pj[kWarpsPerBlock][8];
    __shared__ int32_t s_tj[kWarpsPerBlock][8];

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
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int ia = i_grp * 2 + k;
            pi[k] = cl_pos[ci * 8 + ia];
            int ti = cl_atype[ci * 8 + ia];
            ti_row[k] = (ti >= 0) ? (ti * n_types) : 0;
        }

        float inv_ax = 1.0f / ax, inv_by = 1.0f / by, inv_cz = 1.0f / cz_box;
        int cnt = cj_count[ci];
        int base = ci * kMaxCjPerCluster;

        for (int idx = 0; idx < cnt; ++idx) {
            int cj = cj_list[base + idx];
            uint64_t mask = cj_excl[base + idx];
            if (lane < 8) {
                s_pj[warp_in_blk][lane] = cl_pos[cj * 8 + lane];
                s_tj[warp_in_blk][lane] = cl_atype[cj * 8 + lane];
            }
            __syncwarp();

            float4 pj = s_pj[warp_in_blk][j_lane];
            int tj = s_tj[warp_in_blk][j_lane];
            float fjx = 0.0f, fjy = 0.0f, fjz = 0.0f;

            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int ia = i_grp * 2 + k;
                if ((mask >> (ia * 8 + j_lane)) & 1ULL) continue;
                float dx = pi[k].x - pj.x; dx -= ax * rintf(dx * inv_ax);
                float dy = pi[k].y - pj.y; dy -= by * rintf(dy * inv_by);
                float dz = pi[k].z - pj.z; dz -= cz_box * rintf(dz * inv_cz);
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 >= rc2) continue;
                if (r2 < 1e-10f) { atomicOr(err_flag, 1u); continue; }

                float inv_r = rsqrtf(r2);
                float inv_r2 = inv_r * inv_r;
                float r = r2 * inv_r;
                float4 ljp = lj_table[ti_row[k] + tj];
                float f_over_r = 0.0f;
                if (ljp.y > 0.0f) {
                    float sr2 = ljp.x * inv_r2;
                    float sr6 = sr2 * sr2 * sr2;
                    if constexpr (CalcEnerVir) {
                        u_lj_loc += (ljp.y * sr6 * (sr6 - 1.0f) - ljp.w);
                    }
                    f_over_r += ljp.z * sr6 * (2.0f * sr6 - 1.0f) * inv_r2;
                }
                float qq = kFElecF * pi[k].w * pj.w;
                if (qq != 0.0f) {
                    float br = beta * r;
                    float exp_m = __expf(-br * br);
                    float t = __fdividef(1.0f, 1.0f + 0.3275911f * br);
                    float erfc_br = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f)))) * exp_m;
                    float gauss = two_beta_spi * exp_m;
                    if constexpr (CalcEnerVir) {
                        u_coul_loc += qq * (erfc_br * inv_r - c_shift);
                    }
                    f_over_r += qq * (erfc_br * inv_r + gauss) * inv_r2;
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
            // Reduce fj across the 4 i-groups -> coalesced cluster-order atomicAdd!
            fjx += __shfl_down_sync(0xFFFFFFFFu, fjx, 16);
            fjy += __shfl_down_sync(0xFFFFFFFFu, fjy, 16);
            fjz += __shfl_down_sync(0xFFFFFFFFu, fjz, 16);
            fjx += __shfl_down_sync(0xFFFFFFFFu, fjx, 8);
            fjy += __shfl_down_sync(0xFFFFFFFFu, fjy, 8);
            fjz += __shfl_down_sync(0xFFFFFFFFu, fjz, 8);
            if (lane < 8 && (fjx != 0.0f || fjy != 0.0f || fjz != 0.0f)) {
                int slot = cj * 8 + lane;
                atomicAdd(&cl_forces_f32[3 * slot],     fjx);
                atomicAdd(&cl_forces_f32[3 * slot + 1], fjy);
                atomicAdd(&cl_forces_f32[3 * slot + 2], fjz);
            }
            __syncwarp();
        }

        // Reduce fi across the 8 j-lanes -> coalesced cluster-order atomicAdd!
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
                if (fabsf(sx) > 1.0e9f || fabsf(sy) > 1.0e9f || fabsf(sz) > 1.0e9f || !isfinite(sx)) {
                    atomicOr(err_flag, 4u);
                }
                int slot = ci * 8 + i_grp * 2 + k;
                atomicAdd(&cl_forces_f32[3 * slot],     sx);
                atomicAdd(&cl_forces_f32[3 * slot + 1], sy);
                atomicAdd(&cl_forces_f32[3 * slot + 2], sz);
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

__global__ void k_unpack_cl_forces(const int* d_n_clusters, const int32_t* cl_orig,
                                   const float* cl_forces_f32, float* forces_f32) {
    int n_slots = (*d_n_clusters) * 8;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_slots) return;
    int orig = cl_orig[s];
    if (orig >= 0) {
        forces_f32[3 * orig]     += cl_forces_f32[3 * s];
        forces_f32[3 * orig + 1] += cl_forces_f32[3 * s + 1];
        forces_f32[3 * orig + 2] += cl_forces_f32[3 * s + 2];
    }
}

// Golden f64 multi-type LJ + real-space Ewald + exact f64 virial
__global__ void k_nonbonded_sr_f64(
    const double* pos, const double* q, const int32_t* atype, int n,
    const double* type_sig, const double* type_eps,
    const int32_t* excl_off, const int32_t* excl_idx,
    const int* cell_head, const int* cell_next, const int* atom_cell,
    int cx, int cy, int cz, CellMat cell,
    double rc, double beta, int coul_shift, int lj_shift,
    double* forces, double* e_lj, double* e_coul, double* vir6, uint32_t* err_flag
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
    double vxx = 0.0, vyy = 0.0, vzz = 0.0, vxy = 0.0, vxz = 0.0, vyz = 0.0;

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
                            if (r2 < 1e-12) { atomicOr(err_flag, 1u); return; }
                            if (!is_excluded(i, j, excl_off, excl_idx)) {
                                double r = sqrt(r2);
                                double inv_r2 = 1.0 / r2;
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
                                double qq = kFElec * qi * q[j];
                                if (qq != 0.0) {
                                    double br = beta * r;
                                    double erfc_br = erfc(br);
                                    double gauss = two_beta_spi * exp(-br * br);
                                    u_coul_loc += 0.5 * qq * (erfc_br / r - c_shift);
                                    f_over_r += qq * (erfc_br / r + gauss) * inv_r2;
                                }
                                double fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
                                if (fabs(fpx) > kForceGuard || fabs(fpy) > kForceGuard || fabs(fpz) > kForceGuard) {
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
__device__ __forceinline__ void mic_vec_f(float ax, float by, float cz,
                                          float inv_ax, float inv_by, float inv_cz,
                                          float dx, float dy, float dz,
                                          float& ox, float& oy, float& oz) {
    ox = dx - ax * rintf(dx * inv_ax);
    oy = dy - by * rintf(dy * inv_by);
    oz = dz - cz * rintf(dz * inv_cz);
}

__global__ void k_excl_and_14_f32(
    const float4* pos_f32, int n,
    const int32_t* excl_off, const int32_t* excl_idx,
    const Pair14Gpu* pairs, int n_pairs,
    float ax, float by, float cz, float beta, int calc_ev,
    float* forces_f32, double* e_lj14, double* e_coul_excl, double* vir6, uint32_t* err_flag
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float inv_ax = 1.0f / ax, inv_by = 1.0f / by, inv_cz = 1.0f / cz;
    float two_beta_spi = 2.0f * beta / sqrtf(kPiF);
    double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (tid < n) {
        int i = tid;
        float4 pi = pos_f32[i];
        if (pi.w != 0.0f) {
            int start = excl_off[i], end = excl_off[i + 1];
            for (int k = start; k < end; ++k) {
                int j = excl_idx[k];
                if (j <= i) continue;
                float4 pj = pos_f32[j];
                float qq = kFElecF * pi.w * pj.w;
                if (qq == 0.0f) continue;
                float dx, dy, dz;
                mic_vec_f(ax, by, cz, inv_ax, inv_by, inv_cz, pi.x - pj.x, pi.y - pj.y, pi.z - pj.z, dx, dy, dz);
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
                atomicAdd(&forces_f32[3*i], fpx); atomicAdd(&forces_f32[3*i+1], fpy); atomicAdd(&forces_f32[3*i+2], fpz);
                atomicAdd(&forces_f32[3*j], -fpx); atomicAdd(&forces_f32[3*j+1], -fpy); atomicAdd(&forces_f32[3*j+2], -fpz);
                if (calc_ev) {
                    acc[1] += static_cast<double>(-qq * erf_br * inv_r);
                    acc[2] -= 0.5 * dx * fpx; acc[3] -= 0.5 * dy * fpy; acc[4] -= 0.5 * dz * fpz;
                    acc[5] -= 0.5 * dx * fpy; acc[6] -= 0.5 * dx * fpz; acc[7] -= 0.5 * dy * fpz;
                }
            }
        }
    }
    if (tid < n_pairs) {
        Pair14Gpu p = pairs[tid];
        float4 pi = pos_f32[p.i], pj = pos_f32[p.j];
        float dx, dy, dz;
        mic_vec_f(ax, by, cz, inv_ax, inv_by, inv_cz, pi.x - pj.x, pi.y - pj.y, pi.z - pj.z, dx, dy, dz);
        float r2 = dx*dx + dy*dy + dz*dz;
        if (r2 < 1e-10f) {
            atomicOr(err_flag, 1u);
        } else {
            float inv_r = rsqrtf(r2);
            float inv_r2 = inv_r * inv_r;
            float f_over_r = 0.0f;
            float sig = static_cast<float>(p.sigma), eps = static_cast<float>(p.epsilon);
            if (eps > 0.0f && sig > 0.0f) {
                float sr2 = (sig * sig) * inv_r2;
                float sr6 = sr2 * sr2 * sr2;
                if (calc_ev) acc[0] += static_cast<double>(4.0f * eps * sr6 * (sr6 - 1.0f));
                f_over_r += 24.0f * eps * sr6 * (2.0f * sr6 - 1.0f) * inv_r2;
            }
            float qq = kFElecF * pi.w * pj.w * static_cast<float>(p.fudge_qq);
            if (qq != 0.0f) {
                if (calc_ev) acc[1] += static_cast<double>(qq * inv_r);
                f_over_r += qq * inv_r * inv_r2;
            }
            float fpx = f_over_r * dx, fpy = f_over_r * dy, fpz = f_over_r * dz;
            atomicAdd(&forces_f32[3*p.i], fpx); atomicAdd(&forces_f32[3*p.i+1], fpy); atomicAdd(&forces_f32[3*p.i+2], fpz);
            atomicAdd(&forces_f32[3*p.j], -fpx); atomicAdd(&forces_f32[3*p.j+1], -fpy); atomicAdd(&forces_f32[3*p.j+2], -fpz);
            if (calc_ev) {
                acc[2] -= 0.5 * dx * fpx; acc[3] -= 0.5 * dy * fpy; acc[4] -= 0.5 * dz * fpz;
                acc[5] -= 0.5 * dx * fpy; acc[6] -= 0.5 * dx * fpz; acc[7] -= 0.5 * dy * fpz;
            }
        }
    }
    if (calc_ev) {
        double* tgts[8] = {e_lj14, e_coul_excl, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<8>(acc, tgts);
    }
}

__global__ void k_res_bonds_f32(const double* pos, const BondGpu* bonds, int n_bonds,
                                float ax, float by, float cz, int calc_ev,
                                float* forces_f32, double* e_bond, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float inv_ax = 1.0f / ax, inv_by = 1.0f / by, inv_cz = 1.0f / cz;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_bonds) {
        BondGpu b = bonds[idx];
        double dx = pos[3*b.i] - pos[3*b.j];
        double dy = pos[3*b.i+1] - pos[3*b.j+1];
        double dz = pos[3*b.i+2] - pos[3*b.j+2];
        dx -= static_cast<double>(ax) * rint(dx * static_cast<double>(inv_ax));
        dy -= static_cast<double>(by) * rint(dy * static_cast<double>(inv_by));
        dz -= static_cast<double>(cz) * rint(dz * static_cast<double>(inv_cz));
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
            if (calc_ev) {
                acc[0] = 0.5 * b.k * dr * dr;
                acc[1] = -0.5*dx*fpx; acc[2] = -0.5*dy*fpy; acc[3] = -0.5*dz*fpz;
                acc[4] = -0.5*dx*fpy; acc[5] = -0.5*dx*fpz; acc[6] = -0.5*dy*fpz;
            }
        }
    }
    if (calc_ev) {
        double* tgts[7] = {e_bond, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

__global__ void k_res_angles_f32(const double* pos, const AngleGpu* angles, int n_angles,
                                 float ax, float by, float cz, int calc_ev,
                                 float* forces_f32, double* e_angle, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float inv_ax = 1.0f / ax, inv_by = 1.0f / by, inv_cz = 1.0f / cz;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_angles) {
        AngleGpu a = angles[idx];
        float r1x, r1y, r1z, r2x, r2y, r2z;
        mic_vec_f(ax, by, cz, inv_ax, inv_by, inv_cz,
                  static_cast<float>(pos[3*a.i] - pos[3*a.j]),
                  static_cast<float>(pos[3*a.i+1] - pos[3*a.j+1]),
                  static_cast<float>(pos[3*a.i+2] - pos[3*a.j+2]), r1x, r1y, r1z);
        mic_vec_f(ax, by, cz, inv_ax, inv_by, inv_cz,
                  static_cast<float>(pos[3*a.k] - pos[3*a.j]),
                  static_cast<float>(pos[3*a.k+1] - pos[3*a.j+1]),
                  static_cast<float>(pos[3*a.k+2] - pos[3*a.j+2]), r2x, r2y, r2z);
        float r1_2 = r1x*r1x + r1y*r1y + r1z*r1z;
        float r2_2 = r2x*r2x + r2y*r2y + r2z*r2z;
        if (r1_2 >= 1e-12f && r2_2 >= 1e-12f) {
            float inv_r1 = 1.0f / sqrtf(r1_2), inv_r2 = 1.0f / sqrtf(r2_2);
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
                if (calc_ev) {
                    acc[0] = 0.5 * static_cast<double>(kt) * dt * dt;
                    acc[1] = -0.5*(r1x*fix + r2x*fkx); acc[2] = -0.5*(r1y*fiy + r2y*fky); acc[3] = -0.5*(r1z*fiz + r2z*fkz);
                    acc[4] = -0.5*(r1x*fiy + r2x*fky); acc[5] = -0.5*(r1x*fiz + r2x*fkz); acc[6] = -0.5*(r1y*fiz + r2y*fkz);
                }
            }
        }
    }
    if (calc_ev) {
        double* tgts[7] = {e_angle, &vir6[0], &vir6[1], &vir6[2], &vir6[3], &vir6[4], &vir6[5]};
        block_reduce_add_256<7>(acc, tgts);
    }
}

__global__ void k_res_dihedrals_f32(const double* pos, const DihedralGpu* dihs, int n_dihs,
                                    float ax, float by, float cz, int calc_ev,
                                    float* forces_f32, double* e_dih, double* vir6) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float inv_ax = 1.0f / ax, inv_by = 1.0f / by, inv_cz = 1.0f / cz;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (idx < n_dihs) {
        DihedralGpu d = dihs[idx];
        float b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        mic_vec_f(ax, by, cz, inv_ax, inv_by, inv_cz,
                  static_cast<float>(pos[3*d.i] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.i+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.i+2] - pos[3*d.j+2]), b1x, b1y, b1z);
        mic_vec_f(ax, by, cz, inv_ax, inv_by, inv_cz,
                  static_cast<float>(pos[3*d.k] - pos[3*d.j]),
                  static_cast<float>(pos[3*d.k+1] - pos[3*d.j+1]),
                  static_cast<float>(pos[3*d.k+2] - pos[3*d.j+2]), b2x, b2y, b2z);
        mic_vec_f(ax, by, cz, inv_ax, inv_by, inv_cz,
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
            if (calc_ev) {
                acc[0] = static_cast<double>(kp * (1.0f + ca));
                float rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
                acc[1] = -0.5*(b1x*fix + b2x*fkx + rlx*flx); acc[2] = -0.5*(b1y*fiy + b2y*fky + rly*fly); acc[3] = -0.5*(b1z*fiz + b2z*fkz + rlz*flz);
                acc[4] = -0.5*(b1x*fiy + b2x*fky + rlx*fly); acc[5] = -0.5*(b1x*fiz + b2x*fkz + rlx*flz); acc[6] = -0.5*(b1y*fiz + b2y*fkz + rly*flz);
            }
        }
    }
    if (calc_ev) {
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
            if (p.epsilon > 0.0 && p.sigma > 0.0) {
                double sr2 = (p.sigma * p.sigma) * inv_r2;
                double sr6 = sr2 * sr2 * sr2;
                acc[0] += 4.0 * p.epsilon * sr6 * (sr6 - 1.0);
                f_over_r += 24.0 * p.epsilon * sr6 * (2.0 * sr6 - 1.0) * inv_r2;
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

// ============================================================================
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
            double kx = 2.0 * kPi * ((ix <= nx/2) ? ix : (ix - nx)) / ecell.ax;
            double ky = 2.0 * kPi * ((iy <= ny/2) ? iy : (iy - ny)) / ecell.by;
            double kz = 2.0 * kPi * ((iz <= nz/2) ? iz : (iz - nz)) / ecell.cz;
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
    forces[3*i]     -= qi * gux * nx / ecell.ax;
    forces[3*i + 1] -= qi * guy * ny / ecell.by;
    forces[3*i + 2] -= qi * guz * nz / ecell.cz;
}

// Real-to-Complex (CUFFT_R2C / CUFFT_C2R) FP32 SPME kernels (half FFT grid, half VRAM, 2x faster!)
__global__ void k_res_spme_spread_r(const float4* pos_f32, int n,
                                    float eax, float eby, float ecz, int nx, int ny, int nz,
                                    float* grid_r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pos_f32[i];
    if (p.w == 0.0f) return;
    float inv_eax = 1.0f / eax, inv_eby = 1.0f / eby, inv_ecz = 1.0f / ecz;
    float sx = p.x * inv_eax, sy = p.y * inv_eby, sz = p.z * inv_ecz;
    float ux = (sx - floorf(sx)) * nx, uy = (sy - floorf(sy)) * ny, uz = (sz - floorf(sz)) * nz;
    int bx = static_cast<int>(floorf(ux)), by = static_cast<int>(floorf(uy)), bz = static_cast<int>(floorf(uz));
    float mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4_f(ux - floorf(ux), mx, dmx);
    bspline4_f(uy - floorf(uy), my, dmy);
    bspline4_f(uz - floorf(uz), mz, dmz);
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        float qx = p.w * mx[ix];
        for (int iy = 0; iy < 4; ++iy) {
            int gy = (by - iy) % ny; if (gy < 0) gy += ny;
            float qxy = qx * my[iy];
            int row = (gx * ny + gy) * nz;
            for (int iz = 0; iz < 4; ++iz) {
                int gz = (bz - iz) % nz; if (gz < 0) gz += nz;
                atomicAdd(&grid_r[row + gz], qxy * mz[iz]);
            }
        }
    }
}

// Half-spectrum Hermitian-weighted FP32 SPME k-space + exact reciprocal virial
__global__ void k_res_spme_kspace_r2c(cufftComplex* grid_k, int nx, int ny, int nz,
                                      const float* bx_m, const float* by_m, const float* bz_m,
                                      float eax, float eby, float ecz, float beta, int calc_ev,
                                      double* e_rec, double* vir6) {
    __shared__ double s_red[8][7];
    int nz_c = (nz >> 1) + 1;
    int total_k = nx * ny * nz_c;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    double acc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (tid < total_k) {
        if (tid == 0) {
            grid_k[0].x = 0.0f; grid_k[0].y = 0.0f;
        } else {
            int iz = tid % nz_c, tmp = tid / nz_c, iy = tmp % ny, ix = tmp / ny;
            float kx = 2.0f * kPiF * ((ix <= nx / 2) ? ix : (ix - nx)) / eax;
            float ky = 2.0f * kPiF * ((iy <= ny / 2) ? iy : (iy - ny)) / eby;
            float kz = 2.0f * kPiF * static_cast<float>(iz) / ecz;
            float k2 = kx * kx + ky * ky + kz * kz;
            float vol = eax * eby * ecz;
            float inv_4b2 = 1.0f / (4.0f * beta * beta);
            float g = (2.0f * kPiF * kFElecF / vol) * __expf(-k2 * inv_4b2) / k2
                      * bx_m[ix] * by_m[iy] * bz_m[iz];
            cufftComplex qk = grid_k[tid];
            if (calc_ev) {
                float mult = (iz == 0 || ((nz & 1) == 0 && iz == (nz >> 1))) ? 1.0f : 2.0f;
                float e_term = mult * g * (qk.x * qk.x + qk.y * qk.y);
                float vf = 2.0f / k2 + 2.0f * inv_4b2;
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
    if (!calc_ev) return;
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

__global__ void k_res_spme_gather_r(const float4* pos_f32, int n,
                                    float eax, float eby, float ecz, int nx, int ny, int nz,
                                    const float* phi_grid_r, float* forces_spme_f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = pos_f32[i];
    if (p.w == 0.0f) {
        forces_spme_f32[3*i] = 0.0f;
        forces_spme_f32[3*i + 1] = 0.0f;
        forces_spme_f32[3*i + 2] = 0.0f;
        return;
    }
    float inv_eax = 1.0f / eax, inv_eby = 1.0f / eby, inv_ecz = 1.0f / ecz;
    float sx = p.x * inv_eax, sy = p.y * inv_eby, sz = p.z * inv_ecz;
    float ux = (sx - floorf(sx)) * nx, uy = (sy - floorf(sy)) * ny, uz = (sz - floorf(sz)) * nz;
    int bx = static_cast<int>(floorf(ux)), by = static_cast<int>(floorf(uy)), bz = static_cast<int>(floorf(uz));
    float mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
    bspline4_f(ux - floorf(ux), mx, dmx);
    bspline4_f(uy - floorf(uy), my, dmy);
    bspline4_f(uz - floorf(uz), mz, dmz);
    float gux = 0.0f, guy = 0.0f, guz = 0.0f;
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        for (int iy = 0; iy < 4; ++iy) {
            int gy = (by - iy) % ny; if (gy < 0) gy += ny;
            int row = (gx * ny + gy) * nz;
            for (int iz = 0; iz < 4; ++iz) {
                int gz = (bz - iz) % nz; if (gz < 0) gz += nz;
                float phi = phi_grid_r[row + gz];
                gux += dmx[ix] * my[iy] * mz[iz] * phi;
                guy += mx[ix] * dmy[iy] * mz[iz] * phi;
                guz += mx[ix] * my[iy] * dmz[iz] * phi;
            }
        }
    }
    forces_spme_f32[3*i]     = -p.w * gux * nx * inv_eax;
    forces_spme_f32[3*i + 1] = -p.w * guy * ny * inv_eby;
    forces_spme_f32[3*i + 2] = -p.w * guz * nz * inv_ecz;
}

__global__ void k_merge_spme_forces_f32(float* forces_f32, const float* forces_spme_f32, int n3) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n3) forces_f32[k] += forces_spme_f32[k];
}

// ============================================================================
// 3dc + Dual 9-3 Z-Walls + Virial + GPU Leap-frog + LINCS + KE Tensor
// ============================================================================

__global__ void k_res_3dc_mz(const double* pos, const double* q, int n, double lz,
                             double* d_mz, uint32_t* err_flag) {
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

__global__ void k_res_3dc_apply_f32(const double* q, int n, const double* d_mz,
                                    double vol_ext, float* forces_f32, double* e_3dc, double* vir6) {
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
                                 float* forces_f32, double* e_wall, double* vir6, uint32_t* err_flag) {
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
    for (int a = 0; a < 3; ++a) {
        double x0 = pos[3*i+a];
        old_pos[3*i+a] = x0;
        double f = static_cast<double>(forces_f32[3*i+a]) + static_cast<double>(forces_spme_f32[3*i+a]);
        double v = vel[3*i+a] + dt * im * f;
        vel[3*i+a] = v;
        pos[3*i+a] = x0 + dt * v;
    }
}

// GPU Steepest-Descent capped-displacement energy minimization step (reads merged total forces)
__global__ void k_res_steep_step(double* pos, const double* forces_f64, const float* forces_f32,
                                 int fast_mode, int n, double step_nm, double max_disp_nm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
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

__global__ void k_res_lincs_project(double* pos, const double* inv_m,
                                    const LincsGpu* constr, int n_constr, CellMat cell) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_constr) return;
    LincsGpu c = constr[k];
    double dx, dy, dz;
    mic_vec(cell, pos[3*c.i]-pos[3*c.j], pos[3*c.i+1]-pos[3*c.j+1], pos[3*c.i+2]-pos[3*c.j+2], dx, dy, dz);
    double r = sqrt(dx*dx + dy*dy + dz*dz);
    if (r < 1e-12) return;
    double mi = inv_m[c.i], mj = inv_m[c.j];
    double diff = (r - c.length) / ((mi + mj) * r);
    double corr = 0.5 * diff;
    atomicAdd(&pos[3*c.i],     -mi * corr * dx);
    atomicAdd(&pos[3*c.i + 1], -mi * corr * dy);
    atomicAdd(&pos[3*c.i + 2], -mi * corr * dz);
    atomicAdd(&pos[3*c.j],      mj * corr * dx);
    atomicAdd(&pos[3*c.j + 1],  mj * corr * dy);
    atomicAdd(&pos[3*c.j + 2],  mj * corr * dz);
}

__global__ void k_res_finalize_vel_ke(const double* pos, const double* old_pos, double* vel,
                                      const double* inv_m, int n, double dt, double v_scale,
                                      double* d_ke, double* d_ke_diag) {
    __shared__ double s_ke[8][3];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    double kx = 0.0, ky = 0.0, kz = 0.0;
    if (i < n) {
        double inv_dt = 1.0 / dt;
        double m = 1.0 / inv_m[i];
        double vx = ((pos[3*i]   - old_pos[3*i])   * inv_dt) * v_scale;
        double vy = ((pos[3*i+1] - old_pos[3*i+1]) * inv_dt) * v_scale;
        double vz = ((pos[3*i+2] - old_pos[3*i+2]) * inv_dt) * v_scale;
        vel[3*i] = vx; vel[3*i+1] = vy; vel[3*i+2] = vz;
        kx = 0.5 * m * vx * vx;
        ky = 0.5 * m * vy * vy;
        kz = 0.5 * m * vz * vz;
    }
    double vals[3] = {kx, ky, kz};
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        double v = vals[a];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) s_ke[warp_id][a] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 3) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += s_ke[w][lane];
        if (sum != 0.0) {
            atomicAdd(&d_ke_diag[lane], sum);
            atomicAdd(d_ke, sum);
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

struct ResidentHandle {
    int n_atoms, n_types;
    int n_bonds, n_angles, n_dihs, n_pairs, n_lincs;
    int nx, ny, nz;
    int cx, cy, cz, rx, ry, rz, n_cells;
    int max_clusters;
    int fast_mode;
    int nstlist;
    int step_counter;
    CellMat cell;
    double rc, beta, ewald_zfac, wall_rho, wall_r_linpot;
    double e_self;
    int enable_3dc, enable_walls, coul_shift, lj_shift;

    double *d_pos, *d_old_pos, *d_vel, *d_forces, *d_inv_m, *d_q;
    float *d_forces_f32, *d_forces_spme_f32;
    float4 *d_pos_f32;
    int32_t *d_atype;
    double *d_type_sig, *d_type_eps, *d_wsig, *d_weps;
    float4 *d_lj_table;
    int32_t *d_excl_off, *d_excl_idx;
    BondGpu *d_bonds;
    AngleGpu *d_angles;
    DihedralGpu *d_dihs;
    Pair14Gpu *d_pairs;
    LincsGpu *d_lincs;
    int *d_cell_head, *d_cell_next, *d_atom_cell;
    // 8x8 cluster tiling buffers (fast_mode)
    int *d_cell_count, *d_cell_cl_start, *d_cell_cl_count, *d_cell_write_pos, *d_n_clusters;
    int32_t *d_cl_orig, *d_cl_cell, *d_cl_atype;
    float4 *d_cl_pos, *d_cl_bb_min, *d_cl_bb_max;
    float *d_cl_forces_f32;
    int32_t *d_cj_count, *d_cj_list;
    uint64_t *d_cj_excl;
    cufftDoubleComplex *d_grid_z;
    float *d_grid_r;
    cufftComplex *d_grid_k;
    double *d_bx, *d_by, *d_bz;
    float *d_bx_f, *d_by_f, *d_bz_f;
    double *d_energies; // 21 doubles
    uint32_t *d_err;
    double *h_pinned_energies;
    uint32_t *h_pinned_err;
    uint64_t cached_vram;
    cufftHandle fft_plan_z;
    cufftHandle fft_plan_r2c;
    cufftHandle fft_plan_c2r;
    cudaStream_t stream_nb;
    cudaStream_t stream_spme;
    cudaEvent_t ev_pos_ready;
    cudaEvent_t ev_spme_done;
};

void build_moduli(int k_dim, std::vector<double>& out, std::vector<float>& out_f) {
    out.resize(k_dim);
    out_f.resize(k_dim);
    constexpr double m4[3] = { 1.0/6.0, 4.0/6.0, 1.0/6.0 };
    for (int m = 0; m < k_dim; ++m) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < 3; ++j) {
            double ang = 2.0 * kPi * static_cast<double>(m * j) / static_cast<double>(k_dim);
            re += m4[j] * cos(ang);
            im += m4[j] * sin(ang);
        }
        double val = 1.0 / (re*re + im*im);
        out[m] = val;
        out_f[m] = static_cast<float>(val);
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
    const LincsGpu* h_lincs, int n_lincs,
    const double* cell_params, double rc, double beta,
    int nx, int ny, int nz, double ewald_zfac,
    int enable_3dc, int enable_walls, double wall_rho, double wall_r_linpot,
    int fast_mode, int nstlist
) {
    auto* h = new ResidentHandle{};
    h->n_atoms = n_atoms;
    h->n_types = n_types;
    h->n_bonds = n_bonds; h->n_angles = n_angles; h->n_dihs = n_dihs;
    h->n_pairs = n_pairs; h->n_lincs = n_lincs;
    h->nx = nx; h->ny = ny; h->nz = nz;
    h->fast_mode = fast_mode;
    h->nstlist = std::max(1, nstlist);
    h->step_counter = 0;
    h->cell = CellMat{cell_params[0], cell_params[1], cell_params[2], cell_params[3], cell_params[4], cell_params[5]};
    h->rc = rc; h->beta = beta; h->ewald_zfac = ewald_zfac;
    h->enable_3dc = enable_3dc; h->enable_walls = enable_walls;
    h->wall_rho = wall_rho; h->wall_r_linpot = wall_r_linpot;
    h->coul_shift = 1; h->lj_shift = 1;

    double q2 = 0.0, q_tot = 0.0;
    for (int i = 0; i < n_atoms; ++i) { q2 += h_q[i] * h_q[i]; q_tot += h_q[i]; }
    if (enable_3dc && (!std::isfinite(q_tot) || std::fabs(q_tot) > 1e-4)) {
        delete h;
        return nullptr;
    }
    h->e_self = -kFElec * (beta / sqrt(kPi)) * q2;

    double rlist = rc + 0.12;
    if (fast_mode) {
        auto choose_axis = [&](double L, int& c_out, int& r_out) {
            int c2 = static_cast<int>(floor(L / (0.5 * rlist)));
            if (c2 >= 5) {
                c_out = c2;
                r_out = 2;
            } else {
                c_out = std::max(3, static_cast<int>(floor(L / rlist)));
                r_out = 1;
            }
        };
        choose_axis(h->cell.ax, h->cx, h->rx);
        choose_axis(h->cell.by, h->cy, h->ry);
        choose_axis(h->cell.cz, h->cz, h->rz);
    } else {
        h->cx = std::max(3, static_cast<int>(floor(h->cell.ax / rc)));
        h->cy = std::max(3, static_cast<int>(floor(h->cell.by / rc)));
        h->cz = std::max(3, static_cast<int>(floor(h->cell.cz / rc)));
        h->rx = h->ry = h->rz = 1;
    }
    h->n_cells = h->cx * h->cy * h->cz;
    h->max_clusters = (n_atoms + 7) / 8 + h->n_cells + 1;

    cudaMalloc(&h->d_pos, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_old_pos, sizeof(double) * 3 * n_atoms);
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
    cudaMalloc(&h->d_lincs, sizeof(LincsGpu) * std::max(1, n_lincs));
    cudaMalloc(&h->d_cell_head, sizeof(int) * h->n_cells);
    cudaMalloc(&h->d_cell_next, sizeof(int) * n_atoms);
    cudaMalloc(&h->d_atom_cell, sizeof(int) * n_atoms);
    cudaMalloc(&h->d_energies, sizeof(double) * kNumEnergySlots);
    cudaMalloc(&h->d_err, sizeof(uint32_t));
    cudaHostAlloc(&h->h_pinned_energies, sizeof(double) * kNumEnergySlots, cudaHostAllocDefault);
    cudaHostAlloc(&h->h_pinned_err, sizeof(uint32_t), cudaHostAllocDefault);
    h->cached_vram = 0;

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
    if (n_lincs > 0) cudaMemcpy(h->d_lincs, h_lincs, sizeof(LincsGpu) * n_lincs, cudaMemcpyHostToDevice);

    std::vector<double> bx, by, bz;
    std::vector<float> bx_f, by_f, bz_f;
    build_moduli(nx, bx, bx_f); build_moduli(ny, by, by_f); build_moduli(nz, bz, bz_f);

    if (fast_mode) {
        // Precompute fused LJ pair table [ti * n_types + tj]: (sig^2, 4*eps, 24*eps, u_shift)
        std::vector<float4> lj_tbl(static_cast<size_t>(n_types) * n_types);
        for (int ti = 0; ti < n_types; ++ti) {
            for (int tj = 0; tj < n_types; ++tj) {
                double sig = 0.5 * (h_type_sig[ti] + h_type_sig[tj]);
                double eps = sqrt(h_type_eps[ti] * h_type_eps[tj]);
                double u_sh = 0.0;
                if (eps > 0.0 && sig > 0.0 && h->lj_shift) {
                    double src = sig / rc;
                    double src6 = src * src * src * src * src * src;
                    u_sh = 4.0 * eps * src6 * (src6 - 1.0);
                }
                lj_tbl[ti * n_types + tj] = make_float4(
                    static_cast<float>(sig * sig),
                    static_cast<float>(4.0 * eps),
                    static_cast<float>(24.0 * eps),
                    static_cast<float>(u_sh)
                );
            }
        }
        cudaMalloc(&h->d_forces_f32, sizeof(float) * 3 * n_atoms);
        cudaMalloc(&h->d_forces_spme_f32, sizeof(float) * 3 * n_atoms);
        cudaMemset(h->d_forces_spme_f32, 0, sizeof(float) * 3 * n_atoms);
        cudaMalloc(&h->d_pos_f32, sizeof(float4) * n_atoms);
        cudaMalloc(&h->d_lj_table, sizeof(float4) * lj_tbl.size());
        cudaMemcpy(h->d_lj_table, lj_tbl.data(), sizeof(float4) * lj_tbl.size(), cudaMemcpyHostToDevice);

        cudaMalloc(&h->d_cell_count, sizeof(int) * h->n_cells);
        cudaMalloc(&h->d_cell_cl_start, sizeof(int) * h->n_cells);
        cudaMalloc(&h->d_cell_cl_count, sizeof(int) * h->n_cells);
        cudaMalloc(&h->d_cell_write_pos, sizeof(int) * h->n_cells);
        cudaMalloc(&h->d_n_clusters, sizeof(int));
        cudaMalloc(&h->d_cl_orig, sizeof(int32_t) * static_cast<size_t>(h->max_clusters) * 8);
        cudaMalloc(&h->d_cl_cell, sizeof(int32_t) * h->max_clusters);
        cudaMalloc(&h->d_cl_atype, sizeof(int32_t) * static_cast<size_t>(h->max_clusters) * 8);
        cudaMalloc(&h->d_cl_pos, sizeof(float4) * static_cast<size_t>(h->max_clusters) * 8);
        cudaMalloc(&h->d_cl_forces_f32, sizeof(float) * static_cast<size_t>(h->max_clusters) * 8 * 3);
        cudaMalloc(&h->d_cl_bb_min, sizeof(float4) * h->max_clusters);
        cudaMalloc(&h->d_cl_bb_max, sizeof(float4) * h->max_clusters);
        cudaMalloc(&h->d_cj_count, sizeof(int32_t) * h->max_clusters);
        cudaMalloc(&h->d_cj_list, sizeof(int32_t) * static_cast<size_t>(h->max_clusters) * kMaxCjPerCluster);
        cudaMalloc(&h->d_cj_excl, sizeof(uint64_t) * static_cast<size_t>(h->max_clusters) * kMaxCjPerCluster);

        int nz_c = (nz >> 1) + 1;
        cudaMalloc(&h->d_grid_r, sizeof(float) * nx * ny * nz);
        cudaMalloc(&h->d_grid_k, sizeof(cufftComplex) * nx * ny * nz_c);
        cudaMalloc(&h->d_bx_f, sizeof(float) * nx);
        cudaMalloc(&h->d_by_f, sizeof(float) * ny);
        cudaMalloc(&h->d_bz_f, sizeof(float) * nz);
        cudaMemcpy(h->d_bx_f, bx_f.data(), sizeof(float) * nx, cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_by_f, by_f.data(), sizeof(float) * ny, cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_bz_f, bz_f.data(), sizeof(float) * nz, cudaMemcpyHostToDevice);
        cudaStreamCreateWithFlags(&h->stream_nb, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&h->stream_spme, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&h->ev_pos_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&h->ev_spme_done, cudaEventDisableTiming);
        cufftPlan3d(&h->fft_plan_r2c, nx, ny, nz, CUFFT_R2C);
        cufftPlan3d(&h->fft_plan_c2r, nx, ny, nz, CUFFT_C2R);
        cufftSetStream(h->fft_plan_r2c, h->stream_spme);
        cufftSetStream(h->fft_plan_c2r, h->stream_spme);
    } else {
        cudaMalloc(&h->d_grid_z, sizeof(cufftDoubleComplex) * nx * ny * nz);
        cudaMalloc(&h->d_bx, sizeof(double) * nx);
        cudaMalloc(&h->d_by, sizeof(double) * ny);
        cudaMalloc(&h->d_bz, sizeof(double) * nz);
        cudaMemcpy(h->d_bx, bx.data(), sizeof(double) * nx, cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_by, by.data(), sizeof(double) * ny, cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_bz, bz.data(), sizeof(double) * nz, cudaMemcpyHostToDevice);
        cufftPlan3d(&h->fft_plan_z, nx, ny, nz, CUFFT_Z2Z);
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        h->cached_vram = static_cast<uint64_t>(total_b - free_b);
    }
    return h;
}

static void enqueue_fast_step(
    ResidentHandle* h, int do_step, bool calc_ener_vir, double dt, double v_scale, double mu_xy, double mu_z
) {
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    int total_grid = h->nx * h->ny * h->nz;
    double* d_vir6 = &h->d_energies[kVirOff];
    cudaStream_t snb = h->stream_nb;
    cudaStream_t ssp = h->stream_spme;
    float ax_f = static_cast<float>(h->cell.ax);
    float by_f = static_cast<float>(h->cell.by);
    float cz_f = static_cast<float>(h->cell.cz);

    cudaMemsetAsync(h->d_forces_f32, 0, sizeof(float) * 3 * n, snb);
    if (calc_ener_vir) {
        cudaMemsetAsync(h->d_energies, 0, sizeof(double) * kNumEnergySlots, snb);
    } else if (h->enable_3dc) {
        cudaMemsetAsync(&h->d_energies[10], 0, sizeof(double), snb);
    }
    k_pack_pos_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, h->d_pos_f32);
    cudaEventRecord(h->ev_pos_ready, snb);

    // Launch Real-to-Complex CUFFT_R2C/C2R SPME concurrently on stream_spme!
    if (h->beta > 0.0) {
        CellMat ecell = h->cell;
        ecell.cz *= h->ewald_zfac;
        float eax = static_cast<float>(ecell.ax), eby = static_cast<float>(ecell.by), ecz = static_cast<float>(ecell.cz);
        int nz_c = (h->nz >> 1) + 1;
        int total_k = h->nx * h->ny * nz_c;
        cudaStreamWaitEvent(ssp, h->ev_pos_ready, 0);
        cudaMemsetAsync(h->d_grid_r, 0, sizeof(float) * total_grid, ssp);
        k_res_spme_spread_r<<<ab, 256, 0, ssp>>>(h->d_pos_f32, n, eax, eby, ecz, h->nx, h->ny, h->nz, h->d_grid_r);
        cufftExecR2C(h->fft_plan_r2c, h->d_grid_r, h->d_grid_k);
        k_res_spme_kspace_r2c<<<(total_k + 255) / 256, 256, 0, ssp>>>(h->d_grid_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f, eax, eby, ecz, static_cast<float>(h->beta), calc_ener_vir ? 1 : 0, &h->d_energies[7], d_vir6);
        cufftExecC2R(h->fft_plan_c2r, h->d_grid_k, h->d_grid_r);
        k_res_spme_gather_r<<<ab, 256, 0, ssp>>>(h->d_pos_f32, n, eax, eby, ecz, h->nx, h->ny, h->nz, h->d_grid_r, h->d_forces_spme_f32);
        cudaEventRecord(h->ev_spme_done, ssp);
    } else {
        cudaMemsetAsync(h->d_forces_spme_f32, 0, sizeof(float) * 3 * n, snb);
    }

    int cl_blocks = (h->max_clusters + 255) / 256;
    if (h->step_counter % h->nstlist == 0) {
        cudaMemsetAsync(h->d_cell_count, 0, sizeof(int) * h->n_cells, snb);
        cudaMemsetAsync(h->d_cl_orig, -1, sizeof(int32_t) * static_cast<size_t>(h->max_clusters) * 8, snb);
        k_count_cells<<<ab, 256, 0, snb>>>(h->d_pos, n, h->cell, h->cx, h->cy, h->cz, h->d_cell_count, h->d_atom_cell);
        k_prefix_cells_to_clusters<<<1, 1, 0, snb>>>(h->d_cell_count, h->n_cells, h->d_cell_cl_start, h->d_cell_cl_count, h->d_cell_write_pos, h->d_n_clusters);
        k_scatter_clusters<<<ab, 256, 0, snb>>>(h->d_atom_cell, n, h->d_cell_write_pos, h->d_cl_orig, h->d_cl_cell);
        k_pack_clusters_pos_and_bb<<<cl_blocks, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_atype, h->d_cl_orig, h->d_n_clusters,
            ax_f, by_f, cz_f, h->d_cl_pos, h->d_cl_atype, h->d_cl_bb_min, h->d_cl_bb_max, 1
        );
        float rl = static_cast<float>(h->rc + 0.12);
        int rx_cur = std::max(1, std::min((h->cx - 1) / 2, static_cast<int>(ceil((h->rc + 0.12) / (h->cell.ax / h->cx)))));
        int ry_cur = std::max(1, std::min((h->cy - 1) / 2, static_cast<int>(ceil((h->rc + 0.12) / (h->cell.by / h->cy)))));
        int rz_cur = std::max(1, std::min((h->cz - 1) / 2, static_cast<int>(ceil((h->rc + 0.12) / (h->cell.cz / h->cz)))));
        k_build_cluster_nblist<<<cl_blocks, 256, 0, snb>>>(
            h->d_n_clusters, h->d_cl_orig, h->d_cl_cell, h->d_cl_bb_min, h->d_cl_bb_max,
            h->d_cell_cl_start, h->d_cell_cl_count, h->d_excl_off, h->d_excl_idx,
            h->cx, h->cy, h->cz, rx_cur, ry_cur, rz_cur, ax_f, by_f, cz_f, rl * rl,
            h->d_cj_count, h->d_cj_list, h->d_cj_excl, h->d_err
        );
    } else {
        k_pack_clusters_pos_and_bb<<<cl_blocks, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_atype, h->d_cl_orig, h->d_n_clusters,
            ax_f, by_f, cz_f, h->d_cl_pos, h->d_cl_atype, h->d_cl_bb_min, h->d_cl_bb_max, 0
        );
    }
    cudaMemsetAsync(h->d_cl_forces_f32, 0, sizeof(float) * static_cast<size_t>(h->max_clusters) * 24, snb);
    int nb_blocks = (h->max_clusters + kWarpsPerBlock - 1) / kWarpsPerBlock;
    float rc_f = static_cast<float>(h->rc);
    float beta_f = static_cast<float>(h->beta);
    float two_beta_spi_f = static_cast<float>(2.0 * h->beta / sqrt(kPi));
    float c_shift_f = h->coul_shift ? static_cast<float>(erfc(h->beta * h->rc) / h->rc) : 0.0f;
    if (calc_ener_vir) {
        k_nb_cluster_8x8_f32<true><<<nb_blocks, kWarpsPerBlock * 32, 0, snb>>>(
            h->d_n_clusters, h->d_cl_pos, h->d_cl_atype,
            h->d_lj_table, h->n_types, h->d_cj_count, h->d_cj_list, h->d_cj_excl,
            ax_f, by_f, cz_f, rc_f * rc_f, beta_f, two_beta_spi_f, c_shift_f,
            h->d_cl_forces_f32, &h->d_energies[3], &h->d_energies[5], d_vir6, h->d_err
        );
    } else {
        k_nb_cluster_8x8_f32<false><<<nb_blocks, kWarpsPerBlock * 32, 0, snb>>>(
            h->d_n_clusters, h->d_cl_pos, h->d_cl_atype,
            h->d_lj_table, h->n_types, h->d_cj_count, h->d_cj_list, h->d_cj_excl,
            ax_f, by_f, cz_f, rc_f * rc_f, beta_f, two_beta_spi_f, c_shift_f,
            h->d_cl_forces_f32, &h->d_energies[3], &h->d_energies[5], d_vir6, h->d_err
        );
    }
    k_unpack_cl_forces<<<(h->max_clusters * 8 + 255) / 256, 256, 0, snb>>>(h->d_n_clusters, h->d_cl_orig, h->d_cl_forces_f32, h->d_forces_f32);

    int ex_threads = std::max(n, h->n_pairs);
    int cev = calc_ener_vir ? 1 : 0;
    k_excl_and_14_f32<<<(ex_threads + 255) / 256, 256, 0, snb>>>(
        h->d_pos_f32, n, h->d_excl_off, h->d_excl_idx, h->d_pairs, h->n_pairs,
        ax_f, by_f, cz_f, beta_f, cev,
        h->d_forces_f32, &h->d_energies[4], &h->d_energies[6], d_vir6, h->d_err
    );
    if (h->n_bonds > 0) k_res_bonds_f32<<<(h->n_bonds + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_bonds, h->n_bonds, ax_f, by_f, cz_f, cev, h->d_forces_f32, &h->d_energies[0], d_vir6);
    if (h->n_angles > 0) k_res_angles_f32<<<(h->n_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_angles, h->n_angles, ax_f, by_f, cz_f, cev, h->d_forces_f32, &h->d_energies[1], d_vir6);
    if (h->n_dihs > 0) k_res_dihedrals_f32<<<(h->n_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_dihs, h->n_dihs, ax_f, by_f, cz_f, cev, h->d_forces_f32, &h->d_energies[2], d_vir6);

    if (h->enable_3dc) {
        k_res_3dc_mz<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, h->cell.cz, &h->d_energies[10], h->d_err);
        double vol_ext = h->cell.ax * h->cell.by * h->cell.cz * h->ewald_zfac;
        k_res_3dc_apply_f32<<<ab, 256, 0, snb>>>(h->d_q, n, &h->d_energies[10], vol_ext, h->d_forces_f32, &h->d_energies[8], d_vir6);
    }
    if (h->enable_walls) {
        k_res_zwalls_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_wsig, h->d_weps, n, h->cell.cz, h->wall_rho, h->wall_r_linpot, h->d_forces_f32, &h->d_energies[9], d_vir6, h->d_err);
    }

    if (h->beta > 0.0) {
        cudaStreamWaitEvent(snb, h->ev_spme_done, 0);
    }
    if (do_step) {
        k_res_leapfrog_unconstr_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_forces_f32, h->d_forces_spme_f32, h->d_inv_m, n, dt);
        if (h->n_lincs > 0) {
            int lb = (h->n_lincs + 255) / 256;
            for (int iter = 0; iter < 4; ++iter) {
                k_res_lincs_project<<<lb, 256, 0, snb>>>(h->d_pos, h->d_inv_m, h->d_lincs, h->n_lincs, h->cell);
            }
        }
        k_res_finalize_vel_ke<<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
        if (mu_xy != 1.0 || mu_z != 1.0) {
            k_res_scale_box<<<ab, 256, 0, snb>>>(h->d_pos, n, mu_xy, mu_z);
            h->cell.ax *= mu_xy;
            h->cell.by *= mu_xy;
            h->cell.cz *= mu_z;
        }
        h->step_counter++;
    } else {
        k_merge_spme_forces_f32<<<(3 * n + 255) / 256, 256, 0, snb>>>(h->d_forces_f32, h->d_forces_spme_f32, 3 * n);
    }
}

int dynamol_cuda_resident_eval_and_step(
    void* ptr, int do_step, double dt, double v_scale, double mu_xy, double mu_z,
    double* h_energies_out, double* h_ke_out, double* h_virial6_out, double* h_ke_diag3_out,
    uint32_t* h_err_out, uint64_t* h_vram_out
);

int dynamol_cuda_resident_run_burst(
    void* ptr, int n_steps, double dt, double v_scale, double mu_xy, double mu_z,
    double* h_energies_out, double* h_ke_out, double* h_virial6_out, double* h_ke_diag3_out,
    uint32_t* h_err_out, uint64_t* h_vram_out
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h->fast_mode || n_steps <= 1) {
        return dynamol_cuda_resident_eval_and_step(
            ptr, 1, dt, v_scale, mu_xy, mu_z, h_energies_out, h_ke_out, h_virial6_out, h_ke_diag3_out, h_err_out, h_vram_out
        );
    }
    cudaStream_t snb = h->stream_nb;
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
    for (int s = 0; s < n_steps; ++s) {
        bool is_last = (s == n_steps - 1);
        double vs = is_last ? v_scale : 1.0;
        double mx = is_last ? mu_xy : 1.0;
        double mz = is_last ? mu_z : 1.0;
        enqueue_fast_step(h, 1, is_last, dt, vs, mx, mz);
    }
    if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
        cudaMemcpyAsync(h->h_pinned_energies, h->d_energies, sizeof(double) * kNumEnergySlots, cudaMemcpyDeviceToHost, snb);
    }
    if (h_err_out) {
        cudaMemcpyAsync(h->h_pinned_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
    }
    cudaError_t st = cudaStreamSynchronize(snb);
    if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
        const double* tmp = h->h_pinned_energies;
        if (h_energies_out) {
            for (int k = 0; k < 10; ++k) h_energies_out[k] = tmp[k];
            h_energies_out[10] = h->e_self;
        }
        if (h_ke_out) *h_ke_out = tmp[11];
        if (h_virial6_out) {
            for (int k = 0; k < 6; ++k) h_virial6_out[k] = tmp[kVirOff + k];
        }
        if (h_ke_diag3_out) {
            for (int k = 0; k < 3; ++k) h_ke_diag3_out[k] = tmp[kKeDiagOff + k];
        }
    }
    if (h_err_out) *h_err_out = *h->h_pinned_err;
    if (h_vram_out) *h_vram_out = h->cached_vram;
    return static_cast<int>(st);
}

int dynamol_cuda_resident_eval_and_step(
    void* ptr, int do_step, double dt, double v_scale, double mu_xy, double mu_z,
    double* h_energies_out, double* h_ke_out, double* h_virial6_out, double* h_ke_diag3_out,
    uint32_t* h_err_out, uint64_t* h_vram_out
) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    int total_grid = h->nx * h->ny * h->nz;
    double* d_vir6 = &h->d_energies[kVirOff];

    if (h->fast_mode) {
        cudaStream_t snb = h->stream_nb;
        cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
        enqueue_fast_step(h, do_step, true, dt, v_scale, mu_xy, mu_z);
        if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
            cudaMemcpyAsync(h->h_pinned_energies, h->d_energies, sizeof(double) * kNumEnergySlots, cudaMemcpyDeviceToHost, snb);
        }
        if (h_err_out) {
            cudaMemcpyAsync(h->h_pinned_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
        }
        cudaError_t st = cudaStreamSynchronize(snb);
        if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
            const double* tmp = h->h_pinned_energies;
            if (h_energies_out) {
                for (int k = 0; k < 10; ++k) h_energies_out[k] = tmp[k];
                h_energies_out[10] = h->e_self;
            }
            if (h_ke_out) *h_ke_out = tmp[11];
            if (h_virial6_out) {
                for (int k = 0; k < 6; ++k) h_virial6_out[k] = tmp[kVirOff + k];
            }
            if (h_ke_diag3_out) {
                for (int k = 0; k < 3; ++k) h_ke_diag3_out[k] = tmp[kKeDiagOff + k];
            }
        }
        if (h_err_out) *h_err_out = *h->h_pinned_err;
        if (h_vram_out) *h_vram_out = h->cached_vram;
        return static_cast<int>(st);
    }

    // Golden f64 deterministic path (unchanged single-stream CUFFT_Z2Z)
    cudaMemset(h->d_forces, 0, sizeof(double) * 3 * n);
    cudaMemset(h->d_energies, 0, sizeof(double) * kNumEnergySlots);
    cudaMemset(h->d_err, 0, sizeof(uint32_t));
    cudaMemset(h->d_cell_head, -1, sizeof(int) * h->n_cells);
    k_build_cells<<<ab, 256>>>(h->d_pos, n, h->cell, h->cx, h->cy, h->cz, h->d_cell_head, h->d_cell_next, h->d_atom_cell);
    k_nonbonded_sr_f64<<<ab, 256>>>(
        h->d_pos, h->d_q, h->d_atype, n, h->d_type_sig, h->d_type_eps,
        h->d_excl_off, h->d_excl_idx, h->d_cell_head, h->d_cell_next, h->d_atom_cell,
        h->cx, h->cy, h->cz, h->cell, h->rc, h->beta, h->coul_shift, h->lj_shift,
        h->d_forces, &h->d_energies[3], &h->d_energies[5], d_vir6, h->d_err
    );
    int ex_threads = std::max(n, h->n_pairs);
    k_excl_and_14<<<(ex_threads + 255) / 256, 256>>>(
        h->d_pos, h->d_q, n, h->d_excl_off, h->d_excl_idx, h->d_pairs, h->n_pairs,
        h->cell, h->beta, h->d_forces, &h->d_energies[4], &h->d_energies[6], d_vir6, h->d_err
    );
    if (h->n_bonds > 0) k_res_bonds<<<(h->n_bonds + 255) / 256, 256>>>(h->d_pos, h->d_bonds, h->n_bonds, h->cell, h->d_forces, &h->d_energies[0], d_vir6);
    if (h->n_angles > 0) k_res_angles<<<(h->n_angles + 255) / 256, 256>>>(h->d_pos, h->d_angles, h->n_angles, h->cell, h->d_forces, &h->d_energies[1], d_vir6);
    if (h->n_dihs > 0) k_res_dihedrals<<<(h->n_dihs + 255) / 256, 256>>>(h->d_pos, h->d_dihs, h->n_dihs, h->cell, h->d_forces, &h->d_energies[2], d_vir6);
    if (h->beta > 0.0) {
        CellMat ecell = h->cell;
        ecell.cz *= h->ewald_zfac;
        cudaMemset(h->d_grid_z, 0, sizeof(cufftDoubleComplex) * total_grid);
        k_res_spme_spread_z<<<ab, 256>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z);
        cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_FORWARD);
        k_res_spme_kspace_z<<<(total_grid + 255) / 256, 256>>>(h->d_grid_z, h->nx, h->ny, h->nz, h->d_bx, h->d_by, h->d_bz, ecell, h->beta, &h->d_energies[7], d_vir6);
        cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_INVERSE);
        k_res_spme_gather_z<<<ab, 256>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z, h->d_forces);
    }
    if (h->enable_3dc) {
        k_res_3dc_mz<<<ab, 256>>>(h->d_pos, h->d_q, n, h->cell.cz, &h->d_energies[10], h->d_err);
        double vol_ext = h->cell.ax * h->cell.by * h->cell.cz * h->ewald_zfac;
        k_res_3dc_apply<<<ab, 256>>>(h->d_q, n, &h->d_energies[10], vol_ext, h->d_forces, &h->d_energies[8], d_vir6);
    }
    if (h->enable_walls) {
        k_res_zwalls<<<ab, 256>>>(h->d_pos, h->d_wsig, h->d_weps, n, h->cell.cz, h->wall_rho, h->wall_r_linpot, h->d_forces, &h->d_energies[9], d_vir6, h->d_err);
    }
    if (do_step) {
        k_res_leapfrog_unconstr<<<ab, 256>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_forces, h->d_inv_m, n, dt);
        if (h->n_lincs > 0) {
            int lb = (h->n_lincs + 255) / 256;
            for (int iter = 0; iter < 4; ++iter) {
                k_res_lincs_project<<<lb, 256>>>(h->d_pos, h->d_inv_m, h->d_lincs, h->n_lincs, h->cell);
            }
        }
        k_res_finalize_vel_ke<<<ab, 256>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
        if (mu_xy != 1.0 || mu_z != 1.0) {
            k_res_scale_box<<<ab, 256>>>(h->d_pos, n, mu_xy, mu_z);
            h->cell.ax *= mu_xy;
            h->cell.by *= mu_xy;
            h->cell.cz *= mu_z;
        }
        h->step_counter++;
    }
    cudaError_t st = cudaDeviceSynchronize();
    if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
        double tmp[kNumEnergySlots];
        cudaMemcpy(tmp, h->d_energies, sizeof(double) * kNumEnergySlots, cudaMemcpyDeviceToHost);
        if (h_energies_out) {
            for (int k = 0; k < 10; ++k) h_energies_out[k] = tmp[k];
            h_energies_out[10] = h->e_self;
        }
        if (h_ke_out) *h_ke_out = tmp[11];
        if (h_virial6_out) {
            for (int k = 0; k < 6; ++k) h_virial6_out[k] = tmp[kVirOff + k];
        }
        if (h_ke_diag3_out) {
            for (int k = 0; k < 3; ++k) h_ke_diag3_out[k] = tmp[kKeDiagOff + k];
        }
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

int dynamol_cuda_resident_get_forces(void* ptr, double* h_forces_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (h->fast_mode) {
        std::vector<float> tmp(static_cast<size_t>(3) * h->n_atoms);
        cudaError_t st = cudaMemcpy(tmp.data(), h->d_forces_f32, sizeof(float) * 3 * h->n_atoms, cudaMemcpyDeviceToHost);
        if (st != cudaSuccess) return static_cast<int>(st);
        for (size_t k = 0; k < tmp.size(); ++k) h_forces_out[k] = static_cast<double>(tmp[k]);
        return 0;
    }
    return static_cast<int>(cudaMemcpy(h_forces_out, h->d_forces, sizeof(double) * 3 * h->n_atoms, cudaMemcpyDeviceToHost));
}

int dynamol_cuda_resident_get_state(void* ptr, double* h_pos_out, double* h_vel_out, double* h_cell_out) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    cudaError_t st = cudaMemcpy(h_pos_out, h->d_pos, sizeof(double) * 3 * h->n_atoms, cudaMemcpyDeviceToHost);
    if (st != cudaSuccess) return static_cast<int>(st);
    st = cudaMemcpy(h_vel_out, h->d_vel, sizeof(double) * 3 * h->n_atoms, cudaMemcpyDeviceToHost);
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

int dynamol_cuda_resident_minimize_step(void* ptr, double step_nm, double max_disp_nm) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    if (h->fast_mode) {
        k_res_steep_step<<<ab, 256, 0, h->stream_nb>>>(
            h->d_pos, h->d_forces, h->d_forces_f32, 1, n, step_nm, max_disp_nm
        );
        h->step_counter++;
        return static_cast<int>(cudaStreamSynchronize(h->stream_nb));
    } else {
        k_res_steep_step<<<ab, 256>>>(
            h->d_pos, h->d_forces, nullptr, 0, n, step_nm, max_disp_nm
        );
        h->step_counter++;
        return static_cast<int>(cudaDeviceSynchronize());
    }
}

void dynamol_cuda_resident_destroy(void* ptr) {
    auto* h = static_cast<ResidentHandle*>(ptr);
    if (!h) return;
    if (h->fast_mode) {
        cufftDestroy(h->fft_plan_r2c);
        cufftDestroy(h->fft_plan_c2r);
        cudaStreamDestroy(h->stream_nb);
        cudaStreamDestroy(h->stream_spme);
        cudaEventDestroy(h->ev_pos_ready);
        cudaEventDestroy(h->ev_spme_done);
        cudaFree(h->d_forces_f32); cudaFree(h->d_forces_spme_f32);
        cudaFree(h->d_pos_f32); cudaFree(h->d_lj_table);
        cudaFree(h->d_cell_count); cudaFree(h->d_cell_cl_start);
        cudaFree(h->d_cell_cl_count); cudaFree(h->d_cell_write_pos);
        cudaFree(h->d_n_clusters); cudaFree(h->d_cl_orig); cudaFree(h->d_cl_cell);
        cudaFree(h->d_cl_atype); cudaFree(h->d_cl_pos); cudaFree(h->d_cl_forces_f32);
        cudaFree(h->d_cl_bb_min); cudaFree(h->d_cl_bb_max);
        cudaFree(h->d_cj_count); cudaFree(h->d_cj_list); cudaFree(h->d_cj_excl);
        cudaFree(h->d_grid_r); cudaFree(h->d_grid_k); cudaFree(h->d_bx_f); cudaFree(h->d_by_f); cudaFree(h->d_bz_f);
    } else {
        cufftDestroy(h->fft_plan_z);
        cudaFree(h->d_grid_z); cudaFree(h->d_bx); cudaFree(h->d_by); cudaFree(h->d_bz);
    }
    cudaFree(h->d_pos); cudaFree(h->d_old_pos); cudaFree(h->d_vel); cudaFree(h->d_forces);
    cudaFree(h->d_inv_m); cudaFree(h->d_q); cudaFree(h->d_atype);
    cudaFree(h->d_type_sig); cudaFree(h->d_type_eps);
    cudaFree(h->d_wsig); cudaFree(h->d_weps);
    cudaFree(h->d_excl_off); cudaFree(h->d_excl_idx);
    cudaFree(h->d_bonds); cudaFree(h->d_angles); cudaFree(h->d_dihs);
    cudaFree(h->d_pairs); cudaFree(h->d_lincs);
    cudaFree(h->d_cell_head); cudaFree(h->d_cell_next); cudaFree(h->d_atom_cell);
    cudaFree(h->d_energies); cudaFree(h->d_err);
    cudaFreeHost(h->h_pinned_energies); cudaFreeHost(h->h_pinned_err);
    delete h;
}

} // extern "C"
