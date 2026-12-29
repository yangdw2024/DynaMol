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
//                    ERR_WALL_PENETRATION(16), ERR_LINCS_CONVERGENCE(32), ERR_NBLIST_OVERFLOW(64)

#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace resident {

constexpr double kPi = 3.14159265358979323846;
constexpr float kPiF = 3.14159265358979323846f;
constexpr double kFElec = 138.935457644382;
constexpr float kFElecF = 138.935457644382f;
constexpr double kWallHardGuardNm = 0.05;
constexpr double kForceGuard = 1.0e9;
constexpr int kMaxCjPerCluster = 1280;
constexpr int kWarpsPerBlock = 8; // 256 threads/block for higher Blackwell SM occupancy
constexpr int kEwaldTabSize = 2048;

struct StarLincsGpu {
    int32_t heavy;
    int32_t count;
    int32_t h[4];
    double len[4];
};

// Layout of d_energies (25 doubles):
//   [0]=bond, [1]=angle, [2]=dihedral, [3]=lj_sr, [4]=lj_14,
//   [5]=coul_sr, [6]=coul_excl_14, [7]=coul_recip, [8]=slab_3dc, [9]=z_walls,
//   [10]=mz, [11]=ke,
//   [12..17]=virial [xx, yy, zz, xy, xz, yz],
//   [18..23]=ke_tensor6 [ke_xx, ke_yy, ke_zz, ke_xy, ke_xz, ke_yz],
//   [24]=posres, [25]=umbrella, [26]=metad, [27]=dhdl_vdw, [28]=dhdl_coul
constexpr int kNumEnergySlots = 29;
constexpr int kVirOff = 12;
constexpr int kKeDiagOff = 18;
constexpr int kPosResOff = 24;
constexpr int kUmbrellaOff = 25;
constexpr int kMetadOff = 26;
constexpr int kDhdlVdwOff = 27;
constexpr int kDhdlCoulOff = 28;

struct CellMat {
    double ax, by, cz;
    double bx, cx, cy;
};

struct CellMatF {
    float ax, by, cz;
    float bx, cx, cy;
    float inv_ax, inv_by, inv_cz;
    float h01, h02, h12;
};

struct GraphStepParams {
    CellMat cell;
    CellMatF cell_f;
    CellMatF ecell_f;
    double v_scale;
    double vol_ext;
    double umb_z0;
    double umb_k;
    float half_skin2;
    float _pad;
};

static inline CellMatF make_cell_f(const CellMat& c) {
    double h00 = 1.0 / c.ax;
    double h11 = 1.0 / c.by;
    double h22 = 1.0 / c.cz;
    double h01 = -c.bx / (c.ax * c.by);
    double h12 = -c.cy / (c.by * c.cz);
    double h02 = (c.bx * c.cy - c.by * c.cx) / (c.ax * c.by * c.cz);
    return CellMatF{
        static_cast<float>(c.ax), static_cast<float>(c.by), static_cast<float>(c.cz),
        static_cast<float>(c.bx), static_cast<float>(c.cx), static_cast<float>(c.cy),
        static_cast<float>(h00), static_cast<float>(h11), static_cast<float>(h22),
        static_cast<float>(h01), static_cast<float>(h02), static_cast<float>(h12)
    };
}

static inline bool host_is_triclinic(const CellMat& c) {
    return (std::fabs(c.bx) > 1e-12) || (std::fabs(c.cx) > 1e-12) || (std::fabs(c.cy) > 1e-12);
}

static inline void host_perp_heights(const CellMat& c, double& hx, double& hy, double& hz) {
    double h00 = 1.0 / c.ax;
    double h11 = 1.0 / c.by;
    double h01 = -c.bx / (c.ax * c.by);
    double h12 = -c.cy / (c.by * c.cz);
    double h02 = (c.bx * c.cy - c.by * c.cx) / (c.ax * c.by * c.cz);
    hx = 1.0 / std::sqrt(h00 * h00 + h01 * h01 + h02 * h02);
    hy = 1.0 / std::sqrt(h11 * h11 + h12 * h12);
    hz = c.cz;
}

struct BondGpu { int32_t i, j; double r0, k; };
struct AngleGpu { int32_t i, j, k; double theta0, k_theta; };
struct UbAngleGpu { int32_t i, j, k; double theta0, k_theta, r13_0, k_ub; };
struct DihedralGpu { int32_t i, j, k, l; double phi0, k_phi; int32_t mult; };
struct RbDihedralGpu { int32_t i, j, k, l; double c[6]; };
struct HarmonicImproperGpu { int32_t i, j, k, l; double xi0, k_xi; };
struct Pair14Gpu { int32_t i, j; double sigma, epsilon, fudge_qq, c6, c12; };
struct LincsGpu { int32_t i, j; double length; };
struct SettleGpu { int32_t ow, hw1, hw2; double d_oh, d_hh; };
struct VSiteGpu { int32_t vsite, i, j, k, l, kind; double a, b, c; };
struct PosResGpu { int32_t atom, _pad; double ref_x, ref_y, ref_z, fc_x, fc_y, fc_z; };
struct CmapGpu { int32_t i, j, k, l, m, grid_offset, n_phi, n_psi; };

__device__ __forceinline__ void mic_vec(const CellMat& c, double dx, double dy, double dz,
                                        double& ox, double& oy, double& oz) {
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
        double min_l = fmin(c.ax, fmin(c.by, c.cz));
        double best_sq = tx * tx + ty * ty + tz * tz;
        if (best_sq >= 0.25 * min_l * min_l) {
            double bx0 = tx, by0 = ty, bz0 = tz;
            for (int ix = -1; ix <= 1; ++ix) {
                for (int iy = -1; iy <= 1; ++iy) {
                    for (int iz = -1; iz <= 1; ++iz) {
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
    }
    ox = tx;
    oy = ty;
    oz = tz;
}

__device__ __forceinline__ void mic_vec_f(const CellMatF& c,
                                          float dx, float dy, float dz,
                                          float& ox, float& oy, float& oz) {
    float nz = rintf(dz * c.inv_cz);
    float tx = dx - c.cx * nz;
    float ty = dy - c.cy * nz;
    float tz = dz - c.cz * nz;
    float ny = rintf(ty * c.inv_by);
    tx -= c.bx * ny;
    ty -= c.by * ny;
    float nx = rintf(tx * c.inv_ax);
    ox = tx - c.ax * nx;
    oy = ty;
    oz = tz;
}

__device__ __forceinline__ void wrap_pos_f(const CellMatF& c, float x, float y, float z,
                                           float& wx, float& wy, float& wz) {
    float sz = z * c.inv_cz;
    float sy = y * c.inv_by + z * c.h12;
    float sx = x * c.inv_ax + y * c.h01 + z * c.h02;
    sx -= floorf(sx);
    sy -= floorf(sy);
    sz -= floorf(sz);
    wx = c.ax * sx + c.bx * sy + c.cx * sz;
    wy = c.by * sy + c.cy * sz;
    wz = c.cz * sz;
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


#include "resident_cluster_nb.cuh"
#include "resident_spme_alchem.cuh"
#include "resident_bonded_constraints.cuh"

struct AlchemicalStateSlot {
    double lambda_vdw = 0.0;
    double lambda_coul = 0.0;
    double e_self = 0.0;
    double alc_dhdl_self = 0.0;
    int populated = 0;
};

struct ResidentHandle {
    int n_atoms, n_types;
    int n_bonds, n_angles, n_ub_angles, n_dihs, n_rb_dihs, n_harm_imps, n_pairs, n_lincs, n_settles, n_vsites, n_posres, n_cmaps;
    int n_lincs_stars, n_lincs_rem;
    int nx, ny, nz;
    int cx, cy, cz, rx, ry, rz, n_cols, n_cells;
    int max_clusters;
    int fast_mode;
    int nstlist;
    int remove_com_mode;
    int nblist_dirty;
    int step_counter;
    int steps_since_rebuild;
    double nb_build_rlist;
    double nb_min_scale;
    uint64_t nb_total_rebuilds, nb_disp_rebuilds;
    CellMat cell;
    double rc, beta, ewald_zfac, wall_rho, wall_r_linpot, lj_rswitch;
    double e_self;
    int enable_3dc, enable_walls, coul_shift, lj_shift, comb_rule, spme_zero_net_force;

    double *d_pos, *d_old_pos, *d_vel, *d_forces, *d_inv_m, *d_q;
    float *d_forces_f32, *d_forces_spme_f32;
    float4 *d_pos_f32, *d_pos_b_f32;
    float4 *d_nblist_ref_pos;
    int *d_nblist_flag;
    int *h_pinned_nb_flag;
    int2 *d_evap_ranges;
    int n_evap_mols, evap_capacity;
    double evap_z_absorb;
    int *d_evap_hit;
    int *h_pinned_evap_hit;
    int32_t *d_atype;
    double *d_type_sig, *d_type_eps, *d_pair_c6, *d_pair_c12, *d_wsig, *d_weps;
    float4 *d_lj_table;
    float2 *d_lj_fsw_table;
    float4 *d_ewald_tab;
    int32_t *d_excl_off, *d_excl_idx;
    int32_t *d_excl_u_off, *d_excl_u_idx;
    BondGpu *d_bonds;
    AngleGpu *d_angles;
    UbAngleGpu *d_ub_angles;
    DihedralGpu *d_dihs;
    RbDihedralGpu *d_rb_dihs;
    HarmonicImproperGpu *d_harm_imps;
    Pair14Gpu *d_pairs;
    LincsGpu *d_lincs;
    StarLincsGpu *d_lincs_stars;
    LincsGpu *d_lincs_rem;
    LincsCsrGpu lincs_csr_f64;
    LincsCsrGpu lincs_csr_rem;
    SettleGpu *d_settles;
    VSiteGpu *d_vsites;
    PosResGpu *d_posres;
    int posres_capacity;
    CmapGpu *d_cmaps;
    double *d_cmap_coeffs;
    int n_umb_a, n_umb_b;
    int32_t *d_umb_a, *d_umb_b;
    double *d_umb_wa, *d_umb_wb, *d_umb_last_cv;
    double umb_z0, umb_k;
    int metad_cv_kind, metad_periodic, n_metad_a, n_metad_b, n_metad_hills, metad_hills_cap;
    int32_t metad_atoms[4];
    int32_t *d_metad_a, *d_metad_b;
    double *d_metad_wa, *d_metad_wb, *d_metad_hills, *d_metad_last_cv;
    int metad2d_cv_kind[2], metad2d_periodic[2], n_metad2d_a[2], n_metad2d_b[2], n_metad2d_hills, metad2d_hills_cap;
    int32_t metad2d_atoms[2][4];
    int32_t *d_metad2d_a[2], *d_metad2d_b[2];
    double *d_metad2d_wa[2], *d_metad2d_wb[2], *d_metad2d_hills, *d_metad2d_last_cv;
    int32_t *d_ext_idx;
    double *d_ext_buf;
    int ext_cap;
    uint8_t *d_env_sub_mask;
    int *d_env_count;
    int *h_pinned_env_count;
    int32_t *d_env_idx;
    double *d_env_pos;
    double *d_env_q;
    int env_cap;
    int alchemical_active, alc_sc_power, alc_sc_coul, alc_couple_intramol;
    double alc_lambda_vdw, alc_lambda_coul, alc_sc_alpha, alc_sc_sigma, alc_dhdl_self;
    uint8_t *d_alc_mask;
    double *d_q_orig;
    int io_prepared;
    double *d_pos_stage[2];
    double *h_pinned_pos[2];
    CellMat io_cell_snap[2];
    cudaStream_t stream_io;
    cudaEvent_t ev_step_ready;
    cudaEvent_t ev_io_done[2];
    int *d_cell_head, *d_cell_next, *d_atom_cell;
    // 8x8 cluster tiling buffers (fast_mode)
    int *d_cell_count, *d_cell_cl_start, *d_cell_cl_count, *d_cell_write_pos, *d_n_clusters;
    int32_t *d_cl_orig, *d_cl_cell, *d_cl_atype;
    float4 *d_cl_pos, *d_cl_bb_min, *d_cl_bb_max;
    int2 *d_cl_orig_mm;
    uint8_t *d_cl_pad_mask;
    int32_t *d_cj_count, *d_cj_list;
    uint64_t *d_cj_excl;
    cufftDoubleComplex *d_grid_z;
    cufftDoubleComplex *d_grid_ml_mm_z = nullptr;
    float *d_grid_r;
    cufftComplex *d_grid_k;
    cufftComplex *d_grid_ml_mm_k = nullptr;
    double *d_forces_spme_f64 = nullptr;
    double *d_bx, *d_by, *d_bz;
    float *d_bx_f, *d_by_f, *d_bz_f;
    double *d_energies; // 21 doubles
    double *d_com_p;    // 4 doubles: Px, Py, Pz, M
    uint32_t *d_err;
    uint32_t *d_lincs_more;
    double *h_pinned_energies;
    uint32_t *h_pinned_err;
    uint32_t *h_pinned_lincs_more;
    int lincs_order;
    int lincs_iter;
    uint64_t cached_vram;
    cufftHandle fft_plan_z;
    cufftHandle fft_plan_r2c;
    cufftHandle fft_plan_c2r;
    cudaStream_t stream_nb;
    cudaStream_t stream_spme;
    cudaEvent_t ev_pos_ready;
    cudaEvent_t ev_spme_done;
    int profile_mode;
    double prof_ms[10]; // [0]=nblist [1]=nb8x8 [2]=unpack [3]=excl14 [4]=bonds [5]=angles [6]=dihs [7]=spme_wait [8]=integ [9]=spme_own
    int prof_steps;
    int use_cuda_graph;
    GraphStepParams* d_graph_params;
    GraphStepParams* h_pinned_gp;
    std::unordered_map<uint64_t, cudaGraphExec_t> graph_cache;
    int active_state_id;
    uint64_t graph_captures;
    uint64_t graph_launches;
    double *orig_d_q, *orig_d_pair_c6, *orig_d_pair_c12;
    float4 *orig_d_lj_table;
    float2 *orig_d_lj_fsw_table;
    BondGpu *orig_d_bonds;
    AngleGpu *orig_d_angles;
    UbAngleGpu *orig_d_ub_angles;
    DihedralGpu *orig_d_dihs;
    RbDihedralGpu *orig_d_rb_dihs;
    HarmonicImproperGpu *orig_d_harm_imps;
    Pair14Gpu *orig_d_pairs;
    std::vector<Rest2StateSlot> rest2_states;
    std::vector<AlchemicalStateSlot> alchemical_states;
};

static void clear_graph_cache(ResidentHandle* h) {
    for (auto& kv : h->graph_cache) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    h->graph_cache.clear();
}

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

__global__ void k_res_net_force_accum_f64(
    const double* __restrict__ forces, const double* __restrict__ inv_m, int n, double* d_out4
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    if (i < n && inv_m[i] > 0.0) {
        acc[0] = forces[3 * i + 0];
        acc[1] = forces[3 * i + 1];
        acc[2] = forces[3 * i + 2];
        acc[3] = 1.0 / inv_m[i];
    }
    double* tgts[4] = {&d_out4[0], &d_out4[1], &d_out4[2], &d_out4[3]};
    block_reduce_add_256<4>(acc, tgts);
}

__global__ void k_res_net_force_sub_f64(
    double* forces, const double* __restrict__ inv_m, int n, const double* __restrict__ d_in4
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || inv_m[i] <= 0.0) return;
    double m_tot = d_in4[3];
    if (m_tot <= 0.0) return;
    double w = (1.0 / inv_m[i]) / m_tot;
    forces[3 * i + 0] -= w * d_in4[0];
    forces[3 * i + 1] -= w * d_in4[1];
    forces[3 * i + 2] -= w * d_in4[2];
}

__global__ void k_res_net_force_accum_f32(
    const float* __restrict__ forces_f32, const double* __restrict__ inv_m, int n, double* d_out4
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    if (i < n && inv_m[i] > 0.0) {
        acc[0] = static_cast<double>(forces_f32[3 * i + 0]);
        acc[1] = static_cast<double>(forces_f32[3 * i + 1]);
        acc[2] = static_cast<double>(forces_f32[3 * i + 2]);
        acc[3] = 1.0 / inv_m[i];
    }
    double* tgts[4] = {&d_out4[0], &d_out4[1], &d_out4[2], &d_out4[3]};
    block_reduce_add_256<4>(acc, tgts);
}

__global__ void k_res_net_force_sub_f32(
    float* forces_f32, const double* __restrict__ inv_m, int n, const double* __restrict__ d_in4
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || inv_m[i] <= 0.0) return;
    double m_tot = d_in4[3];
    if (m_tot <= 0.0) return;
    double w = (1.0 / inv_m[i]) / m_tot;
    forces_f32[3 * i + 0] -= static_cast<float>(w * d_in4[0]);
    forces_f32[3 * i + 1] -= static_cast<float>(w * d_in4[1]);
    forces_f32[3 * i + 2] -= static_cast<float>(w * d_in4[2]);
}

__global__ void k_res_spme_spread_subset_z(
    const double* __restrict__ pos, const int32_t* __restrict__ idx,
    const double* __restrict__ ml_q, int n_sub, int n_atoms,
    CellMat ecell, int nx, int ny, int nz, cufftDoubleComplex* grid, uint32_t* err_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sub) return;
    int i = idx[k];
    if (i < 0 || i >= n_atoms) {
        if (err_flag) atomicOr(err_flag, 4u);
        return;
    }
    double qi = ml_q[k];
    if (qi == 0.0) return;
    double sz = pos[3 * i + 2] / ecell.cz;
    double sy = (pos[3 * i + 1] - ecell.cy * sz) / ecell.by;
    double sx = (pos[3 * i] - ecell.bx * sy - ecell.cx * sz) / ecell.ax;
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

__global__ void k_res_spme_spread_subset_r(
    const double* __restrict__ pos, const int32_t* __restrict__ idx,
    const double* __restrict__ ml_q, int n_sub, int n_atoms,
    CellMatF ecell, int nx, int ny, int nz, float* grid_r, uint32_t* err_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sub) return;
    int i = idx[k];
    if (i < 0 || i >= n_atoms) {
        if (err_flag) atomicOr(err_flag, 4u);
        return;
    }
    float qi = static_cast<float>(ml_q[k]);
    if (qi == 0.0f) return;
    float px = static_cast<float>(pos[3 * i + 0]);
    float py = static_cast<float>(pos[3 * i + 1]);
    float pz = static_cast<float>(pos[3 * i + 2]);
    float sz = pz * ecell.inv_cz;
    float sy = py * ecell.inv_by + pz * ecell.h12;
    float sx = px * ecell.inv_ax + py * ecell.h01 + pz * ecell.h02;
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
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        float qx = qi * mx[ix];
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

__global__ void k_res_spme_kspace_ml_z(
    cufftDoubleComplex* grid, const cufftDoubleComplex* __restrict__ grid_mm, int nx, int ny, int nz,
    const double* bx_m, const double* by_m, const double* bz_m,
    CellMat ecell, double beta, double* vir6
) {
    __shared__ double s_red[8][6];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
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
                cufftDoubleComplex q_ml = grid[tid];
                cufftDoubleComplex q_mm = grid_mm[tid];
                double cross_re = q_ml.x * q_mm.x + q_ml.y * q_mm.y;
                double e_term = 2.0 * g * cross_re;
                double vf = 2.0 / k2 + 1.0 / (2.0 * beta * beta);
                acc[0] = 0.5 * e_term * (vf * kx * kx - 1.0);
                acc[1] = 0.5 * e_term * (vf * ky * ky - 1.0);
                acc[2] = 0.5 * e_term * (vf * kz * kz - 1.0);
                acc[3] = 0.5 * e_term * (vf * kx * ky);
                acc[4] = 0.5 * e_term * (vf * kx * kz);
                acc[5] = 0.5 * e_term * (vf * ky * kz);
                double s = 2.0 * g;
                grid[tid].x = q_ml.x * s;
                grid[tid].y = q_ml.y * s;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        double v = acc[k];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) s_red[warp_id][k] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 6) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
        if (sum != 0.0) atomicAdd(&vir6[lane], sum);
    }
}

__global__ void k_res_spme_kspace_ml_r2c(
    cufftComplex* grid_k, const cufftComplex* __restrict__ grid_mm_k, int nx, int ny, int nz,
    const float* __restrict__ bx_m, const float* __restrict__ by_m, const float* __restrict__ bz_m,
    CellMatF ecell, float beta, double* vir6
) {
    __shared__ double s_red[8][6];
    int nz_c = (nz >> 1) + 1;
    int total_k = nx * ny * nz_c;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    double acc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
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
                cufftComplex q_ml = grid_k[tid];
                cufftComplex q_mm = grid_mm_k[tid];
                float mult = (iz == 0 || ((nz & 1) == 0 && iz == (nz >> 1))) ? 1.0f : 2.0f;
                float cross_re = q_ml.x * q_mm.x + q_ml.y * q_mm.y;
                float e_term = mult * 2.0f * g * cross_re;
                float vf = 2.0f * inv_k2 + 2.0f * inv_4b2;
                acc[0] = static_cast<double>(0.5f * e_term * (vf * kx * kx - 1.0f));
                acc[1] = static_cast<double>(0.5f * e_term * (vf * ky * ky - 1.0f));
                acc[2] = static_cast<double>(0.5f * e_term * (vf * kz * kz - 1.0f));
                acc[3] = static_cast<double>(0.5f * e_term * (vf * kx * ky));
                acc[4] = static_cast<double>(0.5f * e_term * (vf * kx * kz));
                acc[5] = static_cast<double>(0.5f * e_term * (vf * ky * kz));
                float s = 2.0f * g;
                grid_k[tid].x = q_ml.x * s;
                grid_k[tid].y = q_ml.y * s;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        double v = acc[k];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) s_red[warp_id][k] = v;
    }
    __syncthreads();
    if (warp_id == 0 && lane < 6) {
        double sum = 0.0;
        for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
        if (sum != 0.0) atomicAdd(&vir6[lane], sum);
    }
}

__global__ void k_merge_forces_f64(double* forces, const double* spme_forces, int n3) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n3) forces[k] += spme_forces[k];
}

__global__ void k_res_spme_gather_mm_only_z(
    const double* __restrict__ pos, const double* __restrict__ q,
    const uint8_t* __restrict__ sub_mask, int n,
    CellMat ecell, int nx, int ny, int nz,
    const cufftDoubleComplex* __restrict__ phi_grid, double* forces
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || sub_mask[i] != 0) return;
    double qi = q[i];
    if (qi == 0.0) return;
    double sz = pos[3 * i + 2] / ecell.cz;
    double sy = (pos[3 * i + 1] - ecell.cy * sz) / ecell.by;
    double sx = (pos[3 * i] - ecell.bx * sy - ecell.cx * sz) / ecell.ax;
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
    forces[3 * i + 0] -= qi * (h00 * ds0);
    forces[3 * i + 1] -= qi * (h01 * ds0 + h11 * ds1);
    forces[3 * i + 2] -= qi * (h02 * ds0 + h12 * ds1 + h22 * ds2);
}

__global__ void k_res_spme_gather_mm_only_r(
    const float4* __restrict__ pos_f32, const uint8_t* __restrict__ sub_mask, int n,
    CellMatF ecell, int nx, int ny, int nz,
    const float* __restrict__ phi_grid_r, float* forces_f32
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || sub_mask[i] != 0) return;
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
    float gux = 0.0f, guy = 0.0f, guz = 0.0f;
    for (int ix = 0; ix < 4; ++ix) {
        int gx = (bx - ix) % nx; if (gx < 0) gx += nx;
        for (int iy = 0; iy < 4; ++iy) {
            int gy = (by - iy) % ny; if (gy < 0) gy += ny;
            int row = (gx * ny + gy) * nz;
            for (int iz = 0; iz < 4; ++iz) {
                int gz = (bz - iz) % nz; if (gz < 0) gz += nz;
                float phi = __ldg(&phi_grid_r[row + gz]);
                gux += dmx[ix] * my[iy] * mz[iz] * phi;
                guy += mx[ix] * dmy[iy] * mz[iz] * phi;
                guz += mx[ix] * my[iy] * dmz[iz] * phi;
            }
        }
    }
    float ds0 = gux * nx, ds1 = guy * ny, ds2 = guz * nz;
    forces_f32[3 * i + 0] -= p.w * (ecell.inv_ax * ds0);
    forces_f32[3 * i + 1] -= p.w * (ecell.h01 * ds0 + ecell.inv_by * ds1);
    forces_f32[3 * i + 2] -= p.w * (ecell.h02 * ds0 + ecell.h12 * ds1 + ecell.inv_cz * ds2);
}

} // namespace resident

using namespace resident;

extern "C" {

void dynamol_cuda_resident_destroy(void* ptr);

void* dynamol_cuda_resident_create(
    int n_atoms, const double* h_pos, const double* h_vel, const double* h_inv_m, const double* h_q,
    const int32_t* h_atype, int n_types, const double* h_type_sig, const double* h_type_eps,
    const double* h_wsig, const double* h_weps,
    const int32_t* h_excl_off, const int32_t* h_excl_idx, int n_excl_idx,
    const BondGpu* h_bonds, int n_bonds,
    const AngleGpu* h_angles, int n_angles,
    const UbAngleGpu* h_ub_angles, int n_ub_angles,
    const DihedralGpu* h_dihs, int n_dihs,
    const RbDihedralGpu* h_rb_dihs, int n_rb_dihs,
    const HarmonicImproperGpu* h_harm_imps, int n_harm_imps,
    const Pair14Gpu* h_pairs, int n_pairs,
    const LincsGpu* h_lincs, int n_lincs,
    const SettleGpu* h_settles, int n_settles,
    const VSiteGpu* h_vsites, int n_vsites,
    const double* cell_params, double rc, double beta,
    int nx, int ny, int nz, double ewald_zfac,
    int enable_3dc, int enable_walls, double wall_rho, double wall_r_linpot,
    int fast_mode, int nstlist, int remove_com_mode, int lj_shift, int coul_shift,
    int comb_rule, double lj_rswitch
) {
    if (n_atoms <= 0 || n_types <= 0) return nullptr;
    if ((enable_3dc || enable_walls) && (std::fabs(cell_params[4]) > 1e-12 || std::fabs(cell_params[5]) > 1e-12)) {
        // 2D slab 3dc/Z-walls require c perpendicular to XY (cx=cy=0)
        return nullptr;
    }
    auto* h = new ResidentHandle{};
    h->n_atoms = n_atoms;
    h->n_types = n_types;
    h->n_bonds = n_bonds; h->n_angles = n_angles; h->n_ub_angles = n_ub_angles; h->n_dihs = n_dihs;
    h->n_rb_dihs = n_rb_dihs; h->n_harm_imps = n_harm_imps;
    h->n_pairs = n_pairs; h->n_lincs = n_lincs; h->n_settles = n_settles; h->n_vsites = n_vsites;
    h->n_posres = 0; h->posres_capacity = 0; h->d_posres = nullptr;
    h->io_prepared = 0; h->d_pos_stage[0] = nullptr; h->d_pos_stage[1] = nullptr;
    h->h_pinned_pos[0] = nullptr; h->h_pinned_pos[1] = nullptr;
    h->nx = nx; h->ny = ny; h->nz = nz;
    h->fast_mode = fast_mode;
    h->nstlist = std::max(1, nstlist);
    h->remove_com_mode = remove_com_mode;
    h->nblist_dirty = 1;
    h->step_counter = 0;
    h->steps_since_rebuild = 0;
    h->nb_build_rlist = rc;
    h->nb_min_scale = 1.0;
    h->nb_total_rebuilds = 0;
    h->nb_disp_rebuilds = 0;
    h->d_evap_ranges = nullptr;
    h->n_evap_mols = 0;
    h->evap_capacity = 0;
    h->evap_z_absorb = 0.0;
    const char* penv = std::getenv("DYNAMOL_CUDA_PROFILE");
    h->profile_mode = (penv && penv[0] == '1') ? 1 : 0;
    for (int k = 0; k < 10; ++k) h->prof_ms[k] = 0.0;
    h->prof_steps = 0;
    h->cell = CellMat{cell_params[0], cell_params[1], cell_params[2], cell_params[3], cell_params[4], cell_params[5]};
    h->rc = rc; h->beta = beta; h->ewald_zfac = ewald_zfac;
    h->enable_3dc = enable_3dc; h->enable_walls = enable_walls;
    h->wall_rho = wall_rho; h->wall_r_linpot = wall_r_linpot;
    h->coul_shift = coul_shift; h->lj_shift = lj_shift;
    h->comb_rule = (comb_rule == 1 || comb_rule == 3) ? comb_rule : 2;
    h->spme_zero_net_force = 0;
    h->lj_rswitch = (lj_rswitch > 0.0 && lj_rswitch < rc) ? lj_rswitch : 0.0;
    h->lincs_order = 4;
    h->lincs_iter = 2;

    double q2 = 0.0, q_tot = 0.0;
    for (int i = 0; i < n_atoms; ++i) { q2 += h_q[i] * h_q[i]; q_tot += h_q[i]; }
    if (enable_3dc && (!std::isfinite(q_tot) || std::fabs(q_tot) > 1e-4)) {
        delete h;
        return nullptr;
    }
    h->e_self = -kFElec * (beta / sqrt(kPi)) * q2;

    double hx0 = 0.0, hy0 = 0.0, hz0 = 0.0;
    host_perp_heights(h->cell, hx0, hy0, hz0);
    double max_safe_skin0 = std::max(0.05, 0.45 * std::min({hx0, hy0, hz0}) - rc);
    double skin = std::min({max_safe_skin0, 0.24, 0.12 + 0.003 * std::max(0, h->nstlist - 10)});
    double rlist = rc + skin;
    if (fast_mode) {
        auto choose_axis = [&](double L, int& c_out, int& r_out) {
            int c3 = static_cast<int>(floor(L / (0.35 * rlist)));
            if (c3 >= 9) {
                c_out = c3;
                r_out = 3;
            } else {
                int c2 = static_cast<int>(floor(L / (0.55 * rlist)));
                if (c2 >= 5) {
                    c_out = c2;
                    r_out = 2;
                } else {
                    c_out = std::max(3, static_cast<int>(floor(L / rlist)));
                    r_out = 1;
                }
            }
        };
        choose_axis(hx0, h->cx, h->rx);
        choose_axis(hy0, h->cy, h->ry);
        h->cz = std::max(4, std::min(64, static_cast<int>(floor(hz0 / 0.35))));
        h->rz = 1;
        h->n_cols = h->cx * h->cy;
        h->n_cells = h->n_cols * h->cz;
        h->max_clusters = (n_atoms + 7) / 8 + h->n_cols + 1;
    } else {
        h->cx = std::max(3, static_cast<int>(floor(hx0 / rc)));
        h->cy = std::max(3, static_cast<int>(floor(hy0 / rc)));
        h->cz = std::max(3, static_cast<int>(floor(hz0 / rc)));
        h->rx = h->ry = h->rz = 1;
        h->n_cols = h->cx * h->cy;
        h->n_cells = h->cx * h->cy * h->cz;
        h->max_clusters = (n_atoms + 7) / 8 + h->n_cells + 1;
    }

    cudaMalloc(&h->d_pos, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_old_pos, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_vel, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_forces, sizeof(double) * 3 * n_atoms);
    cudaMalloc(&h->d_inv_m, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_q, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_atype, sizeof(int32_t) * n_atoms);
    cudaMalloc(&h->d_type_sig, sizeof(double) * n_types);
    cudaMalloc(&h->d_type_eps, sizeof(double) * n_types);
    cudaMalloc(&h->d_pair_c6, sizeof(double) * static_cast<size_t>(n_types) * n_types);
    cudaMalloc(&h->d_pair_c12, sizeof(double) * static_cast<size_t>(n_types) * n_types);
    cudaMalloc(&h->d_wsig, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_weps, sizeof(double) * n_atoms);
    cudaMalloc(&h->d_excl_off, sizeof(int32_t) * (n_atoms + 1));
    cudaMalloc(&h->d_excl_idx, sizeof(int32_t) * std::max(1, n_excl_idx));
    cudaMalloc(&h->d_bonds, sizeof(BondGpu) * std::max(1, n_bonds));
    cudaMalloc(&h->d_angles, sizeof(AngleGpu) * std::max(1, n_angles));
    cudaMalloc(&h->d_ub_angles, sizeof(UbAngleGpu) * std::max(1, n_ub_angles));
    cudaMalloc(&h->d_dihs, sizeof(DihedralGpu) * std::max(1, n_dihs));
    cudaMalloc(&h->d_rb_dihs, sizeof(RbDihedralGpu) * std::max(1, n_rb_dihs));
    cudaMalloc(&h->d_harm_imps, sizeof(HarmonicImproperGpu) * std::max(1, n_harm_imps));
    cudaMalloc(&h->d_pairs, sizeof(Pair14Gpu) * std::max(1, n_pairs));
    cudaMalloc(&h->d_lincs, sizeof(LincsGpu) * std::max(1, n_lincs));
    cudaMalloc(&h->d_settles, sizeof(SettleGpu) * std::max(1, n_settles));
    cudaMalloc(&h->d_vsites, sizeof(VSiteGpu) * std::max(1, n_vsites));
    cudaMalloc(&h->d_cell_head, sizeof(int) * h->n_cells);
    cudaMalloc(&h->d_cell_next, sizeof(int) * n_atoms);
    cudaMalloc(&h->d_atom_cell, sizeof(int) * n_atoms);
    cudaMalloc(&h->d_energies, sizeof(double) * kNumEnergySlots);
    cudaMalloc(&h->d_com_p, sizeof(double) * 4);
    cudaMalloc(&h->d_err, sizeof(uint32_t));
    cudaMemset(h->d_err, 0, sizeof(uint32_t));
    cudaMalloc(&h->d_lincs_more, sizeof(uint32_t));
    cudaMemset(h->d_lincs_more, 0, sizeof(uint32_t));
    cudaMalloc(&h->d_nblist_flag, sizeof(int));
    cudaMemset(h->d_nblist_flag, 0, sizeof(int));
    cudaMalloc(&h->d_evap_hit, sizeof(int));
    cudaMemset(h->d_evap_hit, 0, sizeof(int));
    cudaHostAlloc(&h->h_pinned_energies, sizeof(double) * kNumEnergySlots, cudaHostAllocDefault);
    cudaHostAlloc(&h->h_pinned_err, sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc(&h->h_pinned_lincs_more, sizeof(uint32_t), cudaHostAllocDefault);
    *h->h_pinned_lincs_more = 0;
    cudaHostAlloc(&h->h_pinned_nb_flag, sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc(&h->h_pinned_evap_hit, sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc(&h->h_pinned_env_count, sizeof(int), cudaHostAllocDefault);
    *h->h_pinned_nb_flag = 0;
    *h->h_pinned_evap_hit = 0;
    *h->h_pinned_env_count = 0;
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
    if (n_ub_angles > 0) cudaMemcpy(h->d_ub_angles, h_ub_angles, sizeof(UbAngleGpu) * n_ub_angles, cudaMemcpyHostToDevice);
    if (n_dihs > 0) cudaMemcpy(h->d_dihs, h_dihs, sizeof(DihedralGpu) * n_dihs, cudaMemcpyHostToDevice);
    if (n_rb_dihs > 0) cudaMemcpy(h->d_rb_dihs, h_rb_dihs, sizeof(RbDihedralGpu) * n_rb_dihs, cudaMemcpyHostToDevice);
    if (n_harm_imps > 0) cudaMemcpy(h->d_harm_imps, h_harm_imps, sizeof(HarmonicImproperGpu) * n_harm_imps, cudaMemcpyHostToDevice);
    if (n_pairs > 0) cudaMemcpy(h->d_pairs, h_pairs, sizeof(Pair14Gpu) * n_pairs, cudaMemcpyHostToDevice);
    if (n_lincs > 0) cudaMemcpy(h->d_lincs, h_lincs, sizeof(LincsGpu) * n_lincs, cudaMemcpyHostToDevice);
    if (n_settles > 0) cudaMemcpy(h->d_settles, h_settles, sizeof(SettleGpu) * n_settles, cudaMemcpyHostToDevice);
    h->active_state_id = 0;
    h->graph_captures = 0;
    h->graph_launches = 0;
    h->orig_d_q = h->d_q;
    h->orig_d_pair_c6 = h->d_pair_c6;
    h->orig_d_pair_c12 = h->d_pair_c12;
    h->orig_d_lj_table = nullptr;
    h->orig_d_lj_fsw_table = nullptr;
    h->orig_d_bonds = h->d_bonds;
    h->orig_d_angles = h->d_angles;
    h->orig_d_ub_angles = h->d_ub_angles;
    h->orig_d_dihs = h->d_dihs;
    h->orig_d_rb_dihs = h->d_rb_dihs;
    h->orig_d_harm_imps = h->d_harm_imps;
    h->orig_d_pairs = h->d_pairs;
    cudaStreamCreateWithFlags(&h->stream_nb, cudaStreamNonBlocking);
    h->stream_spme = nullptr;

    if (n_vsites > 0) {
        cudaMemcpyAsync(h->d_vsites, h_vsites, sizeof(VSiteGpu) * n_vsites, cudaMemcpyHostToDevice, h->stream_nb);
        k_res_construct_vsites<<<(n_vsites + 255) / 256, 256, 0, h->stream_nb>>>(h->d_pos, h->d_vsites, n_vsites, h->cell, h->d_err);
        uint32_t err0 = 0;
        cudaMemcpyAsync(&err0, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, h->stream_nb);
        cudaStreamSynchronize(h->stream_nb);
        if (err0 != 0) {
            dynamol_cuda_resident_destroy(h);
            return nullptr;
        }
    }

    std::vector<double> pair_c6_init(static_cast<size_t>(n_types) * n_types);
    std::vector<double> pair_c12_init(static_cast<size_t>(n_types) * n_types);
    for (int ti = 0; ti < n_types; ++ti) {
        for (int tj = 0; tj < n_types; ++tj) {
            double sig = (h->comb_rule == 3)
                ? sqrt(h_type_sig[ti] * h_type_sig[tj])
                : (0.5 * (h_type_sig[ti] + h_type_sig[tj]));
            double eps = sqrt(h_type_eps[ti] * h_type_eps[tj]);
            double s2 = sig * sig;
            double s6 = s2 * s2 * s2;
            pair_c6_init[ti * n_types + tj] = 4.0 * eps * s6;
            pair_c12_init[ti * n_types + tj] = 4.0 * eps * s6 * s6;
        }
    }
    cudaMemcpy(h->d_pair_c6, pair_c6_init.data(), sizeof(double) * pair_c6_init.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(h->d_pair_c12, pair_c12_init.data(), sizeof(double) * pair_c12_init.size(), cudaMemcpyHostToDevice);

    std::vector<double> bx, by, bz;
    std::vector<float> bx_f, by_f, bz_f;
    build_moduli(nx, bx, bx_f); build_moduli(ny, by, by_f); build_moduli(nz, bz, bz_f);

    if (fast_mode) {
        // Precompute fused LJ pair table [ti * n_types + tj]: (c6, c12, u_shift, 0)
        // plus optional ForceSwitch (a, b) table for r_switch < r < rc
        std::vector<float4> lj_tbl(static_cast<size_t>(n_types) * n_types);
        std::vector<float2> lj_fsw_tbl(static_cast<size_t>(n_types) * n_types);
        for (int idx_p = 0; idx_p < n_types * n_types; ++idx_p) {
            double c6 = pair_c6_init[idx_p];
            double c12 = pair_c12_init[idx_p];
            double u_sh = 0.0;
            double a_sw = 0.0, b_sw = 0.0;
            if (c6 > 0.0 || c12 > 0.0) {
                double rc3 = rc * rc * rc;
                double rc6 = rc3 * rc3;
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
            lj_tbl[idx_p] = make_float4(
                static_cast<float>(6.0 * c6),
                static_cast<float>(12.0 * c12),
                static_cast<float>(u_sh),
                0.0f
            );
            lj_fsw_tbl[idx_p] = make_float2(
                static_cast<float>(a_sw),
                static_cast<float>(b_sw)
            );
        }
        cudaMalloc(&h->d_forces_f32, sizeof(float) * 3 * n_atoms);
        cudaMalloc(&h->d_forces_spme_f32, sizeof(float) * 3 * n_atoms);
        cudaMemset(h->d_forces_spme_f32, 0, sizeof(float) * 3 * n_atoms);
        cudaMalloc(&h->d_pos_f32, sizeof(float4) * n_atoms);
        cudaMalloc(&h->d_nblist_ref_pos, sizeof(float4) * n_atoms);
        cudaMalloc(&h->d_lj_table, sizeof(float4) * lj_tbl.size());
        cudaMemcpy(h->d_lj_table, lj_tbl.data(), sizeof(float4) * lj_tbl.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&h->d_lj_fsw_table, sizeof(float2) * lj_fsw_tbl.size());
        cudaMemcpy(h->d_lj_fsw_table, lj_fsw_tbl.data(), sizeof(float2) * lj_fsw_tbl.size(), cudaMemcpyHostToDevice);
        h->orig_d_lj_table = h->d_lj_table;
        h->orig_d_lj_fsw_table = h->d_lj_fsw_table;
        // Build 2048-point exact Ewald real-space lookup table (g_F, g_U, dg_F, dg_U) as single float4 load
        std::vector<float2> ew_raw(kEwaldTabSize);
        double two_b_spi = 2.0 * beta / sqrt(kPi);
        double c_sh = h->coul_shift ? (erfc(beta * rc) / rc) : 0.0;
        for (int k = 0; k < kEwaldTabSize; ++k) {
            double r = (rc * static_cast<double>(k)) / static_cast<double>(kEwaldTabSize - 2);
            double br = beta * r;
            double erfc_br = erfc(br);
            double g_f = erfc_br + two_b_spi * r * exp(-br * br);
            double g_u = erfc_br - c_sh * r;
            ew_raw[k] = make_float2(static_cast<float>(g_f), static_cast<float>(g_u));
        }
        std::vector<float4> ew_tab(kEwaldTabSize);
        for (int k = 0; k < kEwaldTabSize; ++k) {
            float2 e0 = ew_raw[k];
            float2 e1 = (k + 1 < kEwaldTabSize) ? ew_raw[k + 1] : ew_raw[k];
            ew_tab[k] = make_float4(e0.x, e0.y, e1.x - e0.x, e1.y - e0.y);
        }
        cudaMalloc(&h->d_ewald_tab, sizeof(float4) * ew_tab.size());
        cudaMemcpy(h->d_ewald_tab, ew_tab.data(), sizeof(float4) * ew_tab.size(), cudaMemcpyHostToDevice);

        // Pre-filter upper-triangular charged exclusions (j > i and q[i]*q[j] != 0)
        std::vector<int32_t> u_off(static_cast<size_t>(n_atoms) + 1, 0);
        std::vector<int32_t> u_idx;
        u_idx.reserve(static_cast<size_t>(n_excl_idx) / 2 + 1);
        for (int i = 0; i < n_atoms; ++i) {
            if (h_q[i] != 0.0) {
                for (int k = h_excl_off[i]; k < h_excl_off[i + 1]; ++k) {
                    int j = h_excl_idx[k];
                    if (j > i && h_q[j] != 0.0) u_idx.push_back(j);
                }
            }
            u_off[i + 1] = static_cast<int32_t>(u_idx.size());
        }
        cudaMalloc(&h->d_excl_u_off, sizeof(int32_t) * u_off.size());
        cudaMalloc(&h->d_excl_u_idx, sizeof(int32_t) * std::max<size_t>(1, u_idx.size()));
        cudaMemcpy(h->d_excl_u_off, u_off.data(), sizeof(int32_t) * u_off.size(), cudaMemcpyHostToDevice);
        if (!u_idx.empty()) {
            cudaMemcpy(h->d_excl_u_idx, u_idx.data(), sizeof(int32_t) * u_idx.size(), cudaMemcpyHostToDevice);
        }

        // Partition LINCS constraints into disjoint register-only heavy-atom stars + remainder
        // Pre-pass: ensure no heavy atom spans both stars and rem_lincs (which would desync bond lengths)
        std::vector<int> deg(static_cast<size_t>(n_atoms), 0);
        std::vector<int> h_cnt(static_cast<size_t>(n_atoms), 0);
        std::vector<uint8_t> has_rem_c(static_cast<size_t>(n_atoms), 0);
        for (int k = 0; k < n_lincs; ++k) {
            int a = h_lincs[k].i, b = h_lincs[k].j;
            deg[a]++; deg[b]++;
        }
        for (int k = 0; k < n_lincs; ++k) {
            int a = h_lincs[k].i, b = h_lincs[k].j;
            bool a_h = (deg[a] == 1 && h_inv_m[a] > h_inv_m[b]);
            bool b_h = (deg[b] == 1 && h_inv_m[b] > h_inv_m[a]);
            if (a_h && h_cnt[b] < 4) {
                h_cnt[b]++;
            } else if (b_h && h_cnt[a] < 4) {
                h_cnt[a]++;
            } else {
                has_rem_c[a] = 1;
                has_rem_c[b] = 1;
            }
        }
        std::vector<std::vector<std::pair<int32_t, double>>> star_map(static_cast<size_t>(n_atoms));
        std::vector<LincsGpu> rem_lincs;
        for (int k = 0; k < n_lincs; ++k) {
            int a = h_lincs[k].i, b = h_lincs[k].j;
            bool a_h = (deg[a] == 1 && h_inv_m[a] > h_inv_m[b]);
            bool b_h = (deg[b] == 1 && h_inv_m[b] > h_inv_m[a]);
            if (a_h && !has_rem_c[b] && star_map[b].size() < 4) {
                star_map[b].push_back({a, h_lincs[k].length});
            } else if (b_h && !has_rem_c[a] && star_map[a].size() < 4) {
                star_map[a].push_back({b, h_lincs[k].length});
            } else {
                rem_lincs.push_back(h_lincs[k]);
            }
        }
        std::vector<StarLincsGpu> stars;
        for (int c = 0; c < n_atoms; ++c) {
            if (!star_map[c].empty()) {
                StarLincsGpu st{};
                st.heavy = c;
                st.count = static_cast<int32_t>(star_map[c].size());
                for (int m = 0; m < st.count; ++m) {
                    st.h[m] = star_map[c][m].first;
                    st.len[m] = star_map[c][m].second;
                }
                stars.push_back(st);
            }
        }
        h->n_lincs_stars = static_cast<int>(stars.size());
        h->n_lincs_rem = static_cast<int>(rem_lincs.size());
        cudaMalloc(&h->d_lincs_stars, sizeof(StarLincsGpu) * std::max<size_t>(1, stars.size()));
        h->d_lincs_rem = nullptr;
        if (!stars.empty()) {
            cudaMemcpy(h->d_lincs_stars, stars.data(), sizeof(StarLincsGpu) * stars.size(), cudaMemcpyHostToDevice);
        }
        if (!rem_lincs.empty()) {
            h->lincs_csr_rem = build_lincs_csr(n_atoms, h_inv_m, rem_lincs.data(), static_cast<int>(rem_lincs.size()));
        }

        cudaMalloc(&h->d_cell_count, sizeof(int) * h->n_cells);
        cudaMalloc(&h->d_cell_cl_start, sizeof(int) * h->n_cols);
        cudaMalloc(&h->d_cell_cl_count, sizeof(int) * h->n_cols);
        cudaMalloc(&h->d_cell_write_pos, sizeof(int) * h->n_cells);
        cudaMalloc(&h->d_n_clusters, sizeof(int));
        cudaMalloc(&h->d_cl_orig, sizeof(int32_t) * static_cast<size_t>(h->max_clusters) * 8);
        cudaMalloc(&h->d_cl_cell, sizeof(int32_t) * h->max_clusters);
        cudaMalloc(&h->d_cl_atype, sizeof(int32_t) * static_cast<size_t>(h->max_clusters) * 8);
        cudaMalloc(&h->d_cl_pos, sizeof(float4) * static_cast<size_t>(h->max_clusters) * 8);
        cudaMalloc(&h->d_cl_bb_min, sizeof(float4) * h->max_clusters);
        cudaMalloc(&h->d_cl_bb_max, sizeof(float4) * h->max_clusters);
        cudaMalloc(&h->d_cl_orig_mm, sizeof(int2) * h->max_clusters);
        cudaMalloc(&h->d_cl_pad_mask, sizeof(uint8_t) * h->max_clusters);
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
        int low_p = 0, high_p = 0;
        cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
        if (h->stream_nb) { cudaStreamDestroy(h->stream_nb); h->stream_nb = nullptr; }
        cudaStreamCreateWithPriority(&h->stream_nb, cudaStreamNonBlocking, low_p);
        cudaStreamCreateWithPriority(&h->stream_spme, cudaStreamNonBlocking, high_p);
        cudaEventCreateWithFlags(&h->ev_pos_ready, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&h->ev_spme_done, cudaEventDisableTiming);
        cufftPlan3d(&h->fft_plan_r2c, nx, ny, nz, CUFFT_R2C);
        cufftPlan3d(&h->fft_plan_c2r, nx, ny, nz, CUFFT_C2R);
        cufftSetStream(h->fft_plan_r2c, h->stream_spme);
        cufftSetStream(h->fft_plan_c2r, h->stream_spme);
        cudaMalloc(&h->d_graph_params, sizeof(GraphStepParams));
        cudaMallocHost(&h->h_pinned_gp, sizeof(GraphStepParams));
        const char* cg_env = std::getenv("DYNAMOL_CUDA_GRAPH");
        h->use_cuda_graph = (cg_env && std::string(cg_env) == "0") ? 0 : 1;
    } else {
        cudaMalloc(&h->d_grid_z, sizeof(cufftDoubleComplex) * nx * ny * nz);
        cudaMalloc(&h->d_bx, sizeof(double) * nx);
        cudaMalloc(&h->d_by, sizeof(double) * ny);
        cudaMalloc(&h->d_bz, sizeof(double) * nz);
        cudaMemcpy(h->d_bx, bx.data(), sizeof(double) * nx, cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_by, by.data(), sizeof(double) * ny, cudaMemcpyHostToDevice);
        cudaMemcpy(h->d_bz, bz.data(), sizeof(double) * nz, cudaMemcpyHostToDevice);
        cufftPlan3d(&h->fft_plan_z, nx, ny, nz, CUFFT_Z2Z);
        cufftSetStream(h->fft_plan_z, h->stream_nb);
        if (n_lincs > 0) {
            h->lincs_csr_f64 = build_lincs_csr(n_atoms, h_inv_m, h_lincs, n_lincs);
        }
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        h->cached_vram = static_cast<uint64_t>(total_b - free_b);
    }
    return h;
}

static void enqueue_fast_step(
    ResidentHandle* h, int do_step, bool calc_ener_vir, double dt, double v_scale, double mu_xy, double mu_z,
    const GraphStepParams* d_gp = nullptr, bool update_host_counters = true, bool force_disp_check = false
) {
    int n = h->n_atoms;
    int ab = (n + 255) / 256;
    int total_grid = h->nx * h->ny * h->nz;
    double* d_vir6 = &h->d_energies[kVirOff];
    cudaStream_t snb = h->stream_nb;
    cudaStream_t ssp = h->stream_spme;
    cudaEvent_t pe[11];
    if (h->profile_mode) {
        for (int k = 0; k < 11; ++k) cudaEventCreate(&pe[k]);
    }
    auto mark = [&](int idx, cudaStream_t st) { if (h->profile_mode) cudaEventRecord(pe[idx], st); };
    CellMatF cell_f = make_cell_f(h->cell);
    bool is_triclinic = host_is_triclinic(h->cell);

    if (calc_ener_vir) {
        cudaMemsetAsync(h->d_energies, 0, sizeof(double) * kNumEnergySlots, snb);
    } else if (h->enable_3dc) {
        cudaMemsetAsync(&h->d_energies[10], 0, sizeof(double), snb);
    }
    k_pack_pos_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->alchemical_active ? h->d_q_orig : h->d_q, n, h->d_pos_f32);
    if (h->alchemical_active && h->d_pos_b_f32) {
        k_pack_pos_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, h->d_pos_b_f32);
    }
    cudaEventRecord(h->ev_pos_ready, snb);

    // Launch Real-to-Complex CUFFT_R2C/C2R SPME concurrently on stream_spme!
    if (h->beta > 0.0) {
        CellMat ecell = h->cell;
        ecell.cz *= h->ewald_zfac;
        CellMatF ecell_f = make_cell_f(ecell);
        int nz_c = (h->nz >> 1) + 1;
        int total_k = h->nx * h->ny * nz_c;
        cudaStreamWaitEvent(ssp, h->ev_pos_ready, 0);
        mark(9, ssp);
        if (h->alchemical_active && h->d_pos_b_f32) {
            float wa = static_cast<float>(1.0 - h->alc_lambda_coul);
            float wb = static_cast<float>(h->alc_lambda_coul);
            cudaMemsetAsync(h->d_forces_spme_f32, 0, sizeof(float) * 3 * n, ssp);
            cudaMemsetAsync(h->d_grid_r, 0, sizeof(float) * total_grid, ssp);
            k_res_spme_spread_r<<<ab, 256, 0, ssp>>>(h->d_pos_f32, n, ecell_f, h->nx, h->ny, h->nz, h->d_grid_r, d_gp);
            cufftExecR2C(h->fft_plan_r2c, h->d_grid_r, h->d_grid_k);
            if (calc_ener_vir) {
                k_res_spme_kspace_r2c_weighted<true><<<(total_k + 255) / 256, 256, 0, ssp>>>(h->d_grid_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f, ecell_f, static_cast<float>(h->beta), wa, -1.0f, &h->d_energies[7], &h->d_energies[kDhdlCoulOff], d_vir6, d_gp);
            } else {
                k_res_spme_kspace_r2c_weighted<false><<<(total_k + 255) / 256, 256, 0, ssp>>>(h->d_grid_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f, ecell_f, static_cast<float>(h->beta), wa, -1.0f, &h->d_energies[7], &h->d_energies[kDhdlCoulOff], d_vir6, d_gp);
            }
            if (wa != 0.0f) {
                cufftExecC2R(h->fft_plan_c2r, h->d_grid_k, h->d_grid_r);
                k_res_spme_gather_r_add<<<ab, 256, 0, ssp>>>(h->d_pos_f32, n, ecell_f, h->nx, h->ny, h->nz, h->d_grid_r, h->d_forces_spme_f32, d_gp);
            }
            cudaMemsetAsync(h->d_grid_r, 0, sizeof(float) * total_grid, ssp);
            k_res_spme_spread_r<<<ab, 256, 0, ssp>>>(h->d_pos_b_f32, n, ecell_f, h->nx, h->ny, h->nz, h->d_grid_r, d_gp);
            cufftExecR2C(h->fft_plan_r2c, h->d_grid_r, h->d_grid_k);
            if (calc_ener_vir) {
                k_res_spme_kspace_r2c_weighted<true><<<(total_k + 255) / 256, 256, 0, ssp>>>(h->d_grid_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f, ecell_f, static_cast<float>(h->beta), wb, 1.0f, &h->d_energies[7], &h->d_energies[kDhdlCoulOff], d_vir6, d_gp);
            } else {
                k_res_spme_kspace_r2c_weighted<false><<<(total_k + 255) / 256, 256, 0, ssp>>>(h->d_grid_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f, ecell_f, static_cast<float>(h->beta), wb, 1.0f, &h->d_energies[7], &h->d_energies[kDhdlCoulOff], d_vir6, d_gp);
            }
            if (wb != 0.0f) {
                cufftExecC2R(h->fft_plan_c2r, h->d_grid_k, h->d_grid_r);
                k_res_spme_gather_r_add<<<ab, 256, 0, ssp>>>(h->d_pos_b_f32, n, ecell_f, h->nx, h->ny, h->nz, h->d_grid_r, h->d_forces_spme_f32, d_gp);
            }
        } else {
            cudaMemsetAsync(h->d_grid_r, 0, sizeof(float) * total_grid, ssp);
            k_res_spme_spread_r<<<ab, 256, 0, ssp>>>(h->d_pos_f32, n, ecell_f, h->nx, h->ny, h->nz, h->d_grid_r, d_gp);
            cufftExecR2C(h->fft_plan_r2c, h->d_grid_r, h->d_grid_k);
            if (calc_ener_vir) {
                k_res_spme_kspace_r2c<true><<<(total_k + 255) / 256, 256, 0, ssp>>>(h->d_grid_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f, ecell_f, static_cast<float>(h->beta), &h->d_energies[7], d_vir6, d_gp);
            } else {
                k_res_spme_kspace_r2c<false><<<(total_k + 255) / 256, 256, 0, ssp>>>(h->d_grid_k, h->nx, h->ny, h->nz, h->d_bx_f, h->d_by_f, h->d_bz_f, ecell_f, static_cast<float>(h->beta), &h->d_energies[7], d_vir6, d_gp);
            }
            cufftExecC2R(h->fft_plan_c2r, h->d_grid_k, h->d_grid_r);
            k_res_spme_gather_r<<<ab, 256, 0, ssp>>>(h->d_pos_f32, n, ecell_f, h->nx, h->ny, h->nz, h->d_grid_r, h->d_forces_spme_f32, d_gp);
        }
        mark(10, ssp);
        cudaEventRecord(h->ev_spme_done, ssp);
    } else {
        cudaMemsetAsync(h->d_forces_spme_f32, 0, sizeof(float) * 3 * n, snb);
    }

    mark(0, snb);
    int cl_blocks = (h->max_clusters + 255) / 256;
    double hx_cur = 0.0, hy_cur = 0.0, hz_cur = 0.0;
    host_perp_heights(h->cell, hx_cur, hy_cur, hz_cur);
    double max_safe_skin = std::max(0.05, 0.45 * std::min({hx_cur, hy_cur, hz_cur}) - h->rc);
    double skin_cur = std::min({max_safe_skin, 0.24, 0.12 + 0.003 * std::max(0, h->nstlist - 10)});
    if (!d_gp && (h->nblist_dirty || (h->steps_since_rebuild >= h->nstlist))) {
        h->nblist_dirty = 0;
        h->steps_since_rebuild = 0;
        h->nb_build_rlist = h->rc + skin_cur;
        h->nb_min_scale = 1.0;
        h->nb_total_rebuilds++;
        *h->h_pinned_nb_flag = 0;
        cudaMemsetAsync(h->d_nblist_flag, 0, sizeof(int), snb);
        cudaMemcpyAsync(h->d_nblist_ref_pos, h->d_pos_f32, sizeof(float4) * n, cudaMemcpyDeviceToDevice, snb);
        cudaMemsetAsync(h->d_cell_count, 0, sizeof(int) * h->n_cells, snb);
        cudaMemsetAsync(h->d_cl_orig, -1, sizeof(int32_t) * static_cast<size_t>(h->max_clusters) * 8, snb);
        k_count_cells_f32<<<ab, 256, 0, snb>>>(h->d_pos_f32, n, cell_f, h->cx, h->cy, h->cz, h->d_cell_count, h->d_atom_cell);
        k_prefix_cols_to_clusters<<<1, 256, 0, snb>>>(h->d_cell_count, h->n_cols, h->cz, h->d_cell_cl_start, h->d_cell_cl_count, h->d_cell_write_pos, h->d_n_clusters);
        k_scatter_clusters<<<ab, 256, 0, snb>>>(h->d_atom_cell, n, h->cz, h->d_cell_write_pos, h->d_cl_orig, h->d_cl_cell);
        k_pack_clusters_bb<<<cl_blocks, 256, 0, snb>>>(
            h->d_pos_f32, h->d_atype, h->d_cl_orig, h->d_n_clusters,
            cell_f, h->d_cl_pos, h->d_cl_atype, h->d_cl_bb_min, h->d_cl_bb_max,
            h->d_cl_orig_mm, h->d_cl_pad_mask
        );
        float rl = static_cast<float>(h->rc + skin_cur);
        int rx_cur = std::max(1, static_cast<int>(ceil((h->rc + skin_cur) / (hx_cur / h->cx))));
        int ry_cur = std::max(1, static_cast<int>(ceil((h->rc + skin_cur) / (hy_cur / h->cy))));
        k_build_cluster_nblist<<<(h->max_clusters + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, snb>>>(
            h->d_n_clusters, h->d_cl_orig, h->d_cl_cell, h->d_cl_bb_min, h->d_cl_bb_max,
            h->d_cl_orig_mm, h->d_cl_pad_mask,
            h->d_cell_cl_start, h->d_cell_cl_count, h->d_excl_off, h->d_excl_idx,
            h->cx, h->cy, rx_cur, ry_cur, cell_f, is_triclinic ? 1 : 0, rl, rl * rl,
            h->d_cj_count, h->d_cj_list, h->d_cj_excl, h->d_err
        );
    } else {
        k_pack_clusters_pos_fast<<<(h->max_clusters * 8 + 255) / 256, 256, 0, snb>>>(
            h->d_pos_f32, h->d_cl_orig, h->d_n_clusters, cell_f, h->d_cl_pos, d_gp
        );
    }
    mark(1, snb);
    cudaMemsetAsync(h->d_forces_f32, 0, sizeof(float) * 3 * n, snb);
    int nb_blocks = (h->max_clusters + kWarpsPerBlock - 1) / kWarpsPerBlock;
    float rc_f = static_cast<float>(h->rc);
    float rsw_f = static_cast<float>(h->lj_rswitch);
    float beta_f = static_cast<float>(h->beta);
    float tab_scale = static_cast<float>(kEwaldTabSize - 2) / rc_f;
    bool has_fsw = (rsw_f > 0.0f);
    auto launch_nb = [&](auto c_tag, auto t_tag, auto f_tag, auto a_tag) {
        k_nb_cluster_8x8_f32<decltype(c_tag)::value, decltype(t_tag)::value, decltype(f_tag)::value, decltype(a_tag)::value>
            <<<nb_blocks, kWarpsPerBlock * 32, 0, snb>>>(
                h->d_n_clusters, h->d_cl_orig, h->d_cl_pos, h->d_cl_atype,
                h->d_lj_table, h->d_lj_fsw_table, h->n_types, h->d_ewald_tab,
                h->d_cj_count, h->d_cj_list, h->d_cj_excl,
                cell_f, rc_f * rc_f, rsw_f, tab_scale,
                h->d_forces_f32, &h->d_energies[3], &h->d_energies[5], d_vir6, h->d_err, d_gp,
                h->d_alc_mask, h->alc_couple_intramol
            );
    };
    if (h->alchemical_active) {
        if (calc_ener_vir) {
            if (!is_triclinic && !has_fsw)      launch_nb(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else if (!is_triclinic && has_fsw)  launch_nb(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
            else if (is_triclinic && !has_fsw)  launch_nb(std::true_type{}, std::true_type{},  std::false_type{}, std::true_type{});
            else                                launch_nb(std::true_type{}, std::true_type{},  std::true_type{}, std::true_type{});
        } else {
            if (!is_triclinic && !has_fsw)      launch_nb(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else if (!is_triclinic && has_fsw)  launch_nb(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
            else if (is_triclinic && !has_fsw)  launch_nb(std::false_type{}, std::true_type{},  std::false_type{}, std::true_type{});
            else                                launch_nb(std::false_type{}, std::true_type{},  std::true_type{}, std::true_type{});
        }
        double hx_alc = 0.0, hy_alc = 0.0, hz_alc = 0.0;
        host_perp_heights(h->cell, hx_alc, hy_alc, hz_alc);
        int rx_alc = std::max(1, static_cast<int>(ceil(h->rc / (hx_alc / h->cx))));
        int ry_alc = std::max(1, static_cast<int>(ceil(h->rc / (hy_alc / h->cy))));
        int rz_alc = std::max(1, static_cast<int>(ceil(h->rc / (hz_alc / h->cz))));
        cudaMemsetAsync(h->d_cell_head, -1, sizeof(int) * h->n_cells, snb);
        k_build_cells<<<ab, 256, 0, snb>>>(h->d_pos, n, h->cell, h->cx, h->cy, h->cz, h->d_cell_head, h->d_cell_next, h->d_atom_cell);
        k_res_alchemical_pert_fast_f64<<<ab, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_q_orig, h->d_alc_mask, h->d_atype, n,
            h->d_pair_c6, h->d_pair_c12, h->n_types,
            h->d_excl_off, h->d_excl_idx, h->d_cell_head, h->d_cell_next, h->d_atom_cell,
            h->cx, h->cy, h->cz, rx_alc, ry_alc, rz_alc, h->cell, h->rc, h->beta,
            h->coul_shift, h->lj_shift,
            h->alc_lambda_vdw, h->alc_lambda_coul, h->alc_sc_alpha, h->alc_sc_power, h->alc_sc_sigma,
            h->alc_sc_coul, h->alc_couple_intramol, do_step ? 0 : 1,
            h->d_forces_f32, &h->d_energies[3], &h->d_energies[5],
            &h->d_energies[kDhdlVdwOff], &h->d_energies[kDhdlCoulOff], d_vir6, h->d_err, d_gp
        );
    } else {
        if (calc_ener_vir) {
            if (!is_triclinic && !has_fsw)      launch_nb(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            else if (!is_triclinic && has_fsw)  launch_nb(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            else if (is_triclinic && !has_fsw)  launch_nb(std::true_type{}, std::true_type{},  std::false_type{}, std::false_type{});
            else                                launch_nb(std::true_type{}, std::true_type{},  std::true_type{}, std::false_type{});
        } else {
            if (!is_triclinic && !has_fsw)      launch_nb(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            else if (!is_triclinic && has_fsw)  launch_nb(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            else if (is_triclinic && !has_fsw)  launch_nb(std::false_type{}, std::true_type{},  std::false_type{}, std::false_type{});
            else                                launch_nb(std::false_type{}, std::true_type{},  std::true_type{}, std::false_type{});
        }
    }
    mark(2, snb);
    mark(3, snb);

    if (h->alchemical_active) {
        int ex_threads = std::max(n, h->n_pairs);
        k_res_alchemical_excl14_fast_f64<<<(ex_threads + 255) / 256, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_q_orig, h->d_alc_mask, n,
            h->d_excl_off, h->d_excl_idx, h->d_pairs, h->n_pairs,
            h->cell, h->beta, h->alc_lambda_vdw, h->alc_lambda_coul, h->alc_couple_intramol,
            h->d_forces_f32, &h->d_energies[4], &h->d_energies[6],
            &h->d_energies[kDhdlVdwOff], &h->d_energies[kDhdlCoulOff], d_vir6, h->d_err, d_gp
        );
        mark(4, snb);
        if (h->n_bonds > 0) k_res_bonds_f32<true><<<(h->n_bonds + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_bonds, h->n_bonds, h->cell, h->d_forces_f32, &h->d_energies[0], d_vir6, d_gp);
        mark(5, snb);
        if (h->n_angles > 0) k_res_angles_f32<true><<<(h->n_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_angles, h->n_angles, cell_f, h->d_forces_f32, &h->d_energies[1], d_vir6, d_gp);
        if (h->n_ub_angles > 0) k_res_ub_angles_f32<true><<<(h->n_ub_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_ub_angles, h->n_ub_angles, h->cell, h->d_forces_f32, &h->d_energies[1], d_vir6, d_gp);
        mark(6, snb);
        if (h->n_dihs > 0) k_res_dihedrals_f32<true><<<(h->n_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_dihs, h->n_dihs, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        if (h->n_rb_dihs > 0) k_res_rb_dihedrals_f32<true><<<(h->n_rb_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_rb_dihs, h->n_rb_dihs, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        if (h->n_harm_imps > 0) k_res_harm_impropers_f32<true><<<(h->n_harm_imps + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_harm_imps, h->n_harm_imps, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        mark(7, snb);
    } else if (calc_ener_vir) {
        k_excl_f32<true><<<ab, 256, 0, snb>>>(h->d_pos_f32, n, h->d_excl_u_off, h->d_excl_u_idx, cell_f, beta_f, h->d_forces_f32, &h->d_energies[6], d_vir6, h->d_err, d_gp);
        if (h->n_pairs > 0) k_pairs14_f32<true><<<(h->n_pairs + 255) / 256, 256, 0, snb>>>(h->d_pos_f32, h->d_pairs, h->n_pairs, cell_f, h->d_forces_f32, &h->d_energies[4], &h->d_energies[6], d_vir6, h->d_err, d_gp);
        mark(4, snb);
        if (h->n_bonds > 0) k_res_bonds_f32<true><<<(h->n_bonds + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_bonds, h->n_bonds, h->cell, h->d_forces_f32, &h->d_energies[0], d_vir6, d_gp);
        mark(5, snb);
        if (h->n_angles > 0) k_res_angles_f32<true><<<(h->n_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_angles, h->n_angles, cell_f, h->d_forces_f32, &h->d_energies[1], d_vir6, d_gp);
        if (h->n_ub_angles > 0) k_res_ub_angles_f32<true><<<(h->n_ub_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_ub_angles, h->n_ub_angles, h->cell, h->d_forces_f32, &h->d_energies[1], d_vir6, d_gp);
        mark(6, snb);
        if (h->n_dihs > 0) k_res_dihedrals_f32<true><<<(h->n_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_dihs, h->n_dihs, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        if (h->n_rb_dihs > 0) k_res_rb_dihedrals_f32<true><<<(h->n_rb_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_rb_dihs, h->n_rb_dihs, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        if (h->n_harm_imps > 0) k_res_harm_impropers_f32<true><<<(h->n_harm_imps + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_harm_imps, h->n_harm_imps, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        mark(7, snb);
    } else {
        k_excl_f32<false><<<ab, 256, 0, snb>>>(h->d_pos_f32, n, h->d_excl_u_off, h->d_excl_u_idx, cell_f, beta_f, h->d_forces_f32, &h->d_energies[6], d_vir6, h->d_err, d_gp);
        if (h->n_pairs > 0) k_pairs14_f32<false><<<(h->n_pairs + 255) / 256, 256, 0, snb>>>(h->d_pos_f32, h->d_pairs, h->n_pairs, cell_f, h->d_forces_f32, &h->d_energies[4], &h->d_energies[6], d_vir6, h->d_err, d_gp);
        mark(4, snb);
        if (h->n_bonds > 0) k_res_bonds_f32<false><<<(h->n_bonds + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_bonds, h->n_bonds, h->cell, h->d_forces_f32, &h->d_energies[0], d_vir6, d_gp);
        mark(5, snb);
        if (h->n_angles > 0) k_res_angles_f32<false><<<(h->n_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_angles, h->n_angles, cell_f, h->d_forces_f32, &h->d_energies[1], d_vir6, d_gp);
        if (h->n_ub_angles > 0) k_res_ub_angles_f32<false><<<(h->n_ub_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_ub_angles, h->n_ub_angles, h->cell, h->d_forces_f32, &h->d_energies[1], d_vir6, d_gp);
        mark(6, snb);
        if (h->n_dihs > 0) k_res_dihedrals_f32<false><<<(h->n_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_dihs, h->n_dihs, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        if (h->n_rb_dihs > 0) k_res_rb_dihedrals_f32<false><<<(h->n_rb_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_rb_dihs, h->n_rb_dihs, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        if (h->n_harm_imps > 0) k_res_harm_impropers_f32<false><<<(h->n_harm_imps + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_harm_imps, h->n_harm_imps, cell_f, h->d_forces_f32, &h->d_energies[2], d_vir6, d_gp);
        mark(7, snb);
    }

    if (h->enable_3dc) {
        k_res_3dc_mz<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, h->cell.cz, &h->d_energies[10], h->d_err, d_gp);
        double vol_ext = h->cell.ax * h->cell.by * h->cell.cz * h->ewald_zfac;
        k_res_3dc_apply_f32<<<ab, 256, 0, snb>>>(h->d_q, n, &h->d_energies[10], vol_ext, h->d_forces_f32, &h->d_energies[8], d_vir6, d_gp);
    }
    if (h->enable_walls) {
        k_res_zwalls_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_wsig, h->d_weps, n, h->cell.cz, h->wall_rho, h->wall_r_linpot, h->d_forces_f32, &h->d_energies[9], d_vir6, h->d_err, d_gp);
    }
    if (h->n_posres > 0) {
        int pb = (h->n_posres + 255) / 256;
        if (calc_ener_vir) {
            k_res_posres_f32<true><<<pb, 256, 0, snb>>>(h->d_pos, h->d_posres, h->n_posres, h->cell, h->d_forces_f32, &h->d_energies[kPosResOff], d_vir6, h->d_err, d_gp);
        } else {
            k_res_posres_f32<false><<<pb, 256, 0, snb>>>(h->d_pos, h->d_posres, h->n_posres, h->cell, h->d_forces_f32, &h->d_energies[kPosResOff], d_vir6, h->d_err, d_gp);
        }
    }
    if (h->n_cmaps > 0) {
        int cb = (h->n_cmaps + 255) / 256;
        if (calc_ener_vir) {
            k_res_cmap_impl<true, true, float><<<cb, 256, 0, snb>>>(h->d_pos, h->d_cmaps, h->d_cmap_coeffs, h->n_cmaps, h->cell, h->d_forces_f32, &h->d_energies[2], d_vir6, h->d_err, d_gp);
        } else {
            k_res_cmap_impl<false, true, float><<<cb, 256, 0, snb>>>(h->d_pos, h->d_cmaps, h->d_cmap_coeffs, h->n_cmaps, h->cell, h->d_forces_f32, &h->d_energies[2], d_vir6, h->d_err, d_gp);
        }
    }
    if (h->n_umb_a > 0) {
        if (calc_ener_vir) {
            k_res_umbrella_impl<true, float><<<1, 256, 0, snb>>>(h->d_pos, h->d_umb_a, h->d_umb_wa, h->n_umb_a, h->d_umb_b, h->d_umb_wb, h->n_umb_b, h->umb_z0, h->umb_k, h->cell, h->d_forces_f32, &h->d_energies[kUmbrellaOff], d_vir6, h->d_umb_last_cv, h->d_err, d_gp);
        } else {
            k_res_umbrella_impl<false, float><<<1, 256, 0, snb>>>(h->d_pos, h->d_umb_a, h->d_umb_wa, h->n_umb_a, h->d_umb_b, h->d_umb_wb, h->n_umb_b, h->umb_z0, h->umb_k, h->cell, h->d_forces_f32, &h->d_energies[kUmbrellaOff], d_vir6, h->d_umb_last_cv, h->d_err, d_gp);
        }
    }
    if (h->metad_cv_kind > 0) {
        if (calc_ener_vir) {
            k_res_metad_impl<true, float><<<1, 256, 0, snb>>>(h->d_pos, h->metad_cv_kind, h->metad_periodic, h->metad_atoms[0], h->metad_atoms[1], h->metad_atoms[2], h->metad_atoms[3], h->d_metad_a, h->d_metad_wa, h->n_metad_a, h->d_metad_b, h->d_metad_wb, h->n_metad_b, h->d_metad_hills, h->n_metad_hills, h->cell, h->d_forces_f32, &h->d_energies[kMetadOff], d_vir6, h->d_metad_last_cv, h->d_err, d_gp);
        } else {
            k_res_metad_impl<false, float><<<1, 256, 0, snb>>>(h->d_pos, h->metad_cv_kind, h->metad_periodic, h->metad_atoms[0], h->metad_atoms[1], h->metad_atoms[2], h->metad_atoms[3], h->d_metad_a, h->d_metad_wa, h->n_metad_a, h->d_metad_b, h->d_metad_wb, h->n_metad_b, h->d_metad_hills, h->n_metad_hills, h->cell, h->d_forces_f32, &h->d_energies[kMetadOff], d_vir6, h->d_metad_last_cv, h->d_err, d_gp);
        }
    }
    if (h->metad2d_cv_kind[0] > 0 && h->metad2d_cv_kind[1] > 0) {
        if (calc_ener_vir) {
            k_res_metad2d_impl<true, float><<<1, 256, 0, snb>>>(
                h->d_pos,
                h->metad2d_cv_kind[0], h->metad2d_periodic[0], h->metad2d_atoms[0][0], h->metad2d_atoms[0][1], h->metad2d_atoms[0][2], h->metad2d_atoms[0][3],
                h->d_metad2d_a[0], h->d_metad2d_wa[0], h->n_metad2d_a[0], h->d_metad2d_b[0], h->d_metad2d_wb[0], h->n_metad2d_b[0],
                h->metad2d_cv_kind[1], h->metad2d_periodic[1], h->metad2d_atoms[1][0], h->metad2d_atoms[1][1], h->metad2d_atoms[1][2], h->metad2d_atoms[1][3],
                h->d_metad2d_a[1], h->d_metad2d_wa[1], h->n_metad2d_a[1], h->d_metad2d_b[1], h->d_metad2d_wb[1], h->n_metad2d_b[1],
                h->d_metad2d_hills, h->n_metad2d_hills, h->cell, h->d_forces_f32, &h->d_energies[kMetadOff], d_vir6, h->d_metad2d_last_cv, h->d_err, d_gp);
        } else {
            k_res_metad2d_impl<false, float><<<1, 256, 0, snb>>>(
                h->d_pos,
                h->metad2d_cv_kind[0], h->metad2d_periodic[0], h->metad2d_atoms[0][0], h->metad2d_atoms[0][1], h->metad2d_atoms[0][2], h->metad2d_atoms[0][3],
                h->d_metad2d_a[0], h->d_metad2d_wa[0], h->n_metad2d_a[0], h->d_metad2d_b[0], h->d_metad2d_wb[0], h->n_metad2d_b[0],
                h->metad2d_cv_kind[1], h->metad2d_periodic[1], h->metad2d_atoms[1][0], h->metad2d_atoms[1][1], h->metad2d_atoms[1][2], h->metad2d_atoms[1][3],
                h->d_metad2d_a[1], h->d_metad2d_wa[1], h->n_metad2d_a[1], h->d_metad2d_b[1], h->d_metad2d_wb[1], h->n_metad2d_b[1],
                h->d_metad2d_hills, h->n_metad2d_hills, h->cell, h->d_forces_f32, &h->d_energies[kMetadOff], d_vir6, h->d_metad2d_last_cv, h->d_err, d_gp);
        }
    }

    if (h->beta > 0.0) {
        cudaStreamWaitEvent(snb, h->ev_spme_done, 0);
    }
    if (do_step) {
        if (h->n_vsites > 0) {
            int vb = (h->n_vsites + 255) / 256;
            if (calc_ener_vir) {
                k_res_vsite_redistribute_f32<true, false><<<vb, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces_f32, h->d_forces_spme_f32, d_vir6, h->d_err, d_gp);
            } else {
                k_res_vsite_redistribute_f32<false, false><<<vb, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces_f32, h->d_forces_spme_f32, d_vir6, h->d_err, d_gp);
            }
        }
        if (h->spme_zero_net_force && h->beta > 0.0) {
            cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
            k_res_net_force_accum_f32<<<ab, 256, 0, snb>>>(h->d_forces_spme_f32, h->d_inv_m, n, h->d_com_p);
            k_res_net_force_sub_f32<<<ab, 256, 0, snb>>>(h->d_forces_spme_f32, h->d_inv_m, n, h->d_com_p);
        }
        k_res_leapfrog_unconstr_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_forces_f32, h->d_forces_spme_f32, h->d_inv_m, n, dt);
        bool fast_star_only_vel = (!calc_ener_vir && v_scale == 1.0 && h->n_lincs_rem == 0 && h->n_settles == 0 && h->n_vsites == 0);
        if (h->n_lincs_stars > 0) {
            int sb = (h->n_lincs_stars + 255) / 256;
            if (is_triclinic) {
                if (calc_ener_vir) {
                    k_res_lincs_star<true, false, true><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, h->d_lincs_stars, h->n_lincs_stars, h->cell, dt, d_vir6, h->d_err, d_gp);
                } else if (fast_star_only_vel) {
                    k_res_lincs_star<false, true, true><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, h->d_lincs_stars, h->n_lincs_stars, h->cell, dt, d_vir6, h->d_err, d_gp);
                } else {
                    k_res_lincs_star<false, false, true><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, h->d_lincs_stars, h->n_lincs_stars, h->cell, dt, d_vir6, h->d_err, d_gp);
                }
            } else {
                if (calc_ener_vir) {
                    k_res_lincs_star<true, false, false><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, h->d_lincs_stars, h->n_lincs_stars, h->cell, dt, d_vir6, h->d_err, d_gp);
                } else if (fast_star_only_vel) {
                    k_res_lincs_star<false, true, false><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, h->d_lincs_stars, h->n_lincs_stars, h->cell, dt, d_vir6, h->d_err, d_gp);
                } else {
                    k_res_lincs_star<false, false, false><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, h->d_lincs_stars, h->n_lincs_stars, h->cell, dt, d_vir6, h->d_err, d_gp);
                }
            }
        }
        if (h->lincs_csr_rem.nc > 0) {
            if (calc_ener_vir) {
                launch_lincs_csr<true>(h->d_pos, h->d_old_pos, h->d_inv_m, h->lincs_csr_rem, h->cell, dt, d_vir6, h->d_err, h->d_lincs_more, h->h_pinned_lincs_more, h->lincs_order, h->lincs_iter, snb);
            } else {
                launch_lincs_csr<false>(h->d_pos, h->d_old_pos, h->d_inv_m, h->lincs_csr_rem, h->cell, dt, d_vir6, h->d_err, h->d_lincs_more, h->h_pinned_lincs_more, h->lincs_order, h->lincs_iter, snb);
            }
        }
        if (h->n_settles > 0) {
            int sb = (h->n_settles + 255) / 256;
            if (calc_ener_vir) {
                k_res_settle<true><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_inv_m, h->d_settles, h->n_settles, h->cell, dt, d_vir6, h->d_err, d_gp);
            } else {
                k_res_settle<false><<<sb, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_inv_m, h->d_settles, h->n_settles, h->cell, dt, d_vir6, h->d_err, d_gp);
            }
        }
        if (h->n_vsites > 0) {
            k_res_construct_vsites<<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_err, d_gp);
        }
        const GraphStepParams* d_gp_vel = calc_ener_vir ? d_gp : nullptr;
        if (calc_ener_vir && h->remove_com_mode > 0) {
            k_res_finalize_vel_ke_t<false><<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff], d_gp_vel);
            cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
            k_res_com_accum<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p);
            k_res_com_sub_ke<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p, h->remove_com_mode, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
        } else if (calc_ener_vir) {
            k_res_finalize_vel_ke_t<true><<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff], d_gp_vel);
        } else if (!fast_star_only_vel) {
            k_res_finalize_vel_ke_t<false><<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff], d_gp_vel);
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
        if (update_host_counters) {
            h->step_counter++;
            h->steps_since_rebuild++;
        }
        if (d_gp) {
            if (force_disp_check) {
                k_check_disp_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_nblist_ref_pos, n, 0.0f, h->d_nblist_flag, d_gp);
            }
        } else if (calc_ener_vir && h->steps_since_rebuild < h->nstlist && !h->nblist_dirty) {
            double eff_skin = h->nb_min_scale * h->nb_build_rlist - h->rc;
            if (eff_skin <= 0.0) {
                h->nblist_dirty = 1;
            } else {
                // Exact Verlet criterion: max_i |dr_i| > 0.5 * eff_skin guarantees zero missed pairs
                float half_skin = 0.5f * static_cast<float>(eff_skin);
                k_check_disp_f32<<<ab, 256, 0, snb>>>(h->d_pos, h->d_nblist_ref_pos, n, half_skin * half_skin, h->d_nblist_flag);
            }
        }
    } else {
        if (h->n_vsites > 0) {
            k_res_vsite_redistribute_f32<true, true><<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces_f32, h->d_forces_spme_f32, d_vir6, h->d_err);
        }
        if (h->spme_zero_net_force && h->beta > 0.0) {
            cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
            k_res_net_force_accum_f32<<<ab, 256, 0, snb>>>(h->d_forces_spme_f32, h->d_inv_m, n, h->d_com_p);
            k_res_net_force_sub_f32<<<ab, 256, 0, snb>>>(h->d_forces_spme_f32, h->d_inv_m, n, h->d_com_p);
        }
        k_merge_spme_forces_f32<<<(3 * n + 255) / 256, 256, 0, snb>>>(h->d_forces_f32, h->d_forces_spme_f32, 3 * n);
    }
    mark(8, snb);
    if (h->profile_mode) {
        cudaStreamSynchronize(snb);
        float ms = 0.0f;
        for (int k = 0; k < 8; ++k) {
            cudaEventElapsedTime(&ms, pe[k], pe[k + 1]);
            h->prof_ms[k] += ms;
        }
        if (h->beta > 0.0) {
            cudaEventElapsedTime(&ms, pe[9], pe[10]);
            h->prof_ms[9] += ms;
        }
        h->prof_steps++;
        for (int k = 0; k < 11; ++k) cudaEventDestroy(pe[k]);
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
    if (n_steps <= 0) {
        return dynamol_cuda_resident_eval_and_step(
            ptr, 0, dt, 1.0, 1.0, 1.0, h_energies_out, h_ke_out, h_virial6_out, h_ke_diag3_out, h_err_out, h_vram_out
        );
    }
    if (!h->fast_mode || n_steps == 1) {
        return dynamol_cuda_resident_eval_and_step(
            ptr, 1, dt, v_scale, mu_xy, mu_z, h_energies_out, h_ke_out, h_virial6_out, h_ke_diag3_out, h_err_out, h_vram_out
        );
    }
    cudaStream_t snb = h->stream_nb;
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
    bool can_graph = h->use_cuda_graph && (h->lincs_csr_rem.nc == 0) && !h->profile_mode && (mu_xy == 1.0) && (mu_z == 1.0);
    if (can_graph) {
        GraphStepParams& gp = *h->h_pinned_gp;
        gp = GraphStepParams{};
        gp.cell = h->cell;
        gp.cell_f = make_cell_f(h->cell);
        CellMat ecell = h->cell;
        ecell.cz *= h->ewald_zfac;
        gp.ecell_f = make_cell_f(ecell);
        gp.v_scale = v_scale;
        gp.vol_ext = h->cell.ax * h->cell.by * h->cell.cz * h->ewald_zfac;
        gp.umb_z0 = h->umb_z0;
        gp.umb_k = h->umb_k;
        double eff_skin = h->nb_min_scale * h->nb_build_rlist - h->rc;
        float half_skin = (eff_skin > 0.0) ? (0.5f * static_cast<float>(eff_skin)) : 0.0f;
        gp.half_skin2 = half_skin * half_skin;
        cudaMemcpyAsync(h->d_graph_params, h->h_pinned_gp, sizeof(GraphStepParams), cudaMemcpyHostToDevice, snb);

        uint64_t dt_bits = 0;
        std::memcpy(&dt_bits, &dt, sizeof(double));
        uint64_t dt_hash = (dt_bits ^ (dt_bits >> 33)) * 0x9e3779b97f4a7c15ULL;
        uint64_t state_hash = static_cast<uint64_t>(static_cast<uint32_t>(h->active_state_id)) * 0x9e3779b97f4a7c15ULL;
        size_t n_reg = std::max<size_t>(1, std::max(h->rest2_states.size(), h->alchemical_states.size()));
        size_t max_graph_cache = std::max<size_t>(64, 16 * n_reg);

        bool is_tric = host_is_triclinic(h->cell);
        int s = 0;
        while (s < n_steps) {
            if (h->nblist_dirty || (h->steps_since_rebuild >= h->nstlist)) {
                bool is_last = (s == n_steps - 1);
                enqueue_fast_step(h, 1, is_last, dt, is_last ? v_scale : 1.0, 1.0, 1.0);
                double eff_skin_after = h->nb_min_scale * h->nb_build_rlist - h->rc;
                float hs = (eff_skin_after > 0.0) ? (0.5f * static_cast<float>(eff_skin_after)) : 0.0f;
                gp.half_skin2 = hs * hs;
                cudaMemcpyAsync(&h->d_graph_params->half_skin2, &h->h_pinned_gp->half_skin2, sizeof(float), cudaMemcpyHostToDevice, snb);
                s++;
                continue;
            }
            int rem_steps = n_steps - s;
            int rem_nb = h->nstlist - h->steps_since_rebuild;
            int m_noncalc = std::min(rem_steps - 1, rem_nb);
            if (m_noncalc > 0) {
                uint64_t key = ((static_cast<uint64_t>(m_noncalc) << 4) | (is_tric ? 4ULL : 0ULL)) ^ (dt_hash << 16) ^ (state_hash << 8);
                auto it = h->graph_cache.find(key);
                if (it == h->graph_cache.end()) {
                    if (h->graph_cache.size() >= max_graph_cache) clear_graph_cache(h);
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    cudaError_t cst = cudaStreamBeginCapture(snb, cudaStreamCaptureModeThreadLocal);
                    if (cst == cudaSuccess) {
                        for (int k = 0; k < m_noncalc; ++k) {
                            enqueue_fast_step(h, 1, false, dt, 1.0, 1.0, 1.0, h->d_graph_params, false, false);
                        }
                        cst = cudaStreamEndCapture(snb, &graph);
                        if (cst == cudaSuccess && graph) {
                            cst = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                            cudaGraphDestroy(graph);
                        }
                    }
                    if (cst == cudaSuccess && exec) {
                        h->graph_cache[key] = exec;
                        h->graph_captures++;
                        h->graph_launches++;
                        cudaGraphLaunch(exec, snb);
                    } else {
                        if (exec) cudaGraphExecDestroy(exec);
                        for (int k = 0; k < m_noncalc; ++k) {
                            enqueue_fast_step(h, 1, false, dt, 1.0, 1.0, 1.0, nullptr, false, false);
                        }
                    }
                } else {
                    h->graph_launches++;
                    cudaGraphLaunch(it->second, snb);
                }
                h->step_counter += m_noncalc;
                h->steps_since_rebuild += m_noncalc;
                s += m_noncalc;
            } else {
                // Final calc_ener_vir = true step (non-rebuild)
                bool do_disp_check = (h->steps_since_rebuild + 1 < h->nstlist);
                double cur_eff_skin = h->nb_min_scale * h->nb_build_rlist - h->rc;
                if (do_disp_check && cur_eff_skin <= 0.0) {
                    enqueue_fast_step(h, 1, true, dt, v_scale, 1.0, 1.0);
                } else {
                    uint64_t key = ((1ULL << 4) | 1ULL | (do_disp_check ? 2ULL : 0ULL) | (is_tric ? 4ULL : 0ULL)) ^ (dt_hash << 16) ^ (state_hash << 8);
                    auto it = h->graph_cache.find(key);
                    if (it == h->graph_cache.end()) {
                        if (h->graph_cache.size() >= max_graph_cache) clear_graph_cache(h);
                        cudaGraph_t graph = nullptr;
                        cudaGraphExec_t exec = nullptr;
                        cudaError_t cst = cudaStreamBeginCapture(snb, cudaStreamCaptureModeThreadLocal);
                        if (cst == cudaSuccess) {
                            enqueue_fast_step(h, 1, true, dt, v_scale, 1.0, 1.0, h->d_graph_params, false, do_disp_check);
                            cst = cudaStreamEndCapture(snb, &graph);
                            if (cst == cudaSuccess && graph) {
                                cst = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                                cudaGraphDestroy(graph);
                            }
                        }
                        if (cst == cudaSuccess && exec) {
                            h->graph_cache[key] = exec;
                            h->graph_captures++;
                            h->graph_launches++;
                            cudaGraphLaunch(exec, snb);
                        } else {
                            if (exec) cudaGraphExecDestroy(exec);
                            enqueue_fast_step(h, 1, true, dt, v_scale, 1.0, 1.0, nullptr, false, false);
                        }
                    } else {
                        h->graph_launches++;
                        cudaGraphLaunch(it->second, snb);
                    }
                    h->step_counter += 1;
                    h->steps_since_rebuild += 1;
                }
                s += 1;
            }
        }
    } else {
        for (int s = 0; s < n_steps; ++s) {
            bool is_last = (s == n_steps - 1);
            double vs = is_last ? v_scale : 1.0;
            double mx = is_last ? mu_xy : 1.0;
            double mz = is_last ? mu_z : 1.0;
            enqueue_fast_step(h, 1, is_last, dt, vs, mx, mz);
        }
    }
    if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
        cudaMemcpyAsync(h->h_pinned_energies, h->d_energies, sizeof(double) * kNumEnergySlots, cudaMemcpyDeviceToHost, snb);
    }
    if (h_err_out) {
        cudaMemcpyAsync(h->h_pinned_err, h->d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, snb);
    }
    if (h->steps_since_rebuild < h->nstlist && !h->nblist_dirty) {
        cudaMemcpyAsync(h->h_pinned_nb_flag, h->d_nblist_flag, sizeof(int), cudaMemcpyDeviceToHost, snb);
    } else {
        *h->h_pinned_nb_flag = 0;
    }
    cudaError_t st = cudaStreamSynchronize(snb);
    if (h->steps_since_rebuild < h->nstlist && !h->nblist_dirty && *h->h_pinned_nb_flag != 0) {
        h->nblist_dirty = 1;
        h->nb_disp_rebuilds++;
        *h->h_pinned_nb_flag = 0;
    }
    if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
        const double* tmp = h->h_pinned_energies;
        if (h_energies_out) {
            for (int k = 0; k < 10; ++k) h_energies_out[k] = tmp[k];
            h_energies_out[10] = h->e_self;
            h_energies_out[11] = tmp[kPosResOff];
            h_energies_out[12] = tmp[kUmbrellaOff];
            h_energies_out[13] = tmp[kMetadOff];
            h_energies_out[14] = tmp[kDhdlVdwOff];
            h_energies_out[15] = tmp[kDhdlCoulOff] + h->alc_dhdl_self;
        }
        if (h_ke_out) *h_ke_out = tmp[11];
        if (h_virial6_out) {
            for (int k = 0; k < 6; ++k) h_virial6_out[k] = tmp[kVirOff + k];
        }
        if (h_ke_diag3_out) {
            for (int k = 0; k < 6; ++k) h_ke_diag3_out[k] = tmp[kKeDiagOff + k];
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
        if (do_step) {
            cudaMemcpyAsync(h->h_pinned_nb_flag, h->d_nblist_flag, sizeof(int), cudaMemcpyDeviceToHost, snb);
        }
        cudaError_t st = cudaStreamSynchronize(snb);
        if (do_step && *h->h_pinned_nb_flag != 0) {
            h->nblist_dirty = 1;
            h->nb_disp_rebuilds++;
            *h->h_pinned_nb_flag = 0;
        }
        if (h_energies_out || h_ke_out || h_virial6_out || h_ke_diag3_out) {
            const double* tmp = h->h_pinned_energies;
            if (h_energies_out) {
                for (int k = 0; k < 10; ++k) h_energies_out[k] = tmp[k];
                h_energies_out[10] = h->e_self;
                h_energies_out[11] = tmp[kPosResOff];
                h_energies_out[12] = tmp[kUmbrellaOff];
                h_energies_out[13] = tmp[kMetadOff];
                h_energies_out[14] = tmp[kDhdlVdwOff];
                h_energies_out[15] = tmp[kDhdlCoulOff] + h->alc_dhdl_self;
            }
            if (h_ke_out) *h_ke_out = tmp[11];
            if (h_virial6_out) {
                for (int k = 0; k < 6; ++k) h_virial6_out[k] = tmp[kVirOff + k];
            }
            if (h_ke_diag3_out) {
                for (int k = 0; k < 6; ++k) h_ke_diag3_out[k] = tmp[kKeDiagOff + k];
            }
        }
        if (h_err_out) *h_err_out = *h->h_pinned_err;
        if (h_vram_out) *h_vram_out = h->cached_vram;
        return static_cast<int>(st);
    }

    // Golden f64 deterministic path on per-instance non-blocking stream (CUFFT_Z2Z)
    cudaStream_t snb = h->stream_nb;
    cudaMemsetAsync(h->d_forces, 0, sizeof(double) * 3 * n, snb);
    cudaMemsetAsync(h->d_energies, 0, sizeof(double) * kNumEnergySlots, snb);
    cudaMemsetAsync(h->d_err, 0, sizeof(uint32_t), snb);
    cudaMemsetAsync(h->d_cell_head, -1, sizeof(int) * h->n_cells, snb);
    k_build_cells<<<ab, 256, 0, snb>>>(h->d_pos, n, h->cell, h->cx, h->cy, h->cz, h->d_cell_head, h->d_cell_next, h->d_atom_cell);
    double hx_f64 = 0.0, hy_f64 = 0.0, hz_f64 = 0.0;
    host_perp_heights(h->cell, hx_f64, hy_f64, hz_f64);
    int rx_f64 = std::max(1, static_cast<int>(ceil(h->rc / (hx_f64 / h->cx))));
    int ry_f64 = std::max(1, static_cast<int>(ceil(h->rc / (hy_f64 / h->cy))));
    int rz_f64 = std::max(1, static_cast<int>(ceil(h->rc / (hz_f64 / h->cz))));
    if (h->alchemical_active) {
        k_res_alchemical_direct_f64<<<ab, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_q_orig, h->d_alc_mask, h->d_atype, n,
            h->d_pair_c6, h->d_pair_c12, h->n_types,
            h->d_excl_off, h->d_excl_idx, h->d_cell_head, h->d_cell_next, h->d_atom_cell,
            h->cx, h->cy, h->cz, rx_f64, ry_f64, rz_f64, h->cell, h->rc, h->beta,
            h->coul_shift, h->lj_shift,
            h->alc_lambda_vdw, h->alc_lambda_coul, h->alc_sc_alpha, h->alc_sc_power, h->alc_sc_sigma,
            h->alc_sc_coul, h->alc_couple_intramol, do_step ? 0 : 1,
            h->d_forces, &h->d_energies[3], &h->d_energies[5],
            &h->d_energies[kDhdlVdwOff], &h->d_energies[kDhdlCoulOff], d_vir6, h->d_err
        );
        int ex_threads = std::max(n, h->n_pairs);
        k_res_alchemical_excl14_f64<<<(ex_threads + 255) / 256, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_q_orig, h->d_alc_mask, n,
            h->d_excl_off, h->d_excl_idx, h->d_pairs, h->n_pairs,
            h->cell, h->beta, h->alc_lambda_vdw, h->alc_lambda_coul, h->alc_couple_intramol,
            h->d_forces, &h->d_energies[4], &h->d_energies[6],
            &h->d_energies[kDhdlVdwOff], &h->d_energies[kDhdlCoulOff], d_vir6, h->d_err
        );
    } else {
        k_nonbonded_sr_f64<<<ab, 256, 0, snb>>>(
            h->d_pos, h->d_q, h->d_atype, n, h->d_pair_c6, h->d_pair_c12, h->n_types,
            h->d_excl_off, h->d_excl_idx, h->d_cell_head, h->d_cell_next, h->d_atom_cell,
            h->cx, h->cy, h->cz, rx_f64, ry_f64, rz_f64, h->cell, h->rc, h->beta,
            h->coul_shift, h->lj_shift, h->lj_rswitch,
            h->d_forces, &h->d_energies[3], &h->d_energies[5], d_vir6, h->d_err
        );
        int ex_threads = std::max(n, h->n_pairs);
        k_excl_and_14<<<(ex_threads + 255) / 256, 256, 0, snb>>>(
            h->d_pos, h->d_q, n, h->d_excl_off, h->d_excl_idx, h->d_pairs, h->n_pairs,
            h->cell, h->beta, h->d_forces, &h->d_energies[4], &h->d_energies[6], d_vir6, h->d_err
        );
    }
    if (h->n_bonds > 0) k_res_bonds<<<(h->n_bonds + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_bonds, h->n_bonds, h->cell, h->d_forces, &h->d_energies[0], d_vir6);
    if (h->n_angles > 0) k_res_angles<<<(h->n_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_angles, h->n_angles, h->cell, h->d_forces, &h->d_energies[1], d_vir6);
    if (h->n_ub_angles > 0) k_res_ub_angles<<<(h->n_ub_angles + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_ub_angles, h->n_ub_angles, h->cell, h->d_forces, &h->d_energies[1], d_vir6);
    if (h->n_dihs > 0) k_res_dihedrals<<<(h->n_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_dihs, h->n_dihs, h->cell, h->d_forces, &h->d_energies[2], d_vir6);
    if (h->n_rb_dihs > 0) k_res_rb_dihedrals<<<(h->n_rb_dihs + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_rb_dihs, h->n_rb_dihs, h->cell, h->d_forces, &h->d_energies[2], d_vir6);
    if (h->n_harm_imps > 0) k_res_harm_impropers<<<(h->n_harm_imps + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_harm_imps, h->n_harm_imps, h->cell, h->d_forces, &h->d_energies[2], d_vir6);
    if (h->beta > 0.0) {
        CellMat ecell = h->cell;
        ecell.cz *= h->ewald_zfac;
        double* spme_f64_tgt = h->d_forces;
        if (h->spme_zero_net_force) {
            if (!h->d_forces_spme_f64) {
                cudaMalloc(&h->d_forces_spme_f64, sizeof(double) * 3 * n);
            }
            if (h->d_forces_spme_f64) {
                cudaMemsetAsync(h->d_forces_spme_f64, 0, sizeof(double) * 3 * n, snb);
                spme_f64_tgt = h->d_forces_spme_f64;
            }
        }
        if (h->alchemical_active) {
            // Dual-grid GROMACS PME: U = (1 - lc) * U_A + lc * U_B, dU/dlc = U_B - U_A
            double wa = 1.0 - h->alc_lambda_coul;
            double wb = h->alc_lambda_coul;
            cudaMemsetAsync(h->d_grid_z, 0, sizeof(cufftDoubleComplex) * total_grid, snb);
            k_res_spme_spread_z<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q_orig, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z);
            cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_FORWARD);
            k_res_spme_kspace_z_weighted<<<(total_grid + 255) / 256, 256, 0, snb>>>(h->d_grid_z, h->nx, h->ny, h->nz, h->d_bx, h->d_by, h->d_bz, ecell, h->beta, wa, -1.0, &h->d_energies[7], &h->d_energies[kDhdlCoulOff], d_vir6);
            if (wa != 0.0) {
                cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_INVERSE);
                k_res_spme_gather_z<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q_orig, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z, spme_f64_tgt);
            }
            cudaMemsetAsync(h->d_grid_z, 0, sizeof(cufftDoubleComplex) * total_grid, snb);
            k_res_spme_spread_z<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z);
            cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_FORWARD);
            k_res_spme_kspace_z_weighted<<<(total_grid + 255) / 256, 256, 0, snb>>>(h->d_grid_z, h->nx, h->ny, h->nz, h->d_bx, h->d_by, h->d_bz, ecell, h->beta, wb, 1.0, &h->d_energies[7], &h->d_energies[kDhdlCoulOff], d_vir6);
            if (wb != 0.0) {
                cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_INVERSE);
                k_res_spme_gather_z<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z, spme_f64_tgt);
            }
        } else {
            cudaMemsetAsync(h->d_grid_z, 0, sizeof(cufftDoubleComplex) * total_grid, snb);
            k_res_spme_spread_z<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z);
            cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_FORWARD);
            k_res_spme_kspace_z<<<(total_grid + 255) / 256, 256, 0, snb>>>(h->d_grid_z, h->nx, h->ny, h->nz, h->d_bx, h->d_by, h->d_bz, ecell, h->beta, &h->d_energies[7], d_vir6);
            cufftExecZ2Z(h->fft_plan_z, h->d_grid_z, h->d_grid_z, CUFFT_INVERSE);
            k_res_spme_gather_z<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, ecell, h->nx, h->ny, h->nz, h->d_grid_z, spme_f64_tgt);
        }
        if (h->spme_zero_net_force && spme_f64_tgt == h->d_forces_spme_f64) {
            if (h->n_vsites > 0) {
                k_res_vsite_redistribute_f64<true><<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, spme_f64_tgt, d_vir6, h->d_err);
            }
            cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
            k_res_net_force_accum_f64<<<ab, 256, 0, snb>>>(spme_f64_tgt, h->d_inv_m, n, h->d_com_p);
            k_res_net_force_sub_f64<<<ab, 256, 0, snb>>>(spme_f64_tgt, h->d_inv_m, n, h->d_com_p);
            k_merge_forces_f64<<<(3 * n + 255) / 256, 256, 0, snb>>>(h->d_forces, spme_f64_tgt, 3 * n);
        }
    }
    if (h->enable_3dc) {
        double vol_ext = h->cell.ax * h->cell.by * h->cell.cz * h->ewald_zfac;
        if (h->alchemical_active) {
            double wa = 1.0 - h->alc_lambda_coul;
            double wb = h->alc_lambda_coul;
            cudaMemsetAsync(&h->d_energies[10], 0, sizeof(double), snb);
            k_res_3dc_mz<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q_orig, n, h->cell.cz, &h->d_energies[10], h->d_err);
            k_res_3dc_apply_weighted<<<ab, 256, 0, snb>>>(h->d_q_orig, n, &h->d_energies[10], vol_ext, wa, -1.0, h->d_forces, &h->d_energies[8], &h->d_energies[kDhdlCoulOff], d_vir6);
            cudaMemsetAsync(&h->d_energies[10], 0, sizeof(double), snb);
            k_res_3dc_mz<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, h->cell.cz, &h->d_energies[10], h->d_err);
            k_res_3dc_apply_weighted<<<ab, 256, 0, snb>>>(h->d_q, n, &h->d_energies[10], vol_ext, wb, 1.0, h->d_forces, &h->d_energies[8], &h->d_energies[kDhdlCoulOff], d_vir6);
        } else {
            k_res_3dc_mz<<<ab, 256, 0, snb>>>(h->d_pos, h->d_q, n, h->cell.cz, &h->d_energies[10], h->d_err);
            k_res_3dc_apply<<<ab, 256, 0, snb>>>(h->d_q, n, &h->d_energies[10], vol_ext, h->d_forces, &h->d_energies[8], d_vir6);
        }
    }
    if (h->enable_walls) {
        k_res_zwalls<<<ab, 256, 0, snb>>>(h->d_pos, h->d_wsig, h->d_weps, n, h->cell.cz, h->wall_rho, h->wall_r_linpot, h->d_forces, &h->d_energies[9], d_vir6, h->d_err);
    }
    if (h->n_posres > 0) {
        k_res_posres_f64<true><<<(h->n_posres + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_posres, h->n_posres, h->cell, h->d_forces, &h->d_energies[kPosResOff], d_vir6, h->d_err);
    }
    if (h->n_cmaps > 0) {
        k_res_cmap_impl<true, false, double><<<(h->n_cmaps + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_cmaps, h->d_cmap_coeffs, h->n_cmaps, h->cell, h->d_forces, &h->d_energies[2], d_vir6, h->d_err);
    }
    if (h->n_umb_a > 0) {
        k_res_umbrella_impl<true, double><<<1, 256, 0, snb>>>(h->d_pos, h->d_umb_a, h->d_umb_wa, h->n_umb_a, h->d_umb_b, h->d_umb_wb, h->n_umb_b, h->umb_z0, h->umb_k, h->cell, h->d_forces, &h->d_energies[kUmbrellaOff], d_vir6, h->d_umb_last_cv, h->d_err);
    }
    if (h->metad_cv_kind > 0) {
        k_res_metad_impl<true, double><<<1, 256, 0, snb>>>(h->d_pos, h->metad_cv_kind, h->metad_periodic, h->metad_atoms[0], h->metad_atoms[1], h->metad_atoms[2], h->metad_atoms[3], h->d_metad_a, h->d_metad_wa, h->n_metad_a, h->d_metad_b, h->d_metad_wb, h->n_metad_b, h->d_metad_hills, h->n_metad_hills, h->cell, h->d_forces, &h->d_energies[kMetadOff], d_vir6, h->d_metad_last_cv, h->d_err);
    }
    if (h->metad2d_cv_kind[0] > 0 && h->metad2d_cv_kind[1] > 0) {
        k_res_metad2d_impl<true, double><<<1, 256, 0, snb>>>(
            h->d_pos,
            h->metad2d_cv_kind[0], h->metad2d_periodic[0], h->metad2d_atoms[0][0], h->metad2d_atoms[0][1], h->metad2d_atoms[0][2], h->metad2d_atoms[0][3],
            h->d_metad2d_a[0], h->d_metad2d_wa[0], h->n_metad2d_a[0], h->d_metad2d_b[0], h->d_metad2d_wb[0], h->n_metad2d_b[0],
            h->metad2d_cv_kind[1], h->metad2d_periodic[1], h->metad2d_atoms[1][0], h->metad2d_atoms[1][1], h->metad2d_atoms[1][2], h->metad2d_atoms[1][3],
            h->d_metad2d_a[1], h->d_metad2d_wa[1], h->n_metad2d_a[1], h->d_metad2d_b[1], h->d_metad2d_wb[1], h->n_metad2d_b[1],
            h->d_metad2d_hills, h->n_metad2d_hills, h->cell, h->d_forces, &h->d_energies[kMetadOff], d_vir6, h->d_metad2d_last_cv, h->d_err);
    }
    if (h->n_vsites > 0) {
        k_res_vsite_redistribute_f64<true><<<(h->n_vsites + 255) / 256, 256, 0, snb>>>(h->d_pos, h->d_vsites, h->n_vsites, h->cell, h->d_forces, d_vir6, h->d_err);
    }
    if (do_step) {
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
        if (h->remove_com_mode > 0) {
            k_res_finalize_vel_ke_t<false><<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
            cudaMemsetAsync(h->d_com_p, 0, sizeof(double) * 4, snb);
            k_res_com_accum<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p);
            k_res_com_sub_ke<<<ab, 256, 0, snb>>>(h->d_vel, h->d_inv_m, n, h->d_com_p, h->remove_com_mode, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
        } else {
            k_res_finalize_vel_ke<<<ab, 256, 0, snb>>>(h->d_pos, h->d_old_pos, h->d_vel, h->d_inv_m, n, dt, v_scale, &h->d_energies[11], &h->d_energies[kKeDiagOff]);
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
            h_energies_out[11] = tmp[kPosResOff];
            h_energies_out[12] = tmp[kUmbrellaOff];
            h_energies_out[13] = tmp[kMetadOff];
            h_energies_out[14] = tmp[kDhdlVdwOff];
            h_energies_out[15] = tmp[kDhdlCoulOff] + h->alc_dhdl_self;
        }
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
    if (h_vram_out) {
        *h_vram_out = h->cached_vram;
    }
    return static_cast<int>(st);
}


#include "resident_mlmm_ffi.cuh"
