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
    int sc_coul, int couple_intramol,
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
                        if (!isfinite(fax) || !isfinite(fay) || !isfinite(faz)
                            || fabs(fax) > kForceGuard || fabs(fay) > kForceGuard || fabs(faz) > kForceGuard) {
                            atomicOr(err_flag, 4u);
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
    int sc_coul, int couple_intramol,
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
                        if (!isfinite(fax) || !isfinite(fay) || !isfinite(faz)
                            || fabs(fax) > kForceGuard || fabs(fay) > kForceGuard || fabs(faz) > kForceGuard) {
                            atomicOr(err_flag, 4u);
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
            h->alc_sc_coul, h->alc_couple_intramol,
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
            h->alc_sc_coul, h->alc_couple_intramol,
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
