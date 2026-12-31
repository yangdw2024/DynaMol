# DynaMol CUDA Resident Engine Split Plan (Read-Only)

Status: **Plan only (no kernel logic modified)**. Per governance guardrails, CUDA kernel moves require GPU/NVCC CI verification (with `--fmad=false -Werror all-warnings` and numerical parity checks against the pre-split baseline).

## Translation Unit & Build Topology

`crates/dynamol-cuda/build.rs` compiles three translation units (`src/point.cu`, `src/m3_kernels.cu`, `src/resident_m3.cu`) into a single static library (`dynamol_cuda.lib` / `libdynamol_cuda.a`) with strict flags (`-std=c++17`, `--fmad=false`, `-Werror all-warnings`, `/WX` on Windows, `-Wall,-Wextra,-Werror,-fPIC` on Linux).

`crates/dynamol-cuda/src/resident_m3.cu` acts as the single `#include` hub for all resident GPU headers:

1. `L244`: `#include "resident_cluster_nb.cuh"` (`1,415` lines, `76,710` bytes)
2. `L245`: `#include "resident_spme_alchem.cuh"` (`1,113` lines, `55,710` bytes)
3. `L246`: `#include "resident_bonded_constraints.cuh"` (`2,399` lines, `113,564` bytes)
4. `L2141`: `#include "resident_mlmm_ffi.cuh"` (`2,170` lines, `102,548` bytes)

Any new `.cuh` file extracted below **must** be added to `cargo:rerun-if-changed=src/<file>.cuh` in `crates/dynamol-cuda/build.rs` (`L173–L177`), and `#include` order in `resident_m3.cu` must preserve forward visibility of `CellMat`, `CellMatF`, bonded GPU structs, and `ResidentHandle`.

## Current Inventory & Proposed Splits

### 1. `resident_bonded_constraints.cuh` (`2,399` lines → 4 headers, each `< 800` lines)

| Target Header | Source Lines | Key Symbols |
| --- | --- | --- |
| `resident_walls_3dc.cuh` | `L7–L170` | `k_res_3dc_mz`, `k_res_3dc_apply*`, `k_res_zwalls*` |
| `resident_integrator_lincs.cuh` | `L171–L1146` | `k_res_leapfrog_unconstr*`, `k_res_steep_step`, `k_res_lincs_*`, `LincsCsrGpu`, `build/destroy/launch_lincs_csr`, `k_res_finalize_vel_ke*`, `k_res_com_*`, `k_res_scale_box`, `k_res_apply_thermo_baro*`, `k_check_disp_f32`, `k_probe_evap_z`, `k_res_settle` |
| `resident_vsites_posres.cuh` | `L1147–L1558` | `k_res_construct_vsites`, `vsite_redistribute_math`, `k_res_vsite_redistribute*`, `k_res_posres*` |
| `resident_bias_cmap.cuh` | `L1559–L2399` | `cmap_dihedral_geom`, `cmap_link_grads`, `k_res_cmap_impl`, `k_res_umbrella_impl`, `k_res_metad_impl`, `k_res_metad2d_impl`, `Rest2StateSlot` |

### 2. `resident_mlmm_ffi.cuh` (`2,170` lines → 4 headers, each `< 700` lines)

| Target Header | Source Lines | Key Symbols |
| --- | --- | --- |
| `resident_ffi_mlmm.cuh` | `L4–L730` | `k_res_gather_subset_pos`, `k_res_add_subset_forces*`, `k_res_spme_gather_subset_phi*`, `mic_vec_exact`, `k_gather_env_atoms`, `dynamol_cuda_resident_gather_*`, `dynamol_cuda_resident_apply_pme_ml_backreaction`, `dynamol_cuda_resident_add_subset_forces` |
| `resident_ffi_state_thermo.cuh` | `L731–L1143` | `dynamol_cuda_resident_integrate_f64`, `get_forces`, `get_state`, `launch_vsites_and_sync`, `apply_thermo_baro*`, `minimize_step`, `set_evap_watch`, `probe_evap`, `get_nb_stats` |
| `resident_ffi_bias.cuh` | `L1144–L1561` | `dynamol_cuda_resident_set_posres`, `set_cmaps`, `set/get_umbrella*`, `set/get_metad*`, `set/get_metad2d*`, `set_alchemical` |
| `resident_ffi_io_multistate.cuh` | `L1562–L2170` | `cleanup_io_handles`, `prepare_io`, `queue/collect_pos_copy`, `free_rest2_slot`, `set_pair_matrix`, `set/register/select_rest2_state*`, `register/select_alchemical_states*`, `graph_stats`, `set_lincs_params`, `set_frame`, `destroy`, `dynamol_cuda_get_device_count`, `dynamol_cuda_set_device` |

### 3. `resident_m3.cu` (`2,141` lines → core hub `~1,000` lines + 2 headers)

| Target Header | Source Lines | Key Symbols |
| --- | --- | --- |
| `resident_types.cuh` | `L38–L238` | `StarLincsGpu`, `CellMat`, `CellMatF`, `GraphStepParams`, `make_cell_f`, `host_is_triclinic`, `host_perp_heights`, bonded structs (`BondGpu`..`CmapGpu`), `mic_vec*`, `wrap_pos_f`, `is_excluded`, `atomic_add_vir6`, `block_reduce_add_256` |
| `resident_spme_mlmm_kernels.cuh` | `L428–L805` | `k_res_net_force_*`, `k_res_spme_spread_subset_*`, `k_res_spme_kspace_ml_*`, `k_merge_forces_f64`, `k_res_spme_gather_mm_only_*` |
| `resident_m3.cu` (retained hub) | `L1–L37`, `L244–L427`, `L806–L2141` | `AlchemicalStateSlot`, `ResidentHandle`, `clear_graph_cache`, `enqueue_fast_step`, `dynamol_cuda_resident_eval_and_step`, `dynamol_cuda_resident_run_burst`, and `#include` orchestration |

### 4. Secondary Candidates

- **`resident_cluster_nb.cuh` (`1,415` lines → 2 headers)**:
  - `resident_cluster_nblist.cuh` (`L4–L765`): `k_pack_pos_f32`, cell/cluster list construction (`k_build_cells`..`k_build_cluster_nblist`), `k_nb_cluster_8x8_f32`, `k_nonbonded_sr_f64`, `k_excl_f32`, `k_pairs14_f32`.
  - `resident_bonded_forces.cuh` (`L766–L1415`): `f32` and `f64` bonded kernels (`k_res_bonds*`, `k_res_angles*`, `k_res_ub_angles*`, `k_res_dihedrals*`, `k_res_rb_dihedrals*`, `k_res_harm_impropers*`, `k_excl_and_14`).
- **`resident_spme_alchem.cuh` (`1,113` lines → 2 headers)**:
  - `resident_spme.cuh` (`L7–L232`, `L774–L1113`): `bspline4*`, double-precision `k_res_spme_*_z*`, single-precision `k_res_spme_*_r*`, `k_merge_spme_forces_f32`.
  - `resident_alchem.cuh` (`L233–L773`): `k_res_alchemical_direct_f64`, `k_res_alchemical_excl14_f64`, `k_res_alchemical_pert_fast_f64`, `k_res_alchemical_excl14_fast_f64`.

## Safe Execution Gate (When GPU CI Is Available)

1. Split **one** parent header per commit (start with `resident_spme_alchem.cuh`, lowest coupling).
2. Keep every extracted block verbatim (zero math/branch/pragma edits); register each new `.cuh` in `crates/dynamol-cuda/build.rs`.
3. Verify `nvcc` build succeeds with zero warnings under `-Werror all-warnings` and `--fmad=false`.
4. Verify `cargo test --release -p dynamol-cuda --locked` passes on real GPU hardware with identical energy/force parity before proceeding to the next header.
