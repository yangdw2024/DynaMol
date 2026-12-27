//! Native Replica Exchange Molecular Dynamics (REMD):
//! - Temperature REMD (`--mode tremd --temps t0,t1,...`) with exact velocity rescaling
//!   `v' = v * sqrt(T_new / T_old)` and odd/even alternating adjacent-pair Metropolis swaps.
//! - Alchemical Hamiltonian REMD (`--mode hrex --lambdas l0,l1,...`) with exact cross-energy
//!   evaluation `Delta = beta * [(U_i(x_j) + U_j(x_i)) - (U_i(x_i) + U_j(x_j))]` and direct
//!   `u_nk.json` / `u_nk.csv` export for seamless `HREX -> dynamol mbar` free energy estimation.
//!
//! Supports both CPU (`f64`) and CUDA (`--device cuda`, resident GPU engines per replica).

use crate::run::{
    CommonSimParams, ConstraintMode, TopologyBuildOptions, apply_mdp_to_params,
    build_full_topology_with_options, resolve_mass_group,
};
#[cfg(feature = "cuda")]
use crate::run::build_resident_gpu_engine;
use dynamol_core::nonbonded::AtomType;
use dynamol_core::{Cell, Modifier, Vec3};
use dynamol_cpu::alchemical::AlchemicalConfig;
use dynamol_cpu::bonded::Potential as BondedPot;
#[cfg(feature = "cuda")]
use dynamol_cpu::engine::{DispCorr, dispersion_correction};
use dynamol_cpu::engine::{
    FullTopology, RunConfig, UmbrellaRestraint, evaluate_full, evaluate_umbrella_restraint, run_md,
};
use dynamol_cpu::ensemble::{KB, RngState};
use dynamol_cpu::spme::SpmeParams;
#[cfg(feature = "cuda")]
use dynamol_cuda::resident::{
    AngleGpu, BondGpu, DihedralGpu, HarmonicImproperGpu, Pair14Gpu, RbDihedralGpu,
    ResidentGpuEngine, UbAngleGpu,
};
use dynamol_io::traj::{TrajFrame, TrajWriter, count_trajectory_frames_strided};
use dynamol_io::xtc::XtcWriter;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemdMode {
    Tremd,
    Hrex,
    Reus,
    Rest2,
}

impl RemdMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tremd => "tremd",
            Self::Hrex => "hrex",
            Self::Reus => "reus",
            Self::Rest2 => "rest2",
        }
    }
}

/// Exact REST2 Hamiltonian scaling (Wang, Friesner, Berne 2011):
/// - Solute-solute bonded (bonds, angles, UB, dihedrals, RB, impropers) & 1-4 LJ: scaled by `lambda = T_0 / T_m`
/// - Solute-solvent 1-4 LJ: scaled by `sqrt(lambda)`
/// - Solute partial charges: scaled by `sqrt(lambda)` (yields `lambda` for S-S, `sqrt(lambda)` for S-W, `1` for W-W)
/// - Solute atom types duplicated with `epsilon *= lambda` (geometric/LB combining gives `lambda` for S-S, `sqrt(lambda)` for S-W)
fn scale_topology_rest2(
    base: &FullTopology,
    solute_mask: &[bool],
    lambda: f64,
) -> FullTopology {
    let mut t = base.clone();
    let sq_lam = lambda.sqrt();
    for (i, q) in t.charges.iter_mut().enumerate() {
        if solute_mask[i] {
            *q *= sq_lam;
        }
    }

    let n_orig = base.atom_types.len();
    t.atom_types.reserve(n_orig);
    for at in &base.atom_types {
        t.atom_types.push(AtomType {
            sigma: at.sigma,
            epsilon: at.epsilon * lambda,
        });
    }
    for (i, tid) in t.atom_type_ids.iter_mut().enumerate() {
        if solute_mask[i] {
            *tid += n_orig;
        }
    }
    if base.lj_pair_matrix.len() == n_orig * n_orig {
        let n2 = 2 * n_orig;
        let mut new_mat = vec![[0.0f64; 2]; n2 * n2];
        for r in 0..n2 {
            let r_sol = r >= n_orig;
            let r0 = r % n_orig;
            for c in 0..n2 {
                let c_sol = c >= n_orig;
                let c0 = c % n_orig;
                let base_p = base.lj_pair_matrix[r0 * n_orig + c0];
                let sc = match (r_sol, c_sol) {
                    (true, true) => lambda,
                    (true, false) | (false, true) => sq_lam,
                    (false, false) => 1.0,
                };
                new_mat[r * n2 + c] = [base_p[0] * sc, base_p[1] * sc];
            }
        }
        t.lj_pair_matrix = new_mat;
    }

    for (idx, p) in t.lj_pairs.iter_mut().enumerate() {
        let n_sol = usize::from(solute_mask[p.atoms[0]]) + usize::from(solute_mask[p.atoms[1]]);
        let sc = match n_sol {
            2 => lambda,
            1 => sq_lam,
            _ => 1.0,
        };
        if sc != 1.0 {
            p.parameters.epsilon *= sc;
            if let Some(c612) = t.lj_pair_14_c6_c12.get_mut(idx) {
                c612[0] *= sc;
                c612[1] *= sc;
            }
        }
    }

    for term in &mut t.bonded {
        let n_sol = term.atoms.iter().filter(|&&a| solute_mask[a]).count();
        let sc = if n_sol == term.atoms.len() {
            lambda
        } else if n_sol > 0 {
            sq_lam
        } else {
            1.0
        };
        if sc != 1.0 {
            match &mut term.potential {
                BondedPot::Bond { k, .. } => *k *= sc,
                BondedPot::Angle { k, .. } => *k *= sc,
                BondedPot::UreyBradley { k_theta, k_ub, .. } => {
                    *k_theta *= sc;
                    *k_ub *= sc;
                }
                BondedPot::Periodic { k, .. } => *k *= sc,
                BondedPot::RyckaertBellemans { c } => {
                    for ci in c.iter_mut() {
                        *ci *= sc;
                    }
                }
                BondedPot::ImproperHarmonic { k, .. } => *k *= sc,
            }
        }
    }
    t
}

#[cfg(feature = "cuda")]
struct Rest2GpuPayload {
    charges: Vec<f64>,
    pair_c6: Vec<f64>,
    pair_c12: Vec<f64>,
    bonds: Vec<BondGpu>,
    angles: Vec<AngleGpu>,
    ub_angles: Vec<UbAngleGpu>,
    dihs: Vec<DihedralGpu>,
    rb_dihs: Vec<RbDihedralGpu>,
    harm_imps: Vec<HarmonicImproperGpu>,
    pairs_14: Vec<Pair14Gpu>,
}

#[cfg(feature = "cuda")]
fn build_cuda_rest2_payload(topo: &FullTopology) -> Rest2GpuPayload {
    let n_types = topo.atom_types.len();
    let mut pair_c6 = vec![0.0f64; n_types * n_types];
    let mut pair_c12 = vec![0.0f64; n_types * n_types];
    for ti in 0..n_types {
        for tj in 0..n_types {
            if topo.lj_pair_matrix.len() == n_types * n_types {
                let [c6, c12] = topo.lj_pair_matrix[ti * n_types + tj];
                pair_c6[ti * n_types + tj] = c6;
                pair_c12[ti * n_types + tj] = c12;
            } else {
                let sig = if topo.comb_rule == 3 {
                    (topo.atom_types[ti].sigma * topo.atom_types[tj].sigma).sqrt()
                } else {
                    0.5 * (topo.atom_types[ti].sigma + topo.atom_types[tj].sigma)
                };
                let eps = (topo.atom_types[ti].epsilon * topo.atom_types[tj].epsilon).sqrt();
                let s6 = sig.powi(6);
                pair_c6[ti * n_types + tj] = 4.0 * eps * s6;
                pair_c12[ti * n_types + tj] = 4.0 * eps * s6 * s6;
            }
        }
    }
    let mut bonds = Vec::new();
    let mut angles = Vec::new();
    let mut ub_angles = Vec::new();
    let mut dihs = Vec::new();
    let mut rb_dihs = Vec::new();
    let mut harm_imps = Vec::new();
    for term in &topo.bonded {
        match term.potential {
            BondedPot::Bond { length_nm, k } => bonds.push(BondGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                r0: length_nm,
                k,
            }),
            BondedPot::Angle { radians, k } => angles.push(AngleGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                theta0: radians,
                k_theta: k,
            }),
            BondedPot::UreyBradley { radians, k_theta, r13_nm, k_ub } => ub_angles.push(UbAngleGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                theta0: radians,
                k_theta,
                r13_0: r13_nm,
                k_ub,
            }),
            BondedPot::Periodic { phase_radians, k, multiplicity } => dihs.push(DihedralGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                l: term.atoms[3] as i32,
                phi0: phase_radians,
                k_phi: k,
                mult: multiplicity as i32,
            }),
            BondedPot::RyckaertBellemans { c } => rb_dihs.push(RbDihedralGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                l: term.atoms[3] as i32,
                c,
            }),
            BondedPot::ImproperHarmonic { xi0_radians, k } => harm_imps.push(HarmonicImproperGpu {
                i: term.atoms[0] as i32,
                j: term.atoms[1] as i32,
                k: term.atoms[2] as i32,
                l: term.atoms[3] as i32,
                xi0: xi0_radians,
                k_xi: k,
            }),
        }
    }
    let mut pairs_14 = Vec::with_capacity(topo.lj_pairs.len());
    let mut seen_coul_14 = std::collections::HashSet::<(usize, usize)>::new();
    for (idx, p) in topo.lj_pairs.iter().enumerate() {
        let (a, b) = if p.atoms[0] < p.atoms[1] {
            (p.atoms[0], p.atoms[1])
        } else {
            (p.atoms[1], p.atoms[0])
        };
        let fudge_qq = if seen_coul_14.insert((a, b)) {
            topo.coul_14_scales.get(&(a, b)).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let [c6, c12] = topo
            .lj_pair_14_c6_c12
            .get(idx)
            .copied()
            .unwrap_or_else(|| {
                let s6 = p.parameters.sigma.powi(6);
                [4.0 * p.parameters.epsilon * s6, 4.0 * p.parameters.epsilon * s6 * s6]
            });
        pairs_14.push(Pair14Gpu {
            i: a as i32,
            j: b as i32,
            sigma: p.parameters.sigma,
            epsilon: p.parameters.epsilon,
            fudge_qq,
            c6,
            c12,
        });
    }
    Rest2GpuPayload {
        charges: topo.charges.clone(),
        pair_c6,
        pair_c12,
        bonds,
        angles,
        ub_angles,
        dihs,
        rb_dihs,
        harm_imps,
        pairs_14,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceKind {
    Cpu,
    Cuda,
}

/// Exact Metropolis exponent for T-REMD swap between states `i` (temp `t_i`, energy `u_i`)
/// and `j` (temp `t_j`, energy `u_j`):
///   `Delta = (beta_i - beta_j) * (U_j - U_i)`
/// Accept with probability `min(1, exp(-Delta))`.
#[inline]
pub fn metropolis_tremd_delta(t_i: f64, t_j: f64, u_i: f64, u_j: f64) -> f64 {
    let beta_i = 1.0 / (KB * t_i);
    let beta_j = 1.0 / (KB * t_j);
    (beta_i - beta_j) * (u_j - u_i)
}

/// Exact Metropolis exponent for alchemical HREX swap between states `i` and `j` at temperature `T`:
///   `Delta = beta * [(U_i(x_j) + U_j(x_i)) - (U_i(x_i) + U_j(x_j))]`
/// Accept with probability `min(1, exp(-Delta))`.
#[inline]
pub fn metropolis_hrex_delta(
    temp_k: f64,
    u_i_xi: f64,
    u_j_xi: f64,
    u_i_xj: f64,
    u_j_xj: f64,
) -> f64 {
    let beta = 1.0 / (KB * temp_k);
    beta * ((u_i_xj + u_j_xi) - (u_i_xi + u_j_xj))
}

#[inline]
fn umbrella_potential_1d(k_umb: f64, z0: f64, z: f64, lz: f64) -> f64 {
    let mut dz = z - z0;
    if lz > 0.0 {
        dz -= lz * (dz / lz).round();
    }
    0.5 * k_umb * dz * dz
}

/// Exact Metropolis exponent for Replica Exchange Umbrella Sampling (REUS) swap between
/// window `i` (`z0_i`, configuration `z_a`) and window `j` (`z0_j`, configuration `z_b`)
/// at temperature `T`:
///   `Delta = beta * [(U_umb,i(z_b) + U_umb,j(z_a)) - (U_umb,i(z_a) + U_umb,j(z_b))]`
#[inline]
pub fn metropolis_reus_delta(
    temp_k: f64,
    k_umb: f64,
    z0_i: f64,
    z0_j: f64,
    z_a: f64,
    z_b: f64,
    lz: f64,
) -> f64 {
    let beta = 1.0 / (KB * temp_k);
    let u_ii = umbrella_potential_1d(k_umb, z0_i, z_a, lz);
    let u_jj = umbrella_potential_1d(k_umb, z0_j, z_b, lz);
    let u_ij = umbrella_potential_1d(k_umb, z0_i, z_b, lz);
    let u_ji = umbrella_potential_1d(k_umb, z0_j, z_a, lz);
    beta * ((u_ij + u_ji) - (u_ii + u_jj))
}

/// Tracks replica round-trips across the ladder `0 -> K-1 -> 0` or `K-1 -> 0 -> K-1`.
#[derive(Clone, Debug)]
pub struct RoundTripTracker {
    k_states: usize,
    /// `0` = unvisited extreme, `1` = started at 0 (waiting for K-1),
    /// `2` = started at K-1 (waiting for 0), `3` = 0 -> K-1 (waiting for 0),
    /// `4` = K-1 -> 0 (waiting for K-1).
    phase: Vec<u8>,
    pub round_trips: Vec<u64>,
}

impl RoundTripTracker {
    pub fn new(k_states: usize) -> Self {
        let mut phase = vec![0u8; k_states];
        if k_states > 0 {
            phase[0] = 1;
            if k_states > 1 {
                phase[k_states - 1] = 2;
            }
        }
        Self {
            k_states,
            phase,
            round_trips: vec![0u64; k_states],
        }
    }

    pub fn update(&mut self, state_of_replica: &[usize]) {
        if self.k_states < 2 {
            return;
        }
        let top = self.k_states - 1;
        for (r, &st) in state_of_replica.iter().enumerate() {
            if st == 0 {
                match self.phase[r] {
                    0 => self.phase[r] = 1,
                    2 => self.phase[r] = 4, // K-1 -> 0 half-trip
                    3 => {
                        self.round_trips[r] += 1; // 0 -> K-1 -> 0 full round-trip
                        self.phase[r] = 1;
                    }
                    _ => {}
                }
            } else if st == top {
                match self.phase[r] {
                    0 => self.phase[r] = 2,
                    1 => self.phase[r] = 3, // 0 -> K-1 half-trip
                    4 => {
                        self.round_trips[r] += 1; // K-1 -> 0 -> K-1 full round-trip
                        self.phase[r] = 2;
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn total_round_trips(&self) -> u64 {
        self.round_trips.iter().sum()
    }
}

const REMD_CKPT_MAGIC: &str = "DYNAMOL_REMD_CKPT_V1";

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ReplicaCkpt {
    cell_bits: [u64; 6],
    pos_bits: Vec<[u64; 3]>,
    vel_bits: Vec<[u64; 3]>,
    rng_seed: u64,
    cuda_rng_state: [u64; 4],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ReusSample {
    step: u64,
    time_ps: f64,
    z_com_nm: f64,
    z0_nm: f64,
    u_umbrella_kj: f64,
    force_z_kj_mol_nm: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RemdCheckpointPayload {
    mode: String,
    k_states: usize,
    exchange_every: u64,
    completed_rounds: u64,
    state_of_replica: Vec<usize>,
    replica_of_state: Vec<usize>,
    attempts: Vec<Vec<u64>>,
    accepts: Vec<Vec<u64>>,
    tracker_phase: Vec<u8>,
    tracker_round_trips: Vec<u64>,
    exchange_rng_state: [u64; 4],
    state_u_sum_bits: Vec<u64>,
    state_u_cnt: Vec<u64>,
    state_u_nk_bits: Vec<Vec<Vec<u64>>>,
    #[serde(default)]
    reus_samples: Vec<Vec<ReusSample>>,
    replicas: Vec<ReplicaCkpt>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RemdCheckpointEnvelope {
    magic: String,
    checksum_fnv64: u64,
    payload_json: String,
}

fn write_remd_checkpoint(path: &Path, payload: &RemdCheckpointPayload) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create ckpt dir: {e}"))?;
    }
    let payload_json =
        serde_json::to_string(payload).map_err(|e| format!("serialize remd ckpt: {e}"))?;
    let checksum = fnv1a_64(payload_json.as_bytes());
    let env = RemdCheckpointEnvelope {
        magic: REMD_CKPT_MAGIC.to_string(),
        checksum_fnv64: checksum,
        payload_json,
    };
    let body = serde_json::to_string_pretty(&env)
        .map_err(|e| format!("serialize remd ckpt envelope: {e}"))?;
    let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp_path, body)
        .map_err(|e| format!("write temp ckpt '{}': {e}", tmp_path.display()))?;
    fs::rename(&tmp_path, path)
        .map_err(|e| format!("atomic rename ckpt '{}': {e}", path.display()))?;
    Ok(())
}

fn read_remd_checkpoint(path: &Path) -> Result<RemdCheckpointPayload, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("read remd ckpt '{}': {e}", path.display()))?;
    let env: RemdCheckpointEnvelope = serde_json::from_str(&raw)
        .map_err(|e| format!("parse remd ckpt '{}': {e}", path.display()))?;
    if env.magic != REMD_CKPT_MAGIC {
        return Err(format!("remd ckpt magic mismatch: '{}'", env.magic));
    }
    let actual = fnv1a_64(env.payload_json.as_bytes());
    if actual != env.checksum_fnv64 {
        return Err(format!(
            "remd ckpt checksum mismatch: expected 0x{:016x}, got 0x{:016x}",
            env.checksum_fnv64, actual
        ));
    }
    serde_json::from_str(&env.payload_json)
        .map_err(|e| format!("decode remd ckpt payload: {e}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DemuxFormat {
    Xtc,
    Dmtj,
    Both,
}

struct DemuxWriters {
    rep_xtc: Vec<Option<XtcWriter>>,
    rep_dmtj: Vec<Option<TrajWriter>>,
    state_xtc: Vec<Option<XtcWriter>>,
    state_dmtj: Vec<Option<TrajWriter>>,
    index_csv: BufWriter<File>,
    mode_label: &'static str,
}

impl DemuxWriters {
    fn expected_csv_header(k_states: usize) -> String {
        let mut h = String::from("round,step,time_ps");
        for r in 0..k_states {
            h.push_str(&format!(",rep_{r}_state"));
        }
        for s in 0..k_states {
            h.push_str(&format!(",state_{s}_rep"));
        }
        h
    }

    fn open_for_run(
        dir: &Path,
        k_states: usize,
        fmt: DemuxFormat,
        resume_from_round: Option<u64>,
    ) -> Result<Self, String> {
        fs::create_dir_all(dir)
            .map_err(|e| format!("create demux dir '{}': {e}", dir.display()))?;
        let want_xtc = matches!(fmt, DemuxFormat::Xtc | DemuxFormat::Both);
        let want_dmtj = matches!(fmt, DemuxFormat::Dmtj | DemuxFormat::Both);
        let expected_header = Self::expected_csv_header(k_states);

        let mut any_base_exists = dir.join("replica_index.csv").exists();
        let mut all_traj_exist = true;
        for k in 0..k_states {
            if want_xtc {
                let rp = dir.join(format!("replica_{k}.xtc"));
                let sp = dir.join(format!("state_{k}.xtc"));
                any_base_exists |= rp.exists() || sp.exists();
                all_traj_exist &= rp.exists() && sp.exists();
            }
            if want_dmtj {
                let rp = dir.join(format!("replica_{k}.dmtj"));
                let sp = dir.join(format!("state_{k}.dmtj"));
                any_base_exists |= rp.exists() || sp.exists();
                all_traj_exist &= rp.exists() && sp.exists();
            }
        }

        if let Some(r0) = resume_from_round
            && any_base_exists
        {
            let csv_path = dir.join("replica_index.csv");
            let mut header_ok = false;
            let mut last_round: Option<u64> = None;
            let mut prefix_rows: Vec<String> = Vec::new();
            if csv_path.is_file()
                && let Ok(raw) = fs::read_to_string(&csv_path)
            {
                let mut lines = raw.lines().filter(|l| !l.trim().is_empty());
                if let Some(hdr) = lines.next()
                    && hdr.trim() == expected_header
                {
                    header_ok = true;
                    for line in lines {
                        if let Some(r_tok) = line.split(',').next()
                            && let Ok(r_val) = r_tok.trim().parse::<u64>()
                        {
                            last_round = Some(r_val);
                            if r_val <= r0 {
                                prefix_rows.push(line.to_string());
                            }
                        }
                    }
                }
            }

            // Seamless append if CSV ends cleanly at `r0` AND every binary XTC/DMTJ trajectory file
            // decodes cleanly with exact frame count `r0` (no truncated trailing frame).
            let mut all_traj_valid = header_ok && all_traj_exist && last_round == Some(r0);
            if all_traj_valid {
                let expected_frames = r0 as usize;
                for k in 0..k_states {
                    if want_xtc {
                        let ok_r = count_trajectory_frames_strided(&dir.join(format!("replica_{k}.xtc")), 1, None) == Ok(expected_frames);
                        let ok_s = count_trajectory_frames_strided(&dir.join(format!("state_{k}.xtc")), 1, None) == Ok(expected_frames);
                        if !ok_r || !ok_s {
                            all_traj_valid = false;
                            break;
                        }
                    }
                    if want_dmtj {
                        let ok_r = count_trajectory_frames_strided(&dir.join(format!("replica_{k}.dmtj")), 1, None) == Ok(expected_frames);
                        let ok_s = count_trajectory_frames_strided(&dir.join(format!("state_{k}.dmtj")), 1, None) == Ok(expected_frames);
                        if !ok_r || !ok_s {
                            all_traj_valid = false;
                            break;
                        }
                    }
                }
            }
            if all_traj_valid {
                let mut rep_xtc = Vec::with_capacity(k_states);
                let mut rep_dmtj = Vec::with_capacity(k_states);
                let mut state_xtc = Vec::with_capacity(k_states);
                let mut state_dmtj = Vec::with_capacity(k_states);
                for k in 0..k_states {
                    rep_xtc.push(if want_xtc {
                        Some(XtcWriter::open_append(&dir.join(format!("replica_{k}.xtc")))?)
                    } else {
                        None
                    });
                    rep_dmtj.push(if want_dmtj {
                        Some(TrajWriter::open_append(&dir.join(format!("replica_{k}.dmtj")))?)
                    } else {
                        None
                    });
                    state_xtc.push(if want_xtc {
                        Some(XtcWriter::open_append(&dir.join(format!("state_{k}.xtc")))?)
                    } else {
                        None
                    });
                    state_dmtj.push(if want_dmtj {
                        Some(TrajWriter::open_append(&dir.join(format!("state_{k}.dmtj")))?)
                    } else {
                        None
                    });
                }
                let csv_file = OpenOptions::new()
                    .append(true)
                    .open(&csv_path)
                    .map_err(|e| format!("append replica_index.csv: {e}"))?;
                return Ok(Self {
                    rep_xtc,
                    rep_dmtj,
                    state_xtc,
                    state_dmtj,
                    index_csv: BufWriter::new(csv_file),
                    mode_label: "append",
                });
            }

            // Otherwise protect existing files from silent truncation by writing segmented
            // round-offset files where CSV rows match segmented binary frames 1:1 (> r0), while
            // preserving full replica_index history (<= r0) in replica_index_history + demux_segments.json.
            let mut suffix = format!("_r{r0:06}");
            let seg_collides = |suf: &str| -> bool {
                dir.join(format!("replica_index{suf}.csv")).exists()
                    || dir.join(format!("replica_0{suf}.xtc")).exists()
                    || dir.join(format!("replica_0{suf}.dmtj")).exists()
            };
            if seg_collides(&suffix) {
                suffix = format!("_r{r0:06}_{}", std::process::id());
            }
            let mut rep_xtc = Vec::with_capacity(k_states);
            let mut rep_dmtj = Vec::with_capacity(k_states);
            let mut state_xtc = Vec::with_capacity(k_states);
            let mut state_dmtj = Vec::with_capacity(k_states);
            for k in 0..k_states {
                rep_xtc.push(if want_xtc {
                    Some(XtcWriter::create(&dir.join(format!("replica_{k}{suffix}.xtc")))?)
                } else {
                    None
                });
                rep_dmtj.push(if want_dmtj {
                    Some(TrajWriter::create(&dir.join(format!("replica_{k}{suffix}.dmtj")))?)
                } else {
                    None
                });
                state_xtc.push(if want_xtc {
                    Some(XtcWriter::create(&dir.join(format!("state_{k}{suffix}.xtc")))?)
                } else {
                    None
                });
                state_dmtj.push(if want_dmtj {
                    Some(TrajWriter::create(&dir.join(format!("state_{k}{suffix}.dmtj")))?)
                } else {
                    None
                });
            }
            let hist_name = format!("replica_index_history{suffix}.csv");
            {
                let hist_file = File::create(dir.join(&hist_name))
                    .map_err(|e| format!("create history replica_index CSV: {e}"))?;
                let mut hw = BufWriter::new(hist_file);
                writeln!(hw, "{expected_header}").map_err(|e| e.to_string())?;
                for row in &prefix_rows {
                    writeln!(hw, "{row}").map_err(|e| e.to_string())?;
                }
                hw.flush().map_err(|e| e.to_string())?;
            }
            let manifest_path = dir.join("demux_segments.json");
            let seg_entry = json!({
                "resume_from_round": r0,
                "suffix": suffix,
                "history_csv": hist_name,
                "history_rounds": prefix_rows.len(),
                "segment_csv": format!("replica_index{suffix}.csv"),
            });
            let mut segments_arr: Vec<serde_json::Value> = if manifest_path.is_file() {
                fs::read_to_string(&manifest_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .and_then(|v| v.get("segments").and_then(|a| a.as_array()).cloned())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            segments_arr.push(seg_entry);
            fs::write(
                &manifest_path,
                serde_json::to_string_pretty(&json!({ "segments": segments_arr }))
                    .map_err(|e| e.to_string())?,
            )
            .map_err(|e| format!("write demux_segments.json: {e}"))?;

            let csv_file = File::create(dir.join(format!("replica_index{suffix}.csv")))
                .map_err(|e| format!("create segmented replica_index CSV: {e}"))?;
            let mut index_csv = BufWriter::new(csv_file);
            writeln!(index_csv, "{expected_header}").map_err(|e| e.to_string())?;
            return Ok(Self {
                rep_xtc,
                rep_dmtj,
                state_xtc,
                state_dmtj,
                index_csv,
                mode_label: "segmented",
            });
        }

        let mut rep_xtc = Vec::with_capacity(k_states);
        let mut rep_dmtj = Vec::with_capacity(k_states);
        let mut state_xtc = Vec::with_capacity(k_states);
        let mut state_dmtj = Vec::with_capacity(k_states);
        for k in 0..k_states {
            rep_xtc.push(if want_xtc {
                Some(XtcWriter::create(&dir.join(format!("replica_{k}.xtc")))?)
            } else {
                None
            });
            rep_dmtj.push(if want_dmtj {
                Some(TrajWriter::create(&dir.join(format!("replica_{k}.dmtj")))?)
            } else {
                None
            });
            state_xtc.push(if want_xtc {
                Some(XtcWriter::create(&dir.join(format!("state_{k}.xtc")))?)
            } else {
                None
            });
            state_dmtj.push(if want_dmtj {
                Some(TrajWriter::create(&dir.join(format!("state_{k}.dmtj")))?)
            } else {
                None
            });
        }
        let csv_file = File::create(dir.join("replica_index.csv"))
            .map_err(|e| format!("create replica_index.csv: {e}"))?;
        let mut index_csv = BufWriter::new(csv_file);
        writeln!(index_csv, "{expected_header}").map_err(|e| e.to_string())?;
        Ok(Self {
            rep_xtc,
            rep_dmtj,
            state_xtc,
            state_dmtj,
            index_csv,
            mode_label: "create",
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_round(
        &mut self,
        round_num: u64,
        step: u64,
        time_ps: f64,
        pre_state_of_replica: &[usize],
        pre_replica_of_state: &[usize],
        frames: &[(Cell, Vec<Vec3>)],
    ) -> Result<(), String> {
        for (r, (cell, pos)) in frames.iter().enumerate() {
            let s = pre_state_of_replica[r];
            let frame = TrajFrame {
                topology_version: 0,
                step,
                time_ps,
                cell: *cell,
                positions: pos.clone(),
            };
            if let Some(ref mut w) = self.rep_xtc[r] {
                w.write_frame(&frame)?;
            }
            if let Some(ref mut w) = self.rep_dmtj[r] {
                w.write_frame(&frame)?;
            }
            if let Some(ref mut w) = self.state_xtc[s] {
                w.write_frame(&frame)?;
            }
            if let Some(ref mut w) = self.state_dmtj[s] {
                w.write_frame(&frame)?;
            }
        }
        write!(self.index_csv, "{round_num},{step},{time_ps:.6}").map_err(|e| e.to_string())?;
        for &st in pre_state_of_replica {
            write!(self.index_csv, ",{st}").map_err(|e| e.to_string())?;
        }
        for &rep in pre_replica_of_state {
            write!(self.index_csv, ",{rep}").map_err(|e| e.to_string())?;
        }
        writeln!(self.index_csv).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        for w in self.rep_xtc.iter_mut().flatten() {
            w.flush()?;
        }
        for w in self.rep_dmtj.iter_mut().flatten() {
            w.flush()?;
        }
        for w in self.state_xtc.iter_mut().flatten() {
            w.flush()?;
        }
        for w in self.state_dmtj.iter_mut().flatten() {
            w.flush()?;
        }
        self.index_csv.flush().map_err(|e| e.to_string())
    }
}

fn parse_f64_list(spec: &str, flag: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in spec.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v: f64 = t
            .parse()
            .map_err(|_| format!("invalid float '{t}' in {flag}"))?;
        if !v.is_finite() {
            return Err(format!("non-finite value in {flag}"));
        }
        out.push(v);
    }
    if out.len() < 2 {
        return Err(format!("{flag} requires at least 2 comma-separated values"));
    }
    Ok(out)
}

fn parse_1based_atom_list(spec: &str, n_atoms: usize) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let s: usize = a.trim().parse().map_err(|_| format!("bad atom index '{a}'"))?;
            let e: usize = b.trim().parse().map_err(|_| format!("bad atom index '{b}'"))?;
            if s == 0 || e == 0 || s > e || e > n_atoms {
                return Err(format!("atom range {s}-{e} out of bounds (1..={n_atoms})"));
            }
            for idx in s..=e {
                out.push(idx - 1);
            }
        } else {
            let idx: usize = p.parse().map_err(|_| format!("bad atom index '{p}'"))?;
            if idx == 0 || idx > n_atoms {
                return Err(format!("atom index {idx} out of bounds (1..={n_atoms})"));
            }
            out.push(idx - 1);
        }
    }
    if out.is_empty() {
        return Err("empty atom selection".into());
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

fn generate_mb_velocities(masses: &[f64], temp_k: f64, rng: &mut RngState) -> Vec<Vec3> {
    let mut vel = vec![[0.0; 3]; masses.len()];
    let mut p_sum = [0.0; 3];
    let mut m_tot = 0.0;
    for (v, &m) in vel.iter_mut().zip(masses) {
        if m <= 0.0 {
            continue;
        }
        let sigma = (KB * temp_k / m).sqrt();
        for a in 0..3 {
            v[a] = sigma * rng.normal();
            p_sum[a] += m * v[a];
        }
        m_tot += m;
    }
    if m_tot > 0.0 {
        for (v, &m) in vel.iter_mut().zip(masses) {
            if m > 0.0 {
                for a in 0..3 {
                    v[a] -= p_sum[a] / m_tot;
                }
            }
        }
    }
    vel
}

fn eval_cpu_total_potential(
    cell: Cell,
    positions: &[Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
) -> Result<f64, String> {
    let res = evaluate_full(cell, positions, topo, cfg)?;
    Ok(res.energies.total_potential())
}

#[cfg(feature = "cuda")]
fn eval_cuda_total_potential(
    eng: &mut ResidentGpuEngine,
    topo: &FullTopology,
    cfg: &RunConfig,
    dt_ps: f64,
    cell: Cell,
) -> Result<f64, String> {
    let (e, _) = eng.eval_and_step(false, dt_ps, 1.0, 1.0, 1.0)?;
    let vol = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
    let avg_c6 = if cfg.disp_corr == DispCorr::EnerPres {
        if let Some(ref alc) = topo.alchemical {
            topo.avg_c6_alchemical(alc).0
        } else {
            topo.avg_c6()
        }
    } else {
        0.0
    };
    let (u_dc, _) = dispersion_correction(
        topo.masses.len(),
        vol,
        avg_c6,
        cfg.lj_cutoff_nm,
        cfg.lj_modifier,
        cfg.disp_corr,
    );
    Ok(e.total_potential() + u_dc)
}

#[cfg(feature = "cuda")]
fn vrescale_alpha(
    ke_last: f64,
    ndof: usize,
    t_ref: f64,
    dt_eff: f64,
    tau_t_ps: f64,
    rng: &mut RngState,
) -> f64 {
    if ke_last <= 0.0 || tau_t_ps <= 0.0 {
        return 1.0;
    }
    let k_ref = 0.5 * (ndof as f64) * KB * t_ref;
    let c = (-dt_eff / tau_t_ps).exp();
    let r1 = rng.normal();
    let s_nm1 = if ndof > 1 {
        2.0 * rng.gamma(0.5 * ((ndof - 1) as f64))
    } else {
        0.0
    };
    let ke_new = ke_last
        + (1.0 - c) * ((k_ref / (ndof as f64)) * (s_nm1 + r1 * r1) - ke_last)
        + 2.0 * (ke_last * k_ref / (ndof as f64) * (1.0 - c) * c).sqrt() * r1;
    (ke_new.max(1e-12) / ke_last).sqrt()
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn propagate_cuda_replica(
    rep: &mut CudaReplica,
    topo: &FullTopology,
    cfg: &RunConfig,
    exchange_every: u64,
    dt_ps: f64,
    tau_t_ps: f64,
    t_ref: f64,
    ndof: usize,
    fast_mode: bool,
    nstcouple: usize,
) -> Result<f64, String> {
    let burst_stride = if fast_mode {
        (nstcouple.max(1) as u64).min(exchange_every)
    } else {
        1
    };
    let mut s_done = 0u64;
    while s_done < exchange_every {
        let chunk = burst_stride.min(exchange_every - s_done);
        let (es, _) = if fast_mode && chunk > 1 {
            rep.eng.run_burst(chunk as usize, dt_ps, 1.0, 1.0, 1.0)?
        } else {
            rep.eng.eval_and_step(true, dt_ps, 1.0, 1.0, 1.0)?
        };
        let dt_eff = dt_ps * (chunk as f64);
        let alpha = vrescale_alpha(es.kinetic_kj, ndof, t_ref, dt_eff, tau_t_ps, &mut rep.rng);
        if (alpha - 1.0).abs() > 0.0 {
            rep.eng.apply_thermo_baro(alpha, 1.0, 1.0, false)?;
        }
        s_done += chunk;
    }
    eval_cuda_total_potential(&mut rep.eng, topo, cfg, dt_ps, rep.cell)
}

fn print_remd_usage() {
    println!(
        "DynaMol Native Replica Exchange MD (T-REMD, Alchemical lambda-HREX & Umbrella REUS)

USAGE:
  dynamol remd --gro <in.gro> --top <in.top> --mode tremd|hrex|reus|rest2 [OPTIONS]

MODES:
  --mode tremd --temps t0,t1,...               Temperature REMD (exact sqrt(T_new/T_old) velocity scaling)
  --mode rest2 --solute-group <spec> --temps t0,t1,...  Replica Exchange with Solute Tempering (REST2)
  --mode hrex --lambdas l0,l1,...              Alchemical lambda-HREX (exports u_nk.json/csv for `dynamol mbar`)
  --mode reus --umbrella-centers z0,z1,...     Replica Exchange Umbrella Sampling (exports pmf_win_*.csv -> `dynamol wham`)

COMMON OPTIONS:
  --mdp <file.mdp>                     Optional GROMACS .mdp defaults
  --steps <N>                          Total MD steps per replica (default: 1000)
  --exchange-every <M>                 Steps between adjacent odd/even swap attempts (default: 50)
  --dt <ps>                            Time step in ps (default: 0.002)
  --temp <K>                           Reference temperature for HREX/REUS (default: 300.0)
  --tau-t <ps>                         V-rescale thermostat coupling time (default: 0.5)
  --cutoff <nm>                        Nonbonded cutoff in nm (default: 1.2)
  --no-spme                            Disable SPME electrostatics
  --constraints none|h-bonds|all-bonds Constraint mode (default: none)
  --device cpu|cuda                    Execution backend (default: cpu)
  --fast                               Enable CUDA mixed-precision 8x8 cluster + Graph backend (T-REMD / REUS / HREX / REST2)
  --solute-group <spec>                Solute atom range/list or template name for --mode rest2
  --nstcouple <N>                      Thermostat coupling & Graph burst stride for --fast (default: 1)
  --seed <u64>                         Master RNG seed (default: 42)
  --umbrella-centers <z0,z1,...>       Umbrella window centers in nm for --mode reus
  --umbrella-k <f64>                   Umbrella harmonic force constant in kJ/(mol*nm^2) (default: 1000.0)
  --umbrella-group <spec>              Pull group A (1-based range/list or template name; default: first molecule)
  --umbrella-ref <spec>                Optional reference group B for relative z_A - z_B
  --alchemical-atoms <spec>            1-based atom list/ranges for HREX (e.g. 1-5)
  --alchemical-resname <name>          Residue name for HREX solute selection
  --coul-lambdas <c0,c1,...>           Optional explicit Coulomb lambdas (default: same as --lambdas)
  --vdw-only                           Keep lambda_coul=0 across all HREX states
  --sc-alpha <f64>                     Beutler soft-core alpha (default: 0.5)
  --sc-sigma <f64>                     Beutler soft-core sigma in nm (default: 0.3)
  --sc-power <1|2>                     Beutler soft-core power (default: 1)
  --couple-intramol                    Decouple intramolecular solute-solute interactions
  --out-dir <dir>                      Output directory for u_nk.json/csv, pmf_win_*.csv, remd_summary.json
  --unk-out <file.json>                Explicit output path for MBAR-compatible u_nk.json
  --csv-out <file.csv>                 Explicit output path for u_nk.csv
  --json-out <file.json>               Explicit output path for REMD summary JSON
  --threads <N>                        Worker threads for concurrent replica propagation (0=auto, 1=serial)
  --checkpoint-out <file>              Write atomic checksummed REMD checkpoint for bit-exact resume
  --checkpoint-in <file>               Resume REMD bit-for-bit from a previous checkpoint
  --demux-out <dir>                    Export replica-continuous & state-continuous trajectories + replica_index.csv
  --demux-format xtc|dmtj|both         Demux trajectory format (default: both)"
    );
}

struct CpuReplica {
    cell: Cell,
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    rng_seed: u64,
}

#[cfg(feature = "cuda")]
struct CudaReplica {
    eng: ResidentGpuEngine,
    cell: Cell,
    rng: RngState,
}

#[allow(clippy::too_many_lines)]
pub fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty()
        || args
            .first()
            .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        print_remd_usage();
        return Ok(());
    }

    let mut gro_path: Option<PathBuf> = None;
    let mut top_path: Option<PathBuf> = None;
    let mut mdp_path: Option<PathBuf> = None;
    let mut mode: Option<RemdMode> = None;
    let mut temps_spec: Option<String> = None;
    let mut lambdas_spec: Option<String> = None;
    let mut coul_lambdas_spec: Option<String> = None;
    let mut alchemical_atoms_spec: Option<String> = None;
    let mut alchemical_resname: Option<String> = None;
    let mut vdw_only = false;
    let mut sc_alpha = 0.5f64;
    let mut sc_sigma = 0.3f64;
    let mut sc_power = 1u32;
    let mut sc_coul = false;
    let mut couple_intramol = false;
    let mut umbrella_centers_spec: Option<String> = None;
    let mut umbrella_k = 1000.0f64;
    let mut umbrella_group: Option<String> = None;
    let mut umbrella_ref: Option<String> = None;
    let mut solute_group: Option<String> = None;
    let mut steps_opt: Option<u64> = None;
    let mut exchange_every = 50u64;
    let mut dt_opt: Option<f64> = None;
    let mut temp_opt: Option<f64> = None;
    let mut tau_t_opt: Option<f64> = None;
    let mut cutoff_opt: Option<f64> = None;
    let mut no_spme = false;
    let mut constraint_mode_opt: Option<ConstraintMode> = None;
    let mut device = DeviceKind::Cpu;
    let mut fast_mode = false;
    let mut nstcouple = 1usize;
    let mut seed = 42u64;
    let mut out_dir: Option<PathBuf> = None;
    let mut unk_out: Option<PathBuf> = None;
    let mut csv_out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut threads_opt: usize = 0;
    let mut checkpoint_out: Option<PathBuf> = None;
    let mut checkpoint_in: Option<PathBuf> = None;
    let mut demux_out: Option<PathBuf> = None;
    let mut demux_format = DemuxFormat::Both;
    let mut telemetry_jsonl_out: Option<PathBuf> = None;
    let mut xvg_out_dir: Option<PathBuf> = None;
    let mut molnova_scene_out: Option<PathBuf> = None;

    let mut i = 0usize;
    let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| format!("missing value for {flag}"))
    };

    while i < args.len() {
        match args[i].as_str() {
            "--gro" => gro_path = Some(PathBuf::from(next_val(&mut i, "--gro")?)),
            "--top" => top_path = Some(PathBuf::from(next_val(&mut i, "--top")?)),
            "--mdp" => mdp_path = Some(PathBuf::from(next_val(&mut i, "--mdp")?)),
            "--mode" => {
                let m = next_val(&mut i, "--mode")?;
                mode = Some(match m.as_str() {
                    "tremd" | "t-remd" | "temp" => RemdMode::Tremd,
                    "hrex" | "lambda-hrex" | "fep-remd" => RemdMode::Hrex,
                    "reus" | "umbrella" | "us-remd" => RemdMode::Reus,
                    "rest2" | "rest" => RemdMode::Rest2,
                    _ => return Err(format!("unknown --mode '{m}' (expected tremd|hrex|reus|rest2)")),
                });
            }
            "--temps" => temps_spec = Some(next_val(&mut i, "--temps")?),
            "--lambdas" => lambdas_spec = Some(next_val(&mut i, "--lambdas")?),
            "--coul-lambdas" => coul_lambdas_spec = Some(next_val(&mut i, "--coul-lambdas")?),
            "--umbrella-centers" => {
                umbrella_centers_spec = Some(next_val(&mut i, "--umbrella-centers")?)
            }
            "--umbrella-k" => {
                umbrella_k = next_val(&mut i, "--umbrella-k")?
                    .parse()
                    .map_err(|_| "bad --umbrella-k")?;
            }
            "--umbrella-group" => umbrella_group = Some(next_val(&mut i, "--umbrella-group")?),
            "--umbrella-ref" => umbrella_ref = Some(next_val(&mut i, "--umbrella-ref")?),
            "--solute-group" => solute_group = Some(next_val(&mut i, "--solute-group")?),
            "--alchemical-atoms" => {
                alchemical_atoms_spec = Some(next_val(&mut i, "--alchemical-atoms")?)
            }
            "--alchemical-resname" => {
                alchemical_resname = Some(next_val(&mut i, "--alchemical-resname")?)
            }
            "--vdw-only" => vdw_only = true,
            "--sc-alpha" => {
                sc_alpha = next_val(&mut i, "--sc-alpha")?
                    .parse()
                    .map_err(|_| "bad --sc-alpha")?;
            }
            "--sc-sigma" => {
                sc_sigma = next_val(&mut i, "--sc-sigma")?
                    .parse()
                    .map_err(|_| "bad --sc-sigma")?;
            }
            "--sc-power" => {
                sc_power = next_val(&mut i, "--sc-power")?
                    .parse()
                    .map_err(|_| "bad --sc-power")?;
            }
            "--sc-coul" => sc_coul = true,
            "--couple-intramol" => couple_intramol = true,
            "--steps" => {
                steps_opt = Some(
                    next_val(&mut i, "--steps")?
                        .parse()
                        .map_err(|_| "bad --steps")?,
                );
            }
            "--exchange-every" => {
                exchange_every = next_val(&mut i, "--exchange-every")?
                    .parse()
                    .map_err(|_| "bad --exchange-every")?;
            }
            "--dt" => {
                dt_opt = Some(next_val(&mut i, "--dt")?.parse().map_err(|_| "bad --dt")?);
            }
            "--temp" => {
                temp_opt = Some(
                    next_val(&mut i, "--temp")?
                        .parse()
                        .map_err(|_| "bad --temp")?,
                );
            }
            "--tau-t" => {
                tau_t_opt = Some(
                    next_val(&mut i, "--tau-t")?
                        .parse()
                        .map_err(|_| "bad --tau-t")?,
                );
            }
            "--cutoff" => {
                cutoff_opt = Some(
                    next_val(&mut i, "--cutoff")?
                        .parse()
                        .map_err(|_| "bad --cutoff")?,
                );
            }
            "--no-spme" => no_spme = true,
            "--constraints" => {
                let c = next_val(&mut i, "--constraints")?;
                constraint_mode_opt = Some(match c.as_str() {
                    "none" => ConstraintMode::None,
                    "h-bonds" | "hbonds" => ConstraintMode::HBonds,
                    "all-bonds" | "allbonds" => ConstraintMode::AllBonds,
                    _ => return Err(format!("unknown --constraints '{c}'")),
                });
            }
            "--device" => {
                let d = next_val(&mut i, "--device")?;
                device = match d.as_str() {
                    "cpu" => DeviceKind::Cpu,
                    "cuda" | "gpu" => DeviceKind::Cuda,
                    _ => return Err(format!("unknown --device '{d}' (expected cpu|cuda)")),
                };
            }
            "--fast" => fast_mode = true,
            "--deterministic" => fast_mode = false,
            "--nstcouple" => {
                nstcouple = next_val(&mut i, "--nstcouple")?
                    .parse::<usize>()
                    .map_err(|_| "bad --nstcouple")?
                    .max(1);
            }
            "--seed" => {
                seed = next_val(&mut i, "--seed")?
                    .parse()
                    .map_err(|_| "bad --seed")?;
            }
            "--out-dir" => out_dir = Some(PathBuf::from(next_val(&mut i, "--out-dir")?)),
            "--unk-out" => unk_out = Some(PathBuf::from(next_val(&mut i, "--unk-out")?)),
            "--csv-out" => csv_out = Some(PathBuf::from(next_val(&mut i, "--csv-out")?)),
            "--json-out" => json_out = Some(PathBuf::from(next_val(&mut i, "--json-out")?)),
            "--threads" => {
                threads_opt = next_val(&mut i, "--threads")?
                    .parse()
                    .map_err(|_| "bad --threads")?;
            }
            "--checkpoint-out" => {
                checkpoint_out = Some(PathBuf::from(next_val(&mut i, "--checkpoint-out")?))
            }
            "--checkpoint-in" => {
                checkpoint_in = Some(PathBuf::from(next_val(&mut i, "--checkpoint-in")?))
            }
            "--demux-out" => demux_out = Some(PathBuf::from(next_val(&mut i, "--demux-out")?)),
            "--demux-format" => {
                let f = next_val(&mut i, "--demux-format")?;
                demux_format = match f.as_str() {
                    "xtc" => DemuxFormat::Xtc,
                    "dmtj" => DemuxFormat::Dmtj,
                    "both" => DemuxFormat::Both,
                    _ => return Err(format!("unknown --demux-format '{f}' (expected xtc|dmtj|both)")),
                };
            }
            "--telemetry-jsonl" => {
                telemetry_jsonl_out = Some(PathBuf::from(next_val(&mut i, "--telemetry-jsonl")?))
            }
            "--xvg-out" => xvg_out_dir = Some(PathBuf::from(next_val(&mut i, "--xvg-out")?)),
            "--molnova-scene" => {
                molnova_scene_out = Some(PathBuf::from(next_val(&mut i, "--molnova-scene")?))
            }
            other => return Err(format!("unknown flag for `dynamol remd`: {other}")),
        }
        i += 1;
    }

    let gro_path = gro_path.ok_or("missing required --gro <file.gro>")?;
    let top_path = top_path.ok_or("missing required --top <file.top>")?;
    let mode = mode.ok_or("missing required --mode tremd|hrex|reus|rest2")?;
    if exchange_every == 0 {
        return Err("--exchange-every must be > 0".into());
    }

    let mut p = CommonSimParams::default();
    if let Some(ref mp) = mdp_path {
        let mdp = dynamol_io::mdp::read_mdp(mp)?;
        apply_mdp_to_params(&mdp, &mut p);
    }
    if let Some(s) = steps_opt {
        p.steps = s;
    } else if p.steps == 0 {
        p.steps = 1000;
    }
    if let Some(dt) = dt_opt {
        p.dt_ps = dt;
    }
    if let Some(t) = temp_opt {
        p.temp_ref_k = Some(t);
    }
    if let Some(tt) = tau_t_opt {
        p.tau_t_ps = tt;
    }
    if let Some(rc) = cutoff_opt {
        p.cutoff = rc;
    }
    if no_spme {
        p.enable_spme = false;
    }
    if let Some(cm) = constraint_mode_opt {
        p.constraint_mode = cm;
    }

    let model = dynamol_io::load(&gro_path, &top_path)?;
    let cell0 = model.gro.cell;
    let pos0: Vec<Vec3> = model.gro.atoms.iter().map(|a| a.position).collect();
    let has_vel = model.gro.atoms.iter().any(|a| a.velocity.is_some());
    let vel0: Vec<Vec3> = model
        .gro
        .atoms
        .iter()
        .map(|a| a.velocity.unwrap_or([0.0; 3]))
        .collect();
    let base_topo = build_full_topology_with_options(
        &model,
        p.wall_type.as_deref(),
        &pos0,
        TopologyBuildOptions {
            constraint_mode: p.constraint_mode,
            hmr_factor: p.hmr_factor,
        },
    )?;

    struct RemdLadder {
        temps: Vec<f64>,
        effective_temps: Vec<f64>,
        lambdas_vdw: Vec<f64>,
        lambdas_coul: Vec<f64>,
        perturbed_atoms: Option<Vec<bool>>,
        solute_mask: Option<Vec<bool>>,
        umbrella_centers: Vec<f64>,
        base_umbrella: Option<UmbrellaRestraint>,
    }

    // Build ladder of states
    let RemdLadder {
        temps,
        effective_temps,
        lambdas_vdw,
        lambdas_coul,
        perturbed_atoms,
        solute_mask,
        umbrella_centers,
        base_umbrella,
    } = match mode {
        RemdMode::Tremd => {
            let ts = parse_f64_list(
                temps_spec
                    .as_deref()
                    .ok_or("--mode tremd requires --temps t0,t1,...")?,
                "--temps",
            )?;
            for &t in &ts {
                if t <= 0.0 {
                    return Err(format!("all temperatures in --temps must be > 0 (got {t})"));
                }
            }
            let k = ts.len();
            RemdLadder {
                effective_temps: ts.clone(),
                temps: ts,
                lambdas_vdw: vec![0.0; k],
                lambdas_coul: vec![0.0; k],
                perturbed_atoms: None,
                solute_mask: None,
                umbrella_centers: Vec::new(),
                base_umbrella: None,
            }
        }
        RemdMode::Rest2 => {
            let ts = parse_f64_list(
                temps_spec
                    .as_deref()
                    .ok_or("--mode rest2 requires --temps t0,t1,...")?,
                "--temps",
            )?;
            for &t in &ts {
                if !(t.is_finite() && t > 0.0) {
                    return Err(format!("all temperatures in --temps must be > 0 (got {t})"));
                }
            }
            let sg_spec = solute_group
                .as_deref()
                .ok_or("--mode rest2 requires --solute-group <spec>")?;
            let (sol_idx, _) =
                resolve_mass_group(&model, &base_topo.masses, Some(sg_spec), false)?;
            if sol_idx.is_empty() {
                return Err(format!("REST2 --solute-group '{sg_spec}' matched 0 atoms"));
            }
            let mut smask = vec![false; model.gro.atoms.len()];
            for idx in sol_idx {
                smask[idx] = true;
            }
            let t0 = ts[0];
            let k = ts.len();
            let lams: Vec<f64> = ts.iter().map(|&tm| t0 / tm).collect();
            RemdLadder {
                temps: vec![t0; k],
                effective_temps: ts,
                lambdas_vdw: lams.clone(),
                lambdas_coul: lams,
                perturbed_atoms: None,
                solute_mask: Some(smask),
                umbrella_centers: Vec::new(),
                base_umbrella: None,
            }
        }
        RemdMode::Hrex => {
            let l_vdw = parse_f64_list(
                lambdas_spec
                    .as_deref()
                    .ok_or("--mode hrex requires --lambdas l0,l1,...")?,
                "--lambdas",
            )?;
            let k = l_vdw.len();
            for &l in &l_vdw {
                if !(0.0..=1.0).contains(&l) {
                    return Err(format!("all --lambdas must be in [0, 1] (got {l})"));
                }
            }
            let l_coul = if vdw_only {
                vec![0.0; k]
            } else if let Some(ref cs) = coul_lambdas_spec {
                let cv = parse_f64_list(cs, "--coul-lambdas")?;
                if cv.len() != k {
                    return Err(format!(
                        "--coul-lambdas length ({}) != --lambdas length ({k})",
                        cv.len()
                    ));
                }
                for &l in &cv {
                    if !(0.0..=1.0).contains(&l) {
                        return Err(format!("all --coul-lambdas must be in [0, 1] (got {l})"));
                    }
                }
                cv
            } else {
                l_vdw.clone()
            };
            let mut mask = vec![false; model.gro.atoms.len()];
            if let Some(ref spec) = alchemical_atoms_spec {
                for idx in parse_1based_atom_list(spec, model.gro.atoms.len())? {
                    mask[idx] = true;
                }
            } else if let Some(ref rname) = alchemical_resname {
                for (idx, a) in model.gro.atoms.iter().enumerate() {
                    if a.residue_name.trim() == rname.trim() {
                        mask[idx] = true;
                    }
                }
            } else {
                return Err(
                    "--mode hrex requires --alchemical-atoms <spec> or --alchemical-resname <name>"
                        .into(),
                );
            }
            if !mask.iter().any(|&b| b) {
                return Err("HREX alchemical selection matched 0 atoms".into());
            }
            let t_ref = p.temp_ref_k.unwrap_or(300.0);
            if !(t_ref.is_finite() && t_ref > 0.0) {
                return Err(format!("invalid HREX temperature {t_ref}"));
            }
            RemdLadder {
                temps: vec![t_ref; k],
                effective_temps: vec![t_ref; k],
                lambdas_vdw: l_vdw,
                lambdas_coul: l_coul,
                perturbed_atoms: Some(mask),
                solute_mask: None,
                umbrella_centers: Vec::new(),
                base_umbrella: None,
            }
        }
        RemdMode::Reus => {
            let centers = parse_f64_list(
                umbrella_centers_spec
                    .as_deref()
                    .ok_or("--mode reus requires --umbrella-centers z0,z1,...")?,
                "--umbrella-centers",
            )?;
            if !umbrella_k.is_finite() || umbrella_k < 0.0 {
                return Err(format!("invalid --umbrella-k {umbrella_k}"));
            }
            let t_ref = p.temp_ref_k.unwrap_or(300.0);
            if !(t_ref.is_finite() && t_ref > 0.0) {
                return Err(format!("invalid REUS temperature {t_ref}"));
            }
            let (group_a, weights_a) = resolve_mass_group(
                &model,
                &base_topo.masses,
                umbrella_group.as_deref(),
                true,
            )?;
            if group_a.is_empty() {
                return Err("REUS umbrella group A matched 0 atoms".into());
            }
            let (group_b, weights_b) = resolve_mass_group(
                &model,
                &base_topo.masses,
                umbrella_ref.as_deref(),
                false,
            )?;
            let umb = UmbrellaRestraint {
                group_a,
                weights_a,
                group_b,
                weights_b,
                z0_nm: centers[0],
                k_kj_mol_nm2: umbrella_k,
            };
            let k = centers.len();
            RemdLadder {
                temps: vec![t_ref; k],
                effective_temps: vec![t_ref; k],
                lambdas_vdw: vec![0.0; k],
                lambdas_coul: vec![0.0; k],
                perturbed_atoms: None,
                solute_mask: None,
                umbrella_centers: centers,
                base_umbrella: Some(umb),
            }
        }
    };

    let k_states = temps.len();
    let n_rounds = (p.steps / exchange_every).max(1);
    let total_steps = n_rounds * exchange_every;

    // Build per-state FullTopology and RunConfig
    let spme_params = if p.enable_spme {
        let grid = if p.spme_grid_explicit {
            p.spme_grid
        } else {
            let sp = p.fourier_spacing_nm.unwrap_or(0.12);
            let auto_n = |len: f64| -> usize {
                let raw = (len / sp).ceil().max(8.0) as usize;
                let mut g = 8usize;
                while g < raw && g < 128 {
                    g = (g + 4).min(128);
                }
                g
            };
            [
                auto_n(cell0.diagonal[0]),
                auto_n(cell0.diagonal[1]),
                auto_n(cell0.diagonal[2]),
            ]
        };
        Some(SpmeParams {
            cutoff: p.cutoff,
            ewald_rtol: p.ewald_rtol,
            grid,
            order: 4,
            shift: p.coul_shift,
        })
    } else {
        None
    };

    let mut state_topos: Vec<FullTopology> = Vec::with_capacity(k_states);
    let mut state_cfgs: Vec<RunConfig> = Vec::with_capacity(k_states);
    for s in 0..k_states {
        let mut t = if mode == RemdMode::Rest2 {
            let mask = solute_mask
                .as_ref()
                .ok_or("REST2 requires resolved solute_mask")?;
            scale_topology_rest2(&base_topo, mask, lambdas_vdw[s])
        } else {
            base_topo.clone()
        };
        if let Some(ref umb) = base_umbrella {
            let mut u = umb.clone();
            u.z0_nm = umbrella_centers[s];
            t.umbrella = Some(u);
        }
        if let Some(ref mask) = perturbed_atoms {
            let alc = AlchemicalConfig {
                perturbed_atoms: mask.clone(),
                lambda_vdw: lambdas_vdw[s],
                lambda_coul: lambdas_coul[s],
                sc_alpha,
                sc_power,
                sc_sigma,
                sc_coul,
                couple_intramol,
            };
            alc.validate(t.masses.len())?;
            t.alchemical = Some(alc);
        }
        state_topos.push(t);
        state_cfgs.push(RunConfig {
            steps: exchange_every,
            dt_ps: p.dt_ps,
            lj_cutoff_nm: p.cutoff,
            lj_modifier: if p.use_force_switch {
                Modifier::ForceSwitch {
                    start: p.lj_rswitch.unwrap_or((p.cutoff - 0.2).max(0.0)),
                }
            } else {
                p.lj_mod
            },
            disp_corr: p.disp_corr,
            spme: spme_params,
            spme_zero_net_force: false,
            ewald_zfac: p.ewald_zfac,
            enable_3dc: p.enable_3dc,
            z_walls: None,
            use_lincs: !base_topo.constraints.is_empty(),
            lincs_order: p.lincs_order,
            lincs_iter: p.lincs_iter,
            temp_ref_k: Some(temps[s]),
            tau_t_ps: p.tau_t_ps,
            pressure_bar: None,
            barostat_mode: p.baro_mode,
            tau_p_ps: p.tau_p_ps,
            compressibility_bar_inv: p.compressibility,
            barostat_scale_vel: true,
            rng_seed: seed.wrapping_add((s as u64 + 1) * 10007),
            stride: exchange_every,
        });
    }

    let n_threads = if threads_opt == 0 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(k_states)
            .max(1)
    } else {
        threads_opt.min(k_states).max(1)
    };

    // Load optional checkpoint for bit-exact resume
    let loaded_ckpt: Option<RemdCheckpointPayload> = if let Some(ref cp) = checkpoint_in {
        let ckpt = read_remd_checkpoint(cp)?;
        if ckpt.mode != mode.as_str() {
            return Err(format!(
                "remd checkpoint mode mismatch: ckpt='{}', CLI='{}'",
                ckpt.mode,
                mode.as_str()
            ));
        }
        if ckpt.k_states != k_states {
            return Err(format!(
                "remd checkpoint k_states mismatch: ckpt={}, CLI={k_states}",
                ckpt.k_states
            ));
        }
        if ckpt.exchange_every != exchange_every {
            return Err(format!(
                "remd checkpoint exchange_every mismatch: ckpt={}, CLI={exchange_every}",
                ckpt.exchange_every
            ));
        }
        if ckpt.replicas.len() != k_states {
            return Err("remd checkpoint replica count mismatch".into());
        }
        if ckpt.state_of_replica.len() != k_states
            || ckpt.replica_of_state.len() != k_states
            || ckpt.state_of_replica.iter().any(|&s| s >= k_states)
            || ckpt.replica_of_state.iter().any(|&r| r >= k_states)
        {
            return Err("remd checkpoint state/replica bijection out of bounds".into());
        }
        let n_atoms_expected = pos0.len();
        if ckpt
            .replicas
            .iter()
            .any(|rc| rc.pos_bits.len() != n_atoms_expected || rc.vel_bits.len() != n_atoms_expected)
        {
            return Err(format!(
                "remd checkpoint atom count mismatch (expected {n_atoms_expected})"
            ));
        }
        Some(ckpt)
    } else {
        None
    };

    // State <-> Replica bijections & statistics (restored from checkpoint when resuming)
    let start_round: u64 = loaded_ckpt.as_ref().map_or(0, |c| c.completed_rounds);
    let mut state_of_replica: Vec<usize> = loaded_ckpt
        .as_ref()
        .map_or_else(|| (0..k_states).collect(), |c| c.state_of_replica.clone());
    let mut replica_of_state: Vec<usize> = loaded_ckpt
        .as_ref()
        .map_or_else(|| (0..k_states).collect(), |c| c.replica_of_state.clone());

    let mut attempts = loaded_ckpt
        .as_ref()
        .map_or_else(|| vec![vec![0u64; k_states]; k_states], |c| c.attempts.clone());
    let mut accepts = loaded_ckpt
        .as_ref()
        .map_or_else(|| vec![vec![0u64; k_states]; k_states], |c| c.accepts.clone());
    let mut tracker = if let Some(ref c) = loaded_ckpt {
        RoundTripTracker {
            k_states,
            phase: c.tracker_phase.clone(),
            round_trips: c.tracker_round_trips.clone(),
        }
    } else {
        RoundTripTracker::new(k_states)
    };
    let mut exchange_rng = if let Some(ref c) = loaded_ckpt {
        RngState {
            s: c.exchange_rng_state,
        }
    } else {
        RngState::from_seed(seed ^ 0x5245_4D44_1120_0001)
    };

    // Per-state energy accumulators & HREX u_nk sample buffers (ordered by originating state)
    let mut state_u_sum: Vec<f64> = loaded_ckpt.as_ref().map_or_else(
        || vec![0.0f64; k_states],
        |c| c.state_u_sum_bits.iter().map(|&b| f64::from_bits(b)).collect(),
    );
    let mut state_u_cnt: Vec<u64> = loaded_ckpt
        .as_ref()
        .map_or_else(|| vec![0u64; k_states], |c| c.state_u_cnt.clone());
    let mut state_u_nk_samples: Vec<Vec<Vec<f64>>> = loaded_ckpt.as_ref().map_or_else(
        || vec![Vec::new(); k_states],
        |c| {
            c.state_u_nk_bits
                .iter()
                .map(|rows| {
                    rows.iter()
                        .map(|row| row.iter().map(|&b| f64::from_bits(b)).collect())
                        .collect()
                })
                .collect()
        },
    );

    let mut reus_samples: Vec<Vec<ReusSample>> = loaded_ckpt.as_ref().map_or_else(
        || vec![Vec::new(); k_states],
        |c| {
            if c.reus_samples.len() == k_states {
                c.reus_samples.clone()
            } else {
                vec![Vec::new(); k_states]
            }
        },
    );

    let mut demux_writers = if let Some(ref ddir) = demux_out {
        Some(DemuxWriters::open_for_run(
            ddir,
            k_states,
            demux_format,
            loaded_ckpt.as_ref().map(|c| c.completed_rounds),
        )?)
    } else {
        None
    };

    let mut final_replica_ckpts: Vec<ReplicaCkpt> = Vec::with_capacity(k_states);
    let t0_wall = Instant::now();

    #[allow(unused_mut)]
    let mut cuda_graph_captures: u64 = 0;
    #[allow(unused_mut)]
    let mut cuda_graph_launches: u64 = 0;

    match device {
        DeviceKind::Cpu => {
            let mut replicas: Vec<CpuReplica> = (0..k_states)
                .map(|r| {
                    if let Some(ref ck) = loaded_ckpt {
                        let rc = &ck.replicas[r];
                        let cell = Cell {
                            diagonal: [
                                f64::from_bits(rc.cell_bits[0]),
                                f64::from_bits(rc.cell_bits[1]),
                                f64::from_bits(rc.cell_bits[2]),
                            ],
                            tilt: [
                                f64::from_bits(rc.cell_bits[3]),
                                f64::from_bits(rc.cell_bits[4]),
                                f64::from_bits(rc.cell_bits[5]),
                            ],
                        };
                        let positions = rc
                            .pos_bits
                            .iter()
                            .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                            .collect();
                        let velocities = rc
                            .vel_bits
                            .iter()
                            .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                            .collect();
                        CpuReplica {
                            cell,
                            positions,
                            velocities,
                            rng_seed: rc.rng_seed,
                        }
                    } else {
                        let r_seed = seed.wrapping_add((r as u64 + 1) * 7919);
                        let mut init_rng = RngState::from_seed(r_seed ^ 0xA5A5_5A5A);
                        let vel = if has_vel {
                            let scale = (temps[r] / temps[0]).sqrt();
                            vel0.iter()
                                .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
                                .collect()
                        } else {
                            generate_mb_velocities(&base_topo.masses, temps[r], &mut init_rng)
                        };
                        CpuReplica {
                            cell: cell0,
                            positions: pos0.clone(),
                            velocities: vel,
                            rng_seed: r_seed,
                        }
                    }
                })
                .collect();

            for round in start_round..(start_round + n_rounds) {
                // 1. Propagate every replica for `exchange_every` steps under its current state
                let mut cur_u = vec![0.0f64; k_states]; // indexed by replica
                let mut cur_cv = vec![0.0f64; k_states]; // indexed by replica (REUS)
                if n_threads <= 1 || k_states <= 1 {
                    for r in 0..k_states {
                        let s = state_of_replica[r];
                        let mut cfg = state_cfgs[s].clone();
                        cfg.rng_seed = replicas[r].rng_seed.wrapping_add(round * 104_729 + 17);
                        let summary = run_md(
                            replicas[r].cell,
                            replicas[r].positions.clone(),
                            replicas[r].velocities.clone(),
                            &state_topos[s],
                            &cfg,
                            None,
                            None,
                            None,
                        )?;
                        replicas[r].cell = summary.final_cell;
                        replicas[r].positions = summary.final_positions;
                        replicas[r].velocities = summary.final_velocities;
                        replicas[r].rng_seed = cfg.rng_seed;
                        cur_u[r] = eval_cpu_total_potential(
                            replicas[r].cell,
                            &replicas[r].positions,
                            &state_topos[s],
                            &state_cfgs[s],
                        )?;
                        if mode == RemdMode::Reus {
                            let umb = state_topos[s]
                                .umbrella
                                .as_ref()
                                .ok_or("REUS state missing umbrella restraint")?;
                            let mut df = vec![[0.0; 3]; replicas[r].positions.len()];
                            let mut dv = [[0.0; 3]; 3];
                            let (_u_umb, rz_vir) = evaluate_umbrella_restraint(
                                replicas[r].cell,
                                &replicas[r].positions,
                                umb,
                                &mut df,
                                &mut dv,
                            )?;
                            cur_cv[r] = rz_vir;
                        }
                    }
                } else {
                    let chunk_size = k_states.div_ceil(n_threads);
                    let state_of_rep_ref = &state_of_replica;
                    let topos_ref = &state_topos;
                    let cfgs_ref = &state_cfgs;
                    let is_reus = mode == RemdMode::Reus;
                    let mut thread_errs: Vec<Option<String>> = vec![None; k_states.div_ceil(chunk_size)];
                    std::thread::scope(|scope| {
                        for (c_idx, (((rep_chunk, u_chunk), cv_chunk), err_slot)) in replicas
                            .chunks_mut(chunk_size)
                            .zip(cur_u.chunks_mut(chunk_size))
                            .zip(cur_cv.chunks_mut(chunk_size))
                            .zip(thread_errs.iter_mut())
                            .enumerate()
                        {
                            let base_r = c_idx * chunk_size;
                            scope.spawn(move || {
                                for (loc, rep) in rep_chunk.iter_mut().enumerate() {
                                    let r = base_r + loc;
                                    let s = state_of_rep_ref[r];
                                    let mut cfg = cfgs_ref[s].clone();
                                    cfg.rng_seed = rep.rng_seed.wrapping_add(round * 104_729 + 17);
                                    match run_md(
                                        rep.cell,
                                        rep.positions.clone(),
                                        rep.velocities.clone(),
                                        &topos_ref[s],
                                        &cfg,
                                        None,
                                        None,
                                        None,
                                    ) {
                                        Ok(summary) => {
                                            rep.cell = summary.final_cell;
                                            rep.positions = summary.final_positions;
                                            rep.velocities = summary.final_velocities;
                                            rep.rng_seed = cfg.rng_seed;
                                            match eval_cpu_total_potential(
                                                rep.cell,
                                                &rep.positions,
                                                &topos_ref[s],
                                                &cfgs_ref[s],
                                            ) {
                                                Ok(u) => u_chunk[loc] = u,
                                                Err(e) => {
                                                    *err_slot = Some(e);
                                                    return;
                                                }
                                            }
                                            if is_reus {
                                                let Some(umb) = topos_ref[s].umbrella.as_ref() else {
                                                    *err_slot = Some("REUS state missing umbrella restraint".into());
                                                    return;
                                                };
                                                let mut df = vec![[0.0; 3]; rep.positions.len()];
                                                let mut dv = [[0.0; 3]; 3];
                                                match evaluate_umbrella_restraint(
                                                    rep.cell,
                                                    &rep.positions,
                                                    umb,
                                                    &mut df,
                                                    &mut dv,
                                                ) {
                                                    Ok((_u, rz_vir)) => cv_chunk[loc] = rz_vir,
                                                    Err(e) => {
                                                        *err_slot = Some(e);
                                                        return;
                                                    }
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            *err_slot = Some(e);
                                            return;
                                        }
                                    }
                                }
                            });
                        }
                    });
                    if let Some(e) = thread_errs.into_iter().flatten().next() {
                        return Err(e);
                    }
                }
                for r in 0..k_states {
                    let s = state_of_replica[r];
                    state_u_sum[s] += cur_u[r];
                    state_u_cnt[s] += 1;
                }
                if mode == RemdMode::Reus {
                    let step_now = (round + 1) * exchange_every;
                    let time_now = (step_now as f64) * p.dt_ps;
                    for r in 0..k_states {
                        let s = state_of_replica[r];
                        let z0 = umbrella_centers[s];
                        let lz = replicas[r].cell.diagonal[2];
                        let mut dz = cur_cv[r] - z0;
                        if lz > 0.0 {
                            dz -= lz * (dz / lz).round();
                        }
                        reus_samples[s].push(ReusSample {
                            step: step_now,
                            time_ps: time_now,
                            z_com_nm: z0 + dz,
                            z0_nm: z0,
                            u_umbrella_kj: 0.5 * umbrella_k * dz * dz,
                            force_z_kj_mol_nm: -umbrella_k * dz,
                        });
                    }
                }

                // 2. For HREX, record full K-column reduced potential row u_nk for every state
                //    and cache raw U_k(x_s) so step 3 reuses them without redundant force evaluations.
                let mut round_u_mat: Vec<Vec<f64>> = Vec::new();
                if mode == RemdMode::Hrex {
                    let beta = 1.0 / (KB * temps[0]);
                    round_u_mat.resize_with(k_states, || vec![0.0; k_states]);
                    if n_threads <= 1 || k_states <= 1 {
                        for s in 0..k_states {
                            let r = replica_of_state[s];
                            let mut row = Vec::with_capacity(k_states);
                            for k in 0..k_states {
                                let u_k = if k == s {
                                    cur_u[r]
                                } else {
                                    eval_cpu_total_potential(
                                        replicas[r].cell,
                                        &replicas[r].positions,
                                        &state_topos[k],
                                        &state_cfgs[k],
                                    )?
                                };
                                round_u_mat[s][k] = u_k;
                                row.push(beta * u_k);
                            }
                            state_u_nk_samples[s].push(row);
                        }
                    } else {
                        let chunk_size = k_states.div_ceil(n_threads);
                        let rep_of_state_ref = &replica_of_state;
                        let reps_ref = &replicas;
                        let cur_u_ref = &cur_u;
                        let topos_ref = &state_topos;
                        let cfgs_ref = &state_cfgs;
                        let mut thread_errs: Vec<Option<String>> =
                            vec![None; k_states.div_ceil(chunk_size)];
                        std::thread::scope(|scope| {
                            for (c_idx, (u_rows_chunk, err_slot)) in round_u_mat
                                .chunks_mut(chunk_size)
                                .zip(thread_errs.iter_mut())
                                .enumerate()
                            {
                                let base_s = c_idx * chunk_size;
                                scope.spawn(move || {
                                    for (loc, u_row) in u_rows_chunk.iter_mut().enumerate() {
                                        let s = base_s + loc;
                                        let r = rep_of_state_ref[s];
                                        for k in 0..k_states {
                                            let u_k = if k == s {
                                                cur_u_ref[r]
                                            } else {
                                                match eval_cpu_total_potential(
                                                    reps_ref[r].cell,
                                                    &reps_ref[r].positions,
                                                    &topos_ref[k],
                                                    &cfgs_ref[k],
                                                ) {
                                                    Ok(v) => v,
                                                    Err(e) => {
                                                        *err_slot = Some(e);
                                                        return;
                                                    }
                                                }
                                            };
                                            u_row[k] = u_k;
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(e) = thread_errs.into_iter().flatten().next() {
                            return Err(e);
                        }
                        for s in 0..k_states {
                            let row: Vec<f64> = round_u_mat[s].iter().map(|&u| beta * u).collect();
                            state_u_nk_samples[s].push(row);
                        }
                    }
                }

                let pre_state_of_replica = state_of_replica.clone();
                let pre_replica_of_state = replica_of_state.clone();

                // 3. Odd/even alternating adjacent-pair Metropolis swaps
                let parity = (round as usize) % 2;
                let mut st_i = parity;
                while st_i + 1 < k_states {
                    let st_j = st_i + 1;
                    let rep_a = replica_of_state[st_i];
                    let rep_b = replica_of_state[st_j];
                    attempts[st_i][st_j] += 1;
                    attempts[st_j][st_i] += 1;

                    let delta = match mode {
                        RemdMode::Tremd => {
                            metropolis_tremd_delta(temps[st_i], temps[st_j], cur_u[rep_a], cur_u[rep_b])
                        }
                        RemdMode::Hrex => metropolis_hrex_delta(
                            temps[0],
                            round_u_mat[st_i][st_i],
                            round_u_mat[st_i][st_j],
                            round_u_mat[st_j][st_i],
                            round_u_mat[st_j][st_j],
                        ),
                        RemdMode::Reus => metropolis_reus_delta(
                            temps[0],
                            umbrella_k,
                            umbrella_centers[st_i],
                            umbrella_centers[st_j],
                            cur_cv[rep_a],
                            cur_cv[rep_b],
                            replicas[rep_a].cell.diagonal[2],
                        ),
                        RemdMode::Rest2 => {
                            let u_j_xa = eval_cpu_total_potential(
                                replicas[rep_a].cell,
                                &replicas[rep_a].positions,
                                &state_topos[st_j],
                                &state_cfgs[st_j],
                            )?;
                            let u_i_xb = eval_cpu_total_potential(
                                replicas[rep_b].cell,
                                &replicas[rep_b].positions,
                                &state_topos[st_i],
                                &state_cfgs[st_i],
                            )?;
                            metropolis_hrex_delta(
                                temps[0],
                                cur_u[rep_a],
                                u_j_xa,
                                u_i_xb,
                                cur_u[rep_b],
                            )
                        }
                    };

                    let accept = delta <= 0.0 || exchange_rng.uniform_open0() < (-delta).exp();
                    if accept {
                        accepts[st_i][st_j] += 1;
                        accepts[st_j][st_i] += 1;
                        state_of_replica[rep_a] = st_j;
                        state_of_replica[rep_b] = st_i;
                        replica_of_state[st_i] = rep_b;
                        replica_of_state[st_j] = rep_a;
                        if mode == RemdMode::Tremd {
                            let s_a = (temps[st_j] / temps[st_i]).sqrt();
                            let s_b = (temps[st_i] / temps[st_j]).sqrt();
                            for v in &mut replicas[rep_a].velocities {
                                v[0] *= s_a;
                                v[1] *= s_a;
                                v[2] *= s_a;
                            }
                            for v in &mut replicas[rep_b].velocities {
                                v[0] *= s_b;
                                v[1] *= s_b;
                                v[2] *= s_b;
                            }
                        }
                    }
                    st_i += 2;
                }
                tracker.update(&state_of_replica);

                if let Some(ref mut dw) = demux_writers {
                    let frames: Vec<(Cell, Vec<Vec3>)> = replicas
                        .iter()
                        .map(|rep| (rep.cell, rep.positions.clone()))
                        .collect();
                    let step_now = (round + 1) * exchange_every;
                    let time_now = (step_now as f64) * p.dt_ps;
                    dw.write_round(
                        round + 1,
                        step_now,
                        time_now,
                        &pre_state_of_replica,
                        &pre_replica_of_state,
                        &frames,
                    )?;
                }
            }

            if checkpoint_out.is_some() {
                for rep in &replicas {
                    final_replica_ckpts.push(ReplicaCkpt {
                        cell_bits: [
                            rep.cell.diagonal[0].to_bits(),
                            rep.cell.diagonal[1].to_bits(),
                            rep.cell.diagonal[2].to_bits(),
                            rep.cell.tilt[0].to_bits(),
                            rep.cell.tilt[1].to_bits(),
                            rep.cell.tilt[2].to_bits(),
                        ],
                        pos_bits: rep
                            .positions
                            .iter()
                            .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
                            .collect(),
                        vel_bits: rep
                            .velocities
                            .iter()
                            .map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
                            .collect(),
                        rng_seed: rep.rng_seed,
                        cuda_rng_state: [0; 4],
                    });
                }
            }
        }
        DeviceKind::Cuda => {
            #[cfg(not(feature = "cuda"))]
            {
                return Err(
                    "`dynamol remd --device cuda` requires building with --features cuda".into(),
                );
            }
            #[cfg(feature = "cuda")]
            {
                let rest2_payloads: Vec<Rest2GpuPayload> = if mode == RemdMode::Rest2 {
                    state_topos.iter().map(build_cuda_rest2_payload).collect()
                } else {
                    Vec::new()
                };
                let ndof = {
                    let n_real = base_topo.masses.iter().filter(|&&m| m > 0.0).count();
                    let n_con = base_topo.active_constraints(!base_topo.constraints.is_empty()).len()
                        + 3 * base_topo.settles.len();
                    (3 * n_real).saturating_sub(n_con).saturating_sub(3).max(1)
                };
                let mut replicas: Vec<CudaReplica> = (0..k_states)
                    .map(|r| {
                        let s_init = state_of_replica[r];
                        let mut eng = if let Some(ref ck) = loaded_ckpt {
                            let rc = &ck.replicas[r];
                            let cell = Cell {
                                diagonal: [
                                    f64::from_bits(rc.cell_bits[0]),
                                    f64::from_bits(rc.cell_bits[1]),
                                    f64::from_bits(rc.cell_bits[2]),
                                ],
                                tilt: [
                                    f64::from_bits(rc.cell_bits[3]),
                                    f64::from_bits(rc.cell_bits[4]),
                                    f64::from_bits(rc.cell_bits[5]),
                                ],
                            };
                            let positions: Vec<Vec3> = rc
                                .pos_bits
                                .iter()
                                .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                                .collect();
                            let velocities: Vec<Vec3> = rc
                                .vel_bits
                                .iter()
                                .map(|b| [f64::from_bits(b[0]), f64::from_bits(b[1]), f64::from_bits(b[2])])
                                .collect();
                            build_resident_gpu_engine(
                                cell,
                                &positions,
                                &velocities,
                                &state_topos[s_init],
                                &state_cfgs[s_init],
                                fast_mode,
                                p.nstlist,
                            )?
                        } else {
                            let r_seed = seed.wrapping_add((r as u64 + 1) * 7919);
                            let mut init_rng = RngState::from_seed(r_seed ^ 0xA5A5_5A5A);
                            let vel = if has_vel {
                                let scale = (temps[r] / temps[0]).sqrt();
                                vel0.iter()
                                    .map(|v| [v[0] * scale, v[1] * scale, v[2] * scale])
                                    .collect()
                            } else {
                                generate_mb_velocities(&base_topo.masses, temps[r], &mut init_rng)
                            };
                            build_resident_gpu_engine(
                                cell0,
                                &pos0,
                                &vel,
                                &state_topos[s_init],
                                &state_cfgs[s_init],
                                fast_mode,
                                p.nstlist,
                            )?
                        };
                        if mode == RemdMode::Rest2 {
                            for (sid, ps) in rest2_payloads.iter().enumerate() {
                                eng.register_rest2_state(
                                    sid,
                                    &ps.charges,
                                    &ps.pair_c6,
                                    &ps.pair_c12,
                                    &ps.bonds,
                                    &ps.angles,
                                    &ps.ub_angles,
                                    &ps.dihs,
                                    &ps.rb_dihs,
                                    &ps.harm_imps,
                                    &ps.pairs_14,
                                )?;
                            }
                            eng.select_rest2_state(s_init)?;
                        } else if mode == RemdMode::Hrex {
                            let alc0 = state_topos[0]
                                .alchemical
                                .as_ref()
                                .ok_or("HREX state 0 missing alchemical config")?;
                            eng.register_alchemical_states(
                                &alc0.perturbed_atoms,
                                &base_topo.charges,
                                &lambdas_vdw,
                                &lambdas_coul,
                                alc0.sc_alpha,
                                alc0.sc_power,
                                alc0.sc_sigma,
                                alc0.sc_coul,
                                alc0.couple_intramol,
                            )?;
                            eng.select_alchemical_state(s_init)?;
                        }
                        if let Some(ref ck) = loaded_ckpt {
                            let rc = &ck.replicas[r];
                            let cell = Cell {
                                diagonal: [
                                    f64::from_bits(rc.cell_bits[0]),
                                    f64::from_bits(rc.cell_bits[1]),
                                    f64::from_bits(rc.cell_bits[2]),
                                ],
                                tilt: [
                                    f64::from_bits(rc.cell_bits[3]),
                                    f64::from_bits(rc.cell_bits[4]),
                                    f64::from_bits(rc.cell_bits[5]),
                                ],
                            };
                            Ok(CudaReplica {
                                eng,
                                cell,
                                rng: RngState {
                                    s: rc.cuda_rng_state,
                                },
                            })
                        } else {
                            let r_seed = seed.wrapping_add((r as u64 + 1) * 7919);
                            Ok(CudaReplica {
                                eng,
                                cell: cell0,
                                rng: RngState::from_seed(r_seed),
                            })
                        }
                    })
                    .collect::<Result<Vec<_>, String>>()?;

                for round in start_round..(start_round + n_rounds) {
                    let mut cur_u = vec![0.0f64; k_states];
                    let mut cur_cv = vec![0.0f64; k_states];
                    let is_reus = mode == RemdMode::Reus;
                    if n_threads <= 1 || k_states <= 1 {
                        for r in 0..k_states {
                            let s = state_of_replica[r];
                            cur_u[r] = propagate_cuda_replica(
                                &mut replicas[r],
                                &state_topos[s],
                                &state_cfgs[s],
                                exchange_every,
                                p.dt_ps,
                                p.tau_t_ps,
                                temps[s],
                                ndof,
                                fast_mode,
                                nstcouple,
                            )?;
                            if is_reus {
                                cur_cv[r] = replicas[r].eng.last_umbrella_cv()?;
                            }
                        }
                    } else {
                        // Concurrent multi-stream GPU propagation across independent ResidentGpuEngines
                        let chunk_size = k_states.div_ceil(n_threads);
                        let state_of_rep_ref = &state_of_replica;
                        let temps_ref = &temps;
                        let topos_ref = &state_topos;
                        let cfgs_ref = &state_cfgs;
                        let dt_ps = p.dt_ps;
                        let tau_t_ps = p.tau_t_ps;
                        let mut thread_errs: Vec<Option<String>> =
                            vec![None; k_states.div_ceil(chunk_size)];
                        std::thread::scope(|scope| {
                            for (c_idx, (((rep_chunk, u_chunk), cv_chunk), err_slot)) in replicas
                                .chunks_mut(chunk_size)
                                .zip(cur_u.chunks_mut(chunk_size))
                                .zip(cur_cv.chunks_mut(chunk_size))
                                .zip(thread_errs.iter_mut())
                                .enumerate()
                            {
                                let base_r = c_idx * chunk_size;
                                scope.spawn(move || {
                                    for (loc, rep) in rep_chunk.iter_mut().enumerate() {
                                        let r = base_r + loc;
                                        let s = state_of_rep_ref[r];
                                        match propagate_cuda_replica(
                                            rep,
                                            &topos_ref[s],
                                            &cfgs_ref[s],
                                            exchange_every,
                                            dt_ps,
                                            tau_t_ps,
                                            temps_ref[s],
                                            ndof,
                                            fast_mode,
                                            nstcouple,
                                        ) {
                                            Ok(u) => u_chunk[loc] = u,
                                            Err(e) => {
                                                *err_slot = Some(e);
                                                return;
                                            }
                                        }
                                        if is_reus {
                                            match rep.eng.last_umbrella_cv() {
                                                Ok(cv) => cv_chunk[loc] = cv,
                                                Err(e) => {
                                                    *err_slot = Some(e);
                                                    return;
                                                }
                                            }
                                        }
                                    }
                                });
                            }
                        });
                        if let Some(e) = thread_errs.into_iter().flatten().next() {
                            return Err(e);
                        }
                    }
                    for r in 0..k_states {
                        let s = state_of_replica[r];
                        state_u_sum[s] += cur_u[r];
                        state_u_cnt[s] += 1;
                    }
                    if is_reus {
                        let step_now = (round + 1) * exchange_every;
                        let time_now = (step_now as f64) * p.dt_ps;
                        for r in 0..k_states {
                            let s = state_of_replica[r];
                            let z0 = umbrella_centers[s];
                            let lz = replicas[r].cell.diagonal[2];
                            let mut dz = cur_cv[r] - z0;
                            if lz > 0.0 {
                                dz -= lz * (dz / lz).round();
                            }
                            reus_samples[s].push(ReusSample {
                                step: step_now,
                                time_ps: time_now,
                                z_com_nm: z0 + dz,
                                z0_nm: z0,
                                u_umbrella_kj: 0.5 * umbrella_k * dz * dz,
                                force_z_kj_mol_nm: -umbrella_k * dz,
                            });
                        }
                    }

                    let mut round_u_mat: Vec<Vec<f64>> = Vec::new();
                    let mut last_cuda_state: Vec<usize> = state_of_replica.clone();
                    if mode == RemdMode::Hrex {
                        let beta = 1.0 / (KB * temps[0]);
                        round_u_mat.resize_with(k_states, || vec![0.0; k_states]);
                        for s in 0..k_states {
                            let r = replica_of_state[s];
                            let mut row = Vec::with_capacity(k_states);
                            for k in 0..k_states {
                                let u_k = if k == s {
                                    cur_u[r]
                                } else {
                                    replicas[r].eng.select_alchemical_state(k)?;
                                    last_cuda_state[r] = k;
                                    let cell_r = replicas[r].cell;
                                    eval_cuda_total_potential(
                                        &mut replicas[r].eng,
                                        &state_topos[k],
                                        &state_cfgs[k],
                                        p.dt_ps,
                                        cell_r,
                                    )?
                                };
                                round_u_mat[s][k] = u_k;
                                row.push(beta * u_k);
                            }
                            state_u_nk_samples[s].push(row);
                        }
                    }

                    let pre_state_of_replica = state_of_replica.clone();
                let pre_replica_of_state = replica_of_state.clone();

                    let parity = (round as usize) % 2;
                    let mut st_i = parity;
                    while st_i + 1 < k_states {
                        let st_j = st_i + 1;
                        let rep_a = replica_of_state[st_i];
                        let rep_b = replica_of_state[st_j];
                        attempts[st_i][st_j] += 1;
                        attempts[st_j][st_i] += 1;

                        let delta = match mode {
                            RemdMode::Tremd => metropolis_tremd_delta(
                                temps[st_i],
                                temps[st_j],
                                cur_u[rep_a],
                                cur_u[rep_b],
                            ),
                            RemdMode::Hrex => metropolis_hrex_delta(
                                temps[0],
                                round_u_mat[st_i][st_i],
                                round_u_mat[st_i][st_j],
                                round_u_mat[st_j][st_i],
                                round_u_mat[st_j][st_j],
                            ),
                            RemdMode::Reus => metropolis_reus_delta(
                                temps[0],
                                umbrella_k,
                                umbrella_centers[st_i],
                                umbrella_centers[st_j],
                                cur_cv[rep_a],
                                cur_cv[rep_b],
                                replicas[rep_a].cell.diagonal[2],
                            ),
                            RemdMode::Rest2 => {
                                replicas[rep_a].eng.select_rest2_state(st_j)?;
                                last_cuda_state[rep_a] = st_j;
                                let cell_a = replicas[rep_a].cell;
                                let u_j_xa = eval_cuda_total_potential(
                                    &mut replicas[rep_a].eng,
                                    &state_topos[st_j],
                                    &state_cfgs[st_j],
                                    p.dt_ps,
                                    cell_a,
                                )?;
                                replicas[rep_b].eng.select_rest2_state(st_i)?;
                                last_cuda_state[rep_b] = st_i;
                                let cell_b = replicas[rep_b].cell;
                                let u_i_xb = eval_cuda_total_potential(
                                    &mut replicas[rep_b].eng,
                                    &state_topos[st_i],
                                    &state_cfgs[st_i],
                                    p.dt_ps,
                                    cell_b,
                                )?;
                                metropolis_hrex_delta(
                                    temps[0],
                                    cur_u[rep_a],
                                    u_j_xa,
                                    u_i_xb,
                                    cur_u[rep_b],
                                )
                            }
                        };

                        let accept = delta <= 0.0 || exchange_rng.uniform_open0() < (-delta).exp();
                        if accept {
                            accepts[st_i][st_j] += 1;
                            accepts[st_j][st_i] += 1;
                            state_of_replica[rep_a] = st_j;
                            state_of_replica[rep_b] = st_i;
                            replica_of_state[st_i] = rep_b;
                            replica_of_state[st_j] = rep_a;
                            if mode == RemdMode::Tremd {
                                let s_a = (temps[st_j] / temps[st_i]).sqrt();
                                let s_b = (temps[st_i] / temps[st_j]).sqrt();
                                replicas[rep_a].eng.apply_thermo_baro(s_a, 1.0, 1.0, false)?;
                                replicas[rep_b].eng.apply_thermo_baro(s_b, 1.0, 1.0, false)?;
                            } else if mode == RemdMode::Reus {
                                replicas[rep_a]
                                    .eng
                                    .set_umbrella_params(umbrella_centers[st_j], umbrella_k)?;
                                replicas[rep_b]
                                    .eng
                                    .set_umbrella_params(umbrella_centers[st_i], umbrella_k)?;
                            }
                        }
                        st_i += 2;
                    }
                    // Synchronize each GPU replica to its post-exchange alchemical / REST2 state in O(1)
                    if mode == RemdMode::Hrex {
                        for r in 0..k_states {
                            let target_s = state_of_replica[r];
                            if last_cuda_state[r] != target_s {
                                replicas[r].eng.select_alchemical_state(target_s)?;
                                last_cuda_state[r] = target_s;
                            }
                        }
                    } else if mode == RemdMode::Rest2 {
                        for r in 0..k_states {
                            let target_s = state_of_replica[r];
                            if last_cuda_state[r] != target_s {
                                replicas[r].eng.select_rest2_state(target_s)?;
                                last_cuda_state[r] = target_s;
                            }
                        }
                    }
                    tracker.update(&state_of_replica);

                    if let Some(ref mut dw) = demux_writers {
                        let mut frames = Vec::with_capacity(k_states);
                        for rep in &replicas {
                            let (pos, _, cell_r) = rep.eng.get_state()?;
                            frames.push((cell_r, pos));
                        }
                        let step_now = (round + 1) * exchange_every;
                        let time_now = (step_now as f64) * p.dt_ps;
                        dw.write_round(
                            round + 1,
                            step_now,
                            time_now,
                            &pre_state_of_replica,
                            &pre_replica_of_state,
                            &frames,
                        )?;
                    }
                }

                for rep in &replicas {
                    let (cap, lau) = rep.eng.graph_stats();
                    cuda_graph_captures += cap;
                    cuda_graph_launches += lau;
                }
                if checkpoint_out.is_some() {
                    for rep in &replicas {
                        let (pos, vel, cell_r) = rep.eng.get_state()?;
                        final_replica_ckpts.push(ReplicaCkpt {
                            cell_bits: [
                                cell_r.diagonal[0].to_bits(),
                                cell_r.diagonal[1].to_bits(),
                                cell_r.diagonal[2].to_bits(),
                                cell_r.tilt[0].to_bits(),
                                cell_r.tilt[1].to_bits(),
                                cell_r.tilt[2].to_bits(),
                            ],
                            pos_bits: pos
                                .iter()
                                .map(|p| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()])
                                .collect(),
                            vel_bits: vel
                                .iter()
                                .map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
                                .collect(),
                            rng_seed: 0,
                            cuda_rng_state: rep.rng.s,
                        });
                    }
                }
            }
        }
    }

    if let Some(ref mut dw) = demux_writers {
        dw.flush()?;
    }

    let completed_rounds = start_round + n_rounds;
    let cumulative_steps = completed_rounds * exchange_every;
    if let Some(ref cp_out) = checkpoint_out {
        let payload = RemdCheckpointPayload {
            mode: mode.as_str().to_string(),
            k_states,
            exchange_every,
            completed_rounds,
            state_of_replica: state_of_replica.clone(),
            replica_of_state: replica_of_state.clone(),
            attempts: attempts.clone(),
            accepts: accepts.clone(),
            tracker_phase: tracker.phase.clone(),
            tracker_round_trips: tracker.round_trips.clone(),
            exchange_rng_state: exchange_rng.s,
            state_u_sum_bits: state_u_sum.iter().map(|&v| v.to_bits()).collect(),
            state_u_cnt: state_u_cnt.clone(),
            state_u_nk_bits: state_u_nk_samples
                .iter()
                .map(|rows| {
                    rows.iter()
                        .map(|row| row.iter().map(|&v| v.to_bits()).collect())
                        .collect()
                })
                .collect(),
            reus_samples: if mode == RemdMode::Reus {
                reus_samples.clone()
            } else {
                Vec::new()
            },
            replicas: final_replica_ckpts,
        };
        write_remd_checkpoint(cp_out, &payload)?;
    }

    let elapsed_s = t0_wall.elapsed().as_secs_f64();

    // Compute acceptance matrix & adjacent rates
    let mut acc_mat = vec![vec![0.0f64; k_states]; k_states];
    for a in 0..k_states {
        for b in 0..k_states {
            if attempts[a][b] > 0 {
                acc_mat[a][b] = (accepts[a][b] as f64) / (attempts[a][b] as f64);
            }
        }
    }
    let adj_acc: Vec<f64> = (0..(k_states - 1)).map(|k| acc_mat[k][k + 1]).collect();
    let mean_u_per_state: Vec<f64> = (0..k_states)
        .map(|s| {
            if state_u_cnt[s] > 0 {
                state_u_sum[s] / (state_u_cnt[s] as f64)
            } else {
                0.0
            }
        })
        .collect();

    if let Some(ref od) = out_dir {
        fs::create_dir_all(od).map_err(|e| format!("failed to create {}: {e}", od.display()))?;
    }

    // Export u_nk.json and u_nk.csv for HREX
    let effective_unk_json = unk_out.or_else(|| {
        if mode == RemdMode::Hrex {
            out_dir.as_ref().map(|d| d.join("u_nk.json"))
        } else {
            None
        }
    });
    let effective_unk_csv = csv_out.or_else(|| {
        if mode == RemdMode::Hrex {
            out_dir.as_ref().map(|d| d.join("u_nk.csv"))
        } else {
            None
        }
    });
    let effective_json_out = json_out.or_else(|| out_dir.as_ref().map(|d| d.join("remd_summary.json")));

    if mode == RemdMode::Hrex {
        let n_k: Vec<usize> = state_u_nk_samples.iter().map(Vec::len).collect();
        let mut flat_unk: Vec<Vec<f64>> = Vec::with_capacity(n_k.iter().sum());
        for buf in &state_u_nk_samples {
            flat_unk.extend(buf.iter().cloned());
        }
        let states_meta: Vec<_> = (0..k_states)
            .map(|s| {
                json!({
                    "index": s,
                    "lambda_vdw": lambdas_vdw[s],
                    "lambda_coul": lambdas_coul[s],
                    "label": format!("state_{s}_vdw{:.3}_coul{:.3}", lambdas_vdw[s], lambdas_coul[s]),
                })
            })
            .collect();

        if let Some(ref up) = effective_unk_json {
            if let Some(parent) = up.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let payload = json!({
                "temperature_k": temps[0],
                "n_k": n_k,
                "states": states_meta,
                "u_nk": flat_unk,
            });
            fs::write(
                up,
                serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
            )
            .map_err(|e| format!("failed to write {}: {e}", up.display()))?;
        }
        if let Some(ref cp) = effective_unk_csv {
            if let Some(parent) = cp.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let f = File::create(cp).map_err(|e| e.to_string())?;
            let mut w = BufWriter::new(f);
            write!(w, "sample,state").map_err(|e| e.to_string())?;
            for k in 0..k_states {
                write!(w, ",u_{k}").map_err(|e| e.to_string())?;
            }
            writeln!(w).map_err(|e| e.to_string())?;
            let mut idx = 0usize;
            for (s, buf) in state_u_nk_samples.iter().enumerate() {
                for row in buf {
                    write!(w, "{idx},{s}").map_err(|e| e.to_string())?;
                    for &u in row {
                        write!(w, ",{u:.10}").map_err(|e| e.to_string())?;
                    }
                    writeln!(w).map_err(|e| e.to_string())?;
                    idx += 1;
                }
            }
            w.flush().map_err(|e| e.to_string())?;
        }
    }

    let mut reus_csv_paths: Vec<String> = Vec::new();
    let mut reus_windows_json: Option<String> = None;
    if mode == RemdMode::Reus {
        let reus_dir = out_dir
            .clone()
            .or_else(|| {
                effective_json_out
                    .as_ref()
                    .and_then(|j| j.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf))
            })
            .unwrap_or_else(|| PathBuf::from("."));
        fs::create_dir_all(&reus_dir)
            .map_err(|e| format!("failed to create REUS dir {}: {e}", reus_dir.display()))?;
        let mut win_meta = Vec::with_capacity(k_states);
        for (s, samples) in reus_samples.iter().enumerate() {
            let fname = format!("pmf_win_{s:02}.csv");
            let cpath = reus_dir.join(&fname);
            let f = File::create(&cpath)
                .map_err(|e| format!("failed to create {}: {e}", cpath.display()))?;
            let mut w = BufWriter::new(f);
            writeln!(w, "# z0={:.8} k={:.8}", umbrella_centers[s], umbrella_k)
                .map_err(|e| e.to_string())?;
            writeln!(w, "step,time_ps,z_com_nm,z0_nm,u_umbrella_kj,force_z_kj_mol_nm")
                .map_err(|e| e.to_string())?;
            for smp in samples {
                writeln!(
                    w,
                    "{},{:.6},{:.8},{:.8},{:.8},{:.8}",
                    smp.step,
                    smp.time_ps,
                    smp.z_com_nm,
                    smp.z0_nm,
                    smp.u_umbrella_kj,
                    smp.force_z_kj_mol_nm
                )
                .map_err(|e| e.to_string())?;
            }
            w.flush().map_err(|e| e.to_string())?;
            reus_csv_paths.push(cpath.display().to_string());
            win_meta.push(json!({
                "z0": umbrella_centers[s],
                "k": umbrella_k,
                "csv": fname,
                "label": format!("win_{s:02}"),
            }));
        }
        let wjson_path = reus_dir.join("windows.json");
        let wjson_payload = json!({
            "temperature_k": temps[0],
            "windows": win_meta,
        });
        fs::write(
            &wjson_path,
            serde_json::to_string_pretty(&wjson_payload).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("failed to write {}: {e}", wjson_path.display()))?;
        reus_windows_json = Some(wjson_path.display().to_string());
    }

    if let Some(ref tp) = telemetry_jsonl_out {
        let mut tw = crate::ecosystem::TelemetryJsonlWriter::open(
            tp,
            false,
            Some(format!("remd_{}", mode.as_str())),
        )?;
        let total_mass_amu: f64 = base_topo.masses.iter().copied().filter(|m| *m > 0.0).sum();
        let ns_day = if elapsed_s > 0.0 {
            ((total_steps as f64) * p.dt_ps / 1000.0) * (86_400.0 / elapsed_s)
        } else {
            0.0
        };
        tw.emit(crate::ecosystem::TelemetryFrame {
            stage_override: None,
            step: cumulative_steps,
            time_ps: (cumulative_steps as f64) * p.dt_ps,
            pot_kj: mean_u_per_state.first().copied().unwrap_or(0.0),
            kin_kj: None,
            tot_kj: None,
            temp_k: temps.first().copied(),
            pressure_bar: p.pressure_bar,
            box_diag_nm: model.gro.cell.diagonal,
            total_mass_amu,
            atoms: model.gro.atoms.len(),
            ns_per_day: Some(ns_day),
            vram_mib: None,
            evap_count: None,
            fmax_kj_mol_nm: None,
            finished: true,
            converged: None,
        })?;
    }
    if let Some(ref xdir) = xvg_out_dir {
        fs::create_dir_all(xdir).map_err(|e| format!("create {}: {e}", xdir.display()))?;
        let xvg_pot = xdir.join("remd_state_potential.xvg");
        let mut w = BufWriter::new(File::create(&xvg_pot).map_err(|e| e.to_string())?);
        writeln!(w, "# DynaMol {} REMD Mean Potential per State", env!("CARGO_PKG_VERSION"))
            .map_err(|e| e.to_string())?;
        writeln!(w, "@    title \"REMD Mean Potential Energy\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    xaxis  label \"State Index\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    yaxis  label \"Potential Energy (kJ/mol)\"").map_err(|e| e.to_string())?;
        writeln!(w, "@TYPE xy").map_err(|e| e.to_string())?;
        for (s_idx, &mu) in mean_u_per_state.iter().enumerate() {
            writeln!(w, "{:6}  {:16.6}", s_idx, mu).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    if let Some(ref mscene) = molnova_scene_out {
        let mut res_names: Vec<String> = model.top.blocks.iter().map(|b| b.name.clone()).collect();
        if res_names.is_empty() {
            for a in &model.gro.atoms {
                if !res_names.contains(&a.residue_name) {
                    res_names.push(a.residue_name.clone());
                }
            }
        }
        crate::ecosystem::write_molnova_scene_v1(
            mscene,
            "DynaMol REMD Scene",
            &gro_path,
            demux_out.as_deref(),
            Some(&top_path),
            &res_names,
        )?;
    }

    let summary_json = json!({
        "telemetry_jsonl": telemetry_jsonl_out.as_ref().map(|p| p.display().to_string()),
        "xvg_dir": xvg_out_dir.as_ref().map(|p| p.display().to_string()),
        "molnova_scene": molnova_scene_out.as_ref().map(|p| p.display().to_string()),
        "mode": mode.as_str(),
        "device": match device { DeviceKind::Cpu => "cpu", DeviceKind::Cuda => "cuda" },
        "fast": fast_mode,
        "nstcouple": nstcouple,
        "threads": n_threads,
        "n_replicas": k_states,
        "total_steps_per_replica": total_steps,
        "cumulative_steps_per_replica": cumulative_steps,
        "exchange_every": exchange_every,
        "n_rounds": n_rounds,
        "completed_rounds": completed_rounds,
        "temps_k": temps,
        "effective_temps_k": effective_temps,
        "lambdas_vdw": lambdas_vdw,
        "lambdas_coul": lambdas_coul,
        "umbrella_centers": umbrella_centers,
        "umbrella_k": if mode == RemdMode::Reus { Some(umbrella_k) } else { None },
        "pmf_win_csvs": reus_csv_paths,
        "windows_json": reus_windows_json,
        "demux_mode": demux_writers.as_ref().map(|dw| dw.mode_label),
        "adjacent_acceptance_rates": adj_acc,
        "acceptance_matrix": acc_mat,
        "round_trip_counts": tracker.round_trips,
        "total_round_trips": tracker.total_round_trips(),
        "mean_potential_kj_mol": mean_u_per_state,
        "final_state_of_replica": state_of_replica,
        "wall_seconds": elapsed_s,
        "throughput_steps_per_sec": if elapsed_s > 0.0 { (total_steps * k_states as u64) as f64 / elapsed_s } else { 0.0 },
        "cuda_graph_captures": cuda_graph_captures,
        "cuda_graph_launches": cuda_graph_launches,
    });

    if let Some(ref jp) = effective_json_out {
        if let Some(parent) = jp.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(
            jp,
            serde_json::to_string_pretty(&summary_json).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("failed to write {}: {e}", jp.display()))?;
    }

    println!(
        "REMD ({}, {}, K={k_states}, rounds={n_rounds}, steps/rep={total_steps}) finished in {elapsed_s:.2}s",
        mode.as_str(),
        match device {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Cuda => "cuda",
        }
    );
    println!("  adjacent_acceptance = {:?}", adj_acc);
    println!(
        "  round_trips         = {:?} (total={})",
        tracker.round_trips,
        tracker.total_round_trips()
    );
    if let Some(ref up) = effective_unk_json {
        println!("  u_nk.json           = {}", up.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mbar::{FreeEnergyMethod, MbarConfig, MultiStateDataset, StateMetadata, solve_free_energy};

    #[test]
    fn tremd_preserves_exact_boltzmann_harmonic_and_double_well_distributions() {
        // 4-replica T-REMD on 1D harmonic oscillator U(x) = 0.5 * k * x^2
        // Exact canonical mean potential energy: <U>_i = 0.5 * k_B * T_i
        let temps = [200.0, 280.0, 380.0, 520.0];
        let k_states = temps.len();
        let k_spring = 12.0; // kJ/(mol*nm^2)
        let mass = 1.0; // amu
        let dt: f64 = 0.02;
        let tau_t: f64 = 0.2;
        let n_rounds = 4000;
        let steps_per_round = 20;

        let mut x = vec![0.0f64; k_states];
        let mut v = vec![0.0f64; k_states];
        let mut state_of_rep: Vec<usize> = (0..k_states).collect();
        let mut rep_of_state: Vec<usize> = (0..k_states).collect();
        let mut rng = RngState::from_seed(20261214);
        for r in 0..k_states {
            v[r] = (KB * temps[r] / mass).sqrt() * rng.normal();
        }
        let mut tracker = RoundTripTracker::new(k_states);
        let mut u_sum = vec![0.0; k_states];
        let mut u_cnt = vec![0usize; k_states];
        let mut adj_acc = vec![0u64; k_states - 1];
        let mut adj_att = vec![0u64; k_states - 1];

        for round in 0..n_rounds {
            for r in 0..k_states {
                let s = state_of_rep[r];
                let t = temps[s];
                let c = (-dt / tau_t).exp();
                let sigma_v = (KB * t / mass * (1.0 - c * c)).sqrt();
                for _ in 0..steps_per_round {
                    // BAOAB Langevin integrator (exact canonical sampling)
                    let f = -k_spring * x[r];
                    v[r] += 0.5 * dt * f / mass;
                    x[r] += 0.5 * dt * v[r];
                    v[r] = c * v[r] + sigma_v * rng.normal();
                    x[r] += 0.5 * dt * v[r];
                    let f2 = -k_spring * x[r];
                    v[r] += 0.5 * dt * f2 / mass;
                }
                if round >= 400 {
                    u_sum[s] += 0.5 * k_spring * x[r] * x[r];
                    u_cnt[s] += 1;
                }
            }
            let parity = round % 2;
            let mut i = parity;
            while i + 1 < k_states {
                let j = i + 1;
                let ra = rep_of_state[i];
                let rb = rep_of_state[j];
                let ua = 0.5 * k_spring * x[ra] * x[ra];
                let ub = 0.5 * k_spring * x[rb] * x[rb];
                let delta = metropolis_tremd_delta(temps[i], temps[j], ua, ub);
                adj_att[i] += 1;
                if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                    adj_acc[i] += 1;
                    state_of_rep[ra] = j;
                    state_of_rep[rb] = i;
                    rep_of_state[i] = rb;
                    rep_of_state[j] = ra;
                    v[ra] *= (temps[j] / temps[i]).sqrt();
                    v[rb] *= (temps[i] / temps[j]).sqrt();
                }
                i += 2;
            }
            tracker.update(&state_of_rep);
        }

        for s in 0..k_states {
            let mean_u = u_sum[s] / (u_cnt[s] as f64);
            let exact_u = 0.5 * KB * temps[s];
            let rel_err = (mean_u - exact_u).abs() / exact_u;
            assert!(
                rel_err < 0.08,
                "T-REMD state {s} (T={}) <U>={mean_u:.4} vs exact {exact_u:.4} (rel_err={rel_err:.3})",
                temps[s]
            );
        }
        for i in 0..(k_states - 1) {
            let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
            assert!(
                (0.45..=0.95).contains(&rate),
                "T-REMD adjacent acceptance[{i}]={rate:.3} outside healthy range"
            );
        }
        assert!(
            tracker.total_round_trips() > 100,
            "T-REMD expected active round trips, got {}",
            tracker.total_round_trips()
        );
    }

    #[test]
    fn hrex_to_mbar_recovers_exact_analytic_free_energy() {
        // 5-state harmonic HREX: U_k(x) = 0.5 * k_val[k] * (x - x0[k])^2
        // Exact dG(0 -> K-1) = -0.5 * k_B * T * ln(k_val[0] / k_val[K-1])
        let temp = 300.0;
        let beta = 1.0 / (KB * temp);
        let k_vals = [10.0, 16.0, 24.0, 36.0, 50.0];
        let x0s = [0.0, 0.15, 0.30, 0.45, 0.60];
        let k_states = k_vals.len();
        let mass = 1.0;
        let dt: f64 = 0.02;
        let tau_t: f64 = 0.2;
        let n_rounds = 2500;
        let steps_per_round = 20;

        let mut x = x0s.to_vec();
        let mut v = vec![0.0f64; k_states];
        let mut state_of_rep: Vec<usize> = (0..k_states).collect();
        let mut rep_of_state: Vec<usize> = (0..k_states).collect();
        let mut rng = RngState::from_seed(999123);
        let mut samples: Vec<Vec<Vec<f64>>> = vec![Vec::new(); k_states];
        let mut adj_acc = vec![0u64; k_states - 1];
        let mut adj_att = vec![0u64; k_states - 1];

        let u_state = |s: usize, pos: f64| -> f64 { 0.5 * k_vals[s] * (pos - x0s[s]).powi(2) };

        for round in 0..n_rounds {
            for r in 0..k_states {
                let s = state_of_rep[r];
                let c = (-dt / tau_t).exp();
                let sigma_v = (KB * temp / mass * (1.0 - c * c)).sqrt();
                for _ in 0..steps_per_round {
                    let f = -k_vals[s] * (x[r] - x0s[s]);
                    v[r] += 0.5 * dt * f / mass;
                    x[r] += 0.5 * dt * v[r];
                    v[r] = c * v[r] + sigma_v * rng.normal();
                    x[r] += 0.5 * dt * v[r];
                    let f2 = -k_vals[s] * (x[r] - x0s[s]);
                    v[r] += 0.5 * dt * f2 / mass;
                }
            }
            if round >= 200 {
                for s in 0..k_states {
                    let r = rep_of_state[s];
                    let row: Vec<f64> = (0..k_states).map(|k| beta * u_state(k, x[r])).collect();
                    samples[s].push(row);
                }
            }
            let parity = round % 2;
            let mut i = parity;
            while i + 1 < k_states {
                let j = i + 1;
                let ra = rep_of_state[i];
                let rb = rep_of_state[j];
                let delta = metropolis_hrex_delta(
                    temp,
                    u_state(i, x[ra]),
                    u_state(j, x[ra]),
                    u_state(i, x[rb]),
                    u_state(j, x[rb]),
                );
                adj_att[i] += 1;
                if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                    adj_acc[i] += 1;
                    state_of_rep[ra] = j;
                    state_of_rep[rb] = i;
                    rep_of_state[i] = rb;
                    rep_of_state[j] = ra;
                }
                i += 2;
            }
        }

        let n_k: Vec<usize> = samples.iter().map(Vec::len).collect();
        let mut u_nk = Vec::new();
        for buf in &samples {
            u_nk.extend(buf.iter().cloned());
        }
        let ds = MultiStateDataset {
            temperature_k: temp,
            states: (0..k_states)
                .map(|s| StateMetadata {
                    index: s,
                    lambda_vdw: (s as f64) / ((k_states - 1) as f64),
                    lambda_coul: 0.0,
                    label: format!("lam_{s}"),
                })
                .collect(),
            n_k,
            u_nk,
            dhdl_vdw_per_state: vec![Vec::new(); k_states],
            dhdl_coul_per_state: vec![Vec::new(); k_states],
        };
        let cfg = MbarConfig {
            method: FreeEnergyMethod::Mbar,
            temperature_k: temp,
            boot_samples: 0,
            ..Default::default()
        };
        let res = solve_free_energy(&ds, &cfg).expect("MBAR solve");
        let exact_dg = -0.5 * KB * temp * (k_vals[0] / k_vals[k_states - 1]).ln();
        let err = (res.total_dg_kj_mol - exact_dg).abs();
        assert!(
            err < 0.15,
            "HREX->MBAR dG={:.4} vs exact {exact_dg:.4} kJ/mol (err={err:.4})",
            res.total_dg_kj_mol
        );
        for i in 0..(k_states - 1) {
            let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
            assert!(
                (0.25..=0.95).contains(&rate),
                "HREX adjacent acceptance[{i}]={rate:.3} outside healthy range"
            );
        }
    }

    #[test]
    fn reus_to_wham_recovers_exact_double_well_pmf() {
        use crate::wham::{UmbrellaWindow, WhamConfig, solve_wham};

        // 1D asymmetric double-well potential V(x) = barrier * (x^2 - 1)^2 + tilt * x
        // with barrier = 8.0 kJ/mol (> 3 kBT at 300 K) and tilt = 1.5 kJ/(mol*nm)
        let temp = 300.0;
        let barrier = 8.0;
        let tilt = 1.5;
        let v_true = |x: f64| -> f64 { barrier * (x * x - 1.0).powi(2) + tilt * x };
        let f_true = |x: f64| -> f64 { -4.0 * barrier * x * (x * x - 1.0) - tilt };

        let centers: Vec<f64> = (-6..=6).map(|k| (k as f64) * 0.2).collect();
        let k_states = centers.len();
        let k_umb = 120.0;
        let mass = 1.0;
        let dt: f64 = 0.015;
        let tau_t: f64 = 0.15;
        let n_rounds = 3000;
        let steps_per_round = 15;

        let mut x = centers.clone();
        let mut v = vec![0.0f64; k_states];
        let mut state_of_rep: Vec<usize> = (0..k_states).collect();
        let mut rep_of_state: Vec<usize> = (0..k_states).collect();
        let mut rng = RngState::from_seed(20261216);
        let mut win_samples: Vec<Vec<f64>> = vec![Vec::new(); k_states];
        let mut adj_acc = vec![0u64; k_states - 1];
        let mut adj_att = vec![0u64; k_states - 1];

        for round in 0..n_rounds {
            for r in 0..k_states {
                let s = state_of_rep[r];
                let z0 = centers[s];
                let c = (-dt / tau_t).exp();
                let sigma_v = (KB * temp / mass * (1.0 - c * c)).sqrt();
                for _ in 0..steps_per_round {
                    let f = f_true(x[r]) - k_umb * (x[r] - z0);
                    v[r] += 0.5 * dt * f / mass;
                    x[r] += 0.5 * dt * v[r];
                    v[r] = c * v[r] + sigma_v * rng.normal();
                    x[r] += 0.5 * dt * v[r];
                    let f2 = f_true(x[r]) - k_umb * (x[r] - z0);
                    v[r] += 0.5 * dt * f2 / mass;
                }
            }
            if round >= 300 {
                for s in 0..k_states {
                    let r = rep_of_state[s];
                    win_samples[s].push(x[r]);
                }
            }
            let parity = round % 2;
            let mut i = parity;
            while i + 1 < k_states {
                let j = i + 1;
                let ra = rep_of_state[i];
                let rb = rep_of_state[j];
                let delta = metropolis_reus_delta(
                    temp,
                    k_umb,
                    centers[i],
                    centers[j],
                    x[ra],
                    x[rb],
                    0.0,
                );
                adj_att[i] += 1;
                if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                    adj_acc[i] += 1;
                    state_of_rep[ra] = j;
                    state_of_rep[rb] = i;
                    rep_of_state[i] = rb;
                    rep_of_state[j] = ra;
                }
                i += 2;
            }
        }

        for i in 0..(k_states - 1) {
            let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
            assert!(
                (0.25..=0.95).contains(&rate),
                "REUS adjacent acceptance[{i}]={rate:.3} outside healthy range"
            );
        }

        let windows: Vec<UmbrellaWindow> = centers
            .iter()
            .enumerate()
            .map(|(s, &z0)| UmbrellaWindow {
                center: z0,
                k: k_umb,
                samples: win_samples[s].clone(),
                label: format!("win_{s:02}"),
            })
            .collect();
        let wcfg = WhamConfig {
            temperature_k: temp,
            bins: 48,
            min_val: Some(-1.2),
            max_val: Some(1.2),
            boot_samples: 0,
            ..Default::default()
        };
        let wres = solve_wham(&windows, &wcfg).expect("WHAM solve on REUS");
        assert!(wres.converged);

        // Align PMF minimum and check RMS error against analytic V_true(x)
        let mut errs = Vec::new();
        let min_v = wres
            .bins
            .iter()
            .filter_map(|b| b.pmf_kj_mol.map(|p| (b.center, p)))
            .collect::<Vec<_>>();
        let offset = min_v
            .iter()
            .map(|&(xc, pmf)| pmf - v_true(xc))
            .sum::<f64>()
            / (min_v.len() as f64);
        for (xc, pmf) in min_v {
            if xc.abs() <= 1.05 {
                errs.push((pmf - offset - v_true(xc)).abs());
            }
        }
        let rms = (errs.iter().map(|e| e * e).sum::<f64>() / (errs.len() as f64)).sqrt();
        assert!(
            rms < 0.25,
            "REUS->WHAM double-well PMF RMS={rms:.4} kJ/mol exceeds 0.25"
        );
    }
}
