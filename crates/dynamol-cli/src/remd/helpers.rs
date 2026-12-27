#![allow(clippy::too_many_arguments)]
use super::*;

/// Exact REST2 Hamiltonian scaling (Wang, Friesner, Berne 2011):
/// - Solute-solute bonded (bonds, angles, UB, dihedrals, RB, impropers) & 1-4 LJ: scaled by `lambda = T_0 / T_m`
/// - Solute-solvent 1-4 LJ: scaled by `sqrt(lambda)`
/// - Solute partial charges: scaled by `sqrt(lambda)` (yields `lambda` for S-S, `sqrt(lambda)` for S-W, `1` for W-W)
/// - Solute atom types duplicated with `epsilon *= lambda` (geometric/LB combining gives `lambda` for S-S, `sqrt(lambda)` for S-W)
pub(super) fn scale_topology_rest2(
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
pub(super) struct Rest2GpuPayload {
    pub(super) charges: Vec<f64>,
    pub(super) pair_c6: Vec<f64>,
    pub(super) pair_c12: Vec<f64>,
    pub(super) bonds: Vec<BondGpu>,
    pub(super) angles: Vec<AngleGpu>,
    pub(super) ub_angles: Vec<UbAngleGpu>,
    pub(super) dihs: Vec<DihedralGpu>,
    pub(super) rb_dihs: Vec<RbDihedralGpu>,
    pub(super) harm_imps: Vec<HarmonicImproperGpu>,
    pub(super) pairs_14: Vec<Pair14Gpu>,}

#[cfg(feature = "cuda")]
pub(super) fn build_cuda_rest2_payload(topo: &FullTopology) -> Rest2GpuPayload {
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
pub(super) enum DeviceKind {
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
pub(super) fn umbrella_potential_1d(k_umb: f64, z0: f64, z: f64, lz: f64) -> f64 {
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
    pub(super) k_states: usize,
    /// `0` = unvisited extreme, `1` = started at 0 (waiting for K-1),
    /// `2` = started at K-1 (waiting for 0), `3` = 0 -> K-1 (waiting for 0),
    /// `4` = K-1 -> 0 (waiting for K-1).
    pub(super) phase: Vec<u8>,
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

pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ReplicaCkpt {
    pub(super) cell_bits: [u64; 6],
    pub(super) pos_bits: Vec<[u64; 3]>,
    pub(super) vel_bits: Vec<[u64; 3]>,
    pub(super) rng_seed: u64,
    pub(super) cuda_rng_state: [u64; 4],}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ReusSample {
    pub(super) step: u64,
    pub(super) time_ps: f64,
    pub(super) z_com_nm: f64,
    pub(super) z0_nm: f64,
    pub(super) u_umbrella_kj: f64,
    pub(super) force_z_kj_mol_nm: f64,}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RemdCheckpointPayload {
    pub(super) mode: String,
    pub(super) k_states: usize,
    pub(super) exchange_every: u64,
    pub(super) completed_rounds: u64,
    pub(super) state_of_replica: Vec<usize>,
    pub(super) replica_of_state: Vec<usize>,
    pub(super) attempts: Vec<Vec<u64>>,
    pub(super) accepts: Vec<Vec<u64>>,
    pub(super) tracker_phase: Vec<u8>,
    pub(super) tracker_round_trips: Vec<u64>,
    pub(super) exchange_rng_state: [u64; 4],
    pub(super) state_u_sum_bits: Vec<u64>,
    pub(super) state_u_cnt: Vec<u64>,
    pub(super) state_u_nk_bits: Vec<Vec<Vec<u64>>>,
    #[serde(default)]
    pub(super) reus_samples: Vec<Vec<ReusSample>>,
    pub(super) replicas: Vec<ReplicaCkpt>,}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct RemdCheckpointEnvelope {
    pub(super) magic: String,
    pub(super) checksum_fnv64: u64,
    pub(super) payload_json: String,}

pub(super) fn write_remd_checkpoint(path: &Path, payload: &RemdCheckpointPayload) -> Result<(), String> {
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

pub(super) fn read_remd_checkpoint(path: &Path) -> Result<RemdCheckpointPayload, String> {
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
pub(super) enum DemuxFormat {
    Xtc,
    Dmtj,
    Both,
}

pub(super) struct DemuxWriters {
    pub(super) rep_xtc: Vec<Option<XtcWriter>>,
    pub(super) rep_dmtj: Vec<Option<TrajWriter>>,
    pub(super) state_xtc: Vec<Option<XtcWriter>>,
    pub(super) state_dmtj: Vec<Option<TrajWriter>>,
    pub(super) index_csv: BufWriter<File>,
    pub(super) mode_label: &'static str,}

impl DemuxWriters {
    pub(super) fn expected_csv_header(k_states: usize) -> String {
        let mut h = String::from("round,step,time_ps");
        for r in 0..k_states {
            h.push_str(&format!(",rep_{r}_state"));
        }
        for s in 0..k_states {
            h.push_str(&format!(",state_{s}_rep"));
        }
        h
    }

    pub(super) fn open_for_run(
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
    pub(super) fn write_round(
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

    pub(super) fn flush(&mut self) -> Result<(), String> {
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

pub(super) fn parse_f64_list(spec: &str, flag: &str) -> Result<Vec<f64>, String> {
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

pub(super) fn parse_1based_atom_list(spec: &str, n_atoms: usize) -> Result<Vec<usize>, String> {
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

pub(super) fn generate_mb_velocities(masses: &[f64], temp_k: f64, rng: &mut RngState) -> Vec<Vec3> {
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

pub(super) fn eval_cpu_total_potential(
    cell: Cell,
    positions: &[Vec3],
    topo: &FullTopology,
    cfg: &RunConfig,
) -> Result<f64, String> {
    let res = evaluate_full(cell, positions, topo, cfg)?;
    Ok(res.energies.total_potential())
}

#[cfg(feature = "cuda")]
pub(super) fn eval_cuda_total_potential(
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
pub(super) fn vrescale_alpha(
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
pub(super) fn propagate_cuda_replica(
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

pub(super) fn print_remd_usage() {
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

pub(super) struct CpuReplica {
    pub(super) cell: Cell,
    pub(super) positions: Vec<Vec3>,
    pub(super) velocities: Vec<Vec3>,
    pub(super) rng_seed: u64,}

#[cfg(feature = "cuda")]
pub(super) struct CudaReplica {
    pub(super) eng: ResidentGpuEngine,
    pub(super) cell: Cell,
    pub(super) rng: RngState,}

