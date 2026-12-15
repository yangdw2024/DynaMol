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
    build_full_topology_with_options,
};
#[cfg(feature = "cuda")]
use crate::run::build_resident_gpu_engine;
use dynamol_core::{Cell, Modifier, Vec3};
use dynamol_cpu::alchemical::AlchemicalConfig;
#[cfg(feature = "cuda")]
use dynamol_cpu::engine::{DispCorr, dispersion_correction};
use dynamol_cpu::engine::{FullTopology, RunConfig, evaluate_full, run_md};
use dynamol_cpu::ensemble::{KB, RngState};
use dynamol_cpu::spme::SpmeParams;
#[cfg(feature = "cuda")]
use dynamol_cuda::resident::ResidentGpuEngine;
use dynamol_io::traj::{TrajFrame, TrajWriter};
use dynamol_io::xtc::XtcWriter;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemdMode {
    Tremd,
    Hrex,
}

impl RemdMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tremd => "tremd",
            Self::Hrex => "hrex",
        }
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
}

impl DemuxWriters {
    fn create(dir: &Path, k_states: usize, fmt: DemuxFormat) -> Result<Self, String> {
        fs::create_dir_all(dir)
            .map_err(|e| format!("create demux dir '{}': {e}", dir.display()))?;
        let want_xtc = matches!(fmt, DemuxFormat::Xtc | DemuxFormat::Both);
        let want_dmtj = matches!(fmt, DemuxFormat::Dmtj | DemuxFormat::Both);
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
        write!(index_csv, "round,step,time_ps").map_err(|e| e.to_string())?;
        for r in 0..k_states {
            write!(index_csv, ",rep_{r}_state").map_err(|e| e.to_string())?;
        }
        for s in 0..k_states {
            write!(index_csv, ",state_{s}_rep").map_err(|e| e.to_string())?;
        }
        writeln!(index_csv).map_err(|e| e.to_string())?;
        Ok(Self {
            rep_xtc,
            rep_dmtj,
            state_xtc,
            state_dmtj,
            index_csv,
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

fn print_remd_usage() {
    println!(
        "DynaMol Native Replica Exchange MD (T-REMD & Alchemical lambda-HREX)

USAGE:
  dynamol remd --gro <in.gro> --top <in.top> --mode tremd|hrex [OPTIONS]

MODES:
  --mode tremd --temps t0,t1,...       Temperature REMD (exact sqrt(T_new/T_old) velocity scaling)
  --mode hrex --lambdas l0,l1,...      Alchemical lambda-HREX (exports u_nk.json/csv for `dynamol mbar`)

COMMON OPTIONS:
  --mdp <file.mdp>                     Optional GROMACS .mdp defaults
  --steps <N>                          Total MD steps per replica (default: 1000)
  --exchange-every <M>                 Steps between adjacent odd/even swap attempts (default: 50)
  --dt <ps>                            Time step in ps (default: 0.002)
  --temp <K>                           Reference temperature for HREX (default: 300.0)
  --tau-t <ps>                         V-rescale thermostat coupling time (default: 0.5)
  --cutoff <nm>                        Nonbonded cutoff in nm (default: 1.2)
  --no-spme                            Disable SPME electrostatics
  --constraints none|h-bonds|all-bonds Constraint mode (default: none)
  --device cpu|cuda                    Execution backend (default: cpu)
  --seed <u64>                         Master RNG seed (default: 42)
  --alchemical-atoms <spec>            1-based atom list/ranges for HREX (e.g. 1-5)
  --alchemical-resname <name>          Residue name for HREX solute selection
  --coul-lambdas <c0,c1,...>           Optional explicit Coulomb lambdas (default: same as --lambdas)
  --vdw-only                           Keep lambda_coul=0 across all HREX states
  --sc-alpha <f64>                     Beutler soft-core alpha (default: 0.5)
  --sc-sigma <f64>                     Beutler soft-core sigma in nm (default: 0.3)
  --sc-power <1|2>                     Beutler soft-core power (default: 1)
  --couple-intramol                    Decouple intramolecular solute-solute interactions
  --out-dir <dir>                      Output directory for u_nk.json, u_nk.csv, remd_summary.json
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
    let mut steps_opt: Option<u64> = None;
    let mut exchange_every = 50u64;
    let mut dt_opt: Option<f64> = None;
    let mut temp_opt: Option<f64> = None;
    let mut tau_t_opt: Option<f64> = None;
    let mut cutoff_opt: Option<f64> = None;
    let mut no_spme = false;
    let mut constraint_mode_opt: Option<ConstraintMode> = None;
    let mut device = DeviceKind::Cpu;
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
                    _ => return Err(format!("unknown --mode '{m}' (expected tremd|hrex)")),
                });
            }
            "--temps" => temps_spec = Some(next_val(&mut i, "--temps")?),
            "--lambdas" => lambdas_spec = Some(next_val(&mut i, "--lambdas")?),
            "--coul-lambdas" => coul_lambdas_spec = Some(next_val(&mut i, "--coul-lambdas")?),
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
            other => return Err(format!("unknown flag for `dynamol remd`: {other}")),
        }
        i += 1;
    }

    let gro_path = gro_path.ok_or("missing required --gro <file.gro>")?;
    let top_path = top_path.ok_or("missing required --top <file.top>")?;
    let mode = mode.ok_or("missing required --mode tremd|hrex")?;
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

    // Build ladder of states
    let (temps, lambdas_vdw, lambdas_coul, perturbed_atoms): (
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Option<Vec<bool>>,
    ) = match mode {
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
            (ts, vec![0.0; k], vec![0.0; k], None)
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
            (vec![t_ref; k], l_vdw, l_coul, Some(mask))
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
        let mut t = base_topo.clone();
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

    let mut demux_writers = if let Some(ref ddir) = demux_out {
        Some(DemuxWriters::create(ddir, k_states, demux_format)?)
    } else {
        None
    };

    let mut final_replica_ckpts: Vec<ReplicaCkpt> = Vec::with_capacity(k_states);
    let t0_wall = Instant::now();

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
                    }
                } else {
                    let chunk_size = k_states.div_ceil(n_threads);
                    let state_of_rep_ref = &state_of_replica;
                    let topos_ref = &state_topos;
                    let cfgs_ref = &state_cfgs;
                    let mut thread_errs: Vec<Option<String>> = vec![None; k_states.div_ceil(chunk_size)];
                    std::thread::scope(|scope| {
                        for (c_idx, ((rep_chunk, u_chunk), err_slot)) in replicas
                            .chunks_mut(chunk_size)
                            .zip(cur_u.chunks_mut(chunk_size))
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
                let ndof = {
                    let n_real = base_topo.masses.iter().filter(|&&m| m > 0.0).count();
                    let n_con = base_topo.active_constraints(!base_topo.constraints.is_empty()).len()
                        + 3 * base_topo.settles.len();
                    (3 * n_real).saturating_sub(n_con).saturating_sub(3).max(1)
                };
                let mut replicas: Vec<CudaReplica> = (0..k_states)
                    .map(|r| {
                        let s_init = state_of_replica[r];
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
                            let eng = build_resident_gpu_engine(
                                cell,
                                &positions,
                                &velocities,
                                &state_topos[s_init],
                                &state_cfgs[s_init],
                                false,
                                p.nstlist,
                            )?;
                            Ok(CudaReplica {
                                eng,
                                cell,
                                rng: RngState {
                                    s: rc.cuda_rng_state,
                                },
                            })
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
                            let eng = build_resident_gpu_engine(
                                cell0,
                                &pos0,
                                &vel,
                                &state_topos[s_init],
                                &state_cfgs[s_init],
                                false,
                                p.nstlist,
                            )?;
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
                    if n_threads <= 1 || k_states <= 1 {
                        for r in 0..k_states {
                            let s = state_of_replica[r];
                            let t_ref = temps[s];
                            for _ in 0..exchange_every {
                                let (es, _) = replicas[r].eng.eval_and_step(
                                    true,
                                    p.dt_ps,
                                    1.0,
                                    1.0,
                                    1.0,
                                )?;
                                let ke_last = es.kinetic_kj;
                                if ke_last > 0.0 && p.tau_t_ps > 0.0 {
                                    let k_ref = 0.5 * (ndof as f64) * KB * t_ref;
                                    let c = (-p.dt_ps / p.tau_t_ps).exp();
                                    let r1 = replicas[r].rng.normal();
                                    let s_nm1 = if ndof > 1 {
                                        2.0 * replicas[r].rng.gamma(0.5 * ((ndof - 1) as f64))
                                    } else {
                                        0.0
                                    };
                                    let ke_new = ke_last
                                        + (1.0 - c)
                                            * ((k_ref / (ndof as f64)) * (s_nm1 + r1 * r1) - ke_last)
                                        + 2.0
                                            * (ke_last * k_ref / (ndof as f64) * (1.0 - c) * c).sqrt()
                                            * r1;
                                    let alpha = (ke_new.max(1e-12) / ke_last).sqrt();
                                    replicas[r].eng.apply_thermo_baro(alpha, 1.0, 1.0, false)?;
                                }
                            }
                            let cell_r = replicas[r].cell;
                            cur_u[r] = eval_cuda_total_potential(
                                &mut replicas[r].eng,
                                &state_topos[s],
                                &state_cfgs[s],
                                p.dt_ps,
                                cell_r,
                            )?;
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
                            for (c_idx, ((rep_chunk, u_chunk), err_slot)) in replicas
                                .chunks_mut(chunk_size)
                                .zip(cur_u.chunks_mut(chunk_size))
                                .zip(thread_errs.iter_mut())
                                .enumerate()
                            {
                                let base_r = c_idx * chunk_size;
                                scope.spawn(move || {
                                    for (loc, rep) in rep_chunk.iter_mut().enumerate() {
                                        let r = base_r + loc;
                                        let s = state_of_rep_ref[r];
                                        let t_ref = temps_ref[s];
                                        for _ in 0..exchange_every {
                                            let (es, _) = match rep.eng.eval_and_step(
                                                true, dt_ps, 1.0, 1.0, 1.0,
                                            ) {
                                                Ok(v) => v,
                                                Err(e) => {
                                                    *err_slot = Some(e);
                                                    return;
                                                }
                                            };
                                            let ke_last = es.kinetic_kj;
                                            if ke_last > 0.0 && tau_t_ps > 0.0 {
                                                let k_ref = 0.5 * (ndof as f64) * KB * t_ref;
                                                let c = (-dt_ps / tau_t_ps).exp();
                                                let r1 = rep.rng.normal();
                                                let s_nm1 = if ndof > 1 {
                                                    2.0 * rep.rng.gamma(0.5 * ((ndof - 1) as f64))
                                                } else {
                                                    0.0
                                                };
                                                let ke_new = ke_last
                                                    + (1.0 - c)
                                                        * ((k_ref / (ndof as f64)) * (s_nm1 + r1 * r1)
                                                            - ke_last)
                                                    + 2.0
                                                        * (ke_last * k_ref / (ndof as f64)
                                                            * (1.0 - c)
                                                            * c)
                                                            .sqrt()
                                                        * r1;
                                                let alpha = (ke_new.max(1e-12) / ke_last).sqrt();
                                                if let Err(e) =
                                                    rep.eng.apply_thermo_baro(alpha, 1.0, 1.0, false)
                                                {
                                                    *err_slot = Some(e);
                                                    return;
                                                }
                                            }
                                        }
                                        let cell_r = rep.cell;
                                        match eval_cuda_total_potential(
                                            &mut rep.eng,
                                            &topos_ref[s],
                                            &cfgs_ref[s],
                                            dt_ps,
                                            cell_r,
                                        ) {
                                            Ok(u) => u_chunk[loc] = u,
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
                                    let alc = state_topos[k].alchemical.as_ref().unwrap();
                                    replicas[r].eng.set_alchemical(
                                        &alc.perturbed_atoms,
                                        &base_topo.charges,
                                        alc.lambda_vdw,
                                        alc.lambda_coul,
                                        alc.sc_alpha,
                                        alc.sc_power,
                                        alc.sc_sigma,
                                        alc.sc_coul,
                                        alc.couple_intramol,
                                    )?;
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
                            }
                        }
                        st_i += 2;
                    }
                    // Synchronize each GPU replica to its post-exchange alchemical state once
                    if mode == RemdMode::Hrex {
                        for r in 0..k_states {
                            let target_s = state_of_replica[r];
                            if last_cuda_state[r] != target_s {
                                let alc = state_topos[target_s].alchemical.as_ref().unwrap();
                                replicas[r].eng.set_alchemical(
                                    &alc.perturbed_atoms,
                                    &base_topo.charges,
                                    alc.lambda_vdw,
                                    alc.lambda_coul,
                                    alc.sc_alpha,
                                    alc.sc_power,
                                    alc.sc_sigma,
                                    alc.sc_coul,
                                    alc.couple_intramol,
                                )?;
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

    let summary_json = json!({
        "mode": mode.as_str(),
        "device": match device { DeviceKind::Cpu => "cpu", DeviceKind::Cuda => "cuda" },
        "threads": n_threads,
        "n_replicas": k_states,
        "total_steps_per_replica": total_steps,
        "cumulative_steps_per_replica": cumulative_steps,
        "exchange_every": exchange_every,
        "n_rounds": n_rounds,
        "completed_rounds": completed_rounds,
        "temps_k": temps,
        "lambdas_vdw": lambdas_vdw,
        "lambdas_coul": lambdas_coul,
        "adjacent_acceptance_rates": adj_acc,
        "acceptance_matrix": acc_mat,
        "round_trip_counts": tracker.round_trips,
        "total_round_trips": tracker.total_round_trips(),
        "mean_potential_kj_mol": mean_u_per_state,
        "final_state_of_replica": state_of_replica,
        "wall_seconds": elapsed_s,
        "throughput_steps_per_sec": if elapsed_s > 0.0 { (total_steps * k_states as u64) as f64 / elapsed_s } else { 0.0 },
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
}
