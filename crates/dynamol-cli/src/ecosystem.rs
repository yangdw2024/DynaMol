//! OPV 8-Repository Ecosystem Contracts for DynaMol (`v1.17.0+`):
//! - Contract 2: `dynamol.run_bundle.v1` universal loader, zero-drive-path `#include` validator,
//!   `molforge.provenance.v1` SHA-256 chain verifier, and `inspect-bundle` / `run-bundle` CLI drivers.
//! - Live incremental `telemetry.jsonl` writer (`dynamol.telemetry.v1`, 1:1 aligned with `GROMACS-Studio v0.4.0`).
//! - GROMACS-compatible `.xvg` thermodynamic curve exporter (`--xvg-out <dir>`).
//! - Contract 3B: `molnova.scene.v1` 600 DPI orthographic Journal Glossy CPK + Tachyon AO scene generator.

use dynamol_cpu::engine::StepRecord;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub const RUN_BUNDLE_SCHEMA: &str = "dynamol.run_bundle.v1";
pub const TELEMETRY_SCHEMA: &str = "dynamol.telemetry.v1";
pub const MOLNOVA_SCENE_SCHEMA: &str = "molnova.scene.v1";
pub const ECOFIG_STYLE_SCHEMA: &str = "ecofig.style.v1";

/// Conversion factor from `(amu / nm^3)` to `(kg / m^3)`.
const AMU_PER_NM3_TO_KG_M3: f64 = 1.660_539_066_60;

/// Validate that a path inside a `dynamol.run_bundle.v1` manifest is strictly relative,
/// contains no Windows drive prefix (`C:`), no root slash, and no `..` parent traversal.
pub fn validate_bundle_rel_path(raw: &str, field_name: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{field_name} cannot be empty in dynamol.run_bundle.v1"));
    }
    if trimmed.starts_with('-') {
        return Err(format!(
            "{field_name} must not start with '-': '{trimmed}'"
        ));
    }
    if trimmed.contains(':') || trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Err(format!(
            "{field_name} violates dynamol.run_bundle.v1 zero-drive-path contract (absolute/drive path '{trimmed}')"
        ));
    }
    let normalized = trimmed.replace('\\', "/");
    let p = Path::new(&normalized);
    if p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(format!(
            "{field_name} contains disallowed parent traversal or root prefix: '{trimmed}'"
        ));
    }
    Ok(normalized)
}

/// Audit all `#include "..."` / `#include <...>` directives in a `.top` file, enforcing
/// strictly relative portable paths without drive letters or `..` segments.
pub fn validate_portable_topology_includes(top_text: &str) -> Result<Vec<String>, String> {
    let mut includes = Vec::new();
    for (idx, line) in top_text.lines().enumerate() {
        let code = line.split_once(';').map_or(line, |(head, _)| head).trim();
        if !code.starts_with("#include") {
            continue;
        }
        let rest = code.trim_start_matches("#include").trim();
        let target = if let Some(s) = rest.strip_prefix('"') {
            s.split('"').next().unwrap_or("")
        } else if let Some(s) = rest.strip_prefix('<') {
            s.split('>').next().unwrap_or("")
        } else {
            ""
        };
        if target.is_empty() {
            return Err(format!(
                "system.top line {}: malformed #include directive",
                idx + 1
            ));
        }
        let clean = validate_bundle_rel_path(
            target,
            &format!("system.top line {} #include", idx + 1),
        )?;
        includes.push(clean);
    }
    Ok(includes)
}

pub fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BundleSha256Chain {
    #[serde(default)]
    pub smiles_or_2d_sha256: Option<String>,
    #[serde(default)]
    pub conformer_3d_xyz_sha256: Option<String>,
    #[serde(default)]
    pub forcefield_itp_sha256: Option<String>,
    #[serde(default)]
    pub mdp_sha256: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct RawBundleOutputs {
    #[serde(default)]
    telemetry_jsonl: Option<String>,
    #[serde(default)]
    trajectory: Option<String>,
    #[serde(default)]
    trajectory_out: Option<String>,
    #[serde(default)]
    molnova_scene: Option<String>,
}

/// Dual-flavor deserializer accepting `MolForge v0.12+`, `GROMACS-Studio v0.4+`,
/// and superset `bundle.json` payloads under `schema = "dynamol.run_bundle.v1"`.
#[derive(Debug, Clone, Deserialize)]
struct RawRunBundleManifest {
    schema: String,
    #[serde(default = "default_engine_name")]
    engine: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    molecule_name: Option<String>,
    #[serde(default)]
    structure_gro: Option<String>,
    #[serde(default)]
    structure: Option<String>,
    #[serde(default)]
    topology_top: Option<String>,
    #[serde(default)]
    topology: Option<String>,
    #[serde(default)]
    itp_entry: Option<String>,
    #[serde(default)]
    itp: Option<String>,
    #[serde(default)]
    itp_dir: Option<String>,
    #[serde(default)]
    mdp_file: Option<String>,
    #[serde(default)]
    mdp: Option<String>,
    #[serde(default)]
    workflow_file: Option<String>,
    #[serde(default)]
    workflow: Option<String>,
    #[serde(default)]
    provenance: Option<String>,
    #[serde(default)]
    telemetry_jsonl: Option<String>,
    #[serde(default)]
    trajectory_out: Option<String>,
    #[serde(default)]
    trajectory: Option<String>,
    #[serde(default)]
    molnova_scene: Option<String>,
    #[serde(default)]
    outputs: Option<RawBundleOutputs>,
    #[serde(default)]
    sha256_chain: Option<BundleSha256Chain>,
}

fn default_engine_name() -> String {
    "dynamol".to_string()
}

#[derive(Debug, Clone, Serialize)]
pub struct NormalizedRunBundle {
    pub schema: String,
    pub producer_flavor: String,
    pub engine: String,
    pub title: String,
    pub bundle_dir: PathBuf,
    pub structure_rel: String,
    pub topology_rel: String,
    pub itp_rel: Option<String>,
    pub mdp_rel: String,
    pub workflow_rel: Option<String>,
    pub provenance_rel: Option<String>,
    pub telemetry_jsonl_rel: String,
    pub trajectory_out_rel: String,
    pub molnova_scene_rel: String,
    pub included_itps: Vec<String>,
    pub sha256_present: bool,
    pub sha256_verified: bool,
    pub verified_hashes: Vec<(String, String)>,
}

pub fn load_and_verify_bundle(
    bundle_dir_or_json: &Path,
    verify_sha256: bool,
) -> Result<NormalizedRunBundle, String> {
    let (bundle_dir, bundle_json_path) = if bundle_dir_or_json.is_file() {
        let parent = bundle_dir_or_json
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        (parent.to_path_buf(), bundle_dir_or_json.to_path_buf())
    } else {
        (
            bundle_dir_or_json.to_path_buf(),
            bundle_dir_or_json.join("bundle.json"),
        )
    };

    if !bundle_json_path.is_file() {
        return Err(format!(
            "missing bundle.json in '{}' (expected dynamol.run_bundle.v1 directory)",
            bundle_dir.display()
        ));
    }

    let raw_text = fs::read_to_string(&bundle_json_path)
        .map_err(|e| format!("read {}: {e}", bundle_json_path.display()))?;
    let raw_val: Value = serde_json::from_str(&raw_text)
        .map_err(|e| format!("parse {}: {e}", bundle_json_path.display()))?;
    let producer_flavor = if raw_val.get("outputs").is_some() || raw_val.get("molecule_name").is_some()
    {
        "molforge".to_string()
    } else if raw_val.get("structure_gro").is_some() {
        "gromacs-studio".to_string()
    } else {
        "generic".to_string()
    };

    let parsed: RawRunBundleManifest = serde_json::from_value(raw_val)
        .map_err(|e| format!("decode {}: {e}", bundle_json_path.display()))?;
    if parsed.schema.trim() != RUN_BUNDLE_SCHEMA {
        return Err(format!(
            "unsupported bundle schema '{}' in {} (expected '{}')",
            parsed.schema,
            bundle_json_path.display(),
            RUN_BUNDLE_SCHEMA
        ));
    }

    let structure_rel = validate_bundle_rel_path(
        parsed
            .structure_gro
            .as_deref()
            .or(parsed.structure.as_deref())
            .unwrap_or("frame.gro"),
        "structure_gro",
    )?;
    let topology_rel = validate_bundle_rel_path(
        parsed
            .topology_top
            .as_deref()
            .or(parsed.topology.as_deref())
            .unwrap_or("system.top"),
        "topology_top",
    )?;
    let mdp_rel = validate_bundle_rel_path(
        parsed
            .mdp_file
            .as_deref()
            .or(parsed.mdp.as_deref())
            .unwrap_or("md.mdp"),
        "mdp_file",
    )?;
    let itp_rel = match parsed
        .itp_entry
        .as_deref()
        .or(parsed.itp.as_deref())
        .or(parsed.itp_dir.as_deref())
        .filter(|s| !s.trim().is_empty())
    {
        Some(p) => Some(validate_bundle_rel_path(p, "itp")?),
        None => None,
    };
    let workflow_rel = match parsed
        .workflow_file
        .as_deref()
        .or(parsed.workflow.as_deref())
        .filter(|s| !s.trim().is_empty())
    {
        Some(w) => Some(validate_bundle_rel_path(w, "workflow")?),
        None => {
            if bundle_dir.join("workflow.json").is_file() {
                Some("workflow.json".to_string())
            } else {
                None
            }
        }
    };
    let provenance_rel = match parsed
        .provenance
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        Some(pr) => Some(validate_bundle_rel_path(pr, "provenance")?),
        None => {
            if bundle_dir.join("provenance.json").is_file() {
                Some("provenance.json".to_string())
            } else {
                None
            }
        }
    };

    let out_obj = parsed.outputs.unwrap_or_default();
    let telemetry_jsonl_rel = validate_bundle_rel_path(
        parsed
            .telemetry_jsonl
            .as_deref()
            .or(out_obj.telemetry_jsonl.as_deref())
            .unwrap_or("outputs/telemetry.jsonl"),
        "telemetry_jsonl",
    )?;
    let trajectory_out_rel = validate_bundle_rel_path(
        parsed
            .trajectory_out
            .as_deref()
            .or(parsed.trajectory.as_deref())
            .or(out_obj.trajectory.as_deref())
            .or(out_obj.trajectory_out.as_deref())
            .unwrap_or("outputs/traj.dmtj"),
        "trajectory_out",
    )?;
    let molnova_scene_rel = validate_bundle_rel_path(
        parsed
            .molnova_scene
            .as_deref()
            .or(out_obj.molnova_scene.as_deref())
            .unwrap_or("outputs/molnova_scene.json"),
        "molnova_scene",
    )?;

    for (label, rel) in [
        ("structure", &structure_rel),
        ("topology", &topology_rel),
        ("mdp", &mdp_rel),
    ] {
        let full = bundle_dir.join(rel);
        if !full.is_file() {
            return Err(format!(
                "bundle required {label} file not found: {}",
                full.display()
            ));
        }
    }

    let top_text = fs::read_to_string(bundle_dir.join(&topology_rel))
        .map_err(|e| format!("read {}: {e}", bundle_dir.join(&topology_rel).display()))?;
    let included_itps = validate_portable_topology_includes(&top_text)?;
    for inc in &included_itps {
        let inc_path = bundle_dir.join(inc);
        if !inc_path.is_file() {
            return Err(format!(
                "topology #include '{}' not found at {}",
                inc,
                inc_path.display()
            ));
        }
    }

    // Extract SHA-256 chain from bundle.json or provenance.json (`molforge.provenance.v1`)
    let mut chain_opt = parsed.sha256_chain;
    if chain_opt.is_none()
        && let Some(ref prov_rel) = provenance_rel
    {
        let prov_path = bundle_dir.join(prov_rel);
        if prov_path.is_file() {
            let prov_raw = fs::read_to_string(&prov_path)
                .map_err(|e| format!("read {}: {e}", prov_path.display()))?;
            if let Ok(prov_val) = serde_json::from_str::<Value>(&prov_raw)
                && let Some(sc) = prov_val
                    .get("parameters")
                    .and_then(|p| p.get("sha256_chain"))
                    .or_else(|| prov_val.get("sha256_chain"))
                && let Ok(parsed_sc) = serde_json::from_value::<BundleSha256Chain>(sc.clone())
            {
                chain_opt = Some(parsed_sc);
            }
        }
    }

    let mut sha256_present = false;
    let mut sha256_verified = false;
    let mut verified_hashes = Vec::new();
    if let Some(chain) = chain_opt {
        if let Some(exp_mdp) = chain
            .mdp_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            sha256_present = true;
            let actual_mdp = sha256_file_hex(&bundle_dir.join(&mdp_rel))?;
            if verify_sha256 && !actual_mdp.eq_ignore_ascii_case(exp_mdp) {
                return Err(format!(
                    "provenance SHA-256 mismatch on '{}': expected {exp_mdp}, got {actual_mdp}",
                    mdp_rel
                ));
            }
            verified_hashes.push((mdp_rel.clone(), actual_mdp));
        }
        if let Some(exp_itp) = chain
            .forcefield_itp_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            sha256_present = true;
            let candidate_itp: Option<String> = itp_rel
                .as_ref()
                .filter(|r| bundle_dir.join(r).is_file())
                .cloned()
                .or_else(|| {
                    if included_itps.len() == 1 {
                        Some(included_itps[0].clone())
                    } else {
                        None
                    }
                });
            if let Some(itp_file_rel) = candidate_itp {
                let actual_itp = sha256_file_hex(&bundle_dir.join(&itp_file_rel))?;
                if verify_sha256 && !actual_itp.eq_ignore_ascii_case(exp_itp) {
                    return Err(format!(
                        "provenance SHA-256 mismatch on '{}': expected {exp_itp}, got {actual_itp}",
                        itp_file_rel
                    ));
                }
                verified_hashes.push((itp_file_rel, actual_itp));
            }
        }
        if sha256_present && verify_sha256 {
            sha256_verified = true;
        }
    }

    let title = parsed
        .title
        .as_deref()
        .or(parsed.molecule_name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("OPV MD Run Bundle")
        .to_string();

    Ok(NormalizedRunBundle {
        schema: RUN_BUNDLE_SCHEMA.to_string(),
        producer_flavor,
        engine: parsed.engine.trim().to_ascii_lowercase(),
        title,
        bundle_dir,
        structure_rel,
        topology_rel,
        itp_rel,
        mdp_rel,
        workflow_rel,
        provenance_rel,
        telemetry_jsonl_rel,
        trajectory_out_rel,
        molnova_scene_rel,
        included_itps,
        sha256_present,
        sha256_verified,
        verified_hashes,
    })
}

// ── Live Incremental `telemetry.jsonl` Streamer (`dynamol.telemetry.v1`) ─────

pub struct TelemetryJsonlWriter {
    writer: BufWriter<File>,
    stage: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct TelemetryFrame<'a> {
    pub stage_override: Option<&'a str>,
    pub step: u64,
    pub time_ps: f64,
    pub pot_kj: f64,
    pub kin_kj: Option<f64>,
    pub tot_kj: Option<f64>,
    pub temp_k: Option<f64>,
    pub pressure_bar: Option<f64>,
    pub box_diag_nm: [f64; 3],
    pub total_mass_amu: f64,
    pub atoms: usize,
    pub ns_per_day: Option<f64>,
    pub vram_mib: Option<f64>,
    pub evap_count: Option<u64>,
    pub fmax_kj_mol_nm: Option<f64>,
    pub finished: bool,
    pub converged: Option<bool>,
}

impl TelemetryJsonlWriter {
    pub fn open(path: &Path, append: bool, stage: Option<String>) -> Result<Self, String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create telemetry dir {}: {e}", parent.display()))?;
        }
        let file = if append {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| format!("open telemetry {}: {e}", path.display()))?
        } else {
            File::create(path).map_err(|e| format!("create telemetry {}: {e}", path.display()))?
        };
        Ok(Self {
            writer: BufWriter::new(file),
            stage,
        })
    }

    pub fn emit(&mut self, fr: TelemetryFrame<'_>) -> Result<(), String> {
        let vol = (fr.box_diag_nm[0] * fr.box_diag_nm[1] * fr.box_diag_nm[2]).max(0.0);
        let density_kg_m3 = if vol > 1e-12 && fr.total_mass_amu > 0.0 {
            Some((fr.total_mass_amu / vol) * AMU_PER_NM3_TO_KG_M3)
        } else {
            None
        };
        let mut obj = serde_json::Map::with_capacity(20);
        obj.insert("schema".into(), json!(TELEMETRY_SCHEMA));
        obj.insert("engine".into(), json!("dynamol"));
        if let Some(st) = fr.stage_override.or(self.stage.as_deref()) {
            obj.insert("stage".into(), json!(st));
        }
        obj.insert("step".into(), json!(fr.step));
        obj.insert("time_ps".into(), json!(fr.time_ps));
        obj.insert("pot_kj".into(), json!(fr.pot_kj));
        if let Some(k) = fr.kin_kj {
            obj.insert("kin_kj".into(), json!(k));
        }
        if let Some(t) = fr.tot_kj {
            obj.insert("tot_kj".into(), json!(t));
        }
        if let Some(tk) = fr.temp_k {
            obj.insert("temp_k".into(), json!(tk));
        }
        if let Some(p) = fr.pressure_bar {
            obj.insert("pressure_bar".into(), json!(p));
        }
        if vol > 0.0 {
            obj.insert("volume_nm3".into(), json!(vol));
            obj.insert("box_nm".into(), json!(fr.box_diag_nm));
        }
        if let Some(d) = density_kg_m3 {
            obj.insert("density_kg_m3".into(), json!(d));
        }
        obj.insert("atoms".into(), json!(fr.atoms));
        if let Some(nsd) = fr.ns_per_day {
            obj.insert("ns_per_day".into(), json!(nsd));
        }
        if let Some(vm) = fr.vram_mib {
            obj.insert("vram_mib".into(), json!(vm));
        }
        if let Some(ev) = fr.evap_count {
            obj.insert("evap_count".into(), json!(ev));
        }
        if let Some(fm) = fr.fmax_kj_mol_nm {
            obj.insert("fmax".into(), json!(fm));
        }
        obj.insert("finished".into(), json!(fr.finished));
        if let Some(c) = fr.converged {
            obj.insert("converged".into(), json!(c));
        }
        let line = serde_json::to_string(&Value::Object(obj)).map_err(|e| e.to_string())?;
        writeln!(self.writer, "{line}").map_err(|e| format!("write telemetry.jsonl: {e}"))?;
        self.writer
            .flush()
            .map_err(|e| format!("flush telemetry.jsonl: {e}"))?;
        Ok(())
    }
}

// ── GROMACS-Compatible `.xvg` Thermodynamic Curve Exporter (`--xvg-out`) ─────

fn write_single_xvg(
    path: &Path,
    title: &str,
    ylabel: &str,
    legend: &str,
    points: &[(f64, f64)],
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "# Generated by DynaMol {} (ecofig.style.v1 / GROMACS .xvg compatible)", env!("CARGO_PKG_VERSION"))
        .map_err(|e| e.to_string())?;
    writeln!(w, "@    title \"{title}\"").map_err(|e| e.to_string())?;
    writeln!(w, "@    xaxis  label \"Time (ps)\"").map_err(|e| e.to_string())?;
    writeln!(w, "@    yaxis  label \"{ylabel}\"").map_err(|e| e.to_string())?;
    writeln!(w, "@TYPE xy").map_err(|e| e.to_string())?;
    writeln!(w, "@    s0 legend \"{legend}\"").map_err(|e| e.to_string())?;
    for &(t, y) in points {
        writeln!(w, "{t:12.6}  {y:16.6}").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn write_xvg_suite(
    out_dir: &Path,
    records: &[StepRecord],
    total_mass_amu: f64,
) -> Result<Vec<String>, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create xvg dir {}: {e}", out_dir.display()))?;

    let mut pot = Vec::with_capacity(records.len());
    let mut kin = Vec::with_capacity(records.len());
    let mut tot = Vec::with_capacity(records.len());
    let mut temp = Vec::with_capacity(records.len());
    let mut press = Vec::with_capacity(records.len());
    let mut vol = Vec::with_capacity(records.len());
    let mut dens = Vec::with_capacity(records.len());

    for r in records {
        let v = (r.box_diag[0] * r.box_diag[1] * r.box_diag[2]).max(0.0);
        pot.push((r.time_ps, r.potential_kj));
        kin.push((r.time_ps, r.kinetic_kj));
        tot.push((r.time_ps, r.total_kj));
        temp.push((r.time_ps, r.temperature_k));
        press.push((r.time_ps, r.pressure_bar));
        vol.push((r.time_ps, v));
        if v > 1e-12 && total_mass_amu > 0.0 {
            dens.push((r.time_ps, (total_mass_amu / v) * AMU_PER_NM3_TO_KG_M3));
        }
    }

    type XvgSpec<'a> = (&'a str, &'a str, &'a str, &'a str, &'a [(f64, f64)]);
    let specs: [XvgSpec<'_>; 7] = [
        ("potential.xvg", "Potential Energy", "Energy (kJ/mol)", "Potential", &pot),
        ("kinetic.xvg", "Kinetic Energy", "Energy (kJ/mol)", "Kinetic En.", &kin),
        ("total_energy.xvg", "Total Energy", "Energy (kJ/mol)", "Total Energy", &tot),
        ("temperature.xvg", "Temperature", "Temperature (K)", "Temperature", &temp),
        ("pressure.xvg", "Pressure", "Pressure (bar)", "Pressure", &press),
        ("volume.xvg", "Box Volume", "Volume (nm^3)", "Volume", &vol),
        ("density.xvg", "Mass Density", "Density (kg/m^3)", "Density", &dens),
    ];

    let mut written = Vec::new();
    for (fname, title, ylabel, legend, pts) in specs {
        if pts.is_empty() {
            continue;
        }
        let fpath = out_dir.join(fname);
        write_single_xvg(&fpath, title, ylabel, legend, pts)?;
        written.push(fpath.display().to_string());
    }

    // Also write combined multi-series energy_summary.xvg for 1-click multi-curve overlay
    if !records.is_empty() {
        let sum_path = out_dir.join("energy_summary.xvg");
        let f = File::create(&sum_path).map_err(|e| format!("create {}: {e}", sum_path.display()))?;
        let mut w = BufWriter::new(f);
        writeln!(w, "# DynaMol {} Multi-Series Thermodynamic Summary", env!("CARGO_PKG_VERSION"))
            .map_err(|e| e.to_string())?;
        writeln!(w, "@    title \"Thermodynamic Summary\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    xaxis  label \"Time (ps)\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    yaxis  label \"Value\"").map_err(|e| e.to_string())?;
        writeln!(w, "@TYPE xy").map_err(|e| e.to_string())?;
        writeln!(w, "@    s0 legend \"Potential (kJ/mol)\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    s1 legend \"Total Energy (kJ/mol)\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    s2 legend \"Temperature (K)\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    s3 legend \"Pressure (bar)\"").map_err(|e| e.to_string())?;
        writeln!(w, "@    s4 legend \"Density (kg/m^3)\"").map_err(|e| e.to_string())?;
        for r in records {
            let v = (r.box_diag[0] * r.box_diag[1] * r.box_diag[2]).max(1e-12);
            let d = if total_mass_amu > 0.0 {
                (total_mass_amu / v) * AMU_PER_NM3_TO_KG_M3
            } else {
                0.0
            };
            writeln!(
                w,
                "{:12.6}  {:16.6}  {:16.6}  {:12.4}  {:12.4}  {:12.4}",
                r.time_ps, r.potential_kj, r.total_kj, r.temperature_k, r.pressure_bar, d
            )
            .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
        written.push(sum_path.display().to_string());
    }

    Ok(written)
}

// ── Contract 3B: `molnova.scene.v1` 600 DPI Scene Generator ──────────────────

fn is_solvent_resname(res: &str) -> bool {
    matches!(
        res.trim().to_ascii_uppercase().as_str(),
        "CF" | "CHL" | "CB" | "DCB" | "ODCB" | "OXY" | "XYL" | "CN" | "DIO" | "DPE" | "THF" | "TOL" | "SOL" | "WAT" | "TIP3"
    )
}

fn rel_path_for_scene(scene_parent: &Path, target: &Path) -> String {
    let sp_abs = fs::canonicalize(scene_parent).unwrap_or_else(|_| scene_parent.to_path_buf());
    let tg_abs = if target.exists() {
        fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf())
    } else if let Some(tp) = target.parent()
        && let Some(fname) = target.file_name()
    {
        fs::canonicalize(tp)
            .map(|p| p.join(fname))
            .unwrap_or_else(|_| target.to_path_buf())
    } else {
        target.to_path_buf()
    };

    let sp_comps: Vec<_> = sp_abs.components().collect();
    let tg_comps: Vec<_> = tg_abs.components().collect();
    let mut common = 0usize;
    while common < sp_comps.len() && common < tg_comps.len() && sp_comps[common] == tg_comps[common] {
        common += 1;
    }
    if common == 0 {
        return target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("frame.gro")
            .to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    for _ in common..sp_comps.len() {
        parts.push("..".to_string());
    }
    for c in &tg_comps[common..] {
        parts.push(c.as_os_str().to_string_lossy().to_string());
    }
    if parts.is_empty() {
        ".".to_string()
    } else {
        parts.join("/")
    }
}

pub fn write_molnova_scene_v1(
    out_path: &Path,
    title: &str,
    structure_path: &Path,
    trajectory_path: Option<&Path>,
    topology_path: Option<&Path>,
    residue_names_in_order: &[String],
) -> Result<Value, String> {
    let scene_parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(scene_parent)
        .map_err(|e| format!("create scene dir {}: {e}", scene_parent.display()))?;

    let structure_rel = rel_path_for_scene(scene_parent, structure_path);
    let trajectory_rel = trajectory_path.map(|p| rel_path_for_scene(scene_parent, p));
    let topology_rel = topology_path.map(|p| rel_path_for_scene(scene_parent, p));

    let mut seen = BTreeSet::new();
    let mut active_res = Vec::new();
    let mut solvent_res = Vec::new();
    for r in residue_names_in_order {
        let clean = r.trim();
        if clean.is_empty() || !seen.insert(clean.to_string()) {
            continue;
        }
        if is_solvent_resname(clean) {
            solvent_res.push(clean.to_string());
        } else {
            active_res.push(clean.to_string());
        }
    }

    // Okabe-Ito colorblind-safe journal palette (#0072B2 Donor, #D55E00 Acceptor, #009E73 Guest, #CC79A7 4th)
    const OKABE_ITO: [&str; 5] = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"];
    let mut layers = Vec::new();
    for (idx, res) in active_res.iter().enumerate() {
        let color = OKABE_ITO[idx % OKABE_ITO.len()];
        if idx == 0 && active_res.len() >= 2 {
            layers.push(json!({
                "selection": format!("resname {res}"),
                "style": "licorice",
                "radius_ang": 0.16,
                "color_mode": "uniform",
                "color": color,
                "material": "ao_chalky",
                "opacity": 0.88
            }));
        } else {
            layers.push(json!({
                "selection": format!("resname {res}"),
                "style": "cpk_ball_stick",
                "ball_scale": 0.85,
                "bond_radius": 0.30,
                "color_mode": "uniform",
                "color": color,
                "material": "ao_chalky",
                "opacity": 1.0
            }));
        }
    }
    for sres in &solvent_res {
        layers.push(json!({
            "selection": format!("resname {sres}"),
            "style": "licorice",
            "radius_ang": 0.10,
            "color_mode": "uniform",
            "color": "#56B4E9",
            "material": "glossy",
            "opacity": 0.35
        }));
    }
    if layers.is_empty() {
        layers.push(json!({
            "selection": "all",
            "style": "cpk_ball_stick",
            "ball_scale": 0.85,
            "bond_radius": 0.30,
            "color_mode": "element_okabe_ito",
            "color": "#0072B2",
            "material": "ao_chalky",
            "opacity": 1.0
        }));
    }

    let scene = json!({
        "schema": MOLNOVA_SCENE_SCHEMA,
        "style_contract": ECOFIG_STYLE_SCHEMA,
        "generator": format!("dynamol {}", env!("CARGO_PKG_VERSION")),
        "title": if title.trim().is_empty() { "OPV Active Layer Morphology & Trajectory" } else { title.trim() },
        "preset": "journal-glossy-cpk",
        "background": "transparent",
        "projection": "orthographic",
        "resolution": [3840, 2160],
        "dpi": 600,
        "camera": {
            "projection": "orthographic",
            "background": "transparent",
            "dpi": 600
        },
        "lighting": {
            "style": "ao-glossy-tachyon",
            "ao_samples": 32,
            "ao_ambient": 0.80,
            "ao_direct": 0.42,
            "shadows": "soft"
        },
        "inputs": {
            "structure": structure_rel,
            "trajectory": trajectory_rel,
            "topology": topology_rel,
            "volumetric_cubes": []
        },
        "layers": layers
    });

    let encoded = serde_json::to_string_pretty(&scene).map_err(|e| e.to_string())?;
    fs::write(out_path, encoded).map_err(|e| format!("write {}: {e}", out_path.display()))?;
    Ok(scene)
}

// ── CLI Subcommands: `inspect-bundle` & `run-bundle` ─────────────────────────

pub fn run_inspect_bundle_cli(args: &[String]) -> Result<(), String> {
    let usage = "usage: dynamol inspect-bundle <bundle_dir|bundle.json> [--skip-sha256]";
    if args.is_empty()
        || args
            .first()
            .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        if args.is_empty() {
            return Err(usage.into());
        }
        println!("{usage}");
        return Ok(());
    }
    let target = PathBuf::from(&args[0]);
    let verify_sha = !args.iter().skip(1).any(|a| a == "--skip-sha256");
    let norm = load_and_verify_bundle(&target, verify_sha)?;

    let gro_path = norm.bundle_dir.join(&norm.structure_rel);
    let top_path = norm.bundle_dir.join(&norm.topology_rel);
    let mdp_path = norm.bundle_dir.join(&norm.mdp_rel);
    let model = dynamol_io::load(&gro_path, &top_path)?;
    let mdp = dynamol_io::mdp::read_mdp(&mdp_path)?;

    let mut resnames = Vec::new();
    let mut seen_r = BTreeSet::new();
    for a in &model.gro.atoms {
        if seen_r.insert(a.residue_name.clone()) {
            resnames.push(a.residue_name.clone());
        }
    }
    let blocks: Vec<Value> = model
        .top
        .blocks
        .iter()
        .map(|b| json!({ "molecule": b.name, "count": b.count }))
        .collect();

    let report = json!({
        "ok": true,
        "valid": true,
        "schema": norm.schema,
        "producer_flavor": norm.producer_flavor,
        "engine": norm.engine,
        "title": norm.title,
        "bundle_dir": norm.bundle_dir.display().to_string(),
        "structure": norm.structure_rel,
        "topology": norm.topology_rel,
        "mdp": norm.mdp_rel,
        "workflow": norm.workflow_rel,
        "provenance": norm.provenance_rel,
        "included_itps": norm.included_itps,
        "sha256_present": norm.sha256_present,
        "sha256_verified": norm.sha256_verified,
        "verified_hashes": norm.verified_hashes,
        "atoms": model.gro.atoms.len(),
        "residues": resnames,
        "molecule_blocks": blocks,
        "box_diag_nm": model.gro.cell.diagonal,
        "mdp_summary": {
            "integrator": mdp.integrator,
            "nsteps": mdp.nsteps,
            "dt_ps": mdp.dt_ps,
            "temp_ref_k": mdp.temp_ref_k,
            "pressure_bar": mdp.pressure_bar,
            "cutoff_nm": mdp.cutoff_nm,
            "enable_spme": mdp.enable_spme,
        },
        "outputs": {
            "telemetry_jsonl": norm.telemetry_jsonl_rel,
            "trajectory_out": norm.trajectory_out_rel,
            "molnova_scene": norm.molnova_scene_rel,
        }
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

pub fn run_bundle_cli(args: &[String]) -> Result<(), String> {
    let usage = "usage: dynamol run-bundle <bundle_dir|bundle.json> [--device cpu|cuda] [--fast|--deterministic] [--max-stage-steps <N>] [--steps <N>] [--stride <N>] [--no-workflow] [--resume] [--xvg-out <dir>] [--analyze] [--transport] [--skip-sha256]";
    if args.is_empty()
        || args
            .first()
            .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        if args.is_empty() {
            return Err(usage.into());
        }
        println!("{usage}");
        return Ok(());
    }

    let target = PathBuf::from(&args[0]);
    let mut device_opt: Option<String> = None;
    let mut fast_opt: Option<bool> = None;
    let mut max_stage_steps: Option<u64> = None;
    let mut steps_override: Option<u64> = None;
    let mut stride_override: Option<u64> = None;
    let mut no_workflow = false;
    let mut resume = false;
    let mut xvg_dir_opt: Option<PathBuf> = None;
    let mut run_analyze = false;
    let mut run_transport = false;
    let mut verify_sha = true;

    let mut i = 1usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--device" => {
                device_opt = Some(next(i)?.to_ascii_lowercase());
                i += 2;
            }
            "--fast" => {
                fast_opt = Some(true);
                i += 1;
            }
            "--deterministic" => {
                fast_opt = Some(false);
                i += 1;
            }
            "--max-stage-steps" => {
                max_stage_steps = Some(
                    next(i)?
                        .parse()
                        .map_err(|_| "bad --max-stage-steps".to_string())?,
                );
                i += 2;
            }
            "--steps" => {
                steps_override = Some(next(i)?.parse().map_err(|_| "bad --steps".to_string())?);
                i += 2;
            }
            "--stride" => {
                stride_override = Some(next(i)?.parse().map_err(|_| "bad --stride".to_string())?);
                i += 2;
            }
            "--no-workflow" => {
                no_workflow = true;
                i += 1;
            }
            "--resume" => {
                resume = true;
                i += 1;
            }
            "--xvg-out" => {
                xvg_dir_opt = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--analyze" => {
                run_analyze = true;
                i += 1;
            }
            "--transport" => {
                run_transport = true;
                i += 1;
            }
            "--skip-sha256" => {
                verify_sha = false;
                i += 1;
            }
            other => return Err(format!("unknown flag for `dynamol run-bundle`: {other}")),
        }
    }

    let norm = load_and_verify_bundle(&target, verify_sha)?;
    let bdir = &norm.bundle_dir;
    let outputs_dir = bdir.join("outputs");
    fs::create_dir_all(&outputs_dir)
        .map_err(|e| format!("create {}: {e}", outputs_dir.display()))?;

    let telemetry_path = bdir.join(&norm.telemetry_jsonl_rel);
    let traj_target_path = bdir.join(&norm.trajectory_out_rel);
    let scene_path = bdir.join(&norm.molnova_scene_rel);
    let xvg_dir = xvg_dir_opt.unwrap_or_else(|| outputs_dir.join("xvg"));
    let final_gro_path = outputs_dir.join("final.gro");
    let final_top_path = outputs_dir.join("final.top");

    let exe = env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let exec_mode: &str;
    let child_json: Value;

    if !no_workflow && let Some(ref wf_rel) = norm.workflow_rel {
        exec_mode = "workflow";
        let wf_path = bdir.join(wf_rel);
        let mut wf_args = vec![
            "workflow".to_string(),
            wf_path.display().to_string(),
            "--telemetry-jsonl".to_string(),
            telemetry_path.display().to_string(),
            "--xvg-out".to_string(),
            xvg_dir.display().to_string(),
            "--molnova-scene".to_string(),
            scene_path.display().to_string(),
            "--final-traj-out".to_string(),
            traj_target_path.display().to_string(),
            "--final-gro-out".to_string(),
            final_gro_path.display().to_string(),
            "--final-top-out".to_string(),
            final_top_path.display().to_string(),
        ];
        if resume {
            wf_args.push("--resume".into());
        }
        if let Some(ref dev) = device_opt {
            wf_args.extend(["--device".into(), dev.clone()]);
        }
        if let Some(f) = fast_opt {
            wf_args.push(if f { "--fast".into() } else { "--deterministic".into() });
        }
        if let Some(ms) = max_stage_steps.or(steps_override) {
            wf_args.extend(["--max-stage-steps".into(), ms.to_string()]);
        }
        if let Some(st) = stride_override {
            wf_args.extend(["--stride".into(), st.to_string()]);
        }
        let out = Command::new(&exe)
            .args(&wf_args)
            .output()
            .map_err(|e| format!("spawn workflow: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "run-bundle workflow failed ({}):\n{}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            ));
        }
        child_json = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("parse workflow JSON output: {e}"))?;
    } else {
        exec_mode = "single_run";
        let dev = device_opt.unwrap_or_else(|| {
            if cfg!(feature = "cuda") {
                "cuda".into()
            } else {
                "cpu".into()
            }
        });
        let mut run_args = vec![
            "run".to_string(),
            "--gro".to_string(),
            bdir.join(&norm.structure_rel).display().to_string(),
            "--top".to_string(),
            bdir.join(&norm.topology_rel).display().to_string(),
            "--mdp".to_string(),
            bdir.join(&norm.mdp_rel).display().to_string(),
            "--device".to_string(),
            dev.clone(),
            "--traj-out".to_string(),
            traj_target_path.display().to_string(),
            "--traj-compressed".to_string(),
            "--gro-out".to_string(),
            final_gro_path.display().to_string(),
            "--top-out".to_string(),
            final_top_path.display().to_string(),
            "--checkpoint-out".to_string(),
            outputs_dir.join("final.cpt").display().to_string(),
            "--telemetry-jsonl".to_string(),
            telemetry_path.display().to_string(),
            "--xvg-out".to_string(),
            xvg_dir.display().to_string(),
            "--molnova-scene".to_string(),
            scene_path.display().to_string(),
        ];
        if dev == "cuda" {
            run_args.push(if fast_opt.unwrap_or(true) {
                "--fast".into()
            } else {
                "--deterministic".into()
            });
        }
        if let Some(stps) = steps_override.or(max_stage_steps) {
            run_args.extend(["--steps".into(), stps.to_string()]);
        }
        if let Some(strd) = stride_override {
            run_args.extend(["--stride".into(), strd.to_string()]);
        }
        let out = Command::new(&exe)
            .args(&run_args)
            .output()
            .map_err(|e| format!("spawn run: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "run-bundle single run failed ({}):\n{}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            ));
        }
        child_json =
            serde_json::from_slice(&out.stdout).map_err(|e| format!("parse run JSON: {e}"))?;
    }

    if final_top_path.is_file()
        && let Some(ft_parent) = final_top_path.parent()
    {
        for inc in &norm.included_itps {
            let src_inc = bdir.join(inc);
            let dst_inc = ft_parent.join(inc);
            if src_inc.is_file() && !dst_inc.exists() {
                if let Some(dp) = dst_inc.parent() {
                    let _ = fs::create_dir_all(dp);
                }
                let _ = fs::copy(&src_inc, &dst_inc);
            }
        }
    }
    let analysis_dir = outputs_dir.join("analysis");
    let active_top_for_post = if final_top_path.is_file() {
        &final_top_path
    } else {
        &bdir.join(&norm.topology_rel)
    };
    if (run_analyze || run_transport) && traj_target_path.is_file() {
        fs::create_dir_all(&analysis_dir)
            .map_err(|e| format!("create {}: {e}", analysis_dir.display()))?;
        if run_analyze {
            let out = Command::new(&exe)
                .args([
                    "analyze",
                    &traj_target_path.display().to_string(),
                    "--top",
                    &active_top_for_post.display().to_string(),
                    "--eq-skip",
                    "0.0",
                    "--csv-dir",
                    &analysis_dir.display().to_string(),
                ])
                .output()
                .map_err(|e| format!("spawn analyze: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "post-bundle analyze failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        if run_transport {
            let out = Command::new(&exe)
                .args([
                    "transport",
                    &traj_target_path.display().to_string(),
                    "--top",
                    &active_top_for_post.display().to_string(),
                    "--kmc-mode",
                    "all",
                    "--csv-dir",
                    &analysis_dir.display().to_string(),
                ])
                .output()
                .map_err(|e| format!("spawn transport: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "post-bundle transport failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
    }

    let summary = json!({
        "ok": true,
        "status": "completed",
        "schema": RUN_BUNDLE_SCHEMA,
        "producer_flavor": norm.producer_flavor,
        "title": norm.title,
        "execution_mode": exec_mode,
        "bundle_dir": bdir.display().to_string(),
        "sha256_verified": norm.sha256_verified,
        "artifacts": {
            "telemetry_jsonl": telemetry_path.display().to_string(),
            "trajectory": traj_target_path.display().to_string(),
            "final_gro": final_gro_path.display().to_string(),
            "final_top": final_top_path.display().to_string(),
            "xvg_dir": xvg_dir.display().to_string(),
            "molnova_scene": scene_path.display().to_string(),
            "analysis_dir": if run_analyze || run_transport { Some(analysis_dir.display().to_string()) } else { None },
        },
        "engine_result": child_json,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_drive_letters_and_parent_traversal_in_bundle_and_top() {
        assert!(validate_bundle_rel_path(&format!("{}:\\data\\frame.gro", 'C'), "gro").is_err());
        assert!(validate_bundle_rel_path(&format!("{}:/work/system.top", 'E'), "top").is_err());
        assert!(validate_bundle_rel_path("../secret.itp", "itp").is_err());
        assert!(validate_bundle_rel_path("/etc/passwd", "top").is_err());
        assert_eq!(
            validate_bundle_rel_path("itp\\pm6.itp", "itp").unwrap(),
            "itp/pm6.itp"
        );

        let bad_top = format!(
            "[ defaults ]\n1 2 yes 0.5 0.8333\n#include \"{}:/ff/pm6.itp\"\n",
            'D'
        );
        let bad_top = bad_top.as_str();
        assert!(validate_portable_topology_includes(bad_top).is_err());

        let good_top = "[ defaults ]\n1 2 yes 0.5 0.8333\n#include \"itp/pm6.itp\"\n";
        assert_eq!(
            validate_portable_topology_includes(good_top).unwrap(),
            vec!["itp/pm6.itp".to_string()]
        );
    }

    #[test]
    fn parses_both_molforge_and_gromacs_studio_bundle_flavors_and_verifies_sha256() {
        let dir = env::temp_dir().join(format!("dynamol_bundle_unit_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("itp")).unwrap();
        fs::create_dir_all(dir.join("outputs")).unwrap();

        let gro = "Test\n1\n    1PM6     C1    1   0.500   0.500   0.500\n   2.50000   2.50000   2.50000\n";
        let itp = "[ atomtypes ]\nca 6 12.011 0.0 A 0.34 0.36\n[ moleculetype ]\npm6 3\n[ atoms ]\n1 ca 1 PM6 C1 1 0.0 12.011\n";
        let top = "[ defaults ]\n1 2 yes 0.5 0.8333\n#include \"itp/pm6.itp\"\n[ system ]\nTest\n[ molecules ]\npm6 1\n";
        let mdp = "integrator = md\ndt = 0.002\n";

        fs::write(dir.join("frame.gro"), gro).unwrap();
        fs::write(dir.join("itp/pm6.itp"), itp).unwrap();
        fs::write(dir.join("system.top"), top).unwrap();
        fs::write(dir.join("md.mdp"), mdp).unwrap();

        let itp_sha = sha256_file_hex(&dir.join("itp/pm6.itp")).unwrap();
        let mdp_sha = sha256_file_hex(&dir.join("md.mdp")).unwrap();

        // 1. MolForge v0.12.0 flavor
        let mf_bundle = json!({
            "schema": "dynamol.run_bundle.v1",
            "engine": "dynamol",
            "molecule_name": "PM6_Unit",
            "structure": "frame.gro",
            "topology": "system.top",
            "itp": "itp/pm6.itp",
            "mdp": "md.mdp",
            "outputs": {
                "telemetry_jsonl": "outputs/telemetry.jsonl",
                "trajectory": "outputs/traj.dmtj",
                "molnova_scene": "outputs/molnova_scene.json"
            },
            "sha256_chain": {
                "smiles_or_2d_sha256": "00",
                "conformer_3d_xyz_sha256": "11",
                "forcefield_itp_sha256": itp_sha,
                "mdp_sha256": mdp_sha
            }
        });
        fs::write(
            dir.join("bundle.json"),
            serde_json::to_string_pretty(&mf_bundle).unwrap(),
        )
        .unwrap();
        let norm_mf = load_and_verify_bundle(&dir, true).unwrap();
        assert_eq!(norm_mf.producer_flavor, "molforge");
        assert!(norm_mf.sha256_verified);
        assert_eq!(norm_mf.included_itps, vec!["itp/pm6.itp"]);

        // Tamper detection
        let tampered = json!({
            "schema": "dynamol.run_bundle.v1",
            "engine": "dynamol",
            "molecule_name": "PM6_Unit",
            "structure": "frame.gro",
            "topology": "system.top",
            "itp": "itp/pm6.itp",
            "mdp": "md.mdp",
            "sha256_chain": {
                "forcefield_itp_sha256": "deadbeef"
            }
        });
        fs::write(
            dir.join("bundle.json"),
            serde_json::to_string_pretty(&tampered).unwrap(),
        )
        .unwrap();
        assert!(load_and_verify_bundle(&dir, true).is_err());

        // 2. GROMACS-Studio v0.4.0 flavor
        let gs_bundle = json!({
            "schema": "dynamol.run_bundle.v1",
            "engine": "dynamol",
            "title": "GS_Bundle",
            "structure_gro": "frame.gro",
            "topology_top": "system.top",
            "itp_dir": "itp",
            "mdp_file": "md.mdp",
            "workflow_file": null,
            "telemetry_jsonl": "outputs/telemetry.jsonl",
            "trajectory_out": "outputs/traj.dmtj",
            "molnova_scene": "outputs/molnova_scene.json",
            "created_at_utc": "2026-12-26T00:00:00Z"
        });
        fs::write(
            dir.join("bundle.json"),
            serde_json::to_string_pretty(&gs_bundle).unwrap(),
        )
        .unwrap();
        let norm_gs = load_and_verify_bundle(&dir, true).unwrap();
        assert_eq!(norm_gs.producer_flavor, "gromacs-studio");
        assert_eq!(norm_gs.title, "GS_Bundle");

        let _ = fs::remove_dir_all(&dir);
    }
}
