use super::RUN_BUNDLE_SCHEMA;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
// std::collections::BTreeSet not needed here
use std::fs;
use std::path::{Component, Path, PathBuf};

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
