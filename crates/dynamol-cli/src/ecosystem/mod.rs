//! OPV 8-Repository Ecosystem Contracts for DynaMol (`v1.17.0+`):
//! - Contract 2: `dynamol.run_bundle.v1` universal loader, zero-drive-path `#include` validator,
//!   `molforge.provenance.v1` SHA-256 chain verifier, and `inspect-bundle` / `run-bundle` CLI drivers.
//! - Live incremental `telemetry.jsonl` writer (`dynamol.telemetry.v1`, 1:1 aligned with `GROMACS-Studio v0.4.0`).
//! - GROMACS-compatible `.xvg` thermodynamic curve exporter (`--xvg-out <dir>`).
//! - Contract 3B: `molnova.scene.v1` 600 DPI orthographic Journal Glossy CPK + Tachyon AO scene generator.


mod bundle;
mod outputs;
mod telemetry;

pub use bundle::{
    load_and_verify_bundle, validate_portable_topology_includes,
    // re-exported for crate/tests below
};
#[cfg(test)]
pub use bundle::{sha256_file_hex, validate_bundle_rel_path};
pub use outputs::{write_molnova_scene_v1, write_xvg_suite};
pub use telemetry::{TelemetryFrame, TelemetryJsonlWriter};

use serde_json::{Value, json};
use std::env;
use std::fs;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::Command;

pub const RUN_BUNDLE_SCHEMA: &str = "dynamol.run_bundle.v1";
pub const TELEMETRY_SCHEMA: &str = "dynamol.telemetry.v1";
pub const MOLNOVA_SCENE_SCHEMA: &str = "molnova.scene.v1";
pub const ECOFIG_STYLE_SCHEMA: &str = "ecofig.style.v1";

/// Conversion factor from `(amu / nm^3)` to `(kg / m^3)`.
pub(super) const AMU_PER_NM3_TO_KG_M3: f64 = 1.660_539_066_60;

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
