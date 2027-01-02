use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn make_scratch_dir(tag: &str) -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ws_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or(&manifest_dir);
    let dir = ws_root
        .join(".cache")
        .join("tmp")
        .join(format!("test_bundle_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("itp")).expect("create itp dir");
    fs::create_dir_all(dir.join("outputs")).expect("create outputs dir");
    dir
}

fn write_minimal_opv_inputs(dir: &Path) -> (String, String) {
    let itp = "\
[ moleculetype ]
; name  nrexcl
DON     1

[ atoms ]
; nr  type  resnr  residue  atom  cgnr  charge  mass
  1   CA    1      DON      C1    1     0.150   12.011
  2   CA    1      DON      C2    1    -0.150   12.011

[ bonds ]
; ai  aj  funct  b0     kb
  1   2   1      0.140  250000.0
";
    let top = "\
[ defaults ]
; nbfunc  comb-rule  gen-pairs  fudgeLJ  fudgeQQ
  1       2          yes        0.5      0.8333

[ atomtypes ]
; name  at.num  mass    charge  ptype  sigma  epsilon
  CA    6       12.011  0.000   A      0.340  0.360

#include \"itp/donor.itp\"

[ system ]
OPV Portable Bundle Test

[ molecules ]
DON  2
";
    let gro = "\
OPV Portable Bundle Test
    4
    1DON     C1    1   1.000   1.000   1.000
    1DON     C2    2   1.145   1.000   1.000
    2DON     C1    3   1.600   1.600   1.600
    2DON     C2    4   1.745   1.600   1.600
   3.00000   3.00000   3.00000
";
    let mdp = "\
integrator = md
dt = 0.001
nsteps = 10
nstxout-compressed = 5
cutoff-scheme = Verlet
rcoulomb = 0.9
rvdw = 0.9
coulombtype = PME
tcoupl = V-rescale
ref_t = 300.0
tau_t = 0.1
pcoupl = C-rescale
ref_p = 1.0
tau_p = 1.0
compressibility = 4.5e-5
constraints = none
";
    fs::write(dir.join("itp/donor.itp"), itp).expect("write itp");
    fs::write(dir.join("system.top"), top).expect("write top");
    fs::write(dir.join("frame.gro"), gro).expect("write gro");
    fs::write(dir.join("md.mdp"), mdp).expect("write mdp");
    (sha256_hex(itp.as_bytes()), sha256_hex(mdp.as_bytes()))
}

#[test]
fn run_bundle_executes_molforge_flavor_end_to_end_and_verifies_sha256() {
    let dir = make_scratch_dir("molforge");
    let (itp_sha, mdp_sha) = write_minimal_opv_inputs(&dir);

    let prov = json!({
        "schema": "molforge.provenance.v1",
        "molecule_name": "DON_Dimer",
        "smiles_or_2d_sha256": sha256_hex(b"c1ccccc1"),
        "conformer_3d_xyz_sha256": sha256_hex(b"xyz"),
        "forcefield_itp_sha256": itp_sha,
        "mdp_sha256": mdp_sha,
    });
    fs::write(
        dir.join("provenance.json"),
        serde_json::to_string_pretty(&prov).expect("prov json"),
    )
    .expect("write prov");

    let wf = json!({
        "schema": "dynamol.workflow.v1",
        "system": "DON_Dimer",
        "stages": [
            { "id": "01_em", "kind": "minimize", "max_steps": 8 },
            { "id": "02_nvt", "kind": "nvt", "temp_k": 300.0, "nsteps": 6 },
            { "id": "03_npt", "kind": "npt", "temp_k": 300.0, "pressure_bar": 1.0, "nsteps": 6 }
        ]
    });
    fs::write(
        dir.join("workflow.json"),
        serde_json::to_string_pretty(&wf).expect("wf json"),
    )
    .expect("write wf");

    let bundle = json!({
        "schema": "dynamol.run_bundle.v1",
        "producer": "MolForge",
        "producer_version": "0.12.0",
        "molecule_name": "DON_Dimer",
        "structure": "frame.gro",
        "topology": "system.top",
        "itp": "itp/donor.itp",
        "mdp": "md.mdp",
        "workflow": "workflow.json",
        "provenance": "provenance.json",
        "outputs": {
            "telemetry_jsonl": "outputs/telemetry.jsonl",
            "trajectory": "outputs/traj.dmtj",
            "molnova_scene": "outputs/molnova_scene.json"
        },
        "sha256_chain": {
            "forcefield_itp_sha256": itp_sha,
            "mdp_sha256": mdp_sha
        }
    });
    fs::write(
        dir.join("bundle.json"),
        serde_json::to_string_pretty(&bundle).expect("bundle json"),
    )
    .expect("write bundle");

    let bin = env!("CARGO_BIN_EXE_dynamol");

    // 1. inspect-bundle
    let inspect_out = Command::new(bin)
        .arg("inspect-bundle")
        .arg(&dir)
        .output()
        .expect("run inspect-bundle");
    assert!(
        inspect_out.status.success(),
        "inspect-bundle failed: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect_json: Value =
        serde_json::from_slice(&inspect_out.stdout).expect("parse inspect json");
    assert_eq!(inspect_json["valid"], true);
    assert_eq!(inspect_json["sha256_verified"], true);
    assert_eq!(inspect_json["producer_flavor"], "molforge");

    // 2. run-bundle on CPU with --analyze
    let run_out = Command::new(bin)
        .arg("run-bundle")
        .arg(&dir)
        .args(["--device", "cpu", "--stride", "2", "--analyze"])
        .output()
        .expect("run run-bundle");
    assert!(
        run_out.status.success(),
        "run-bundle failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    let run_json: Value = serde_json::from_slice(&run_out.stdout).expect("parse run-bundle json");
    assert_eq!(run_json["status"], "completed");
    assert_eq!(run_json["execution_mode"], "workflow");
    assert_eq!(
        run_json["engine_result"]["stages"]
            .as_array()
            .map(Vec::len),
        Some(3),
        "expected 3 workflow stages in engine_result.stages"
    );

    // Verify outputs/telemetry.jsonl, outputs/traj.dmtj, outputs/xvg/potential.xvg, outputs/molnova_scene.json
    let telem_text =
        fs::read_to_string(dir.join("outputs/telemetry.jsonl")).expect("read telemetry");
    let lines: Vec<&str> = telem_text.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(lines.len() >= 3, "expected >=3 telemetry lines, got {}", lines.len());
    let last_rec: Value = serde_json::from_str(lines[lines.len() - 1]).expect("parse last telem");
    assert_eq!(last_rec["schema"], "dynamol.telemetry.v1");
    assert_eq!(last_rec["engine"], "dynamol");
    assert_eq!(last_rec["finished"], true);

    assert!(dir.join("outputs/traj.dmtj").is_file());
    assert!(dir.join("outputs/xvg/potential.xvg").is_file());
    assert!(dir.join("outputs/analysis/rho_z.csv").is_file());

    let scene_val: Value = serde_json::from_str(
        &fs::read_to_string(dir.join("outputs/molnova_scene.json")).expect("read scene"),
    )
    .expect("parse scene");
    assert_eq!(scene_val["schema"], "molnova.scene.v1");
    assert_eq!(scene_val["camera"]["dpi"], 600);

    // 3. Tamper with md.mdp and confirm SHA-256 rejection
    fs::write(dir.join("md.mdp"), "integrator = md\ndt = 0.002\n").expect("tamper mdp");
    let tamper_out = Command::new(bin)
        .arg("inspect-bundle")
        .arg(&dir)
        .output()
        .expect("run tampered inspect-bundle");
    assert!(!tamper_out.status.success(), "tampered bundle must fail verification");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn run_bundle_executes_gromacs_studio_flavor_and_rejects_drive_letter_includes() {
    let dir = make_scratch_dir("gmx_studio");
    let (_itp_sha, _mdp_sha) = write_minimal_opv_inputs(&dir);

    let wf = json!({
        "name": "GMX_Studio_OPV",
        "gro": "frame.gro",
        "top": "system.top",
        "work_dir": "stages",
        "enable_3dc": false,
        "enable_walls": false,
        "stages": [
            { "name": "em", "kind": "minimize", "steps": 5 },
            { "name": "prod", "kind": "nvt", "steps": 6, "temp_k": 300.0, "dt_ps": 0.001, "stride": 2 }
        ]
    });
    fs::write(
        dir.join("workflow.json"),
        serde_json::to_string_pretty(&wf).expect("wf"),
    )
    .expect("write wf");

    let bundle = json!({
        "schema": "dynamol.run_bundle.v1",
        "engine": "dynamol",
        "title": "GMX_Studio_OPV",
        "structure_gro": "frame.gro",
        "topology_top": "system.top",
        "itp_dir": "itp",
        "mdp_file": "md.mdp",
        "workflow_file": "workflow.json",
        "telemetry_jsonl": "outputs/telemetry.jsonl",
        "trajectory_out": "outputs/traj.xtc",
        "molnova_scene": "outputs/molnova_scene.json"
    });
    fs::write(
        dir.join("bundle.json"),
        serde_json::to_string_pretty(&bundle).expect("bundle"),
    )
    .expect("write bundle");

    let bin = env!("CARGO_BIN_EXE_dynamol");
    let run_out = Command::new(bin)
        .arg("run-bundle")
        .arg(&dir)
        .args(["--device", "cpu"])
        .output()
        .expect("run gmx_studio bundle");
    assert!(
        run_out.status.success(),
        "gmx_studio run-bundle failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(dir.join("outputs/traj.xtc").is_file());
    assert!(dir.join("outputs/molnova_scene.json").is_file());

    // Inject non-portable drive-letter #include into system.top -> must reject
    fs::write(
        dir.join("system.top"),
        format!("#include \"{}:/gromacs/top/forcefield.itp\"\n", 'C'),
    )
    .expect("poison top");
    let bad_out = Command::new(bin)
        .arg("inspect-bundle")
        .arg(&dir)
        .output()
        .expect("inspect poisoned top");
    assert!(
        !bad_out.status.success(),
        "non-portable Windows drive-letter #include must be rejected"
    );

    let _ = fs::remove_dir_all(&dir);
}
