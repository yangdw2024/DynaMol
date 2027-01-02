//! Zero-threshold onboarding, environment diagnostics (`dynamol doctor` / `--self-test`),
//! zero-file live demonstration (`dynamol demo`), project scaffolding (`dynamol init`),
//! and shared CLI usability helpers (`--device auto`, parent-directory creation, grouped `--help`).

use serde_json::{Value, json};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const EMBEDDED_DIMER_LJ: &str = include_str!("../assets/onboarding/dimer.lj");
const EMBEDDED_QUICK_GRO: &str = include_str!("../assets/onboarding/frame.gro");
const EMBEDDED_QUICK_TOP: &str = include_str!("../assets/onboarding/system.top");
const EMBEDDED_QUICK_MDP: &str = include_str!("../assets/onboarding/md.mdp");

const QUICKSTART_WORKFLOW_JSON: &str = r#"{
  "name": "Quickstart_Charged_Mixture_Workflow",
  "gro": "frame.gro",
  "top": "system.top",
  "work_dir": "workflow_runs",
  "device": "auto",
  "fast": true,
  "cutoff_nm": 1.0,
  "dispcorr": "enerpres",
  "spme_grid": [16, 16, 16],
  "stages": [
    {
      "name": "em",
      "kind": "minimize",
      "steps": 30,
      "minimize_step_nm": 0.003
    },
    {
      "name": "nvt_300k",
      "kind": "nvt",
      "steps": 100,
      "dt_ps": 0.001,
      "stride": 20,
      "temp_k": 300.0,
      "tau_t_ps": 0.2
    }
  ]
}
"#;

/// Resolve `--device auto` safely to `"cuda"` when compiled with CUDA and a live GPU device
/// responds, otherwise seamlessly fall back to `"cpu"`.
pub fn resolve_auto_device(gpu_id: Option<usize>) -> &'static str {
    let pref = env::var("DYNAMOL_VARIANT")
        .or_else(|_| env::var("DYNAMOL_ACCEL"))
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if pref == "cpu" {
        return "cpu";
    }
    #[cfg(feature = "cuda")]
    {
        let gid = gpu_id.unwrap_or(0);
        if dynamol_cuda::resident::cuda_device_count().is_ok_and(|n| n > gid)
            && dynamol_cuda::resident::set_cuda_device(gid).is_ok()
        {
            return "cuda";
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = gpu_id;
    }
    "cpu"
}

/// Ensure the parent directory of an output file exists so users never hit OS error 3
/// when passing nested paths such as `--traj-out outputs/run1/traj.xtc`.
pub fn ensure_parent_dir(path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
    }
    Ok(())
}

pub fn print_run_help(is_resume: bool) {
    if is_resume {
        println!(
            "DynaMol `resume` - Bit-Exact MD Continuation from an Atomic Checkpoint

USAGE:
  dynamol resume --gro <frame.gro> --top <system.top> --checkpoint-in <prev.cpt> [OPTIONS]

REQUIRED:
  --gro <FILE>              Input coordinate file (.gro) matching topology
  --top <FILE>              GROMACS topology file (.top, supports #include & #define)
  --checkpoint-in <FILE>    Verified atomic checkpoint (.cpt) from an earlier `dynamol run`

COMMON OPTIONS:
  --device <auto|cpu|cuda>  Compute backend (default: cpu; `auto` picks CUDA GPU if available)
  --fast                    Enable GPU-resident mixed-precision CUDA Graph acceleration
  --steps <N>               Additional integration steps to run
  --dt <PS>                 Time step in ps (e.g., 0.001, 0.002, or 0.004 with --hmr 3.0)
  --traj-out <FILE>         Output trajectory (.xtc or variable-atom .dmtj)
  --checkpoint-out <FILE>   Save updated checkpoint at the end of the run
  --gro-out <FILE>          Write final coordinates (.gro)

EXAMPLE:
  dynamol resume --device auto --fast --gro frame.gro --top system.top \\
    --checkpoint-in step1.cpt --steps 5000 --traj-out step2.xtc --checkpoint-out step2.cpt"
        );
        return;
    }

    println!(
        "DynaMol `run` - Full-Force-Field Classical & Hybrid ML/MM Molecular Dynamics

USAGE:
  dynamol run --gro <frame.gro> --top <system.top> [OPTIONS]

1. ESSENTIAL INPUTS:
  --gro <FILE>              Input GROMACS structure (.gro)
  --top <FILE>              Input GROMACS topology (.top; supports #include, -I, $GMXLIB)
  --mdp <FILE>              Optional GROMACS parameter file (.mdp); explicit CLI flags override it
  -I, --include-dir <DIR>   Extra directory for #include \".itp\" force-field lookup (repeatable)
  --define <MACRO[,M2]>     Define preprocessor macros (e.g., --define POSRES,FLEXIBLE)

2. DEVICE & PERFORMANCE:
  --device <auto|cpu|cuda>  `auto` uses NVIDIA CUDA GPU if available, else multi-core CPU (default: cpu)
  --fast                    High-throughput GPU-resident mixed-precision + CUDA Graph mode
  --deterministic           Strict IEEE-754 f64 evaluation mode
  --gpu-id <ID>             Select NVIDIA GPU index on multi-GPU workstations (default: 0)
  --threads <N>             CPU Rayon thread count (default: all logical cores)

3. INTEGRATOR, THERMOSTAT & BAROSTAT:
  --steps <N>               Number of MD integration steps (use 0 for single-point / EM only)
  --dt <PS>                 Integration time step in ps (default: 0.001)
  --stride <N>              Trajectory & energy sampling interval in steps (default: 10)
  --minimize-steps <N>      Run N steepest-descent energy minimization steps before MD
  --minimize-step-nm <NM>   Initial steepest-descent max displacement in nm (default: 0.01)
  --temp <K>                Target V-rescale temperature in Kelvin (e.g., --temp 300)
  --temp-end <K>            Linearly ramp temperature from --temp to --temp-end across --steps
  --tau-t <PS>              Thermostat coupling time constant in ps (default: 0.1)
  --pressure <BAR>          Enable C-rescale barostat at target pressure in bar (e.g., --pressure 1.0)
  --semiisotropic           Couple XY area uniformly while locking Lz (2D slab/thin-film safe)
  --semiisotropic-z         Couple Z only while locking XY area (NPzT)
  --anisotropic-xy          2D in-plane XY shear relaxation while strictly locking Lz (thin-film slab!)
  --no-barostat             Explicitly disable pressure coupling (NVT / NVE)
  --lincs                   Constrain H-bonds via LINCS (or combine with --constraints all-bonds)
  --hmr [FACTOR]            Hydrogen Mass Repartitioning (default 3.0 amu -> enables 4 fs --dt 0.004)

4. NONBONDED, 2D OPV THIN-FILM & IN-SITU SOLVENT EVAPORATION:
  --cutoff <NM>             Real-space LJ & Coulomb cutoff in nm (default: 1.0)
  --lj-modifier <MODE>      plain | shift | force-switch (default: plain)
  --dispcorr <none|enerpres> Analytical long-range LJ energy/pressure correction
  --spme-grid <Nx,Ny,Nz>    Explicit 3D SPME FFT grid (e.g., --spme-grid 32,32,64)
  --3dc                     Yeh-Berkowitz 2D slab dipole correction (requires orthogonal Z: cx=cy=0)
  --ewald-zfac <FAC>        Virtual vacuum expansion factor for --3dc (recommended: 3.0)
  --z-walls                 Enable bottom (z=0) & top (z=Lz) 9-3 Lennard-Jones confining walls
  --evap-z <Z_NM>           Remove solvent molecules whose COM enters top absorption zone z >= Z_NM
  --evap-template <NAME>    Molecule type(s) eligible for evaporation (e.g., --evap-template CF)
  --evap-every <STEPS>      Check absorption zone every N steps (default: 5)

5. OUTPUTS & ECOSYSTEM TELEMETRY (parent directories are created automatically):
  --traj-out <FILE>         Write trajectory (.xtc for fixed-N; .dmtj required when --evap-z is active)
  --gro-out <FILE>          Write final structure (.gro)
  --top-out <FILE>          Write updated post-evaporation topology (.top)
  --checkpoint-out <FILE>   Write checksummed atomic restart checkpoint (.cpt)
  --telemetry-jsonl <FILE>  Stream live step telemetry (`dynamol.telemetry.v1` JSONL)
  --xvg-out <DIR>           Export GROMACS/Grace-compatible energy/temperature/box .xvg curves
  --molnova-scene <FILE>    Export 600 DPI 3D visualization handoff (`molnova.scene.v1` JSON)

QUICK COPY-PASTE EXAMPLES:
  # A) First 5-second test (generate starter files first with `dynamol init demo_job`):
  dynamol run --device auto --gro examples/quickstart/frame.gro --top examples/quickstart/system.top \\
    --mdp examples/quickstart/md.mdp --steps 100 --stride 10 --traj-out out/quick.xtc --gro-out out/final.gro

  # B) OPV thin-film in-situ chloroform evaporation on GPU:
  dynamol run --device auto --fast --gro wet_film.gro --top system.top \\
    --cutoff 1.0 --3dc --ewald-zfac 3.0 --z-walls --lincs --temp 330 --no-barostat \\
    --evap-z 5.6 --evap-every 25 --evap-template CF --steps 5000 --stride 50 \\
    --traj-out out/evap.dmtj --gro-out out/dried.gro --top-out out/dried.top"
    );
}

fn find_bundled_examples_dir() -> Option<PathBuf> {
    if let Ok(cwd) = env::current_dir() {
        let local = cwd.join("examples");
        if local.join("quickstart").join("frame.gro").is_file() {
            return Some(local);
        }
    }
    if let Ok(exe) = env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for cand in [
            exe_dir.join("examples"),
            exe_dir.join("..").join("examples"),
            exe_dir.join("..").join("..").join("..").join("examples"),
        ] {
            if cand.join("quickstart").join("frame.gro").is_file() {
                return cand.canonicalize().ok().or(Some(cand));
            }
        }
    }
    None
}

fn probe_nvidia_smi() -> Option<String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if line.is_empty() { None } else { Some(line) }
}

fn make_temp_dir(prefix: &str) -> Result<PathBuf, String> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create temporary directory {}: {e}", dir.display()))?;
    Ok(dir)
}

/// `dynamol doctor` / `dynamol --self-test`
pub fn run_doctor(args: &[String]) -> Result<(), String> {
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!(
            "usage: dynamol doctor [--json]
       dynamol --self-test [--json]

Checks CPU/CUDA backend readiness, NVIDIA GPU driver visibility, force-field search paths,
and executes a 3-stage self-contained physics & trajectory smoke test (zero files needed)."
        );
        return Ok(());
    }
    let mut want_json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => want_json = true,
            other => return Err(format!("unknown flag for `dynamol doctor`: {other}")),
        }
    }

    let exe_path = env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "dynamol".into());
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let compiled_cuda = cfg!(feature = "cuda");
    let cuda_devices: usize = {
        #[cfg(feature = "cuda")]
        {
            dynamol_cuda::resident::cuda_device_count().unwrap_or(0)
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    };
    let auto_device = resolve_auto_device(None);
    let smi_info = probe_nvidia_smi();
    let examples_dir = find_bundled_examples_dir();
    let gmxlib = env::var("GMXLIB").ok().filter(|s| !s.trim().is_empty());
    let inc_env = env::var("DYNAMOL_INCLUDE_PATH")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let t0 = Instant::now();
    let tmp_dir = make_temp_dir("dynamol_doctor")?;
    let result = (|| -> Result<Value, String> {
        // Check 1: Dual-Oracle f64 LJ single-point parity
        let lj_path = tmp_dir.join("dimer.lj");
        fs::write(&lj_path, EMBEDDED_DIMER_LJ)
            .map_err(|e| format!("write temp dimer.lj: {e}"))?;
        let (cell, positions, lj) = dynamol_cli::load(&lj_path)?;
        let sp_cpu = dynamol_cpu::evaluate(cell, &positions, lj)?;
        let sp_ora = dynamol_oracle::evaluate(cell, &positions, lj)?;
        let mut max_df = 0.0_f64;
        for (fc, fo) in sp_cpu.forces.iter().zip(sp_ora.forces.iter()) {
            for k in 0..3 {
                max_df = max_df.max((fc[k] - fo[k]).abs());
            }
        }
        if max_df > 1e-12 {
            return Err(format!(
                "Check 1 failed: CPU vs Oracle max force diff {max_df:.3e} > 1e-12"
            ));
        }

        // Check 2: Charged molecular SPME MD + .xtc + .cpt write via current binary
        let gro_path = tmp_dir.join("frame.gro");
        let top_path = tmp_dir.join("system.top");
        let mdp_path = tmp_dir.join("md.mdp");
        let xtc_path = tmp_dir.join("out").join("doctor.xtc");
        let cpt_path = tmp_dir.join("out").join("doctor.cpt");
        fs::write(&gro_path, EMBEDDED_QUICK_GRO).map_err(|e| e.to_string())?;
        fs::write(&top_path, EMBEDDED_QUICK_TOP).map_err(|e| e.to_string())?;
        fs::write(&mdp_path, EMBEDDED_QUICK_MDP).map_err(|e| e.to_string())?;

        let run_args = vec![
            "--device".to_string(),
            auto_device.to_string(),
            "--gro".to_string(),
            gro_path.display().to_string(),
            "--top".to_string(),
            top_path.display().to_string(),
            "--mdp".to_string(),
            mdp_path.display().to_string(),
            "--steps".to_string(),
            "20".to_string(),
            "--stride".to_string(),
            "5".to_string(),
            "--traj-out".to_string(),
            xtc_path.display().to_string(),
            "--checkpoint-out".to_string(),
            cpt_path.display().to_string(),
        ];
        let exe = env::current_exe().map_err(|e| e.to_string())?;
        let out_md = Command::new(&exe)
            .arg("run")
            .args(&run_args)
            .output()
            .map_err(|e| format!("spawn dynamol run: {e}"))?;
        if !out_md.status.success() {
            return Err(format!(
                "Check 2 (SPME MD) failed: {}",
                String::from_utf8_lossy(&out_md.stderr)
            ));
        }
        if !xtc_path.is_file() || !cpt_path.is_file() {
            return Err("Check 2 failed: expected .xtc and .cpt outputs were not created".into());
        }

        // Check 3: Streaming trajectory analyze -> Origin CSV export
        let csv_dir = tmp_dir.join("out").join("csv");
        let out_an = Command::new(&exe)
            .args([
                "analyze",
                &xtc_path.display().to_string(),
                "--top",
                &top_path.display().to_string(),
                "--z-bins",
                "10",
                "--rdf-rmax",
                "1.0",
                "--rdf-bins",
                "20",
                "--csv-dir",
                &csv_dir.display().to_string(),
            ])
            .output()
            .map_err(|e| format!("spawn dynamol analyze: {e}"))?;
        if !out_an.status.success() || !csv_dir.join("rho_z.csv").is_file() {
            return Err(format!(
                "Check 3 (trajectory analyze) failed: {}",
                String::from_utf8_lossy(&out_an.stderr)
            ));
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(json!({
            "status": "PASS",
            "version": env!("CARGO_PKG_VERSION"),
            "binary": exe_path,
            "compiled_cuda_feature": compiled_cuda,
            "cuda_device_count": cuda_devices,
            "auto_selected_device": auto_device,
            "nvidia_smi": smi_info,
            "cpu_logical_threads": threads,
            "bundled_examples_dir": examples_dir.as_ref().map(|p| p.display().to_string()),
            "gmxlib": gmxlib,
            "dynamol_include_path": inc_env,
            "checks": {
                "dual_oracle_lj_f64_max_force_diff": max_df,
                "spme_md_and_checkpoint": "PASS",
                "streaming_analyze_csv": "PASS"
            },
            "elapsed_ms": (elapsed_ms * 10.0).round() / 10.0
        }))
    })();
    let _ = fs::remove_dir_all(&tmp_dir);
    let report = result?;

    if want_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "========================================================================
  DynaMol v{} - Environment Doctor & Scientific Self-Test
========================================================================",
            env!("CARGO_PKG_VERSION")
        );
        println!("  Executable       : {}", report["binary"].as_str().unwrap_or(""));
        println!(
            "  Compiled Engine  : {}",
            if compiled_cuda {
                "Rust f64 CPU + NVIDIA CUDA GPU (--features cuda)"
            } else {
                "Rust Multi-Core f64 CPU (portable build)"
            }
        );
        println!("  CPU Threads      : {threads} logical cores");
        match (&smi_info, compiled_cuda, cuda_devices) {
            (Some(gpu), true, n) if n > 0 => {
                println!("  NVIDIA GPU       : {gpu} ({n} CUDA device ready -> `--device auto` uses CUDA)");
            }
            (Some(gpu), false, _) => {
                println!(
                    "  NVIDIA GPU       : {gpu} detected, but current binary is CPU-only (use `-cuda` release or `--features cuda`)"
                );
            }
            _ => {
                println!("  NVIDIA GPU       : None detected (`--device auto` uses multi-core f64 CPU)");
            }
        }
        let clean_ex = examples_dir.as_ref().map(|p| {
            let s = p.display().to_string();
            s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
        });
        println!(
            "  Bundled Examples : {}",
            clean_ex.unwrap_or_else(|| "Embedded built-in quickstart fixtures (run `dynamol init` to unpack)".into())
        );
        println!("------------------------------------------------------------------------");
        println!(
            "  [PASS 1/3] Dual-Oracle f64 LJ Force Parity  (max |dF| = {:.2e} kJ/mol/nm)",
            report["checks"]["dual_oracle_lj_f64_max_force_diff"]
                .as_f64()
                .unwrap_or(0.0)
        );
        println!(
            "  [PASS 2/3] Charged SPME MD + .xtc + .cpt    (device = {auto_device}, 20 steps)"
        );
        println!("  [PASS 3/3] Streaming Trajectory CSV Export  (rho_z.csv, rdf.csv)");
        println!("------------------------------------------------------------------------");
        println!(
            "  [PASS] All 3/3 checks succeeded in {:.1} ms! Ready for production.",
            report["elapsed_ms"].as_f64().unwrap_or(0.0)
        );
        println!("  Next: run `dynamol demo` for a live tour, or `dynamol init my_job` to create inputs.");
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    let entries = fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let sp = entry.path();
        let dp = dst.join(entry.file_name());
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else {
            fs::copy(&sp, &dp).map_err(|e| format!("copy {} -> {}: {e}", sp.display(), dp.display()))?;
        }
    }
    Ok(())
}

/// `dynamol init [DIR] [--kit quickstart|opv-fullatom]`
pub fn run_init(args: &[String]) -> Result<(), String> {
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!(
            "usage: dynamol init [TARGET_DIR] [--kit quickstart|opv-fullatom] [--force]

Creates a ready-to-run starter directory with real GROMACS inputs (.gro, .top, .mdp, workflow.json)
so you can test DynaMol immediately even when installed via `pip` or `npx` in an empty folder.

KITS:
  quickstart    Small charged flexible molecular mixture (runs in <1s on any CPU or GPU) [default]
  opv-fullatom  3,512-atom explicit-alkyl PM6:Y6 + CHCl3 thin-film evaporation & KPM-TLT kit"
        );
        return Ok(());
    }

    let mut target_dir: Option<PathBuf> = None;
    let mut kit = String::from("quickstart");
    let mut force = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--kit" => {
                let val = args.get(i + 1).ok_or("missing value for --kit")?;
                kit = val.to_ascii_lowercase();
                i += 2;
            }
            "--force" => {
                force = true;
                i += 1;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown flag for `dynamol init`: {flag}"));
            }
            pos => {
                if target_dir.is_some() {
                    return Err(format!("unexpected extra positional argument: {pos}"));
                }
                target_dir = Some(PathBuf::from(pos));
                i += 1;
            }
        }
    }

    let out_dir = target_dir.unwrap_or_else(|| {
        if kit == "opv-fullatom" {
            PathBuf::from("dynamol_opv_fullatom")
        } else {
            PathBuf::from("dynamol_quickstart")
        }
    });

    match kit.as_str() {
        "quickstart" | "basic" => {}
        "opv-fullatom" | "opv" => {
            let Some(ex_dir) = find_bundled_examples_dir() else {
                return Err(
                    "Bundled `examples/opv_pm6_y6_fullatom` was not found next to the binary. Run `dynamol --download-only` via pip/npx or use `--kit quickstart`."
                        .into(),
                );
            };
            let src_kit = ex_dir.join("opv_pm6_y6_fullatom");
            if !src_kit.join("wet_film.gro").is_file() {
                return Err(format!("missing kit files in {}", src_kit.display()));
            }
        }
        other => {
            return Err(format!(
                "unknown --kit '{other}' (expected `quickstart` or `opv-fullatom`)"
            ));
        }
    }

    if out_dir.exists() && !force {
        let non_empty = fs::read_dir(&out_dir)
            .ok()
            .and_then(|mut it| it.next())
            .is_some();
        if non_empty {
            return Err(format!(
                "target directory '{}' already exists and is non-empty (pass --force to overwrite)",
                out_dir.display()
            ));
        }
    }
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;

    let d_str = out_dir.display();
    match kit.as_str() {
        "quickstart" | "basic" => {
            fs::write(out_dir.join("frame.gro"), EMBEDDED_QUICK_GRO).map_err(|e| e.to_string())?;
            fs::write(out_dir.join("system.top"), EMBEDDED_QUICK_TOP).map_err(|e| e.to_string())?;
            fs::write(out_dir.join("md.mdp"), EMBEDDED_QUICK_MDP).map_err(|e| e.to_string())?;
            fs::write(out_dir.join("workflow.json"), QUICKSTART_WORKFLOW_JSON)
                .map_err(|e| e.to_string())?;
            let guide = format!(
                "# DynaMol Quickstart Workspace\n\nRun these 3 commands in order:\n\n```bash\n# 1. Inspect topology & atom counts\ndynamol inspect --gro {d_str}/frame.gro --top {d_str}/system.top\n\n# 2. Run 100 steps of charged SPME MD (auto-uses GPU or CPU)\ndynamol run --device auto --gro {d_str}/frame.gro --top {d_str}/system.top --mdp {d_str}/md.mdp --steps 100 --stride 10 --traj-out {d_str}/outputs/traj.xtc --gro-out {d_str}/outputs/final.gro\n\n# 3. Analyze trajectory & export Origin-ready CSV tables\ndynamol analyze {d_str}/outputs/traj.xtc --top {d_str}/system.top --csv-dir {d_str}/outputs/csv\n```\n"
            );
            fs::write(out_dir.join("RUN_ME_FIRST.md"), guide).map_err(|e| e.to_string())?;
            println!("[OK] Created DynaMol quickstart workspace in: {d_str}");
            println!("\nCopy & run these 3 commands next:");
            println!("  1) dynamol inspect --gro {d_str}/frame.gro --top {d_str}/system.top");
            println!(
                "  2) dynamol run --device auto --gro {d_str}/frame.gro --top {d_str}/system.top --mdp {d_str}/md.mdp --steps 100 --stride 10 --traj-out {d_str}/outputs/traj.xtc --gro-out {d_str}/outputs/final.gro"
            );
            println!(
                "  3) dynamol analyze {d_str}/outputs/traj.xtc --top {d_str}/system.top --csv-dir {d_str}/outputs/csv"
            );
        }
        "opv-fullatom" | "opv" => {
            let Some(ex_dir) = find_bundled_examples_dir() else {
                return Err(
                    "Bundled `examples/opv_pm6_y6_fullatom` was not found next to the binary. Run `dynamol --download-only` via pip/npx or use `--kit quickstart`."
                        .into(),
                );
            };
            let src_kit = ex_dir.join("opv_pm6_y6_fullatom");
            if !src_kit.join("wet_film.gro").is_file() {
                return Err(format!("missing kit files in {}", src_kit.display()));
            }
            copy_dir_recursive(&src_kit, &out_dir)?;
            println!("[OK] Unpacked 3,512-atom explicit-alkyl PM6:Y6 + CHCl3 OPV kit into: {d_str}");
            println!("\nCopy & run these commands next:");
            println!(
                "  1) dynamol run --device auto --fast --gro {d_str}/wet_film.gro --top {d_str}/system.top --cutoff 1.0 --3dc --ewald-zfac 3.0 --z-walls --lincs --temp 330 --no-barostat --evap-z 5.6 --evap-every 25 --evap-template CF --steps 1000 --stride 25 --traj-out {d_str}/outputs/evap.dmtj --gro-out {d_str}/outputs/dried.gro --top-out {d_str}/outputs/dried.top"
            );
            println!(
                "  2) dynamol transport {d_str}/outputs/evap.dmtj --top {d_str}/outputs/dried.top --ndx {d_str}/index.ndx --donor-group Donor --acceptor-group Acceptor --polarizable --dynamic-disorder --kmc-mode all --csv-dir {d_str}/outputs/transport_csv"
            );
        }
        other => {
            return Err(format!(
                "unknown --kit '{other}' (expected `quickstart` or `opv-fullatom`)"
            ));
        }
    }
    Ok(())
}

/// `dynamol demo [--out-dir DIR] [--device auto|cpu|cuda]`
pub fn run_demo(args: &[String]) -> Result<(), String> {
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!(
            "usage: dynamol demo [--out-dir DIR] [--device auto|cpu|cuda]

Zero-configuration 1-command live demonstration! Unpacks a self-contained charged molecular
system into `./dynamol_demo_output` (or --out-dir), runs energy minimization + SPME MD +
streaming trajectory analysis, and prints a human-readable summary of every output file."
        );
        return Ok(());
    }

    let mut out_dir = PathBuf::from("dynamol_demo_output");
    let mut device = String::from("auto");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                out_dir = PathBuf::from(args.get(i + 1).ok_or("missing value for --out-dir")?);
                i += 2;
            }
            "--device" => {
                device = args
                    .get(i + 1)
                    .ok_or("missing value for --device")?
                    .to_ascii_lowercase();
                i += 2;
            }
            other => return Err(format!("unknown flag for `dynamol demo`: {other}")),
        }
    }

    if !matches!(device.as_str(), "auto" | "cpu" | "cuda") {
        return Err(format!(
            "unknown --device '{device}' (expected auto|cpu|cuda)"
        ));
    }

    let resolved = if device == "auto" {
        resolve_auto_device(None).to_string()
    } else {
        device
    };

    let inputs_dir = out_dir.join("inputs");
    let csv_dir = out_dir.join("csv");
    fs::create_dir_all(&inputs_dir).map_err(|e| e.to_string())?;
    fs::create_dir_all(&csv_dir).map_err(|e| e.to_string())?;

    let gro_path = inputs_dir.join("frame.gro");
    let top_path = inputs_dir.join("system.top");
    let mdp_path = inputs_dir.join("md.mdp");
    fs::write(&gro_path, EMBEDDED_QUICK_GRO).map_err(|e| e.to_string())?;
    fs::write(&top_path, EMBEDDED_QUICK_TOP).map_err(|e| e.to_string())?;
    fs::write(&mdp_path, EMBEDDED_QUICK_MDP).map_err(|e| e.to_string())?;

    let traj_path = out_dir.join("demo_traj.xtc");
    let final_gro = out_dir.join("final_300k.gro");
    let cpt_path = out_dir.join("restart.cpt");
    let xvg_dir = out_dir.join("xvg");

    println!(
        "==> [1/2] Running DynaMol SPME Molecular Dynamics (device = {resolved}, 100 steps @ 300 K)..."
    );
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let mut run_cmd = Command::new(&exe);
    run_cmd.args([
        "run",
        "--device",
        &resolved,
        "--gro",
        &gro_path.display().to_string(),
        "--top",
        &top_path.display().to_string(),
        "--mdp",
        &mdp_path.display().to_string(),
        "--minimize-steps",
        "15",
        "--steps",
        "100",
        "--stride",
        "10",
        "--traj-out",
        &traj_path.display().to_string(),
        "--gro-out",
        &final_gro.display().to_string(),
        "--checkpoint-out",
        &cpt_path.display().to_string(),
        "--xvg-out",
        &xvg_dir.display().to_string(),
    ]);
    if resolved == "cuda" {
        run_cmd.arg("--fast");
    }
    let md_out = run_cmd.output().map_err(|e| format!("spawn run: {e}"))?;
    if !md_out.status.success() {
        return Err(format!(
            "demo MD step failed:\n{}",
            String::from_utf8_lossy(&md_out.stderr)
        ));
    }
    let md_json: Value = serde_json::from_slice(&md_out.stdout)
        .map_err(|e| format!("parse MD JSON summary: {e}"))?;

    println!("==> [2/2] Running Streaming Trajectory Analysis -> Origin CSV tables...");
    let an_out = Command::new(&exe)
        .args([
            "analyze",
            &traj_path.display().to_string(),
            "--top",
            &top_path.display().to_string(),
            "--z-bins",
            "15",
            "--rdf-rmax",
            "1.2",
            "--rdf-bins",
            "40",
            "--csv-dir",
            &csv_dir.display().to_string(),
        ])
        .output()
        .map_err(|e| format!("spawn analyze: {e}"))?;
    if !an_out.status.success() {
        return Err(format!(
            "demo analyze step failed:\n{}",
            String::from_utf8_lossy(&an_out.stderr)
        ));
    }

    let u0 = md_json["initial_energies_kj_mol"]["total_potential"]
        .as_f64()
        .unwrap_or(0.0);
    let ns_day = md_json["ns_per_day"].as_f64().unwrap_or(0.0);
    let wall_ms = md_json["wall_ms"].as_f64().unwrap_or(0.0);

    println!("\n========================================================================");
    println!("  [SUCCESS] DynaMol Live Demo Completed ({wall_ms:.1} ms, {ns_day:.1} ns/day)");
    println!("========================================================================");
    println!("  Initial Potential : {u0:.4} kJ/mol");
    println!("  Inputs Used       : {}", inputs_dir.display());
    println!("  Trajectory (.xtc) : {}", traj_path.display());
    println!("  Final Structure   : {}", final_gro.display());
    println!("  Restart (.cpt)    : {}", cpt_path.display());
    println!("  Origin CSV Tables : {} (rho_z.csv, rdf.csv, time_series.csv, ...)", csv_dir.display());
    println!("  Grace XVG Curves  : {}", xvg_dir.display());
    println!("------------------------------------------------------------------------");
    println!("  Want a full 3,512-atom OPV thin-film evaporation workspace next?");
    println!("    dynamol init my_opv_film --kit opv-fullatom");
    Ok(())
}
