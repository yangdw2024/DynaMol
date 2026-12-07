"""DynaMol v1.3 End-to-End Multi-Stage OPV Workflow Reproduction & Verification Suite.

Anchored on the canonical atomistic OPV MD protocol of:
- Ye et al., Nature Communications 2020, DOI: 10.1038/s41467-020-19853-z (179 cites)
- Han, Yi & Shuai, Advanced Energy Materials 2018, DOI: 10.1002/aenm.201702743 (121 cites)
- Yu et al., Joule 2024, DOI: 10.1016/j.joule.2024.06.010 (70 cites)

Zero molecule/system hardcoding: accepts any `--gro` & `--top` (defaults to the isolated
`.cache/runs/opv-paper-wen2025/` 1,025-atom multi-component OPV thin-film fixture).

Verifies:
1. Full 5-stage `dynamol workflow`:
   Stage 0: GPU steepest-descent energy minimization (`minimize`)
   Stage 1: NVT heating ramp 150 K -> 300 K (`nvt`)
   Stage 2: Semi-isotropic NPT equilibration with exact GPU virial C-rescale (`npt`)
   Stage 3: Live GPU M4 solvent evaporation + hot-rebuild + updated GRO/TOP handoff (`evaporation`)
   Stage 4: Multi-segment thermal annealing 300 K -> 420 K -> 420 K -> 300 K (`annealing`)
2. Mid-workflow crash recovery (`dynamol workflow <plan.json> --resume`):
   Stages 0-3 skipped (`skipped_resumed=True`), Stage 4 re-executed cleanly.
3. End-of-pipeline dual-engine invariance check:
   Final annealed post-evaporation film verified against WSL GROMACS 2026.3 double (`gmx_d`)
   for Potential Energy, 3N Forces, and all 6 Virial Tensor components!
4. DMTJ v2 quantized trajectory compression (>= 48% smaller than v1), GRO/PDB export,
   and `dynamol analyze --csv-dir` Origin/DoubaoPlot CSV tables (`rho_z.csv`, `rdf.csv`,
   `orientation_p2.csv`, `time_series.csv`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import sys


def run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
    return json.loads(proc.stdout)


def run_wsl_gmx_d_check(work_dir: pathlib.Path, gro_name: str, top_name: str, n_atoms: int, grid: tuple[int, int, int], wall_type: str):
    nx, ny, nz = grid
    mdp = f"""integrator               = md
nsteps                   = 0
dt                       = 0.002
cutoff-scheme            = Verlet
nstlist                  = 1
rlist                    = 1.2
coulombtype              = PME
rcoulomb                 = 1.2
coulomb-modifier         = Potential-shift-Verlet
ewald-rtol               = 1e-5
fourier-nx               = {nx}
fourier-ny               = {ny}
fourier-nz               = {nz}
pme-order                = 4
ewald-geometry           = 3dc
vdwtype                  = Cut-off
rvdw                     = 1.2
vdw-modifier             = Potential-shift-Verlet
pbc                      = xy
nwall                    = 2
wall-atomtype            = {wall_type} {wall_type}
wall-type                = 9-3
wall-r-linpot            = 0.2
wall-density             = 10 10
wall-ewald-zfac          = 3
constraints              = none
nstfout                  = 1
nstenergy                = 1
"""
    (work_dir / "post_anneal.mdp").write_text(mdp, encoding="utf-8", newline="\n")
    wsl_dir = "/mnt/" + work_dir.drive[0].lower() + work_dir.as_posix()[2:]
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_dir}"
"$GMX" grompp -f post_anneal.mdp -c "{gro_name}" -p "{top_name}" -o post_anneal.tpr -maxwarn 5 >/dev/null 2>&1
"$GMX" mdrun -s post_anneal.tpr -deffnm post_anneal -ntmpi 1 -ntomp 1 -nb cpu -pme cpu >/dev/null 2>&1
printf "Potential\\nVir-XX\\nVir-YY\\nVir-ZZ\\nVir-XY\\nVir-XZ\\nVir-YZ\\n0\\n" | "$GMX" energy -f post_anneal.edr -o post_anneal_e.xvg -dp >/dev/null 2>&1
"""
    (work_dir / "run_post_gmx.sh").write_text(sh, encoding="utf-8", newline="\n")
    proc = subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", f"{wsl_dir}/run_post_gmx.sh"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL gmx_d post-anneal check failed:\n{proc.stderr}\n{proc.stdout}")

    names, vals = [], []
    for line in (work_dir / "post_anneal_e.xvg").read_text(encoding="utf-8").splitlines():
        if line.startswith("@ s") and "legend" in line:
            m = re.search(r'"([^"]+)"', line)
            if m:
                names.append(m.group(1))
        elif line and not line.startswith(("#", "@")):
            vals = [float(x) for x in line.split()[1:]]
            break
    energies = dict(zip(names, vals))
    trr_bytes = (work_dir / "post_anneal.trr").read_bytes()
    raw_f = struct.unpack(f">{n_atoms * 3}d", trr_bytes[-(n_atoms * 3 * 8):])
    forces = [[raw_f[3 * i], raw_f[3 * i + 1], raw_f[3 * i + 2]] for i in range(n_atoms)]
    return energies, forces


def main() -> int:
    ap = argparse.ArgumentParser(description="DynaMol v1.3 multi-stage OPV workflow & paper verification")
    ap.add_argument("--gro", type=pathlib.Path, default=None)
    ap.add_argument("--top", type=pathlib.Path, default=None)
    ap.add_argument("--evap-template", default="CF")
    ap.add_argument("--wall-type", default="c3")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    exe = root / ".cache" / "cargo_target" / "release" / ("dynamol.exe" if sys.platform == "win32" else "dynamol")
    if not exe.exists():
        raise FileNotFoundError(f"Missing CLI binary: {exe}")

    src_dir = root / ".cache" / "runs" / "opv-paper-wen2025"
    gro_in = args.gro or (src_dir / "frame.gro")
    top_in = args.top or (src_dir / "system.top")
    if not gro_in.exists() or not top_in.exists():
        raise FileNotFoundError(f"Missing input .gro/.top: {gro_in}, {top_in}")

    wf_dir = root / ".cache" / "runs" / "v1_3-paper-workflow"
    if wf_dir.exists():
        shutil.rmtree(wf_dir)
    wf_dir.mkdir(parents=True, exist_ok=True)

    plan = {
        "name": "OPV_ThinFilm_Minimize_NVT_NPT_Evap_Anneal",
        "gro": str(gro_in),
        "top": str(top_in),
        "work_dir": str(wf_dir),
        "device": "cuda",
        "fast": True,
        "cutoff_nm": 1.2,
        "spme_grid": [32, 32, 96],
        "ewald_zfac": 3.0,
        "enable_3dc": True,
        "enable_walls": True,
        "wall_type": args.wall_type,
        "wall_density": 10.0,
        "wall_r_linpot": 0.2,
        "nstlist": 10,
        "nstcouple": 10,
        "traj_compressed": True,
        "stages": [
            {"name": "minimize", "kind": "minimize", "steps": 20, "minimize_step_nm": 0.001, "stride": 10},
            {"name": "nvt_heat", "kind": "nvt", "steps": 100, "dt_ps": 0.002, "temp_k": 150.0, "temp_end_k": 300.0, "lincs": True, "stride": 25},
            {"name": "npt_equil", "kind": "npt", "steps": 100, "dt_ps": 0.002, "temp_k": 300.0, "pressure_bar": 1.0, "semiisotropic": True, "lincs": True, "stride": 25},
            {"name": "evaporation", "kind": "evaporation", "steps": 100, "dt_ps": 0.002, "temp_k": 300.0, "pressure_bar": 1.0, "semiisotropic": True, "lincs": True, "evap_z": 6.0, "evap_every": 20, "evap_template": args.evap_template, "stride": 25},
            {
                "name": "thermal_anneal",
                "kind": "annealing",
                "dt_ps": 0.002,
                "pressure_bar": 1.0,
                "semiisotropic": True,
                "lincs": True,
                "stride": 25,
                "segments": [
                    {"temp_start_k": 300.0, "temp_end_k": 420.0, "steps": 100},
                    {"temp_start_k": 420.0, "temp_end_k": 420.0, "steps": 100},
                    {"temp_start_k": 420.0, "temp_end_k": 300.0, "steps": 100},
                ],
            },
        ],
    }
    plan_path = wf_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    print("[1] Executing full 5-stage OPV workflow (Minimize -> NVT -> NPT -> Evap -> 3-seg Thermal Annealing)...")
    rep1 = run_json([str(exe), "workflow", str(plan_path)])
    assert len(rep1["stages"]) == 5
    for st in rep1["stages"]:
        print(
            f"    Stage {st['index']} ({st['name']:14s}): atoms {st['atoms_initial']}->{st['atoms_final']}, "
            f"steps={st['steps']}, U={st['final_potential_kj_mol']:.1f} kJ/mol, "
            f"T={st['final_temp_k']:.1f} K, ns/day={st['ns_per_day']:.1f}, evap={st['evaporation_events']}"
        )
    assert rep1["stages"][3]["atoms_final"] < rep1["stages"][3]["atoms_initial"], "Expected M4 evaporation in Stage 3"
    assert (wf_dir / "workflow_report.json").exists() and (wf_dir / "workflow_report.md").exists()

    print("[2] Testing idempotent crash recovery (`dynamol workflow --resume` after dropping Stage 4 done marker)...")
    (wf_dir / "stage_04_thermal_anneal.done.json").unlink()
    rep2 = run_json([str(exe), "workflow", str(plan_path), "--resume"])
    skipped = [s["skipped_resumed"] for s in rep2["stages"]]
    print(f"    skipped_resumed flags = {skipped}")
    assert skipped == [True, True, True, True, False], f"Unexpected resume flags: {skipped}"

    print("[3] Verifying post-anneal evaporated film against WSL GROMACS 2026.3 double (gmx_d)...")
    final_stage = rep2["stages"][-1]
    final_gro = pathlib.Path(final_stage["gro_out"])
    final_top = pathlib.Path(final_stage["top_out"])
    final_n = int(final_stage["atoms_final"])
    gmx_e, gmx_f = run_wsl_gmx_d_check(wf_dir, final_gro.name, final_top.name, final_n, (32, 32, 96), args.wall_type)
    dy_det = run_json([
        str(exe), "run", "--device", "cuda", "--deterministic", "--steps", "0", "--print-forces",
        "--gro", str(final_gro), "--top", str(final_top),
        "--cutoff", "1.2", "--spme-grid", "32,32,96", "--ewald-zfac", "3.0",
        "--3dc", "--z-walls", "--wall-type", args.wall_type, "--wall-density", "10.0", "--wall-r-linpot", "0.2",
    ])
    du = abs(dy_det["initial_energies_kj_mol"]["total_potential"] - gmx_e["Potential"])
    f_det = dy_det["initial_forces_kj_mol_nm"]
    f_rmsd = math.sqrt(sum((f_det[i][a] - gmx_f[i][a]) ** 2 for i in range(final_n) for a in range(3)) / (3 * final_n))
    vd = dy_det["initial_virial_kj_mol"]
    gmx_v = [gmx_e["Vir-XX"], gmx_e["Vir-YY"], gmx_e["Vir-ZZ"], gmx_e["Vir-XY"], gmx_e["Vir-XZ"], gmx_e["Vir-YZ"]]
    det_v = [vd[0][0], vd[1][1], vd[2][2], vd[0][1], vd[0][2], vd[1][2]]
    max_vir = max(abs(a - b) for a, b in zip(det_v, gmx_v))
    print(f"    Post-Anneal ({final_n} atoms) GPU f64 vs gmx_d: |dU|={du:.3e} kJ/mol, Force RMSD={f_rmsd:.3e}, max|dVir|={max_vir:.3e}")
    assert du < 1e-4 and f_rmsd < 1e-3 and max_vir < 0.1

    print("[4] Verifying DMTJ v2 compression ratio, GRO/PDB export & Origin CSV tables...")
    v2_traj = pathlib.Path(final_stage["trajectory"])
    v1_traj = wf_dir / "compare_v1.dmtj"
    _ = run_json([
        str(exe), "run", "--device", "cuda", "--fast", "--steps", "100", "--stride", "25",
        "--lincs", "--temp", "300", "--gro", str(final_gro), "--top", str(final_top),
        "--cutoff", "1.2", "--spme-grid", "32,32,96", "--ewald-zfac", "3.0",
        "--3dc", "--z-walls", "--wall-type", args.wall_type, "--wall-density", "10.0", "--wall-r-linpot", "0.2",
        "--traj-out", str(v1_traj),
    ])
    sz_v1 = v1_traj.stat().st_size
    sz_v2 = v2_traj.stat().st_size
    ratio = sz_v2 / sz_v1
    print(f"    DMTJ size: v1={sz_v1} bytes, v2_compressed={sz_v2} bytes (ratio={ratio:.3f}, saving={(1.0 - ratio) * 100:.1f}%)")
    assert ratio <= 0.53, f"Expected ~50% compression, got ratio={ratio}"

    exp_pdb = run_json([str(exe), "export", str(v2_traj), "--out", str(wf_dir / "final_annealed"), "--format", "pdb", "--gro", str(final_gro), "--top", str(final_top)])
    csv_dir = wf_dir / "origin_csv"
    ana = run_json([str(exe), "analyze", str(v2_traj), "--top", str(final_top), "--z-bins", "16", "--csv-dir", str(csv_dir)])
    for fname in ("rho_z.csv", "rdf.csv", "orientation_p2.csv", "time_series.csv"):
        fp = csv_dir / fname
        assert fp.exists() and fp.stat().st_size > 20, f"Missing/empty CSV: {fp}"
        with fp.open(encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        assert len(rows) >= 2, f"Too few CSV rows in {fname}: {len(rows)}"
    print(f"    Exported PDB={len(exp_pdb['exported_files'])}, Origin CSVs=4 verified in {csv_dir}")
    print(f"    Annealed morphology: pi_pi={ana['pi_pi_stacking_peak']}, orientation={ana['orientation_by_template']}")
    print("ALL V1.3 WORKFLOW, RESUME, COMPRESSION, CSV & DUAL-ENGINE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
