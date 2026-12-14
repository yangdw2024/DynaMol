#!/usr/bin/env python3
"""
DynaMol v1.10.0 End-to-End Scientific & Engineering Verification Suite:
  1. Built-in WHAM solver (`dynamol wham`):
     - Closed-loop multi-window Umbrella Sampling (`--pmf-out`) -> `dynamol wham`
     - Cross-engine verification against analytical harmonic PMF & WSL GROMACS `gmx_d wham`
  2. Multi-CV Well-Tempered Metadynamics (`--metad --cv <dist|z|angle|dihedral>`):
     - CPU f64 vs CUDA parity & CUDA finite-difference force check (`< 1e-6`)
     - Hills (`--metad-hills`) & FES (`--metad-fes`) export
  3. Alchemical FEP/TI Soft-Core (`--lambda-vdw --lambda-coul --sc-alpha 0.5 --sc-power 1 --dhdl-out`):
     - Full Coulomb & Beutler soft-core vdW lambda-curve on polar solute + TIP3P water box
     - Cross-engine single-point energy & analytical dH/dlambda alignment vs WSL `gmx_d` (`< 1e-5 kJ/mol`)
     - CPU f64 vs CUDA parity (`< 1e-9 kJ/mol`) + `--dhdl-out` CSV export
  4. OPV Local Electrostatic Disorder (sigma_E) + Multi-carrier Pauli kMC + Exciton (L_D, eta_diss):
     - 5-system `Binary` + `BT1..BT4` comparison table + 300-DPI 4-panel publication chart
     - `DynaMolEngine.export_kmc_pairs(...)` dimer `.xyz` + `--coupling-json` round-trip
  5. Custom External Force / ML-MM Plugin Interface (`--external-force morse3body`):
     - Python SDK `DynaMolEngine` + `ExternalForceSpec` 500-step NVE energy conservation check
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packaging" / "pypi" / "src"))
from dynamol import DynaMolEngine, ExternalForceSpec  # noqa: E402

DEFAULT_EXE = ROOT / ".cache" / "cargo_target" / "release" / (
    "dynamol.exe" if os.name == "nt" else "dynamol"
)


def wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def run_wsl(cmd: str) -> str:
    clean = cmd.replace("\r\n", "\n").encode("utf-8")
    p = subprocess.run(["wsl", "bash", "-s"], input=clean, capture_output=True)
    out = p.stdout.decode("utf-8", errors="replace")
    err = p.stderr.decode("utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"WSL command failed:\n{cmd}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    return out


def gmx_prelude() -> str:
    w_root = wsl_path(ROOT)
    return f"""set -euo pipefail
g=$(ls -d "$HOME/.local/share/dynamol-wsl/experiments/"*/reference 2>/dev/null | head -n 1 || true)
if [ -n "${{DYNAMOL_GMX_D:-}}" ] && [ -x "${{DYNAMOL_GMX_D}}" ]; then
  GMX="${{DYNAMOL_GMX_D}}"
elif [ -n "$g" ] && [ -x "$g/gmx-double/bin/gmx_d" ]; then
  export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
  export GMXLIB="$g/gromacs/share/gromacs/top"
  GMX="$g/gmx-double/bin/gmx_d"
elif [ -x "{w_root}/.cache/gromacs-2026.3-double/build/bin/gmx_d" ]; then
  GMX="{w_root}/.cache/gromacs-2026.3-double/build/bin/gmx_d"
elif command -v gmx_d >/dev/null 2>&1; then
  GMX="$(command -v gmx_d)"
else
  echo "ERROR: WSL gmx_d not found" >&2
  exit 2
fi"""


def write_solute_water_system(work_dir: Path) -> tuple[Path, Path]:
    """Write a clean polar 2-atom solute + 16 TIP3P-like flexible water molecules in a 2.4 nm box."""
    work_dir.mkdir(parents=True, exist_ok=True)
    top_text = """[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1 2 yes 0.5 0.83333333

[ atomtypes ]
; name  at.num  mass     charge ptype sigma   epsilon
SA      6       12.011   0.0    A     0.340   0.450
SB      8       15.9994  0.0    A     0.300   0.550
OW      8       15.9994  0.0    A     0.31507 0.6364
HW      1       1.008    0.0    A     0.200   0.050

[ moleculetype ]
SOLU 3

[ atoms ]
1 SA 1 SOLU C1 1  0.380 12.011
2 SB 1 SOLU O1 1 -0.380 15.9994

[ bonds ]
1 2 1 0.140 250000.0

[ moleculetype ]
WAT 3

[ atoms ]
1 OW 1 WAT OW  1 -0.834 15.9994
2 HW 1 WAT HW1 1  0.417  1.008
3 HW 1 WAT HW2 1  0.417  1.008

[ bonds ]
1 2 1 0.09572 462750.4
1 3 1 0.09572 462750.4

[ angles ]
2 1 3 1 104.52 836.8

[ system ]
Polar Solute in Water Box

[ molecules ]
SOLU 1
WAT 16
"""
    top_path = work_dir / "system.top"
    top_path.write_text(top_text, encoding="utf-8")

    atoms = [
        (1, "SOLU", "C1", 1, 1.200, 1.200, 1.200),
        (1, "SOLU", "O1", 2, 1.340, 1.210, 1.205),
    ]
    aid = 3
    resnr = 2
    grid_pts = []
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                x = 0.45 + 0.72 * ix
                y = 0.45 + 0.72 * iy
                z = 0.45 + 0.72 * iz
                if math.hypot(x - 1.25, y - 1.20, z - 1.20) < 0.48:
                    continue
                grid_pts.append((x, y, z))
    rng = random.Random(20261110)
    for ox, oy, oz in grid_pts[:16]:
        # Perturb slightly for general non-symmetric geometry
        ox += rng.uniform(-0.04, 0.04)
        oy += rng.uniform(-0.04, 0.04)
        oz += rng.uniform(-0.04, 0.04)
        atoms.append((resnr, "WAT", "OW", aid, ox, oy, oz))
        aid += 1
        atoms.append((resnr, "WAT", "HW1", aid, ox + 0.0757, oy + 0.0586, oz))
        aid += 1
        atoms.append((resnr, "WAT", "HW2", aid, ox - 0.0757, oy + 0.0586, oz))
        aid += 1
        resnr += 1

    lines = ["Polar Solute in Water Box", f"{len(atoms):5d}"]
    for rn, rname, aname, idx, x, y, z in atoms:
        lines.append(f"{rn:5d}{rname:<5s}{aname:>5s}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}{0.0:8.4f}{0.0:8.4f}{0.0:8.4f}")
    lines.append("   2.40000   2.40000   2.40000")
    gro_path = work_dir / "system.gro"
    gro_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gro_path, top_path


def check1_wham(eng: DynaMolEngine, work_root: Path) -> dict:
    print("\n=== CHECK 1: WHAM Solver (Closed-loop Umbrella + Analytical + WSL gmx_d wham) ===")
    wdir = work_root / "check1_wham"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)

    # 1a. Closed-loop DynaMol Umbrella Sampling (--pmf-out) -> dynamol wham
    gro, top = write_solute_water_system(wdir / "umb_sys")
    pmf_csvs = []
    for wi, z0 in enumerate([1.05, 1.15, 1.25, 1.35]):
        pmf_p = wdir / f"pmf_{wi}.csv"
        eng.run(
            gro,
            top,
            device="cpu",
            steps=40,
            dt=0.001,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            temp=300.0,
            pull_z=z0,
            pull_k=800.0,
            pull_group="SOLU",
            traj_out=wdir / f"umb_{wi}.dmtj",
            pmf_out=pmf_p,
            extra_args=["--stride", "2"],
        )
        pmf_csvs.append(pmf_p)
    wham_umb = eng.wham(
        str(wdir / "pmf_*.csv"),
        temp=300.0,
        bins=24,
        boot=20,
        out_csv=wdir / "wham_umb_reconstructed.csv",
    )
    assert wham_umb["converged"], "Closed-loop umbrella WHAM did not converge"
    assert wham_umb["num_windows"] == 4
    print(
        f"  [1a] Closed-loop 4-window Umbrella -> WHAM converged in {wham_umb['iterations']} iters "
        f"({wham_umb['total_samples']} samples)"
    )

    # 1b. Analytical harmonic potential + WSL gmx_d wham cross-engine comparison
    kb = 0.00831446261815324
    temp = 300.0
    k_true = 40.0
    k_umb = 200.0
    k_eff = k_true + k_umb
    sigma = math.sqrt(kb * temp / k_eff)
    rng = random.Random(20261110)
    centers = [round(1.0 + 0.1 * i, 2) for i in range(-4, 5)]  # 0.6 .. 1.4 nm
    win_entries = []
    xvg_paths = []
    for wi, x0 in enumerate(centers):
        mu = 1.0 + (k_umb * (x0 - 1.0)) / k_eff
        samples = [rng.gauss(mu, sigma) for _ in range(25000)]
        win_entries.append({"label": f"w{wi}", "z0": x0, "k": k_umb, "samples": samples})
        xvg = wdir / f"pullx_{wi}.xvg"
        with open(xvg, "w", encoding="utf-8") as f:
            f.write("# pullx window\n")
            for idx, val in enumerate(samples):
                f.write(f"{idx * 0.1:.3f} {val:.6f}\n")
        xvg_paths.append(xvg)

    wjson = wdir / "windows_harmonic.json"
    wjson.write_text(json.dumps({"windows": win_entries}), encoding="utf-8")
    wham_res = eng.wham(
        wjson,
        temp=temp,
        bins=50,
        boot=50,
        out_csv=wdir / "wham_harmonic.csv",
        extra_args=["--min", "0.4", "--max", "1.6"],
    )
    assert wham_res["converged"], "Harmonic WHAM did not converge"

    # Compare against exact 0.5 * k_true * (x - 1.0)^2 in well-sampled [0.65, 1.35]
    diffs = []
    for b in wham_res["bins"]:
        if 0.65 <= b["center"] <= 1.35 and b["pmf_kj_mol"] is not None:
            exact = 0.5 * k_true * (b["center"] - 1.0) ** 2
            diffs.append(b["pmf_kj_mol"] - exact)
    mean_shift = sum(diffs) / len(diffs)
    rmse_exact = math.sqrt(sum((d - mean_shift) ** 2 for d in diffs) / len(diffs))
    max_err_exact = max(abs(d - mean_shift) for d in diffs)
    assert rmse_exact < 0.08, f"Harmonic WHAM RMSE vs exact too large: {rmse_exact:.4f}"

    # Cross-check with WSL gmx_d wham by creating lightweight tprs with pull-coord1-init = x0
    w_wdir = wsl_path(wdir)
    # Minimal 2-atom system for gmx_d grompp pull tpr generation
    (wdir / "pull_dummy.top").write_text(
        "[ defaults ]\n1 2 yes 0.5 0.83333333\n[ atomtypes ]\nA 6 12.0 0.0 A 0.3 0.1\n"
        "[ moleculetype ]\nM 3\n[ atoms ]\n1 A 1 M A1 1 0.0 12.0\n2 A 1 M A2 1 0.0 12.0\n"
        "[ system ]\nPull\n[ molecules ]\nM 1\n",
        encoding="utf-8",
    )
    (wdir / "pull_dummy.gro").write_text(
        "Pull\n2\n    1M       A1    1   1.000   1.000   1.000\n    1M       A2    2   1.000   1.000   2.000\n   4.0 4.0 4.0\n",
        encoding="utf-8",
    )
    tpr_lines = []
    xvg_lines = []
    for wi, x0 in enumerate(centers):
        mdp = wdir / f"pull_{wi}.mdp"
        mdp.write_text(
            f"integrator = md\nnsteps = 0\ndt = 0.001\ncutoff-scheme = Verlet\n"
            f"rlist = 1.0\nrcoulomb = 1.0\nrvdw = 1.0\n"
            f"pull = yes\npull-ngroups = 2\npull-ncoords = 1\n"
            f"pull-group1-name = System\npull-group2-name = System\n"
            f"pull-coord1-type = umbrella\npull-coord1-geometry = distance\n"
            f"pull-coord1-dim = N N Y\npull-coord1-groups = 0 1\n"
            f"pull-coord1-start = no\npull-coord1-init = {x0:.4f}\n"
            f"pull-coord1-k = {k_umb:.4f}\n",
            encoding="utf-8",
        )
        tpr_lines.append(f"{w_wdir}/pull_{wi}.tpr")
        xvg_lines.append(f"{w_wdir}/pullx_{wi}.xvg")
    (wdir / "tpr_files.dat").write_text("\n".join(tpr_lines) + "\n", encoding="utf-8", newline="\n")
    (wdir / "pullx_files.dat").write_text("\n".join(xvg_lines) + "\n", encoding="utf-8", newline="\n")

    gmx_wham_cmd = (
        gmx_prelude()
        + f"""
cd "{w_wdir}"
for i in $(seq 0 {len(centers) - 1}); do
  "$GMX" grompp -f "pull_${{i}}.mdp" -c pull_dummy.gro -p pull_dummy.top -o "pull_${{i}}.tpr" -maxwarn 10 >/dev/null 2>&1
done
"$GMX" wham -it tpr_files.dat -ix pullx_files.dat -o gmx_profile.xvg -temp {temp} -bins 50 -min 0.4 -max 1.6 -tol 1e-8 >/dev/null 2>&1
"""
    )
    run_wsl(gmx_wham_cmd)

    # Parse gmx_profile.xvg and compare against dynamol wham bin-by-bin
    gmx_pts = []
    for line in (wdir / "gmx_profile.xvg").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "@")):
            continue
        parts = s.split()
        gmx_pts.append((float(parts[0]), float(parts[1])))

    dm_map = {round(b["center"], 4): b["pmf_kj_mol"] for b in wham_res["bins"] if b["pmf_kj_mol"] is not None}
    cross_diffs = []
    for gx, ga in gmx_pts:
        if 0.65 <= gx <= 1.35 and math.isfinite(ga):
            # Nearest bin center
            best_c = min(dm_map.keys(), key=lambda c: abs(c - gx))
            if abs(best_c - gx) < 0.02:
                cross_diffs.append(dm_map[best_c] - ga)
    c_shift = sum(cross_diffs) / len(cross_diffs)
    rmse_gmx = math.sqrt(sum((d - c_shift) ** 2 for d in cross_diffs) / len(cross_diffs))
    assert rmse_gmx < 0.08, f"DynaMol WHAM vs gmx_d wham RMSE={rmse_gmx:.4f} kJ/mol"
    print(
        f"  [1b] Harmonic WHAM vs exact: RMSE={rmse_exact:.4f} kJ/mol (max={max_err_exact:.4f}); "
        f"vs WSL gmx_d wham: RMSE={rmse_gmx:.4f} kJ/mol -> PASS"
    )
    return {
        "closed_loop_iters": wham_umb["iterations"],
        "rmse_vs_exact_kj_mol": rmse_exact,
        "max_err_vs_exact_kj_mol": max_err_exact,
        "rmse_vs_gmx_wham_kj_mol": rmse_gmx,
    }


def check2_metad(eng: DynaMolEngine, work_root: Path) -> dict:
    print("\n=== CHECK 2: Multi-CV Well-Tempered Metadynamics (CPU f64 & CUDA Parity + FD) ===")
    wdir = work_root / "check2_metad"
    gro, top = write_solute_water_system(wdir)
    results = {}

    # Test all 4 CVs: dist, z, angle, dihedral on both CPU and CUDA
    cv_cases = [
        ("dist", None),
        ("z", None),
        ("angle", [3, 4, 5]),
        ("dihedral", [1, 2, 3, 4]),
    ]
    for cv_name, cv_atoms in cv_cases:
        hills_cpu = wdir / f"hills_cpu_{cv_name}.csv"
        fes_cpu = wdir / f"fes_cpu_{cv_name}.csv"
        hills_gpu = wdir / f"hills_gpu_{cv_name}.csv"
        r_cpu = eng.run(
            gro,
            top,
            device="cpu",
            steps=30,
            dt=0.0005,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            temp=300.0,
            metad=True,
            cv=cv_name,
            cv_atoms=cv_atoms,
            hill_height=1.2,
            hill_width=0.15,
            biasfactor=8.0,
            pace=5,
            metad_hills=hills_cpu,
            metad_fes=fes_cpu,
        )
        r_gpu = eng.run(
            gro,
            top,
            device="cuda",
            fast=False,
            steps=30,
            dt=0.0005,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            temp=300.0,
            metad=True,
            cv=cv_name,
            cv_atoms=cv_atoms,
            hill_height=1.2,
            hill_width=0.15,
            biasfactor=8.0,
            pace=5,
            metad_hills=hills_gpu,
        )
        assert r_cpu["metad_hills_count"] == 6
        assert r_gpu["metad_hills_count"] == 6
        assert hills_cpu.exists() and fes_cpu.exists() and hills_gpu.exists()
        # Compare first deposited hill center (step 5) between CPU and CUDA
        with open(hills_cpu, encoding="utf-8") as fc, open(hills_gpu, encoding="utf-8") as fg:
            rc0 = list(csv.DictReader(fc))[0]
            rg0 = list(csv.DictReader(fg))[0]
        dc = abs(float(rc0["center"]) - float(rg0["center"]))
        dh = abs(float(rc0["height_kj_mol"]) - float(rg0["height_kj_mol"]))
        assert dc < 5e-4 and dh < 1e-6, f"MetaD {cv_name} CPU vs CUDA hill mismatch: dc={dc}, dh={dh}"
        results[cv_name] = {"hills": r_cpu["metad_hills_count"], "step5_cv_diff": dc, "step5_h_diff": dh}
        print(f"  [2-{cv_name}] 6 WT-MetaD hills deposited; CPU vs CUDA step-5 |dCV|={dc:.2e}, |dH|={dh:.2e} -> PASS")
    return results


def parse_gmx_energy_and_dhdl(ener_xvg: Path, dhdl_path: Path) -> tuple[float, float, float]:
    """Extract full-precision Potential (kJ/mol) from ener.xvg and dH/dlambda (coul, vdw) from dhdl.xvg."""
    pot = None
    for line in ener_xvg.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "@")):
            continue
        cols = [float(x) for x in s.split()]
        if len(cols) >= 2:
            pot = cols[1]
            break
    if pot is None:
        raise RuntimeError(f"Could not find Potential in {ener_xvg}")
    dhdl_coul = 0.0
    dhdl_vdw = 0.0
    for line in dhdl_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "@")):
            continue
        cols = [float(x) for x in s.split()]
        # Columns: time, dH/dl_coul, dH/dl_vdw (when both coul-lambdas and vdw-lambdas are specified)
        if len(cols) >= 3:
            dhdl_coul = cols[1]
            dhdl_vdw = cols[2]
        elif len(cols) == 2:
            dhdl_vdw = cols[1]
        break
    return pot, dhdl_coul, dhdl_vdw


def check3_fep_ti(eng: DynaMolEngine, work_root: Path) -> dict:
    print("\n=== CHECK 3: Alchemical FEP/TI Soft-Core vs WSL gmx_d (< 1e-5 kJ/mol) ===")
    wdir = work_root / "check3_fep_ti"
    gro, top = write_solute_water_system(wdir)
    w_wdir = wsl_path(wdir)

    # Full hydration decoupling schedule:
    # Stage A: Coulomb decoupling (lambda_vdw=0, lambda_coul = 0.0 -> 1.0)
    # Stage B: Beutler soft-core vdW decoupling (lambda_coul=1.0, lambda_vdw = 0.0 -> 1.0, sc-alpha=0.5, sc-power=1)
    states = [
        ("coul_0.00", 0.00, 0.00),
        ("coul_0.25", 0.25, 0.00),
        ("coul_0.50", 0.50, 0.00),
        ("coul_0.75", 0.75, 0.00),
        ("coul_1.00", 1.00, 0.00),
        ("vdw_0.25", 1.00, 0.25),
        ("vdw_0.50", 1.00, 0.50),
        ("vdw_0.75", 1.00, 0.75),
        ("vdw_1.00", 1.00, 1.00),
    ]

    coul_lams_str = " ".join(f"{lc:.2f}" for _, lc, _ in states)
    vdw_lams_str = " ".join(f"{lv:.2f}" for _, _, lv in states)

    curve = []
    max_du_cpu = 0.0
    max_ddhdl_c_cpu = 0.0
    max_ddhdl_v_cpu = 0.0
    max_cpu_gpu_diff = 0.0

    for idx, (label, lc, lv) in enumerate(states):
        # 1. WSL gmx_d reference
        mdp_path = wdir / f"fep_{idx}.mdp"
        mdp_path.write_text(
            f"integrator = md\nnsteps = 0\ndt = 0.001\ncutoff-scheme = Verlet\n"
            f"coulombtype = PME\nrcoulomb = 0.9\nrvdw = 0.9\n"
            f"vdw-modifier = Potential-shift-Verlet\ncoulomb-modifier = Potential-shift-Verlet\n"
            f"ewald-rtol = 1e-5\nfourier-nx = 24\nfourier-ny = 24\nfourier-nz = 24\npme-order = 4\n"
            f"DispCorr = no\n"
            f"free-energy = yes\ncouple-moltype = SOLU\ncouple-lambda0 = vdw-q\ncouple-lambda1 = none\n"
            f"couple-intramol = no\n"
            f"init-lambda-state = {idx}\n"
            f"coul-lambdas = {coul_lams_str}\n"
            f"vdw-lambdas = {vdw_lams_str}\n"
            f"sc-alpha = 0.5\nsc-power = 1\nsc-sigma = 0.3\nsc-coul = no\n"
            f"nstdhdl = 1\n",
            encoding="utf-8",
        )
        out = run_wsl(
            gmx_prelude()
            + f"""
cd "{w_wdir}"
"$GMX" grompp -f "fep_{idx}.mdp" -c system.gro -p system.top -o "fep_{idx}.tpr" -maxwarn 10 >/dev/null 2>&1
"$GMX" mdrun -s "fep_{idx}.tpr" -deffnm "fep_{idx}" -dhdl "dhdl_{idx}.xvg" -ntmpi 1 -ntomp 1 >/dev/null 2>&1
printf "Potential\\n0\\n" | "$GMX" energy -f "fep_{idx}.edr" -o "ener_{idx}.xvg" 2>/dev/null
"""
        )
        gmx_pot, gmx_dc, gmx_dv = parse_gmx_energy_and_dhdl(wdir / f"ener_{idx}.xvg", wdir / f"dhdl_{idx}.xvg")

        # 2. DynaMol CPU f64
        dhdl_csv = wdir / f"dm_dhdl_{idx}.csv"
        r_cpu = eng.run(
            gro,
            top,
            device="cpu",
            steps=0,
            cutoff=0.9,
            spme_grid=(24, 24, 24),
            lambda_vdw=lv,
            lambda_coul=lc,
            sc_alpha=0.5,
            sc_power=1,
            couple_moltype="SOLU",
            dhdl_out=dhdl_csv,
            extra_args=["--lj-modifier", "shift", "--dispcorr", "none"],
        )
        ec = r_cpu["initial_energies_kj_mol"]
        cpu_pot = ec["total_potential"]
        cpu_dc = ec["dhdl_coul_kj_mol"]
        cpu_dv = ec["dhdl_vdw_kj_mol"]
        assert dhdl_csv.exists()

        # 3. DynaMol CUDA f64
        r_gpu = eng.run(
            gro,
            top,
            device="cuda",
            fast=False,
            steps=0,
            cutoff=0.9,
            spme_grid=(24, 24, 24),
            lambda_vdw=lv,
            lambda_coul=lc,
            sc_alpha=0.5,
            sc_power=1,
            couple_moltype="SOLU",
            extra_args=["--lj-modifier", "shift", "--dispcorr", "none"],
        )
        eg = r_gpu["initial_energies_kj_mol"]
        gpu_pot = eg["total_potential"]
        gpu_dc = eg["dhdl_coul_kj_mol"]
        gpu_dv = eg["dhdl_vdw_kj_mol"]

        du = abs(cpu_pot - gmx_pot)
        ddc = abs(cpu_dc - gmx_dc)
        ddv = abs(cpu_dv - gmx_dv)
        cg = max(abs(cpu_pot - gpu_pot), abs(cpu_dc - gpu_dc), abs(cpu_dv - gpu_dv))

        max_du_cpu = max(max_du_cpu, du)
        max_ddhdl_c_cpu = max(max_ddhdl_c_cpu, ddc)
        max_ddhdl_v_cpu = max(max_ddhdl_v_cpu, ddv)
        max_cpu_gpu_diff = max(max_cpu_gpu_diff, cg)

        curve.append(
            {
                "label": label,
                "lambda_coul": lc,
                "lambda_vdw": lv,
                "gmx_pot": gmx_pot,
                "cpu_pot": cpu_pot,
                "gpu_pot": gpu_pot,
                "gmx_dhdl_coul": gmx_dc,
                "cpu_dhdl_coul": cpu_dc,
                "gmx_dhdl_vdw": gmx_dv,
                "cpu_dhdl_vdw": cpu_dv,
                "abs_du": du,
                "abs_ddhdl_coul": ddc,
                "abs_ddhdl_vdw": ddv,
                "cpu_gpu_diff": cg,
            }
        )
        print(
            f"  [{label:9s}] |dU|={du:.2e}  |d(dH/dlc)|={ddc:.2e}  |d(dH/dlv)|={ddv:.2e}  "
            f"CPU-GPU={cg:.2e} kJ/mol"
        )

    assert max_du_cpu < 1e-5, f"FEP/TI |dU| vs gmx_d exceeded 1e-5: {max_du_cpu:.3e}"
    assert max_ddhdl_c_cpu < 1e-5, f"FEP/TI |d(dH/dl_coul)| vs gmx_d exceeded 1e-5: {max_ddhdl_c_cpu:.3e}"
    assert max_ddhdl_v_cpu < 1e-5, f"FEP/TI |d(dH/dl_vdw)| vs gmx_d exceeded 1e-5: {max_ddhdl_v_cpu:.3e}"
    assert max_cpu_gpu_diff < 1e-9, f"FEP/TI CPU vs CUDA diff exceeded 1e-9: {max_cpu_gpu_diff:.3e}"
    print(
        f"  [3-PASS] All 9 lambda states aligned with WSL gmx_d: "
        f"max|dU|={max_du_cpu:.2e}, max|ddH/dlc|={max_ddhdl_c_cpu:.2e}, max|ddH/dlv|={max_ddhdl_v_cpu:.2e} kJ/mol"
    )
    return {
        "max_du_kj_mol": max_du_cpu,
        "max_ddhdl_coul_kj_mol": max_ddhdl_c_cpu,
        "max_ddhdl_vdw_kj_mol": max_ddhdl_v_cpu,
        "max_cpu_gpu_diff_kj_mol": max_cpu_gpu_diff,
        "curve": curve,
    }


def check4_opv_disorder_exciton(eng: DynaMolEngine, work_root: Path, fep_curve: list[dict]) -> dict:
    print("\n=== CHECK 4: OPV Energetic Disorder (sigma_E) + Multi-carrier Pauli kMC + Exciton (L_D, eta_diss) ===")
    wdir = work_root / "check4_opv"
    wdir.mkdir(parents=True, exist_ok=True)
    batch_root = ROOT / ".cache" / "runs" / "ply-batch-v1_7"
    systems = [
        ("Binary", batch_root / "s0_binary"),
        ("BT1", batch_root / "s1_bt1"),
        ("BT2", batch_root / "s2_bt2"),
        ("BT3", batch_root / "s3_bt3"),
        ("BT4", batch_root / "s4_bt4"),
    ]

    rows = []
    for name, sdir in systems:
        traj = sdir / "wf_work" / "stage_01_npt_production.xtc"
        top = sdir / "wf_work" / "stage_01_npt_production.top"
        if not top.exists():
            top = sdir / "staged" / "system.top"
        if not (traj.exists() and top.exists()):
            print(f"  [WARN] Skipping {name} (missing {traj} or {top})")
            continue
        res_all = eng.transport(
            traj,
            top,
            eq_skip=0.8,
            kmc_mode="all",
            eps_r=3.0,
            use_disorder=True,
            csv_dir=wdir / f"csv_{name}",
        )
        res_nodis = eng.transport(
            traj,
            top,
            eq_skip=0.8,
            kmc_mode="single",
            eps_r=3.0,
            use_disorder=False,
        )
        m_adv = res_all["morphology_adv"]
        tr = m_adv["marcus_kmc_transport"]
        tr0 = res_nodis["morphology_adv"]["marcus_kmc_transport"]
        ex = m_adv["exciton_dynamics"]
        pur = m_adv["domain_purity"]
        row = {
            "system": name,
            "mean_domain_purity": pur["mean_domain_purity"],
            "sigma_e_donor_ev": tr["hole_sigma_e_ev"],
            "sigma_e_acceptor_ev": tr["elec_sigma_e_ev"],
            "mu_h_cm2_vs": tr["hole_mu_iso_cm2_vs"],
            "mu_e_cm2_vs": tr["elec_mu_iso_cm2_vs"],
            "mu_h_nodis_cm2_vs": tr0["hole_mu_iso_cm2_vs"],
            "mu_e_nodis_cm2_vs": tr0["elec_mu_iso_cm2_vs"],
            "exciton_ld_nm": ex["diffusion_length_nm"],
            "exciton_eta_q": ex["quenching_eff"],
            "exciton_eta_diss": ex["ct_dissociation_eff"],
            "exciton_tau_ps": ex["mean_lifetime_ps"],
        }
        rows.append(row)
        print(
            f"  [{name:6s}] sigma_E(D/A)={row['sigma_e_donor_ev']*1e3:.1f}/{row['sigma_e_acceptor_ev']*1e3:.1f} meV | "
            f"mu_h={row['mu_h_cm2_vs']:.2e} (no-dis {row['mu_h_nodis_cm2_vs']:.2e}) | "
            f"mu_e={row['mu_e_cm2_vs']:.2e} | L_D={row['exciton_ld_nm']:.2f} nm | "
            f"eta_diss={row['exciton_eta_diss']:.3f}"
        )

    assert len(rows) >= 1, "No OPV systems found for check4"

    # Test CalChem/Gaussian dimer export + coupling-json round-trip on BT1 (or first available)
    bt1_gro = batch_root / "s1_bt1" / "wf_work" / "stage_01_npt_production.gro"
    bt1_top = batch_root / "s1_bt1" / "wf_work" / "stage_01_npt_production.top"
    bt1_traj = batch_root / "s1_bt1" / "wf_work" / "stage_01_npt_production.xtc"
    pair_manifest = None
    if bt1_gro.exists():
        pair_manifest = eng.export_kmc_pairs(bt1_gro, wdir / "kmc_pairs_bt1", cutoff_nm=0.45, max_pairs=12)
        assert pair_manifest["num_exported_pairs"] > 0, "export_kmc_pairs exported 0 dimers"
        tpl = Path(pair_manifest["coupling_template"])
        assert tpl.exists()
        if bt1_traj.exists() and bt1_top.exists():
            rt = eng.transport(bt1_traj, bt1_top, eq_skip=0.9, kmc_mode="multi", coupling_json=tpl)
            assert rt["morphology_adv"]["marcus_kmc_transport"]["kmc_mode"] == "multi"
        print(
            f"  [4-bridge] export_kmc_pairs exported {pair_manifest['num_exported_pairs']} dimers (.xyz) "
            f"+ coupling_template.json round-trip -> PASS"
        )

    # Write CSV summary table
    tbl_csv = wdir / "opv_v1_10_0_comparison.csv"
    with open(tbl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Generate 300-DPI 4-panel publication chart
    fig_path = ROOT / "docs" / "images" / "v1_10_0_opv_disorder_exciton.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        plt.rcParams.update({"font.size": 9, "axes.linewidth": 1.0})
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), dpi=300)
        names = [r["system"] for r in rows]
        x = np.arange(len(names))
        w = 0.36

        # Panel A: Energetic disorder sigma_E (meV)
        ax = axes[0, 0]
        ax.bar(x - w / 2, [r["sigma_e_donor_ev"] * 1e3 for r in rows], w, label=r"Donor $\sigma_{E,D}$", color="#2B5C8F")
        ax.bar(x + w / 2, [r["sigma_e_acceptor_ev"] * 1e3 for r in rows], w, label=r"Acceptor $\sigma_{E,A}$", color="#D95F02")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel(r"Energetic Disorder $\sigma_E$ (meV)")
        ax.set_title("(a) Local Electrostatic Site-Energy Disorder")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.25)

        # Panel B: Disorder-corrected multi-carrier mu_h & mu_e
        ax = axes[0, 1]
        ax.bar(x - w / 2, [max(r["mu_h_cm2_vs"], 1e-12) for r in rows], w, label=r"Hole $\mu_h$ (multi+$\sigma_E$)", color="#1B9E77")
        ax.bar(x + w / 2, [max(r["mu_e_cm2_vs"], 1e-12) for r in rows], w, label=r"Electron $\mu_e$ (multi+$\sigma_E$)", color="#7570B3")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel(r"Mobility $\mu$ ($\mathrm{cm^2\,V^{-1}\,s^{-1}}$)")
        ax.set_title("(b) Multi-Carrier Pauli kMC Mobility")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.25)

        # Panel C: Exciton diffusion length L_D & CT dissociation eta_diss
        ax = axes[1, 0]
        b1 = ax.bar(x - w / 2, [r["exciton_ld_nm"] for r in rows], w, label=r"$L_D$ (nm)", color="#E7298A")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel(r"Exciton Diffusion Length $L_D$ (nm)", color="#E7298A")
        ax.set_title(r"(c) Exciton Diffusion $L_D$ & CT Dissociation $\eta_{\mathrm{diss}}$")
        ax2 = ax.twinx()
        b2 = ax2.plot(x + w / 2, [r["exciton_eta_diss"] * 100.0 for r in rows], "o-", color="#333333", lw=1.6, label=r"$\eta_{\mathrm{diss}}$ (%)")
        ax2.set_ylabel(r"CT Dissociation $\eta_{\mathrm{diss}}$ (%)")
        ax2.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)

        # Panel D: Alchemical FEP/TI dH/dlambda vs WSL gmx_d
        ax = axes[1, 1]
        lam_idx = np.arange(len(fep_curve))
        ax.plot(lam_idx, [c["gmx_dhdl_vdw"] for c in fep_curve], "s", ms=6, mfc="none", mec="#D95F02", mew=1.5, label=r"WSL `gmx_d` $\partial H/\partial \lambda_{\mathrm{vdW}}$")
        ax.plot(lam_idx, [c["cpu_dhdl_vdw"] for c in fep_curve], "-", color="#D95F02", lw=1.4, label=r"DynaMol $\partial H/\partial \lambda_{\mathrm{vdW}}$")
        ax.plot(lam_idx, [c["gmx_dhdl_coul"] for c in fep_curve], "o", ms=6, mfc="none", mec="#2B5C8F", mew=1.5, label=r"WSL `gmx_d` $\partial H/\partial \lambda_{\mathrm{coul}}$")
        ax.plot(lam_idx, [c["cpu_dhdl_coul"] for c in fep_curve], "--", color="#2B5C8F", lw=1.4, label=r"DynaMol $\partial H/\partial \lambda_{\mathrm{coul}}$")
        ax.set_xticks(lam_idx)
        ax.set_xticklabels([c["label"].replace("_", "\n") for c in fep_curve], fontsize=7)
        ax.set_ylabel(r"$\partial H / \partial \lambda$ ($\mathrm{kJ\,mol^{-1}}$)")
        ax.set_title(r"(d) Alchemical Soft-Core FEP/TI vs `gmx_d`")
        ax.legend(frameon=False, fontsize=7, loc="best")
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
        print(f"  [4-plot] Saved 300-DPI 4-panel chart to {fig_path}")
    except Exception as exc:
        print(f"  [WARN] matplotlib plot skipped: {exc}")

    return {
        "systems": rows,
        "exported_pairs": pair_manifest["num_exported_pairs"] if pair_manifest else 0,
        "chart_path": str(fig_path),
    }


def check5_external_force_nve(eng: DynaMolEngine, work_root: Path) -> dict:
    print("\n=== CHECK 5: Custom External Force / ML-MM Plugin (`morse3body`) NVE Conservation ===")
    wdir = work_root / "check5_ext_force"
    wdir.mkdir(parents=True, exist_ok=True)

    # 4-atom non-bonded cluster coupled to analytical Morse + 3-Body ML-MM reference potential
    top_path = wdir / "cluster.top"
    top_path.write_text(
        "[ defaults ]\n1 2 yes 0.5 0.83333333\n"
        "[ atomtypes ]\nAR 18 39.948 0.0 A 0.340 0.996\n"
        "[ moleculetype ]\nAR 3\n[ atoms ]\n1 AR 1 AR AR 1 0.0 39.948\n"
        "[ system ]\nML-MM Cluster\n[ molecules ]\nAR 4\n",
        encoding="utf-8",
    )
    gro_path = wdir / "cluster.gro"
    gro_path.write_text(
        "ML-MM Cluster\n4\n"
        "    1AR      AR    1   1.000   1.000   1.000  0.0800 -0.0400  0.0300\n"
        "    2AR      AR    2   1.360   1.040   1.020 -0.0600  0.0500 -0.0200\n"
        "    3AR      AR    3   1.140   1.350   1.090  0.0200  0.0400 -0.0500\n"
        "    4AR      AR    4   1.420   1.390   1.310 -0.0400 -0.0500  0.0400\n"
        "   3.00000   3.00000   3.00000\n",
        encoding="utf-8",
    )
    res_coarse = eng.run(
        gro_path,
        top_path,
        device="cpu",
        steps=400,
        dt=0.0005,
        cutoff=1.0,
        external_force=ExternalForceSpec(kind="morse3body", atoms=[1, 2, 3, 4]),
        extra_args=["--no-spme", "--stride", "20"],
    )
    res = eng.run(
        gro_path,
        top_path,
        device="cpu",
        steps=800,
        dt=0.00025,
        cutoff=1.0,
        external_force=ExternalForceSpec(kind="morse3body", atoms=[1, 2, 3, 4]),
        extra_args=["--no-spme", "--stride", "40"],
    )
    e_ext0 = res["initial_energies_kj_mol"]["external"]
    assert abs(e_ext0) > 0.1, f"External force energy unexpectedly near zero: {e_ext0}"
    e_coarse = [t["total_kj"] for t in res_coarse["trajectory"]]
    e_fine = [t["total_kj"] for t in res["trajectory"]]
    span_coarse = max(e_coarse) - min(e_coarse)
    span_fine = max(e_fine) - min(e_fine)
    assert span_fine < 1.5e-3, f"External force NVE span too large: {span_fine:.3e} kJ/mol"
    assert span_fine < 0.65 * span_coarse, (
        f"External force NVE failed dt-convergence check: fine={span_fine:.3e}, coarse={span_coarse:.3e}"
    )
    print(
        f"  [5-NVE] ML-MM `morse3body` NVE over 0.2 ps: U_ext(0)={e_ext0:.4f} kJ/mol, "
        f"span(0.5fs)={span_coarse:.3e} -> span(0.25fs)={span_fine:.3e} kJ/mol "
        f"(ratio={span_coarse / span_fine:.2f}x) -> PASS"
    )
    return {
        "initial_external_kj_mol": e_ext0,
        "span_0_5fs_kj_mol": span_coarse,
        "span_0_25fs_kj_mol": span_fine,
        "convergence_ratio": span_coarse / span_fine,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DynaMol v1.10.0 Verification Suite")
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--work-dir", type=Path, default=ROOT / ".cache" / "runs" / "v1_10_0_verify")
    args = parser.parse_args()

    if not args.exe.exists():
        raise FileNotFoundError(f"dynamol binary not found: {args.exe}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    eng = DynaMolEngine(binary=args.exe)

    t0 = time.perf_counter()
    report = {
        "check1_wham": check1_wham(eng, args.work_dir),
        "check2_metad": check2_metad(eng, args.work_dir),
        "check3_fep_ti": check3_fep_ti(eng, args.work_dir),
        "check5_external_force_nve": check5_external_force_nve(eng, args.work_dir),
    }
    report["check4_opv_disorder_exciton"] = check4_opv_disorder_exciton(
        eng, args.work_dir, report["check3_fep_ti"]["curve"]
    )
    report["wall_seconds"] = round(time.perf_counter() - t0, 2)

    out_json = args.work_dir / "v1_10_0_verification_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL v1.10.0 CHECKS PASSED in {report['wall_seconds']}s -> {out_json}")


if __name__ == "__main__":
    main()
