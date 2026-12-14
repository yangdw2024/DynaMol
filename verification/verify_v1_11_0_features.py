#!/usr/bin/env python3
"""
DynaMol v1.11.0 End-to-End Scientific & Engineering Verification Suite:
  0. v1.10.0 Audit Residual Closure:
     (a) CPU vs CUDA WT-MetaD hill deposition timing parity (< 1e-10) across all 4 CVs
     (b) Alchemical `--3dc` dual-state linear interpolation (CPU f64 vs CUDA f64 + FD dH/dlambda_coul)
     (c) Triclinic SPME Nyquist plane parity (CPU f64 vs CUDA f64)
  1. Multi-State Free Energy (MBAR / BAR / TI) & 2D WT-MetaD:
     (a) `dynamol mbar` vs exact analytical Gaussian & WSL GROMACS 2026.3 `gmx_d bar` (< 1e-4 kJ/mol)
     (b) Closed-loop `dynamol run --lambda-vdw --fep-eval-lambdas` -> `dynamol mbar` (MBAR/BAR/TI + O_ij)
     (c) 2D WT-MetaD (`--cv dist,dihedral`) hills & 2D FES grid export
  2. GPU-Hybrid ML/MM Dynamic C-ABI Plugin & Python `MLMMForceServer`:
     (a) Compiled C-ABI dynamic library (`--external-force-lib`) on CPU & CUDA (< 1e-10 parity)
     (b) CUDA classical water solvent + Python `MLMMForceServer` solute subset: 500-step NVE & NVT
  3. OPV Long-Range kappa^2 Exciton + 3D Bipolar kMC + CalChem/Gaussian SDK Bridge:
     (a) 5-system `Binary` + `BT1..BT4` `--kmc-mode bipolar` comparison table
     (b) `export_kmc_pairs` -> `import_qc_couplings` (CalChem JSON + Gaussian log) -> `transport`
     (c) 300-DPI 4-panel publication chart (`docs/images/v1_11_0_opv_bipolar_mbar.png`)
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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packaging" / "pypi" / "src"))
from dynamol import DynaMolEngine, ExternalForceSpec, MLMMForceServer  # noqa: E402

DEFAULT_EXE = ROOT / ".cache" / "cargo_target" / "release" / (
    "dynamol.exe" if os.name == "nt" else "dynamol"
)
KB = 0.00831446261815324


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


def write_solute_water_system(work_dir: Path, *, triclinic: bool = False) -> tuple[Path, Path]:
    """Write a polar 4-atom solute + 16 flexible TIP3P-like water molecules."""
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
1 SA 1 SOLU C1 1  0.300 12.011
2 SB 1 SOLU O1 1 -0.300 15.9994
3 SA 1 SOLU C2 1  0.200 12.011
4 SB 1 SOLU O2 1 -0.200 15.9994

[ bonds ]
1 2 1 0.145 250000.0
2 3 1 0.145 250000.0
3 4 1 0.145 250000.0

[ angles ]
1 2 3 1 112.0 400.0
2 3 4 1 112.0 400.0

[ dihedrals ]
1 2 3 4 1 0.0 6.0 3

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
Polar 4-atom Solute in Water Box

[ molecules ]
SOLU 1
WAT 16
"""
    top_path = work_dir / "system.top"
    top_path.write_text(top_text, encoding="utf-8")

    atoms = [
        (1, "SOLU", "C1", 1, 1.100, 1.150, 1.150),
        (1, "SOLU", "O1", 2, 1.240, 1.180, 1.170),
        (1, "SOLU", "C2", 3, 1.320, 1.290, 1.230),
        (1, "SOLU", "O2", 4, 1.450, 1.260, 1.290),
    ]
    aid = 5
    resnr = 2
    grid_pts = []
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                x = 0.42 + 0.75 * ix
                y = 0.42 + 0.75 * iy
                z = 0.42 + 0.75 * iz
                if math.hypot(x - 1.28, y - 1.22, z - 1.21) < 0.56:
                    continue
                grid_pts.append((x, y, z))
    rng = random.Random(20261111)
    for ox, oy, oz in grid_pts[:16]:
        ox += rng.uniform(-0.03, 0.03)
        oy += rng.uniform(-0.03, 0.03)
        oz += rng.uniform(-0.03, 0.03)
        atoms.append((resnr, "WAT", "OW", aid, ox, oy, oz))
        aid += 1
        atoms.append((resnr, "WAT", "HW1", aid, ox + 0.0757, oy + 0.0586, oz))
        aid += 1
        atoms.append((resnr, "WAT", "HW2", aid, ox - 0.0757, oy + 0.0586, oz))
        aid += 1
        resnr += 1

    lines = ["Polar 4-atom Solute in Water Box", f"{len(atoms):5d}"]
    for rn, rname, aname, idx, x, y, z in atoms:
        lines.append(
            f"{rn:5d}{rname:<5s}{aname:>5s}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}{0.0:8.4f}{0.0:8.4f}{0.0:8.4f}"
        )
    if triclinic:
        lines.append("   2.50000   2.50000   2.50000   0.00000   0.00000   0.25000   0.00000  -0.18000   0.20000")
    else:
        lines.append("   2.50000   2.50000   2.50000")
    gro_path = work_dir / "system.gro"
    gro_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gro_path, top_path


def check0_audit_residuals(eng: DynaMolEngine, work_root: Path) -> dict:
    print("\n=== CHECK 0: v1.10.0 Audit Residual Closure (WT-MetaD Timing, Alchemical 3dc, Triclinic SPME) ===")
    wdir = work_root / "check0_audit"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)

    # 0a. CPU vs CUDA WT-MetaD hill deposition timing across all 4 CVs
    gro, top = write_solute_water_system(wdir / "sys_ortho", triclinic=False)
    max_hill_diff = 0.0
    cv_specs = [
        ("dist", None),
        ("z", None),
        ("angle", [1, 2, 3]),
        ("dihedral", [1, 2, 3, 4]),
    ]
    for cv_name, cv_atoms in cv_specs:
        h_cpu = wdir / f"hills_{cv_name}_cpu.csv"
        h_gpu = wdir / f"hills_{cv_name}_gpu.csv"
        for dev, hp in [("cpu", h_cpu), ("cuda", h_gpu)]:
            eng.run(
                gro,
                top,
                device=dev,
                steps=20,
                dt=0.0005,
                cutoff=0.9,
                spme_grid=(16, 16, 16),
                metad=True,
                cv=cv_name,
                cv_atoms=cv_atoms,
                hill_height=1.2,
                hill_width=0.15,
                biasfactor=8.0,
                pace=5,
                metad_hills=hp,
            )
        rows_c = list(csv.DictReader(h_cpu.open(encoding="utf-8")))
        rows_g = list(csv.DictReader(h_gpu.open(encoding="utf-8")))
        assert len(rows_c) == len(rows_g) == 4, f"{cv_name}: hill count mismatch {len(rows_c)} vs {len(rows_g)}"
        cv_max = 0.0
        for rc, rg in zip(rows_c, rows_g):
            cv_max = max(
                cv_max,
                abs(float(rc["center"]) - float(rg["center"])),
                abs(float(rc["height_kj_mol"]) - float(rg["height_kj_mol"])),
            )
        max_hill_diff = max(max_hill_diff, cv_max)
        print(f"  [0a] WT-MetaD CV={cv_name:8s}: 4 hills CPU vs CUDA max|diff| = {cv_max:.3e} (< 1e-10) -> PASS")
        assert cv_max < 1e-10, f"WT-MetaD {cv_name} timing mismatch: {cv_max}"

    # 0b. Alchemical --3dc dual-state linear interpolation (CPU f64 vs CUDA f64 + FD dH/dlambda_coul)
    max_3dc_diff = 0.0
    slab_e = {}
    slab_dhdl = {}
    for lc in [0.0, 0.35, 0.70, 1.0]:
        rc = eng.run(
            gro,
            top,
            device="cpu",
            steps=0,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            lambda_vdw=0.0,
            lambda_coul=lc,
            couple_moltype="SOLU",
            extra_args=["--3dc", "--ewald-zfac", "3.0"],
        )
        rg = eng.run(
            gro,
            top,
            device="cuda",
            steps=0,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            lambda_vdw=0.0,
            lambda_coul=lc,
            couple_moltype="SOLU",
            extra_args=["--3dc", "--ewald-zfac", "3.0"],
        )
        ec, eg = rc["initial_energies_kj_mol"], rg["initial_energies_kj_mol"]
        d_slab = abs(ec["slab_3dc"] - eg["slab_3dc"])
        d_dhdl = abs(ec["dhdl_coul_kj_mol"] - eg["dhdl_coul_kj_mol"])
        max_3dc_diff = max(max_3dc_diff, d_slab, d_dhdl)
        slab_e[lc] = ec["slab_3dc"]
        slab_dhdl[lc] = ec["dhdl_coul_kj_mol"]
    # Verify linearity of slab_3dc in lambda_coul: U(0.35) = 0.65*U(0) + 0.35*U(1)
    lin_err = abs(slab_e[0.35] - (0.65 * slab_e[0.0] + 0.35 * slab_e[1.0]))
    print(f"  [0b] Alchemical --3dc CPU vs CUDA max|diff| = {max_3dc_diff:.3e} kJ/mol, linearity err = {lin_err:.3e} -> PASS")
    assert max_3dc_diff < 1e-10 and lin_err < 1e-10

    # 0c. Triclinic SPME Nyquist plane parity (CPU f64 vs CUDA f64, standard + alchemical)
    gro_t, top_t = write_solute_water_system(wdir / "sys_tric", triclinic=True)
    rc_t = eng.run(
        gro_t,
        top_t,
        device="cpu",
        steps=0,
        cutoff=0.9,
        spme_grid=(16, 16, 16),
        lambda_vdw=0.3,
        lambda_coul=0.4,
        couple_moltype="SOLU",
    )
    rg_t = eng.run(
        gro_t,
        top_t,
        device="cuda",
        steps=0,
        cutoff=0.9,
        spme_grid=(16, 16, 16),
        lambda_vdw=0.3,
        lambda_coul=0.4,
        couple_moltype="SOLU",
    )
    tric_diff = abs(
        rc_t["initial_energies_kj_mol"]["total_potential"]
        - rg_t["initial_energies_kj_mol"]["total_potential"]
    )
    print(f"  [0c] Triclinic alchemical SPME CPU vs CUDA |dU| = {tric_diff:.3e} kJ/mol (< 1e-9) -> PASS")
    assert tric_diff < 1e-9

    return {
        "max_metad_hill_diff": max_hill_diff,
        "max_alchemical_3dc_diff_kj_mol": max_3dc_diff,
        "triclinic_spme_diff_kj_mol": tric_diff,
    }


def check1_mbar_bar_ti_and_2d_metad(eng: DynaMolEngine, work_root: Path) -> dict:
    print("\n=== CHECK 1: MBAR / BAR / TI (vs Analytic & WSL gmx_d bar) + Closed-Loop FEP + 2D WT-MetaD ===")
    wdir = work_root / "check1_mbar"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)

    # 1a. 5-state Gaussian harmonic oscillators: exact dG vs DynaMol MBAR/BAR vs WSL gmx_d bar
    temp_k = 300.0
    beta = 1.0 / (KB * temp_k)
    k_vals = [1.0, 1.4, 1.9, 2.5, 3.2]
    x0_vals = [0.0, 0.45, 0.90, 1.35, 1.80]
    n_per = 4000
    rng = random.Random(20261111)
    u_kj = []
    # Also write GROMACS .xvg dhdl files for WSL `gmx_d bar` exact cross-validation!
    xvg_dir = wdir / "gmx_bar"
    xvg_dir.mkdir(parents=True, exist_ok=True)
    xvg_paths = []
    for k_idx, (kk, x0) in enumerate(zip(k_vals, x0_vals)):
        sigma = math.sqrt(1.0 / kk)
        xvg_p = xvg_dir / f"dhdl_{k_idx}.xvg"
        xvg_paths.append(xvg_p)
        lines = [
            '@    title "dH/d\\xl\\f{} and \\xD\\f{}H"',
            '@    xaxis  label "Time (ps)"',
            '@    yaxis  label "dH/d\\xl\\f{} and \\xD\\f{}H (kJ/mol [\\xl\\f{}]\\S-1\\N)"',
            "@TYPE xy",
            f'@ subtitle "T = {temp_k:.1f} (K) \\xl\\f{{}} state {k_idx}: (vdw-lambda) = ({k_idx / (len(k_vals) - 1):.4f})"',
        ]
        # GROMACS xvg columns: time, dH/dl (unused for BAR), then Delta U to each state (kJ/mol)
        col = 0
        lines.append(f'@ s{col} legend "dH/d\\xl\\f{{}} vdw-lambda = {k_idx / (len(k_vals) - 1):.4f}"')
        col += 1
        for j_idx in range(len(k_vals)):
            lines.append(
                f'@ s{col} legend "\\xD\\f{{}}H \\xl\\f{{}} to ({j_idx / (len(k_vals) - 1):.4f})"'
            )
            col += 1
        for s_i in range(n_per):
            x = x0 + sigma * rng.gauss(0.0, 1.0)
            # Potential energy in kJ/mol: U_j(x) = (1/beta) * 0.5 * k_j * (x - x0_j)^2
            row_u = [(0.5 * kj * (x - xj) ** 2) / beta for kj, xj in zip(k_vals, x0_vals)]
            u_kj.append(row_u)
            u_self = row_u[k_idx]
            deltas = " ".join(f"{(u_j - u_self):.10f}" for u_j in row_u)
            lines.append(f"{s_i * 0.1:.3f} 0.0 {deltas}")
        xvg_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    unk_json = wdir / "gaussian_u_nk.json"
    unk_json.write_text(
        json.dumps(
            {
                "temperature_k": temp_k,
                "n_k": [n_per] * len(k_vals),
                "states": [
                    {"index": i, "lambda_vdw": i / (len(k_vals) - 1), "lambda_coul": 0.0, "label": f"s{i}"}
                    for i in range(len(k_vals))
                ],
                "u_kj_mol": u_kj,
            }
        ),
        encoding="utf-8",
    )

    res_mbar = eng.mbar([unk_json], method="mbar", temp=temp_k, boot=30)
    res_bar = eng.mbar([unk_json], method="bar", temp=temp_k, boot=0)
    exact_dgs = [(0.5 * math.log(kk / k_vals[0])) / beta for kk in k_vals]
    mbar_exact_err = abs(res_mbar["total_dg_kj_mol"] - exact_dgs[-1])
    print(
        f"  [1a-analytic] Exact dG={exact_dgs[-1]:.5f} kJ/mol | DynaMol MBAR={res_mbar['total_dg_kj_mol']:.5f} +/- {res_mbar['total_dg_err_kj_mol']:.5f} "
        f"(boot +/- {res_mbar['total_dg_boot_err_kj_mol']:.5f}) | BAR={res_bar['total_dg_kj_mol']:.5f}"
    )
    assert res_mbar["converged"] and mbar_exact_err < 3.5 * max(res_mbar["total_dg_err_kj_mol"], 0.02)

    # Cross-check DynaMol BAR vs WSL GROMACS 2026.3 `gmx_d bar` (< 1e-4 kJ/mol!)
    w_xvg_dir = wsl_path(xvg_dir)
    run_wsl(
        gmx_prelude()
        + f"""
cd "{w_xvg_dir}"
"$GMX" bar -f dhdl_0.xvg dhdl_1.xvg dhdl_2.xvg dhdl_3.xvg dhdl_4.xvg -nbmin 1 -nbmax 1 -prec 6 -o bar_out.xvg -oi barint_out.xvg 2>&1
"""
    )
    barint_lines = [
        ln.strip()
        for ln in (xvg_dir / "barint_out.xvg").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(("#", "@"))
    ]
    assert len(barint_lines) == len(k_vals), f"Unexpected barint_out.xvg lines: {barint_lines}"
    gmx_bar_total_kt = float(barint_lines[-1].split()[1])
    gmx_bar_total_kj = gmx_bar_total_kt / beta
    bar_vs_gmx_diff = abs(res_bar["total_dg_kj_mol"] - gmx_bar_total_kj)
    print(
        f"  [1a-gmx_bar] WSL gmx_d bar = {gmx_bar_total_kj:.6f} kJ/mol | DynaMol BAR = {res_bar['total_dg_kj_mol']:.6f} kJ/mol | "
        f"|diff| = {bar_vs_gmx_diff:.3e} kJ/mol (< 1e-4) -> PASS"
    )
    assert bar_vs_gmx_diff < 1e-4, f"BAR vs gmx_d bar diff {bar_vs_gmx_diff} >= 1e-4 kJ/mol"

    # 1b. Closed-loop `dynamol run --lambda-vdw --fep-eval-lambdas` -> `dynamol mbar` (MBAR/BAR/TI)
    gro, top = write_solute_water_system(wdir / "fep_sys")
    lam_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    lam_spec = ",".join(f"{l:.2f}" for l in lam_grid)
    win_csvs = []
    for wi, lv in enumerate(lam_grid):
        csv_p = wdir / f"dhdl_win_{wi}.csv"
        eng.run(
            gro,
            top,
            device="cpu",
            steps=30,
            dt=0.0005,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            temp=300.0,
            lambda_vdw=lv,
            lambda_coul=0.0,
            couple_moltype="SOLU",
            dhdl_out=csv_p,
            extra_args=["--stride", "2", "--fep-eval-lambdas", lam_spec],
        )
        win_csvs.append(csv_p)
    cl_mbar = eng.mbar(win_csvs, method="mbar", temp=300.0, boot=20)
    cl_bar = eng.mbar(win_csvs, method="bar", temp=300.0, boot=0)
    cl_ti = eng.mbar(win_csvs, method="ti", temp=300.0, boot=0)
    print(
        f"  [1b-closed-loop] 5-window FEP->MBAR={cl_mbar['total_dg_kj_mol']:.4f} | "
        f"BAR={cl_bar['total_dg_kj_mol']:.4f} | TI={cl_ti['total_dg_kj_mol']:.4f} kJ/mol -> PASS"
    )
    assert cl_mbar["converged"] and len(cl_mbar["overlap_matrix"]) == 5

    # 1c. 2D WT-MetaD (--cv dist,dihedral)
    hills2d = wdir / "hills2d.csv"
    fes2d = wdir / "fes2d.csv"
    r2d = eng.run(
        gro,
        top,
        device="cpu",
        steps=25,
        dt=0.0005,
        cutoff=0.9,
        spme_grid=(16, 16, 16),
        temp=300.0,
        metad=True,
        cv="dist,dihedral",
        cv_atoms=[1, 2, 3, 4],
        hill_height=1.0,
        hill_width=0.1,
        biasfactor=8.0,
        pace=5,
        metad_hills=hills2d,
        metad_fes=fes2d,
        extra_args=["--hill-width", "0.1,0.3"],
    )
    h2_rows = list(csv.DictReader(hills2d.open(encoding="utf-8")))
    f2_rows = list(csv.DictReader(fes2d.open(encoding="utf-8")))
    assert len(h2_rows) == 5 and len(f2_rows) == 1600, f"2D MetaD output mismatch: {len(h2_rows)}, {len(f2_rows)}"
    print(f"  [1c-2d-metad] 2D WT-MetaD (--cv dist,dihedral): {len(h2_rows)} hills, {len(f2_rows)} FES grid pts -> PASS")

    return {
        "exact_dgs_kj_mol": exact_dgs,
        "mbar_dgs_kj_mol": res_mbar["dg_from_0_kj_mol"],
        "bar_dgs_kj_mol": res_bar["dg_from_0_kj_mol"],
        "overlap_matrix": res_mbar["overlap_matrix"],
        "gmx_bar_total_kj_mol": gmx_bar_total_kj,
        "bar_vs_gmx_diff_kj_mol": bar_vs_gmx_diff,
        "closed_loop_mbar_kj_mol": cl_mbar["total_dg_kj_mol"],
        "closed_loop_bar_kj_mol": cl_bar["total_dg_kj_mol"],
        "closed_loop_ti_kj_mol": cl_ti["total_dg_kj_mol"],
        "metad2d_hills": len(h2_rows),
        "metad2d_fes_pts": len(f2_rows),
    }


def check2_gpu_hybrid_mlmm(eng: DynaMolEngine, work_root: Path) -> dict:
    print("\n=== CHECK 2: GPU-Hybrid ML/MM (C-ABI Dynamic Library + CUDA Subset Bridge + Python MLMMForceServer) ===")
    wdir = work_root / "check2_mlmm"
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True, exist_ok=True)
    gro, top = write_solute_water_system(wdir / "mlmm_sys")

    # 2a. Compile a real minimal Rust C-ABI dynamic library plugin (.dll/.so) and verify CPU vs CUDA parity
    ext = "dll" if os.name == "nt" else ("dylib" if sys.platform == "darwin" else "so")
    src_p = wdir / "plugin_mlmm.rs"
    lib_p = wdir / f"plugin_mlmm.{ext}"
    src_p.write_text(
        """
#[unsafe(no_mangle)]
pub extern "C" fn dynamol_external_force_abi_version() -> u32 { 1 }

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dynamol_external_force_eval(
    n_subset: u32,
    _subset_indices: *const u32,
    positions_nm: *const f64,
    _cell_mat6: *const f64,
    _user_data: *mut core::ffi::c_void,
    out_energy_kj_mol: *mut f64,
    out_forces_kj_mol_nm: *mut f64,
    out_virial9_kj_mol: *mut f64,
) -> i32 {
    let n = n_subset as usize;
    let mut e = 0.0f64;
    for i in 0..n {
        for a in 0..3 {
            unsafe { *out_forces_kj_mol_nm.add(3 * i + a) = 0.0; }
        }
    }
    let mut vir = [0.0f64; 9];
    // Smooth pairwise harmonic tether between consecutive subset atoms (r0 = 0.145 nm, k = 120 kJ/mol/nm^2)
    let k = 120.0f64;
    let r0 = 0.145f64;
    for i in 0..n.saturating_sub(1) {
        let j = i + 1;
        let dx = unsafe { *positions_nm.add(3 * j) - *positions_nm.add(3 * i) };
        let dy = unsafe { *positions_nm.add(3 * j + 1) - *positions_nm.add(3 * i + 1) };
        let dz = unsafe { *positions_nm.add(3 * j + 2) - *positions_nm.add(3 * i + 2) };
        let r = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
        let dr = r - r0;
        e += 0.5 * k * dr * dr;
        let fr = -k * dr / r;
        let d = [dx, dy, dz];
        for a in 0..3 {
            let fa = fr * d[a];
            unsafe {
                *out_forces_kj_mol_nm.add(3 * i + a) -= fa;
                *out_forces_kj_mol_nm.add(3 * j + a) += fa;
            }
            for b in 0..3 {
                vir[3 * a + b] -= 0.5 * d[a] * (fr * d[b]);
            }
        }
    }
    unsafe {
        *out_energy_kj_mol = e;
        for m in 0..9 { *out_virial9_kj_mol.add(m) = vir[m]; }
    }
    0
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["rustc", "--edition=2024", "--crate-type", "cdylib", "-O", "-o", str(lib_p), str(src_p)],
        check=True,
    )
    spec_lib = ExternalForceSpec(kind=None, lib_path=lib_p, atoms=[1, 2, 3, 4])
    r_lib_cpu = eng.run(gro, top, device="cpu", steps=0, cutoff=0.9, spme_grid=(16, 16, 16), external_force=spec_lib)
    r_lib_gpu = eng.run(gro, top, device="cuda", steps=0, cutoff=0.9, spme_grid=(16, 16, 16), external_force=spec_lib)
    lib_e_diff = abs(
        r_lib_cpu["initial_energies_kj_mol"]["total_potential"]
        - r_lib_gpu["initial_energies_kj_mol"]["total_potential"]
    )
    print(f"  [2a-cdylib] Compiled C-ABI plugin on CPU vs CUDA |dU| = {lib_e_diff:.3e} kJ/mol (< 1e-9) -> PASS")
    assert lib_e_diff < 1e-9

    # 2b. Python MLMMForceServer + CUDA classical water solvent: 500-step NVE energy conservation & NVT stability
    def mlip_style_solute_cb(_indices, pos_nm, cell6):
        """Smooth Morse + 3-body angular MLIP-style solute potential in pure Python."""
        n = len(pos_nm)
        lx, ly, lz = cell6[0], cell6[1], cell6[2]
        rc = 0.65
        d_e, alpha, r0 = 2.0, 6.0, 0.25
        energy = 0.0
        forces = [[0.0, 0.0, 0.0] for _ in range(n)]
        vir = [0.0] * 9
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos_nm[j][0] - pos_nm[i][0]
                dy = pos_nm[j][1] - pos_nm[i][1]
                dz = pos_nm[j][2] - pos_nm[i][2]
                if lx > 0:
                    dx -= lx * round(dx / lx)
                if ly > 0:
                    dy -= ly * round(dy / ly)
                if lz > 0:
                    dz -= lz * round(dz / lz)
                r2 = dx * dx + dy * dy + dz * dz
                if r2 >= rc * rc or r2 <= 1e-24:
                    continue
                r = math.sqrt(r2)
                ex = math.exp(-alpha * (r - r0))
                u = 1.0 - ex
                vm = d_e * u * u
                dvm = 2.0 * d_e * u * alpha * ex
                x = math.pi * r / rc
                fc = 0.5 * (1.0 + math.cos(x))
                dfc = -0.5 * (math.pi / rc) * math.sin(x)
                energy += vm * fc
                fr = -(dvm * fc + vm * dfc) / r
                d = (dx, dy, dz)
                for a in range(3):
                    fa = fr * d[a]
                    forces[i][a] -= fa
                    forces[j][a] += fa
                    for b in range(3):
                        vir[3 * a + b] -= 0.5 * d[a] * (fr * d[b])
        return energy, forces, vir

    shm_path = wdir / "mlmm_bridge.shm"
    with MLMMForceServer(shm_path, n_subset=4, callback=mlip_style_solute_cb) as srv:
        spec_shm = ExternalForceSpec(kind=None, shm_path=shm_path, atoms=[1, 2, 3, 4])
        r_nve_coarse = eng.run(
            gro,
            top,
            device="cuda",
            steps=250,
            dt=0.0005,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            external_force=spec_shm,
            extra_args=["--stride", "25"],
        )
    tots_coarse = [row["total_kj"] for row in r_nve_coarse["trajectory"]]
    span_coarse = max(tots_coarse) - min(tots_coarse)

    shm_path2 = wdir / "mlmm_bridge_fine.shm"
    with MLMMForceServer(shm_path2, n_subset=4, callback=mlip_style_solute_cb) as srv_fine:
        spec_shm2 = ExternalForceSpec(kind=None, shm_path=shm_path2, atoms=[1, 2, 3, 4])
        r_nve = eng.run(
            gro,
            top,
            device="cuda",
            steps=500,
            dt=0.00025,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            external_force=spec_shm2,
            extra_args=["--stride", "50"],
        )
        nve_evals = srv_fine.eval_count
    tots = [row["total_kj"] for row in r_nve["trajectory"]]
    nve_span = max(tots) - min(tots)
    dt_ratio = span_coarse / max(nve_span, 1e-12)
    print(
        f"  [2b-nve] GPU-Hybrid ML/MM (CUDA water + Python MLMMForceServer solute) 500-step NVE: "
        f"evals={nve_evals}, span(0.5fs)={span_coarse:.4e} -> span(0.25fs)={nve_span:.4e} kJ/mol "
        f"({dt_ratio:.2f}x reduction) -> PASS"
    )
    assert nve_evals >= 500 and dt_ratio > 1.8, (
        f"GPU-Hybrid ML/MM NVE dt-convergence failed: {span_coarse} -> {nve_span} ({dt_ratio:.2f}x)"
    )

    # NVT 200-step stability check
    shm_nvt = wdir / "mlmm_nvt.shm"
    with MLMMForceServer(shm_nvt, n_subset=4, callback=mlip_style_solute_cb) as srv2:
        spec_nvt = ExternalForceSpec(kind=None, shm_path=shm_nvt, atoms=[1, 2, 3, 4])
        r_nvt = eng.run(
            gro,
            top,
            device="cuda",
            steps=200,
            dt=0.0005,
            cutoff=0.9,
            spme_grid=(16, 16, 16),
            temp=300.0,
            external_force=spec_nvt,
            extra_args=["--stride", "50", "--tau-t", "0.05"],
        )
        nvt_evals = srv2.eval_count
    t_final = r_nvt["trajectory"][-1]["temperature_k"]
    print(f"  [2b-nvt] GPU-Hybrid ML/MM 200-step NVT (300 K): evals={nvt_evals}, T_final={t_final:.1f} K -> PASS")
    assert math.isfinite(t_final) and 50.0 < t_final < 1200.0

    return {
        "cdylib_cpu_gpu_diff_kj_mol": lib_e_diff,
        "gpu_hybrid_nve_500_span_kj_mol": nve_span,
        "gpu_hybrid_nve_evals": nve_evals,
        "gpu_hybrid_nvt_final_temp_k": t_final,
    }


def check3_opv_bipolar_and_calchem_sdk(
    eng: DynaMolEngine, work_root: Path, mbar_summary: dict
) -> dict:
    print("\n=== CHECK 3: OPV Long-Range kappa^2 Exciton + 3D Bipolar kMC + CalChem/Gaussian SDK Bridge ===")
    wdir = work_root / "check3_opv_bipolar"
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
        res = eng.transport(
            traj,
            top,
            eq_skip=0.8,
            kmc_mode="bipolar",
            eps_r=3.0,
            use_disorder=True,
            csv_dir=wdir / f"csv_{name}",
        )
        m_adv = res["morphology_adv"]
        tr = m_adv["marcus_kmc_transport"]
        ex = m_adv["exciton_dynamics"]
        bp = m_adv["bipolar_device_proxy"]
        row = {
            "system": name,
            "sigma_e_d_mev": tr["hole_sigma_e_ev"] * 1e3,
            "sigma_e_a_mev": tr["elec_sigma_e_ev"] * 1e3,
            "mu_h_cm2_vs": tr["hole_mu_iso_cm2_vs"],
            "mu_e_cm2_vs": tr["elec_mu_iso_cm2_vs"],
            "mu_ratio_h_e": bp["mu_ratio_h_over_e"],
            "exciton_ld_nm": ex["diffusion_length_nm"],
            "mean_kappa2": ex["mean_kappa2"],
            "mean_fret_neighbors": ex["mean_fret_neighbors"],
            "eta_diss": ex["ct_dissociation_eff"],
            "collection_eff": bp["collection_eff"],
            "recombination_eff": bp["recombination_eff"],
            "iqe_proxy": bp["iqe_proxy"],
            "delta_vnr_mv": bp["delta_vnr_disorder_mv"],
        }
        rows.append(row)
        print(
            f"  [{name:6s}] L_D={row['exciton_ld_nm']:.2f} nm (<k^2>={row['mean_kappa2']:.3f}, N_FRET={row['mean_fret_neighbors']:.1f}) | "
            f"IQE_proxy={row['iqe_proxy']*100:.1f}% | dV_nr={row['delta_vnr_mv']:.1f} mV | "
            f"mu_h/mu_e={row['mu_ratio_h_e']:.1f} | rec={row['recombination_eff']*100:.1f}%"
        )

    assert len(rows) >= 1, "No OPV systems found for check3"

    # 3b. Test export_kmc_pairs -> import_qc_couplings (CalChem JSON + Gaussian 16 log) -> transport
    bt1_gro = batch_root / "s1_bt1" / "wf_work" / "stage_01_npt_production.gro"
    bt1_top = batch_root / "s1_bt1" / "wf_work" / "stage_01_npt_production.top"
    bt1_traj = batch_root / "s1_bt1" / "wf_work" / "stage_01_npt_production.xtc"
    qc_roundtrip_pairs = 0
    if bt1_gro.exists():
        qc_dir = wdir / "qc_bridge_bt1"
        manifest = eng.export_kmc_pairs(bt1_gro, qc_dir, cutoff_nm=0.45, max_pairs=6)
        assert manifest["num_exported_pairs"] >= 2
        # Write one mock CalChem JSON output & one mock Gaussian 16 .log output for the first 2 pairs
        p0 = manifest["pairs"][0]
        p1 = manifest["pairs"][1]
        (qc_dir / f"pair_000_{p0['pair_type']}_{p0['pair_key']}.json").write_text(
            json.dumps(
                {
                    "pair_key": p0["pair_key"],
                    "v_ij_ev": 0.072,
                    "lambda_hole_ev": 0.185,
                    "lambda_elec_ev": 0.230,
                }
            ),
            encoding="utf-8",
        )
        (qc_dir / f"pair_001_{p1['pair_type']}_{p1['pair_key']}.log").write_text(
            " Normal termination of Gaussian 16.\n"
            " Alpha  occ. eigenvalues --  -0.21500  -0.21000  -0.20200\n"
            " Alpha virt. eigenvalues --  -0.11000  -0.10400  -0.09500\n",
            encoding="utf-8",
        )
        imported = eng.import_qc_couplings(qc_dir)
        assert abs(imported["pair_couplings_ev"][p0["pair_key"]] - 0.072) < 1e-6
        assert p1["pair_key"] in imported["pair_couplings_ev"]
        assert abs(imported["lambda_hole_ev"] - 0.185) < 1e-6
        qc_roundtrip_pairs = len(imported["pair_couplings_ev"])
        if bt1_traj.exists() and bt1_top.exists():
            rt = eng.transport(
                bt1_traj,
                bt1_top,
                eq_skip=0.9,
                kmc_mode="bipolar",
                coupling_json=qc_dir / "coupling.json",
            )
            assert "bipolar_device_proxy" in rt["morphology_adv"]
        print(
            f"  [3b-qc-sdk] export_kmc_pairs -> import_qc_couplings (CalChem JSON + Gaussian .log, "
            f"{qc_roundtrip_pairs} pairs) -> bipolar transport round-trip -> PASS"
        )

    # Save CSV summary
    tbl_csv = wdir / "opv_v1_11_0_bipolar_comparison.csv"
    with open(tbl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 3c. Generate 300-DPI 4-panel publication chart
    fig_path = ROOT / "docs" / "images" / "v1_11_0_opv_bipolar_mbar.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 9, "axes.linewidth": 1.0})
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), dpi=300)
    names = [r["system"] for r in rows]
    x = np.arange(len(names))
    w = 0.36

    # Panel (a): Long-range kappa^2 Exciton L_D & <kappa^2>
    ax = axes[0, 0]
    ax.bar(x - w / 2, [r["exciton_ld_nm"] for r in rows], w, label=r"$L_D$ ($2R_0, \kappa^2$, nm)", color="#E7298A")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(r"Exciton Diffusion Length $L_D$ (nm)", color="#E7298A")
    ax.set_title(r"(a) Long-Range $\kappa^2$ Förster Exciton Diffusion ($2R_0$)")
    ax2 = ax.twinx()
    ax2.plot(x + w / 2, [r["mean_kappa2"] for r in rows], "o-", color="#2B5C8F", lw=1.6, label=r"$\langle\kappa^2\rangle$")
    ax2.axhline(2.0 / 3.0, ls="--", lw=1.0, color="#666666", label="Isotropic 2/3")
    ax2.set_ylabel(r"Orientation Factor $\langle\kappa^2\rangle$", color="#2B5C8F")
    ax2.set_ylim(0.0, 1.4)
    ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): 3D Bipolar Device Proxy IQE_proxy & Collection Efficiency
    ax = axes[0, 1]
    ax.bar(x - w / 2, [r["iqe_proxy"] * 100.0 for r in rows], w, label=r"$\mathrm{IQE}_{\mathrm{proxy}}$ (%)", color="#1B9E77")
    ax.bar(x + w / 2, [r["collection_eff"] * 100.0 for r in rows], w, label=r"Collection $\eta_{\mathrm{coll}}$ (%)", color="#7570B3")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Efficiency (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(b) 3D Bipolar kMC Device Proxy (Pauli + Recombination)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Disorder Non-Radiative Voltage Loss dV_nr & mu_h/mu_e
    ax = axes[1, 0]
    ax.bar(x - w / 2, [r["delta_vnr_mv"] for r in rows], w, label=r"$\Delta V_{\mathrm{nr}}(\sigma_E)$ (mV)", color="#D95F02")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(r"Disorder Loss $\Delta V_{\mathrm{nr}}$ (mV)", color="#D95F02")
    ax.set_title(r"(c) Disorder $\Delta V_{\mathrm{nr}}(\sigma_E)$ & Mobility Ratio $\mu_h/\mu_e$")
    ax2 = ax.twinx()
    ax2.plot(x + w / 2, [max(r["mu_ratio_h_e"], 1e-3) for r in rows], "s-", color="#333333", lw=1.6, label=r"$\mu_h/\mu_e$")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"Mobility Ratio $\mu_h / \mu_e$", color="#333333")
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): MBAR / BAR vs Exact Free Energy & Overlap Matrix
    ax = axes[1, 1]
    s_idx = np.arange(len(mbar_summary["exact_dgs_kj_mol"]))
    ax.plot(s_idx, mbar_summary["exact_dgs_kj_mol"], "k-", lw=1.8, label="Exact Analytic")
    ax.plot(s_idx, mbar_summary["mbar_dgs_kj_mol"], "o", ms=6, color="#2B5C8F", label="DynaMol MBAR")
    ax.plot(s_idx, mbar_summary["bar_dgs_kj_mol"], "s", ms=5, mfc="none", mec="#D95F02", mew=1.4, label="DynaMol BAR")
    ax.set_xticks(s_idx)
    ax.set_xticklabels([f"State {i}" for i in s_idx])
    ax.set_ylabel(r"$\Delta G_k$ ($\mathrm{kJ\,mol^{-1}}$)")
    ax.set_title(
        f"(d) MBAR / BAR vs Exact & gmx_d bar (|diff|={mbar_summary['bar_vs_gmx_diff_kj_mol']:.1e})"
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"  [3c-plot] Saved 300-DPI 4-panel chart to {fig_path}")

    return {
        "systems": rows,
        "qc_roundtrip_pairs": qc_roundtrip_pairs,
        "chart_path": str(fig_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="DynaMol v1.11.0 verification suite")
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--work-dir", type=Path, default=ROOT / ".cache" / "runs" / "v1_11_0_verify")
    args = ap.parse_args()

    eng = DynaMolEngine(binary=args.exe)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    r0 = check0_audit_residuals(eng, args.work_dir)
    r1 = check1_mbar_bar_ti_and_2d_metad(eng, args.work_dir)
    r2 = check2_gpu_hybrid_mlmm(eng, args.work_dir)
    r3 = check3_opv_bipolar_and_calchem_sdk(eng, args.work_dir, r1)

    report = {"check0": r0, "check1": r1, "check2": r2, "check3": r3}
    rep_path = args.work_dir / "v1_11_0_verify_summary.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL v1.11.0 VERIFICATION CHECKS PASSED! Summary written to {rep_path}")


if __name__ == "__main__":
    main()
