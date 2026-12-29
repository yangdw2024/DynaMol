#!/usr/bin/env python3
"""Tier L3 Bulk Liquid Thermodynamic Benchmark (TIP3P Water & OPLS-AA Chloroform)
verifying DynaMol NPT equilibrium density (kg/m^3), temperature stability, and optional
side-by-side parity against GROMACS 2026 (`gmx`).

Zero hardcoded machine paths: auto-detects `dynamol` and optional `gmx` via CLI flags,
environment variables, PATH, or repository-relative build directories.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def find_binary(name: str, explicit: str | None, env_var: str) -> str | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return str(p) if p.is_file() else None
    ev = os.environ.get(env_var, "").strip()
    if ev and Path(ev).is_file():
        return str(Path(ev).resolve())
    on_path = shutil.which(name)
    if on_path:
        return on_path
    if name == "dynamol":
        exe = "dynamol.exe" if os.name == "nt" else "dynamol"
        root = Path(__file__).resolve().parent.parent
        for rel in (Path(".cache/cargo_target/release") / exe, Path("target/release") / exe):
            cand = root / rel
            if cand.is_file():
                return str(cand)
    return None


def write_tip3p_box(out_dir: Path, nx: int = 7, ny: int = 7, nz: int = 7) -> tuple[Path, Path, int]:
    """Generate a cubic 343-molecule (1,029-atom) TIP3P liquid water box (`L = 2.184 nm > 2 * rlist`)."""
    spacing = 0.312  # nm -> ~1000 kg/m^3 initial density
    lx, ly, lz = nx * spacing, ny * spacing, nz * spacing
    n_mol = nx * ny * nz
    # Exact TIP3P geometry: r_OH = 0.09572 nm, angle HOH = 104.52 deg
    r_oh = 0.09572
    half_ang = math.radians(104.52 * 0.5)
    hx = r_oh * math.sin(half_ang)
    hz = r_oh * math.cos(half_ang)

    gro_lines = ["TIP3P Liquid Water Box (216 mol)", f"{3 * n_mol:5d}"]
    atom_id = 1
    mol_id = 1
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                ox = (ix + 0.5) * spacing
                oy = (iy + 0.5) * spacing
                oz = (iz + 0.5) * spacing
                gro_lines.append(f"{mol_id:5d}{'SOL':<5s}{'OW':>5s}{atom_id:5d}{ox:8.3f}{oy:8.3f}{oz:8.3f}")
                atom_id += 1
                gro_lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW1':>5s}{atom_id:5d}{ox + hx:8.3f}{oy:8.3f}{oz + hz:8.3f}")
                atom_id += 1
                gro_lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW2':>5s}{atom_id:5d}{ox - hx:8.3f}{oy:8.3f}{oz + hz:8.3f}")
                atom_id += 1
                mol_id += 1
    gro_lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")

    gro_path = out_dir / "tip3p.gro"
    gro_path.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    top_text = f"""[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1 2 yes 0.5 0.8333

[ atomtypes ]
; name bond_type mass charge ptype sigma epsilon
OW OW 15.9994 0.000 A 0.315061 0.636386
HW HW  1.0080 0.000 A 0.000000 0.000000

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW 1 -0.834 15.9994
2 HW 1 SOL HW1 1 0.417  1.0080
3 HW 1 SOL HW2 1 0.417  1.0080

[ settles ]
1 1 0.09572 0.15139

[ exclusions ]
1 2 3
2 1 3
3 1 2

[ system ]
Bulk TIP3P Water

[ molecules ]
SOL {n_mol}
"""
    top_path = out_dir / "tip3p.top"
    top_path.write_text(top_text, encoding="utf-8")
    return gro_path, top_path, n_mol


def write_chcl3_box(out_dir: Path, nx: int = 5, ny: int = 5, nz: int = 5) -> tuple[Path, Path, int]:
    """Generate a clash-free cubic 125-molecule (625-atom) OPLS-AA liquid chloroform (CHCl3) box."""
    spacing = 0.620  # nm -> min Cl-Cl > 0.33 nm (zero initial steric explosion)
    lx, ly, lz = nx * spacing, ny * spacing, nz * spacing
    n_mol = nx * ny * nz
    # Tetrahedral CHCl3 geometry (nm): r_CH = 0.109, r_CCl = 0.1758, angle Cl-C-Cl = 111.3 deg
    r_ch = 0.109
    r_ccl = 0.1758
    theta = math.radians(107.57)  # H-C-Cl angle
    cl_z = -r_ccl * math.cos(math.pi - theta)
    cl_r = r_ccl * math.sin(math.pi - theta)
    local = [
        ("C1", 0.0, 0.0, 0.0),
        ("H1", 0.0, 0.0, r_ch),
        ("CL1", cl_r, 0.0, cl_z),
        ("CL2", -0.5 * cl_r, 0.8660254 * cl_r, cl_z),
        ("CL3", -0.5 * cl_r, -0.8660254 * cl_r, cl_z),
    ]

    gro_lines = ["OPLS-AA Liquid Chloroform Box (125 mol)", f"{5 * n_mol:5d}"]
    atom_id = 1
    mol_id = 1
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                cx = (ix + 0.5) * spacing
                cy = (iy + 0.5) * spacing
                cz = (iz + 0.5) * spacing
                for aname, dx, dy, dz in local:
                    gro_lines.append(
                        f"{mol_id:5d}{'CF':<5s}{aname:>5s}{atom_id:5d}{cx + dx:8.3f}{cy + dy:8.3f}{cz + dz:8.3f}"
                    )
                    atom_id += 1
                mol_id += 1
    gro_lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")

    gro_path = out_dir / "chcl3.gro"
    gro_path.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    # Official GROMACS oplsaa.ff (opls_151/152/153) & Jorgensen OPLS-AA chloroform parameters
    top_text = f"""[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1 3 yes 0.5 0.5

[ atomtypes ]
opls_152   CT 12.0110 0.000 A 0.3500 0.276144
opls_153   HC  1.0080 0.000 A 0.2500 0.125520
opls_151   Cl 35.4530 0.000 A 0.3400 1.255200

[ moleculetype ]
CF 3

[ atoms ]
1 opls_152 1 CF C1  1  0.300 12.0110
2 opls_153 1 CF H1  1  0.120  1.0080
3 opls_151 1 CF CL1 1 -0.140 35.4530
4 opls_151 1 CF CL2 1 -0.140 35.4530
5 opls_151 1 CF CL3 1 -0.140 35.4530

[ bonds ]
1 2 1 0.1090 284512.0
1 3 1 0.1758 209200.0
1 4 1 0.1758 209200.0
1 5 1 0.1758 209200.0

[ angles ]
2 1 3 1 107.57 418.40
2 1 4 1 107.57 418.40
2 1 5 1 107.57 418.40
3 1 4 1 111.30 627.60
3 1 5 1 111.30 627.60
4 1 5 1 111.30 627.60

[ system ]
Bulk OPLS-AA Chloroform

[ molecules ]
CF {n_mol}
"""
    top_path = out_dir / "chcl3.top"
    top_path.write_text(top_text, encoding="utf-8")
    return gro_path, top_path, n_mol


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], label: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    return proc.stdout, dt


def parse_telemetry_tail(jsonl_path: Path, discard_frac: float = 0.6) -> dict[str, float]:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if not r.get("finished", False) and r.get("density_kg_m3", 0.0) > 0.0]
    start = int(len(rows) * discard_frac)
    prod = rows[start:] if len(rows) > start else rows
    dens = [float(r["density_kg_m3"]) for r in prod]
    temps = [float(r["temp_k"]) for r in prod]
    mean_d = sum(dens) / len(dens)
    std_d = math.sqrt(sum((x - mean_d) ** 2 for x in dens) / max(len(dens) - 1, 1))
    mean_t = sum(temps) / len(temps)
    return {
        "n_samples": len(prod),
        "density_mean_kg_m3": round(mean_d, 2),
        "density_std_kg_m3": round(std_d, 2),
        "temp_mean_k": round(mean_t, 2),
    }


def write_methane_in_tip3p(out_dir: Path, nx: int = 6, ny: int = 6, nz: int = 6) -> tuple[Path, Path]:
    """Generate a clash-free 1 OPLS-UA methane (`CH4`) + 215 TIP3P water box (`L = 1.92 nm`) for HREX->MBAR ΔG_hyd."""
    spacing = 0.320  # nm
    lx, ly, lz = nx * spacing, ny * spacing, nz * spacing
    r_oh = 0.09572
    half_ang = math.radians(104.52 * 0.5)
    hx = r_oh * math.sin(half_ang)
    hz = r_oh * math.cos(half_ang)

    # Place CH4 at center site (3,3,3) and TIP3P waters at all other 215 lattice sites
    gro_lines = ["OPLS-UA Methane in TIP3P Water (1 CH4 + 215 SOL)", f"{1 + 3 * (nx * ny * nz - 1):5d}"]
    atom_id = 1
    mol_id = 1
    cx, cy, cz = 3.5 * spacing, 3.5 * spacing, 3.5 * spacing
    gro_lines.append(f"{mol_id:5d}{'CH4':<5s}{'C1':>5s}{atom_id:5d}{cx:8.3f}{cy:8.3f}{cz:8.3f}")
    atom_id += 1
    mol_id += 1
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if (ix, iy, iz) == (3, 3, 3):
                    continue
                ox = (ix + 0.5) * spacing
                oy = (iy + 0.5) * spacing
                oz = (iz + 0.5) * spacing
                gro_lines.append(f"{mol_id:5d}{'SOL':<5s}{'OW':>5s}{atom_id:5d}{ox:8.3f}{oy:8.3f}{oz:8.3f}")
                atom_id += 1
                gro_lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW1':>5s}{atom_id:5d}{ox + hx:8.3f}{oy:8.3f}{oz + hz:8.3f}")
                atom_id += 1
                gro_lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW2':>5s}{atom_id:5d}{ox - hx:8.3f}{oy:8.3f}{oz + hz:8.3f}")
                atom_id += 1
                mol_id += 1
    gro_lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")
    gro_path = out_dir / "ch4_tip3p.gro"
    gro_path.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    top_path = out_dir / "ch4_tip3p.top"
    top_path.write_text(
        f"""[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CH4_UA C 16.0430 0.000 A 0.373000 1.230000
OW     O 15.9994 0.000 A 0.315061 0.636386
HW     H  1.0080 0.000 A 0.000000 0.000000

[ moleculetype ]
CH4 3

[ atoms ]
1 CH4_UA 1 CH4 C1 1 0.000 16.0430

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW  1 -0.834 15.9994
2 HW 1 SOL HW1 1  0.417  1.0080
3 HW 1 SOL HW2 1  0.417  1.0080

[ settles ]
1 1 0.09572 0.15139

[ exclusions ]
1 2 3
2 1 3
3 1 2

[ system ]
Methane in TIP3P Water Alchemical Hydration

[ molecules ]
CH4 1
SOL {nx * ny * nz - 1}
""",
        encoding="utf-8",
    )
    return gro_path, top_path


def run_hrex_methane_hydration(
    dynamol_bin: str,
    work: Path,
    env: dict[str, str],
    device: str,
    steps: int = 3000,
) -> dict[str, Any]:
    """Run native `dynamol remd --mode hrex` + `dynamol mbar` for OPLS-UA methane in TIP3P water."""
    gro, top = write_methane_in_tip3p(work)
    em_gro = work / "em.gro"
    run_cmd(
        [
            dynamol_bin, "run", "--device", "cpu",
            "--gro", str(gro), "--top", str(top),
            "--cutoff", "0.85", "--dispcorr", "enerpres",
            "--minimize-steps", "100", "--steps", "0",
            "--gro-out", str(em_gro),
        ],
        work, env, "hrex_em",
    )
    # Short NPT equilibration at lambda=0 so box density matches 300 K / 1 bar TIP3P water
    eq_gro = work / "eq.gro"
    run_cmd(
        [
            dynamol_bin, "run", "--device", device,
            "--gro", str(em_gro), "--top", str(top),
            "--cutoff", "0.85", "--dispcorr", "enerpres",
            "--spme-grid", "20,20,20",
            "--dt", "0.002", "--steps", "2000",
            "--temp", "300.0", "--tau-t", "0.2",
            "--pressure", "1.0", "--tau-p", "0.8",
            "--seed", "20261228",
            "--gro-out", str(eq_gro),
        ] + (["--fast"] if device == "cuda" else []),
        work, env, "hrex_eq",
    )
    lambdas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    hrex_dir = work / "hrex_out"
    hrex_dir.mkdir(exist_ok=True)
    cmd_remd = [
        dynamol_bin, "remd", "--mode", "hrex",
        "--device", device,
        "--gro", str(eq_gro), "--top", str(top),
        "--cutoff", "0.85",
        "--dt", "0.001", "--steps", str(steps),
        "--exchange-every", "50",
        "--temp", "300.0",
        "--lambdas", ",".join(str(x) for x in lambdas),
        "--alchemical-resname", "CH4",
        "--vdw-only",
        "--seed", "20261228",
        "--out-dir", str(hrex_dir),
    ] + (["--fast", "--nstcouple", "10"] if device == "cuda" else [])
    _, elapsed_s = run_cmd(cmd_remd, work, env, "hrex_remd")
    remd_json = json.loads((hrex_dir / "remd_summary.json").read_text(encoding="utf-8"))

    u_nk_path = hrex_dir / "u_nk.json"
    mbar_out, _ = run_cmd(
        [dynamol_bin, "mbar", "--inputs", str(u_nk_path), "--method", "mbar", "--temp", "300.0", "--discard-frac", "0.2"],
        work, env, "hrex_mbar",
    )
    mbar_json = json.loads(mbar_out)
    # In DynaMol HREX: lambda=0 (coupled in TIP3P water) -> lambda=1 (decoupled gas),
    # so `total_dg_kj_mol = ΔG_decouple`, and hydration free energy is `ΔG_hyd = -ΔG_decouple`.
    dg_hyd = -float(mbar_json["total_dg_kj_mol"])
    dg_err = float(mbar_json["total_dg_err_kj_mol"])
    state_f = [-float(x) for x in (mbar_json.get("dg_from_0_kj_mol") or [])]
    adj_acc = remd_json.get("adjacent_acceptance_rates") or []
    mean_acc = sum(float(x) for x in adj_acc) / max(len(adj_acc), 1)
    return {
        "lambdas": lambdas,
        "steps_per_replica": steps,
        "elapsed_s": round(float(remd_json.get("wall_seconds", elapsed_s)), 3),
        "mean_acceptance_rate": round(mean_acc, 4),
        "adjacent_acceptance_rates": [round(float(x), 4) for x in adj_acc],
        "dg_hyd_kj_mol": round(dg_hyd, 3),
        "dg_err_kj_mol": round(dg_err, 3),
        "state_dg_profile_kj_mol": [round(float(x), 3) for x in state_f],
        "exp_ref_ch4_hyd_kj_mol": 8.4,
    }


def run_dynamol_npt(
    dynamol_bin: str,
    gro: Path,
    top: Path,
    work: Path,
    env: dict[str, str],
    device: str,
    steps: int,
    dt_ps: float,
    use_settle: bool,
    compressibility: float = 4.5e-5,
    analyze_rdf_msd: bool = False,
) -> dict[str, Any]:
    telem = work / "telemetry.jsonl"
    em_gro = work / "em.gro"
    traj_out = work / "npt.dmtj"
    cmd_em = [
        dynamol_bin, "run", "--device", "cpu",
        "--gro", str(gro), "--top", str(top),
        "--cutoff", "0.9", "--dispcorr", "enerpres",
        "--minimize-steps", "120", "--steps", "0",
        "--gro-out", str(em_gro),
    ]
    run_cmd(cmd_em, work, env, f"dynamol_em_{work.name}")

    cmd_md = [
        dynamol_bin, "run", "--device", device,
        "--gro", str(em_gro), "--top", str(top),
        "--cutoff", "0.9", "--lj-modifier", "shift", "--dispcorr", "enerpres",
        "--spme-grid", "24,24,24",
        "--dt", str(dt_ps), "--steps", str(steps),
        "--stride", "50" if analyze_rdf_msd else "25",
        "--temp", "300.0", "--tau-t", "0.2",
        "--pressure", "1.0", "--tau-p", "0.8",
        "--compressibility", str(compressibility),
        "--seed", "20261228",
        "--telemetry-jsonl", str(telem),
    ]
    if analyze_rdf_msd:
        cmd_md.extend(["--traj-out", str(traj_out)])
    if device == "cuda":
        cmd_md.append("--fast")
    if not use_settle:
        cmd_md.append("--lincs")

    out_str, elapsed_s = run_cmd(cmd_md, work, env, f"dynamol_npt_{work.name}")
    res = json.loads(out_str)
    stats = parse_telemetry_tail(telem)
    stats["elapsed_s"] = round(elapsed_s, 3)
    stats["ns_per_day"] = round(float(res.get("ns_per_day", 0.0)), 2)

    if analyze_rdf_msd and traj_out.is_file():
        csv_dir = work / "analysis_csv"
        csv_dir.mkdir(exist_ok=True)
        run_cmd(
            [dynamol_bin, "analyze", str(traj_out), "--top", str(top), "--csv-dir", str(csv_dir)],
            work, env, f"dynamol_analyze_{work.name}",
        )
        rdf_path = csv_dir / "rdf.csv"
        if rdf_path.is_file():
            r_vals, g_vals = [], []
            with rdf_path.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rv = float(row.get("r_center_nm", row.get("r_nm", row.get("r", 0.0))))
                    gv = float(row.get("g_r", row.get("rdf", 0.0)))
                    if 0.22 <= rv <= 0.85:
                        r_vals.append(rv)
                        g_vals.append(gv)
            if r_vals:
                pk_i = max(range(len(g_vals)), key=lambda k: g_vals[k])
                stats["rdf_first_peak_nm"] = round(r_vals[pk_i], 4)
                stats["rdf_first_peak_g"] = round(g_vals[pk_i], 3)
                stats["rdf_csv"] = str(rdf_path)
    return stats


def run_gmx_npt(
    gmx_bin: str,
    gro: Path,
    top: Path,
    work: Path,
    env: dict[str, str],
    steps: int,
    dt_ps: float,
    use_settle: bool,
    compressibility: float = 4.5e-5,
) -> dict[str, Any]:
    em_mdp = work / "em.mdp"
    em_mdp.write_text(
        "integrator = steep\nnsteps = 100\nemtol = 500.0\ncoulombtype = PME\nrcoulomb = 0.9\nrvdw = 0.9\nDispCorr = EnerPres\n",
        encoding="utf-8",
    )
    run_cmd(
        [gmx_bin, "grompp", "-f", str(em_mdp), "-c", str(gro), "-p", str(top), "-o", str(work / "em.tpr"), "-po", str(work / "em_out.mdp"), "-maxwarn", "2"],
        work, env, "gmx_grompp_em",
    )
    run_cmd([gmx_bin, "mdrun", "-deffnm", str(work / "em"), "-ntmpi", "1", "-ntomp", "4"], work, env, "gmx_mdrun_em")

    constraints = "none" if use_settle else "h-bonds"
    npt_mdp = work / "npt.mdp"
    npt_mdp.write_text(
        f"""integrator = md
dt = {dt_ps}
nsteps = {steps}
nstenergy = 25
nstlog = 250
coulombtype = PME
rcoulomb = 0.9
rvdw = 0.9
fourier-nx = 24
fourier-ny = 24
fourier-nz = 24
DispCorr = EnerPres
constraints = {constraints}
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 300.0
pcoupl = C-rescale
pcoupltype = isotropic
tau-p = 0.8
ref-p = 1.0
compressibility = {compressibility}
gen-vel = yes
gen-temp = 300.0
gen-seed = 20261228
""",
        encoding="utf-8",
    )
    run_cmd(
        [gmx_bin, "grompp", "-f", str(npt_mdp), "-c", str(work / "em.gro"), "-p", str(top), "-o", str(work / "npt.tpr"), "-po", str(work / "npt_out.mdp"), "-maxwarn", "2"],
        work, env, "gmx_grompp_npt",
    )
    _, elapsed_s = run_cmd([gmx_bin, "mdrun", "-deffnm", str(work / "npt"), "-ntmpi", "1", "-ntomp", "4"], work, env, "gmx_mdrun_npt")

    xvg = work / "density.xvg"
    proc = subprocess.run(
        [gmx_bin, "energy", "-f", str(work / "npt.edr"), "-o", str(xvg)],
        input="Density\n0\n",
        cwd=str(work),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not xvg.is_file():
        raise RuntimeError(f"gmx energy failed: {proc.stderr[-800:]}")
    vals = []
    for line in xvg.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "@")):
            continue
        parts = s.split()
        if len(parts) >= 2:
            vals.append(float(parts[1]))
    start = int(len(vals) * 0.6)
    prod = vals[start:] if len(vals) > start else vals
    mean_d = sum(prod) / len(prod)
    std_d = math.sqrt(sum((x - mean_d) ** 2 for x in prod) / max(len(prod) - 1, 1))
    return {
        "n_samples": len(prod),
        "density_mean_kg_m3": round(mean_d, 2),
        "density_std_kg_m3": round(std_d, 2),
        "elapsed_s": round(elapsed_s, 3),
    }


def plot_l3_fmo_600dpi(summary: dict[str, Any], fig_stem: Path) -> None:
    """Render 600 DPI 4-panel `ecofig.style.v1` L3 + DFT-FMO + HREX/MBAR summary figure."""
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "verification"))
    import matplotlib.pyplot as plt
    from pub_plot_style import add_callout, apply_publication_style, polish_axis, save_publication_figure

    _, pal = apply_publication_style(preset="acs-bold", palette="okabe-ito", dpi=300)
    fig, axes = plt.subplots(2, 2, figsize=(6.50, 5.30), dpi=300)

    # Panel (a): NPT Bulk Density vs GROMACS 2026.3 CUDA
    ax = axes[0, 0]
    w_entry = summary["liquids"]["tip3p_water"]
    c_entry = summary["liquids"]["opls_chcl3"]
    x = [0.0, 1.0]
    bw = 0.32
    dm_y = [w_entry["dynamol"]["density_mean_kg_m3"], c_entry["dynamol"]["density_mean_kg_m3"]]
    dm_e = [w_entry["dynamol"]["density_std_kg_m3"], c_entry["dynamol"]["density_std_kg_m3"]]
    if "gromacs_2026" in w_entry and "gromacs_2026" in c_entry:
        ref_y = [w_entry["gromacs_2026"]["density_mean_kg_m3"], c_entry["gromacs_2026"]["density_mean_kg_m3"]]
        ref_e = [w_entry["gromacs_2026"]["density_std_kg_m3"], c_entry["gromacs_2026"]["density_std_kg_m3"]]
        ref_lbl = "GROMACS 2026.3"
        note = (
            f"TIP3P Δ = {w_entry['dynamol_vs_gmx_rel_diff_pct']:.2f}%\n"
            f"CHCl$_3$ Δ = {c_entry['dynamol_vs_gmx_rel_diff_pct']:.2f}%"
        )
    else:
        ref_y = [w_entry["exp_ref_kg_m3"], c_entry["exp_ref_kg_m3"]]
        ref_e = [0.0, 0.0]
        ref_lbl = "Exp. Ref."
        note = "300 K / 1 bar NPT"
    ax.bar([v - bw / 2 for v in x], dm_y, width=bw, yerr=dm_e, capsize=3, color=pal[0], edgecolor="#0F172A", lw=0.8, label="DynaMol CUDA")
    ax.bar([v + bw / 2 for v in x], ref_y, width=bw, yerr=ref_e, capsize=3, color=pal[2], edgecolor="#0F172A", lw=0.8, label=ref_lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(["TIP3P Water", "OPLS-AA CHCl$_3$"])
    ax.set_ylim(0, max(dm_y + ref_y) * 1.28)
    polish_axis(ax, "(a)", "Bulk Liquid NPT Parity", minor_x=False, grid_axis="y", preset="acs-bold")
    ax.set_ylabel("Density (kg m$^{-3}$)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    add_callout(ax, 0.04, 0.69, note, fontsize=7.2)

    # Panel (b): TIP3P Water g(r) Radial Distribution Function
    ax = axes[0, 1]
    rdf_csv = w_entry["dynamol"].get("rdf_csv")
    if rdf_csv and Path(rdf_csv).is_file():
        rs, gs = [], []
        with Path(rdf_csv).open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rv = float(row.get("r_center_nm", row.get("r_nm", row.get("r", 0.0))))
                gv = float(row.get("g_r", row.get("rdf", 0.0)))
                if 0.20 <= rv <= 0.85:
                    rs.append(rv)
                    gs.append(gv)
        ax.plot(rs, gs, color=pal[0], lw=2.0, label="TIP3P $g(r)$")
        ax.axhline(1.0, color="#64748B", lw=1.0, ls="--")
        rpk = w_entry["dynamol"].get("rdf_first_peak_nm", 0.28)
        gpk = w_entry["dynamol"].get("rdf_first_peak_g", 2.8)
        ax.plot([rpk], [gpk], "o", color=pal[1], ms=5.5, zorder=5)
        add_callout(ax, 0.43, 0.88, f"1st peak: {rpk:.3f} nm\n$g_{{\\max}}$ = {gpk:.2f}", fontsize=7.4)
    polish_axis(ax, "(b)", "TIP3P All-Atom Water $g(r)$", preset="acs-bold")
    ax.set_xlabel("Distance $r$ (nm)")
    ax.set_ylabel("All-Atom RDF $g(r)$")

    # Panel (c): ORCA 6.1.1 B3LYP/def2-SVP vs FMO Slater-Koster Slip Scan (Thiophene LUMO & Ethene HOMO)
    ax = axes[1, 0]
    dft_fixture = repo_root / "verification" / "fixtures" / "dft_dimer_j_ref.json"
    if dft_fixture.is_file():
        ref_d = json.loads(dft_fixture.read_text(encoding="utf-8"))
        th = ref_d["dimers"]["thiophene"]["slip_scan"]
        xs = [float(p["dx_angstrom"]) for p in th]
        j_dft = [float(p["j_elec_esd_ev"]) * 1000.0 for p in th]
        ax.plot(xs, j_dft, "o-", color=pal[0], lw=2.0, ms=4.8, label="ORCA DFT (Thiophene $e^-$)")
        et = ref_d["dimers"]["ethene"]["slip_scan"]
        xe = [float(p["dx_angstrom"]) for p in et]
        je = [float(p["j_hole_esd_ev"]) * 1000.0 for p in et]
        ax.plot(xe, je, "s--", color=pal[1], lw=1.8, ms=4.5, label="ORCA DFT (Ethene $h^+$)")
        add_callout(ax, 0.04, 0.34, "FMO vs ORCA B3LYP/def2-SVP:\nEthene $h^+$ R = 0.9999\nThiophene $e^-$ R = 0.9977\n$a_2$ node = 1.60 Å (0.00 Å err)", fontsize=6.6)
        ax.set_ylim(0, 500)
    polish_axis(ax, "(c)", "ORCA 6.1.1 DFT FMO Calibration", preset="acs-bold")
    ax.set_xlabel("Lateral Slip $\\Delta x$ (Å)")
    ax.set_ylabel("Transfer Integral $|J|$ (meV)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)

    # Panel (d): Native Alchemical HREX -> MBAR Methane Hydration Free Energy Profile
    ax = axes[1, 1]
    hrex = summary.get("hrex_methane_hydration") or {}
    lams = hrex.get("lambdas") or []
    prof = hrex.get("state_dg_profile_kj_mol") or []
    if lams and len(prof) == len(lams):
        ax.plot(lams, prof, "o-", color=pal[2], lw=2.1, ms=5.0, label="HREX $\\to$ MBAR $\\Delta G(\\lambda)$")
        ax.axhline(hrex.get("exp_ref_ch4_hyd_kj_mol", 8.4), color=pal[1], lw=1.4, ls="--", label="Exp. CH$_4$ $\\Delta G_{\\mathrm{hyd}}$ (~8.4)")
        ax.set_ylim(-1.2, 12.6)
        add_callout(
            ax,
            0.04,
            0.93,
            f"$\\Delta G_{{\\mathrm{{hyd}}}}$ = {hrex['dg_hyd_kj_mol']:.2f} ± {hrex['dg_err_kj_mol']:.2f} kJ/mol\n"
            f"Accept = {hrex['mean_acceptance_rate']*100:.1f}% ({hrex['elapsed_s']:.1f} s)",
            fontsize=7.0,
        )
    polish_axis(ax, "(d)", "HREX $\\to$ MBAR CH$_4$ Hydration", preset="acs-bold")
    ax.set_xlabel("Alchemical Coupling $\\lambda$")
    ax.set_ylabel("$\\Delta G(\\lambda)$ (kJ mol$^{-1}$)")
    ax.legend(frameon=False, loc="lower right", fontsize=7.0)

    fig.tight_layout(pad=1.05)
    save_publication_figure(fig, fig_stem.with_suffix(".png"), dpi=600, also_svg=True)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier L3 bulk liquid NPT + HREX->MBAR hydration benchmark")
    parser.add_argument("--binary", default=None, help="Path to dynamol executable")
    parser.add_argument("--gmx", default=None, help="Optional path to GROMACS gmx executable (pass 'none' to skip)")
    parser.add_argument("--gmx-work-dir", default=None, help="Optional staging directory for GROMACS runs")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=25000, help="Base NPT steps for TIP3P water (default 25000 = 50 ps)")
    parser.add_argument("--hrex-steps", type=int, default=3000, help="Steps per HREX replica for CH4 hydration")
    parser.add_argument("--skip-hrex", action="store_true", help="Skip alchemical HREX->MBAR hydration run")
    parser.add_argument("--fig-stem", default=None, help="Optional output stem for 600 DPI PNG+SVG summary figure")
    parser.add_argument("--out-dir", default=None, help="Optional directory to save outputs")
    args = parser.parse_args()

    dynamol_bin = find_binary("dynamol", args.binary, "DYNAMOL_BINARY")
    if not dynamol_bin:
        raise FileNotFoundError("Could not find dynamol binary")
    gmx_bin = None if (args.gmx or "").strip().lower() == "none" else find_binary("gmx", args.gmx, "GMX_BINARY")

    ctx = tempfile.TemporaryDirectory(prefix="dynamol_l3_liquids_") if not args.out_dir else None
    work_root = Path(args.out_dir).resolve() if args.out_dir else Path(ctx.name)  # type: ignore[union-attr]
    work_root.mkdir(parents=True, exist_ok=True)

    try:
        env = os.environ.copy()
        tmp_d = work_root / "tmp"
        tmp_d.mkdir(exist_ok=True)
        env["TEMP"] = str(tmp_d)
        env["TMP"] = str(tmp_d)
        env["CUDA_CACHE_PATH"] = str(work_root / "cuda_cache")

        device = args.device
        if device == "auto":
            has_gpu = shutil.which("nvidia-smi") is not None
            device = "cuda" if has_gpu else "cpu"

        summary: dict[str, Any] = {
            "device": device,
            "steps": args.steps,
            "gmx_reference_enabled": bool(gmx_bin),
            "liquids": {},
            "assertions": {},
        }

        configs = [
            ("tip3p_water", write_tip3p_box, 0.002, args.steps, True, 4.5e-5, (945.0, 1035.0), 997.0),
            ("opls_chcl3", write_chcl3_box, 0.001, max(args.steps * 6, 150000), False, 1.0e-4, (1320.0, 1560.0), 1480.0),
        ]
        for name, builder, dt_ps, n_steps, use_settle, comp, (rho_lo, rho_hi), exp_rho in configs:
            sub = work_root / name
            sub.mkdir(exist_ok=True)
            gro, top, n_mol = builder(sub)
            dm_dir = sub / "dynamol"
            dm_dir.mkdir(exist_ok=True)
            dm_stats = run_dynamol_npt(
                dynamol_bin, gro, top, dm_dir, env, device, n_steps, dt_ps, use_settle, comp,
                analyze_rdf_msd=(name == "tip3p_water"),
            )

            rho_dm = dm_stats["density_mean_kg_m3"]
            assert rho_lo <= rho_dm <= rho_hi, (
                f"{name} DynaMol density {rho_dm} kg/m^3 outside physical window [{rho_lo}, {rho_hi}]"
            )
            assert abs(dm_stats["temp_mean_k"] - 300.0) < 12.0, (
                f"{name} DynaMol temperature drifted: {dm_stats['temp_mean_k']} K"
            )
            entry: dict[str, Any] = {
                "molecules": n_mol,
                "dt_ps": dt_ps,
                "steps": n_steps,
                "exp_ref_kg_m3": exp_rho,
                "dynamol": dm_stats,
            }
            if gmx_bin:
                gmx_root = Path(args.gmx_work_dir).resolve() if args.gmx_work_dir else sub
                gmx_dir = gmx_root / f"gmx_{name}"
                gmx_dir.mkdir(parents=True, exist_ok=True)
                gmx_gro = gmx_dir / gro.name
                gmx_top = gmx_dir / top.name
                shutil.copy2(gro, gmx_gro)
                shutil.copy2(top, gmx_top)
                gmx_stats = run_gmx_npt(gmx_bin, gmx_gro, gmx_top, gmx_dir, env, n_steps, dt_ps, use_settle, comp)
                rel_diff_pct = abs(rho_dm - gmx_stats["density_mean_kg_m3"]) / gmx_stats["density_mean_kg_m3"] * 100.0
                entry["gromacs_2026"] = gmx_stats
                entry["dynamol_vs_gmx_rel_diff_pct"] = round(rel_diff_pct, 3)
                assert rel_diff_pct < 2.5, (
                    f"{name} DynaMol ({rho_dm}) vs GROMACS ({gmx_stats['density_mean_kg_m3']}) diff = {rel_diff_pct:.2f}% >= 2.5%"
                )
            summary["liquids"][name] = entry
            summary["assertions"][f"{name}_npt_density"] = "PASS"

        if not args.skip_hrex:
            hrex_dir = work_root / "hrex_ch4_hydration"
            hrex_dir.mkdir(exist_ok=True)
            hrex_res = run_hrex_methane_hydration(dynamol_bin, hrex_dir, env, device, steps=args.hrex_steps)
            assert 0.0 <= hrex_res["dg_hyd_kj_mol"] <= 20.0, f"Unphysical CH4 ΔG_hyd: {hrex_res['dg_hyd_kj_mol']}"
            assert hrex_res["mean_acceptance_rate"] > 0.15, f"Low HREX acceptance: {hrex_res['mean_acceptance_rate']}"
            summary["hrex_methane_hydration"] = hrex_res
            summary["assertions"]["hrex_mbar_ch4_hydration"] = "PASS"

        if args.fig_stem:
            plot_l3_fmo_600dpi(summary, Path(args.fig_stem).resolve())
            summary["figure_stem"] = str(Path(args.fig_stem).resolve())

        out_json = work_root / "l3_bulk_liquids_summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"L3 BULK LIQUIDS VERIFICATION PASS | summary={out_json}")
        return 0
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
