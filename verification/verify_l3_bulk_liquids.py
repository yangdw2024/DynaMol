#!/usr/bin/env python3
"""Tier L3 Bulk Liquid Thermodynamic Benchmark (TIP3P Water & OPLS-AA Chloroform)
verifying DynaMol NPT equilibrium density (kg/m^3), temperature stability, and optional
side-by-side parity against GROMACS 2026 (`gmx`).

Zero hardcoded machine paths: auto-detects `dynamol` and optional `gmx` via CLI flags,
environment variables, PATH, or repository-relative build directories.
"""
from __future__ import annotations

import argparse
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
) -> dict[str, Any]:
    telem = work / "telemetry.jsonl"
    em_gro = work / "em.gro"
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
        "--cutoff", "0.9", "--dispcorr", "enerpres",
        "--spme-grid", "24,24,24",
        "--dt", str(dt_ps), "--steps", str(steps),
        "--stride", "25",
        "--temp", "300.0", "--tau-t", "0.2",
        "--pressure", "1.0", "--tau-p", "0.8",
        "--compressibility", str(compressibility),
        "--seed", "20261228",
        "--telemetry-jsonl", str(telem),
    ]
    if device == "cuda":
        cmd_md.append("--fast")
    if not use_settle:
        cmd_md.append("--lincs")

    out_str, elapsed_s = run_cmd(cmd_md, work, env, f"dynamol_npt_{work.name}")
    res = json.loads(out_str)
    stats = parse_telemetry_tail(telem)
    stats["elapsed_s"] = round(elapsed_s, 3)
    stats["ns_per_day"] = round(float(res.get("ns_per_day", 0.0)), 2)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier L3 bulk liquid NPT benchmark (TIP3P & CHCl3)")
    parser.add_argument("--binary", default=None, help="Path to dynamol executable")
    parser.add_argument("--gmx", default=None, help="Optional path to GROMACS gmx executable (pass 'none' to skip)")
    parser.add_argument("--gmx-work-dir", default=None, help="Optional staging directory for GROMACS runs")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=25000, help="Base NPT steps for TIP3P water (default 25000 = 50 ps)")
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
            ("opls_chcl3", write_chcl3_box, 0.001, max(args.steps * 3, 80000), False, 1.0e-4, (1320.0, 1560.0), 1480.0),
        ]
        for name, builder, dt_ps, n_steps, use_settle, comp, (rho_lo, rho_hi), exp_rho in configs:
            sub = work_root / name
            sub.mkdir(exist_ok=True)
            gro, top, n_mol = builder(sub)
            dm_dir = sub / "dynamol"
            dm_dir.mkdir(exist_ok=True)
            dm_stats = run_dynamol_npt(dynamol_bin, gro, top, dm_dir, env, device, n_steps, dt_ps, use_settle, comp)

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
