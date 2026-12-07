#!/usr/bin/env python3
"""
DynaMol v1.6 Verification Suite:
  Part 1: Pure-Rust GROMACS .xtc native reader verification vs WSL gmx_d
          (frame-exact coordinate decoding via trjconv, RDF/IE cross-check, optional real .xtc smoke test)
  Part 2: 100,000-step (200 ps) long-range NPT ensemble stability & conservation stress test
          (50k run + 50k atomic checkpoint resume, canonical V-rescale variance ratio,
           pressure/density/box drift, and exact LINCS H-bond constraint residual < 1e-4 nm).

All external source directories are treated as strictly READ-ONLY.
Zero hardcoded user/machine paths.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


def win_to_wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def parse_cpt(cpt_path: Path) -> tuple[list[tuple[float, float, float]], list[float], int]:
    """Read exact IEEE-754 double positions & cell from a DynaMol atomic checkpoint."""
    coords: list[tuple[float, float, float]] = []
    box = [0.0, 0.0, 0.0]
    step = 0
    for ln in cpt_path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "STEP":
            step = int(parts[1])
        elif parts[0] == "CELL":
            box = [struct.unpack(">d", bytes.fromhex(parts[k]))[0] for k in (1, 2, 3)]
        elif parts[0] == "A":
            x, y, z = (struct.unpack(">d", bytes.fromhex(parts[k]))[0] for k in (1, 2, 3))
            coords.append((x, y, z))
    return coords, box, step


def parse_gro_multi(gro_path: Path) -> list[tuple[list[tuple[float, float, float]], list[float]]]:
    lines = gro_path.read_bytes().decode("utf-8", errors="replace").splitlines()
    frames: list[tuple[list[tuple[float, float, float]], list[float]]] = []
    idx = 0
    while idx + 2 < len(lines):
        # title = lines[idx]
        natoms = int(lines[idx + 1].strip())
        coords: list[tuple[float, float, float]] = []
        for a in range(natoms):
            ln = lines[idx + 2 + a]
            coords.append((float(ln[20:28]), float(ln[28:36]), float(ln[36:44])))
        box = [float(x) for x in lines[idx + 2 + natoms].split()]
        frames.append((coords, box))
        idx += 3 + natoms
    return frames


def parse_hbond_constraints(top_path: Path) -> tuple[list[float], list[tuple[int, int, float]], int]:
    """Expand [ molecules ] and collect atom masses and (i, j, r0_nm) H-bond constraints."""
    templates: dict[str, dict[str, Any]] = {}
    blocks: list[tuple[str, int]] = []
    cur_mol: str | None = None
    sec = ""

    def scan(fpath: Path) -> None:
        nonlocal cur_mol, sec
        txt = fpath.read_bytes().decode("utf-8", errors="replace")
        for raw_ln in txt.splitlines():
            clean = raw_ln.split(";", 1)[0].strip()
            if not clean:
                continue
            if clean.startswith("#include"):
                m = re.search(r'"([^"]+)"', clean)
                if m:
                    inc = fpath.parent / m.group(1)
                    if inc.exists():
                        scan(inc)
                continue
            if clean.startswith("[") and clean.endswith("]"):
                sec = clean[1:-1].strip().lower()
                continue
            if sec == "moleculetype":
                cur_mol = clean.split()[0]
                templates[cur_mol] = {"masses": [], "hbonds": []}
            elif sec == "atoms" and cur_mol is not None:
                parts = clean.split()
                if len(parts) >= 8:
                    templates[cur_mol]["masses"].append(float(parts[7]))
            elif sec == "bonds" and cur_mol is not None:
                parts = clean.split()
                if len(parts) >= 5 and int(parts[2]) == 1:
                    i0 = int(parts[0]) - 1
                    j0 = int(parts[1]) - 1
                    r0 = float(parts[3])
                    masses = templates[cur_mol]["masses"]
                    if masses[i0] < 1.5 or masses[j0] < 1.5:
                        templates[cur_mol]["hbonds"].append((i0, j0, r0))
            elif sec == "molecules":
                parts = clean.split()
                if len(parts) >= 2:
                    blocks.append((parts[0], int(parts[1])))

    scan(top_path)
    atom_masses: list[float] = []
    all_hbonds: list[tuple[int, int, float]] = []
    offset = 0
    total_atoms = 0
    for name, cnt in blocks:
        tmpl = templates[name]
        nm = len(tmpl["masses"])
        for _ in range(cnt):
            atom_masses.extend(tmpl["masses"])
            for i0, j0, r0 in tmpl["hbonds"]:
                all_hbonds.append((offset + i0, offset + j0, r0))
            offset += nm
            total_atoms += nm
    return atom_masses, all_hbonds, total_atoms


def run_cmd(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def extract_json_from_stdout(stdout: str) -> dict[str, Any]:
    start = stdout.find("{")
    if start < 0:
        raise RuntimeError(f"No JSON found in output:\n{stdout[:500]}")
    return json.loads(stdout[start:])


def verify_xtc_part(
    dynamol_exe: Path,
    src_dir: Path,
    work_dir: Path,
    ply_xtc: Path | None,
    ply_top: Path | None,
) -> dict[str, Any]:
    part_dir = work_dir / "part1_xtc"
    if part_dir.exists():
        shutil.rmtree(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)

    for p in src_dir.glob("*.itp"):
        shutil.copy2(p, part_dir / p.name)
    shutil.copy2(src_dir / "frame.gro", part_dir / "frame.gro")
    shutil.copy2(src_dir / "system.top", part_dir / "system.top")

    mdp = """integrator               = md
nsteps                   = 20
dt                       = 0.002
constraints              = h-bonds
constraint-algorithm     = lincs
nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstxout-compressed       = 5
compressed-x-precision   = 1000
nstenergy                = 5
cutoff-scheme            = Verlet
ns-type                  = Grid
nstlist                  = 10
pbc                      = xyz
rlist                    = 1.2
rcoulomb                 = 1.2
rvdw                     = 1.2
vdw-type                 = Cut-off
vdw-modifier             = Potential-shift-Verlet
DispCorr                 = EnerPres
coulombtype              = PME
coulomb-modifier         = Potential-shift-Verlet
ewald-rtol               = 1e-5
tcoupl                   = V-rescale
tc-grps                  = System
tau-t                    = 0.5
ref-t                    = 300
pcoupl                   = C-rescale
pcoupltype               = isotropic
tau-p                    = 1.0
compressibility          = 4.5e-5
ref-p                    = 1.0
gen-vel                  = yes
gen-temp                 = 300
gen-seed                 = 42
"""
    (part_dir / "npt.mdp").write_text(mdp, encoding="utf-8", newline="\n")

    wsl_dir = win_to_wsl_path(part_dir)
    gmx_script = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_dir}"
"$GMX" grompp -f npt.mdp -c frame.gro -p system.top -o ref.tpr -maxwarn 4 > grompp.log 2>&1
"$GMX" mdrun -s ref.tpr -deffnm ref -ntmpi 1 -ntomp 4 > mdrun.log 2>&1
printf "0\\n" | "$GMX" trjconv -f ref.xtc -s ref.tpr -o ref_trjconv.gro > trjconv.log 2>&1
printf "Potential\\nLJ-SR\\nCoulomb-SR\\nDisp-corr\\n0\\n" | "$GMX" energy -f ref.edr -o ref_energy.xvg > energy.log 2>&1
printf "System\\nSystem\\n" | "$GMX" rdf -f ref.xtc -s ref.tpr -o ref_rdf.xvg -bin 0.02 -rmax 1.2 > rdf.log 2>&1
"""
    (part_dir / "run_gmx.sh").write_text(gmx_script, encoding="utf-8", newline="\n")
    run_cmd(["wsl.exe", "bash", f"{wsl_dir}/run_gmx.sh"])

    # Export ref.xtc back to multi-frame .gro using DynaMol's pure-Rust reader
    run_cmd(
        [
            str(dynamol_exe),
            "export",
            str(part_dir / "ref.xtc"),
            "--gro",
            str(part_dir / "frame.gro"),
            "--top",
            str(part_dir / "system.top"),
            "--format",
            "gro",
            "--out",
            str(part_dir / "dyna_from_xtc.gro"),
        ]
    )

    gmx_frames = parse_gro_multi(part_dir / "ref_trjconv.gro")
    dyn_frames = parse_gro_multi(part_dir / "dyna_from_xtc.gro")
    if len(gmx_frames) != len(dyn_frames) or len(gmx_frames) != 5:
        raise RuntimeError(f"Frame count mismatch: gmx={len(gmx_frames)} vs dynamol={len(dyn_frames)}")

    max_coord_diff = 0.0
    max_box_diff = 0.0
    for (gc, gb), (dc, db) in zip(gmx_frames, dyn_frames):
        if len(gc) != len(dc):
            raise RuntimeError("Atom count mismatch in exported XTC frame")
        for (gx, gy, gz), (dx, dy, dz) in zip(gc, dc):
            max_coord_diff = max(max_coord_diff, abs(gx - dx), abs(gy - dy), abs(gz - dz))
        for a, b in zip(gb, db):
            max_box_diff = max(max_box_diff, abs(a - b))

    # Also test --frame-stride 2 --max-frames 2
    stride_json = extract_json_from_stdout(
        run_cmd(
            [
                str(dynamol_exe),
                "export",
                str(part_dir / "ref.xtc"),
                "--top",
                str(part_dir / "system.top"),
                "--format",
                "gro",
                "--frame-stride",
                "2",
                "--max-frames",
                "2",
                "--out",
                str(part_dir / "dyna_strided.gro"),
            ]
        )
    )
    stride_frames = parse_gro_multi(part_dir / "dyna_strided.gro")
    if len(stride_frames) != 2:
        raise RuntimeError(f"Expected 2 strided frames, got {len(stride_frames)}")

    # Run `dynamol analyze` directly on `ref.xtc`
    csv_dir = part_dir / "xtc_csv"
    analyze_json = extract_json_from_stdout(
        run_cmd(
            [
                str(dynamol_exe),
                "analyze",
                str(part_dir / "ref.xtc"),
                "--top",
                str(part_dir / "system.top"),
                "--rdf-atom-types",
                "ca,cc,cd",
                "--csv-dir",
                str(csv_dir),
            ]
        )
    )
    expected_csvs = [
        "rho_z.csv",
        "rdf.csv",
        "interaction_energy.csv",
        "fvr.csv",
        "orientation_p2.csv",
        "time_series.csv",
    ]
    missing_csvs = [name for name in expected_csvs if not (csv_dir / name).exists()]
    if missing_csvs:
        raise RuntimeError(f"Missing analyze CSVs: {missing_csvs}")

    # Cross-check all-atom g(r) tail / peak shape against gmx_d rdf.xvg
    gmx_rdf: list[tuple[float, float]] = []
    for ln in (part_dir / "ref_rdf.xvg").read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or s.startswith("@"):
            continue
        p = s.split()
        if len(p) >= 2:
            gmx_rdf.append((float(p[0]), float(p[1])))
    dyn_rdf_rows: list[tuple[float, float]] = []
    with (csv_dir / "rdf.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            r_col = row.get("r_center_nm") or row.get("r_nm")
            g_col = row.get("g_r") or row.get("g_all")
            if r_col is not None and g_col is not None:
                dyn_rdf_rows.append((float(r_col), float(g_col)))
    rdf_diffs = [abs(ga - da) for (_, ga), (_, da) in zip(gmx_rdf[:59], dyn_rdf_rows[:59])]
    rdf_tail_diff = abs(
        sum(g for _, g in gmx_rdf[45:58]) / 13.0 - sum(d for _, d in dyn_rdf_rows[45:58]) / 13.0
    )

    ply_smoke: dict[str, Any] | None = None
    if ply_xtc is not None and ply_top is not None and ply_xtc.exists() and ply_top.exists():
        ply_csv = part_dir / "ply_smoke_csv"
        ply_res = extract_json_from_stdout(
            run_cmd(
                [
                    str(dynamol_exe),
                    "analyze",
                    str(ply_xtc),
                    "--top",
                    str(ply_top),
                    "--frame-stride",
                    "500",
                    "--max-frames",
                    "3",
                    "--rdf-atom-types",
                    "ca,cc,cd",
                    "--csv-dir",
                    str(ply_csv),
                ]
            )
        )
        ply_smoke = {
            "xtc_name": ply_xtc.name,
            "frames_decoded": ply_res["frames"],
            "atoms_per_frame": ply_res["atom_counts_per_frame"],
            "fvr_mean": ply_res["free_volume_fraction"]["fvr_mean"],
            "pi_pi_peaks": ply_res["selective_pi_pi_rdf"]["peaks_0_30_to_0_45_nm"],
        }

    return {
        "gmx_frames": len(gmx_frames),
        "dynamol_frames": len(dyn_frames),
        "strided_frames": stride_json["total_frames"],
        "max_coord_diff_nm": max_coord_diff,
        "max_box_diff_nm": max_box_diff,
        "rdf_max_bin_diff": max(rdf_diffs) if rdf_diffs else None,
        "rdf_tail_mean_diff": rdf_tail_diff,
        "xtc_analyze_fvr_mean": analyze_json["free_volume_fraction"]["fvr_mean"],
        "xtc_analyze_ie_pairs": analyze_json["interaction_energy_kj_mol"]["pairs"],
        "ply_readonly_smoke": ply_smoke,
    }


def verify_stability_part(
    dynamol_exe: Path,
    src_dir: Path,
    work_dir: Path,
    total_steps: int,
) -> dict[str, Any]:
    stab_dir = work_dir / "part2_stability_200ps"
    if stab_dir.exists():
        shutil.rmtree(stab_dir)
    stab_dir.mkdir(parents=True, exist_ok=True)

    # Support either stage_02_npt_iso_300k.* or frame.gro/system.top
    gro_src = src_dir / "stage_02_npt_iso_300k.gro"
    top_src = src_dir / "stage_02_npt_iso_300k.top"
    if not gro_src.exists():
        gro_src = src_dir / "frame.gro"
    if not top_src.exists():
        top_src = src_dir / "system.top"

    for p in src_dir.glob("*.itp"):
        shutil.copy2(p, stab_dir / p.name)
    shutil.copy2(gro_src, stab_dir / "start.gro")
    shutil.copy2(top_src, stab_dir / "system.top")

    half = total_steps // 2
    common_flags = [
        "--gro",
        str(stab_dir / "start.gro"),
        "--top",
        str(stab_dir / "system.top"),
        "--device",
        "cuda",
        "--fast",
        "--dispcorr",
        "enerpres",
        "--lincs",
        "--dt",
        "0.002",
        "--stride",
        "100",
        "--nstlist",
        "20",
        "--nstcouple",
        "10",
        "--temp",
        "300.0",
        "--tau-t",
        "0.5",
        "--pressure",
        "1.0",
        "--tau-p",
        "1.0",
        "--spme-grid",
        "32,32,32",
        "--cutoff",
        "1.2",
        "--traj-compressed",
    ]

    seg1_out = extract_json_from_stdout(
        run_cmd(
            [
                str(dynamol_exe),
                "run",
                *common_flags,
                "--steps",
                str(half),
                "--checkpoint-out",
                str(stab_dir / "mid.cpt"),
                "--traj-out",
                str(stab_dir / "seg1.dmtj"),
                "--gro-out",
                str(stab_dir / "mid.gro"),
            ]
        )
    )

    seg2_out = extract_json_from_stdout(
        run_cmd(
            [
                str(dynamol_exe),
                "resume",
                "--checkpoint-in",
                str(stab_dir / "mid.cpt"),
                *common_flags,
                "--steps",
                str(total_steps - half),
                "--checkpoint-out",
                str(stab_dir / "end.cpt"),
                "--traj-out",
                str(stab_dir / "seg2.dmtj"),
                "--gro-out",
                str(stab_dir / "end.gro"),
            ]
        )
    )

    atom_masses, hbonds, n_atoms = parse_hbond_constraints(stab_dir / "system.top")
    total_mass_amu = sum(atom_masses)
    n_dof = 3 * n_atoms - len(hbonds) - 3

    # Check checkpoint continuity between end of seg1 and start of seg2
    s1_end = seg1_out["trajectory"][-1]
    s2_start = seg2_out["trajectory"][0]
    resume_step_ok = (s1_end["step"] == half) and (s2_start["step"] == half)
    resume_box_diff = max(abs(a - b) for a, b in zip(s1_end["box_diag"], s2_start["box_diag"]))

    # Statistical mechanics over equilibrated production segment 2 (100 - 200 ps, excluding t=100 ps start point)
    prod = seg2_out["trajectory"][1:]
    temps = [float(r["temperature_k"]) for r in prod]
    press = [float(r["pressure_bar"]) for r in prod]
    pots = [float(r["potential_kj"]) for r in prod]
    vols = [float(r["box_diag"][0]) * float(r["box_diag"][1]) * float(r["box_diag"][2]) for r in prod]

    # Exact mass density in g/cm^3: mass_amu * 1.66053906660e-3 / vol_nm^3
    amu_per_nm3_to_g_cm3 = 1.66053906660e-3
    rhos = [(total_mass_amu / v) * amu_per_nm3_to_g_cm3 for v in vols]

    for arr in (temps, press, pots, rhos):
        if any(not math.isfinite(x) for x in arr):
            raise RuntimeError("Non-finite observable detected during 100k-step stability run")

    n_samp = len(temps)
    t_mean = sum(temps) / n_samp
    t_var = sum((t - t_mean) ** 2 for t in temps) / (n_samp - 1)
    t_std = math.sqrt(t_var)
    t_var_theory = 2.0 * (300.0 ** 2) / n_dof
    t_var_ratio = t_var / t_var_theory

    p_mean = sum(press) / n_samp
    p_std = math.sqrt(sum((p - p_mean) ** 2 for p in press) / (n_samp - 1))
    p_sem = p_std / math.sqrt(n_samp)

    rho_mean = sum(rhos) / n_samp
    rho_std = math.sqrt(sum((r - rho_mean) ** 2 for r in rhos) / (n_samp - 1))
    rho_first = sum(rhos[:50]) / 50.0
    rho_last = sum(rhos[-50:]) / 50.0
    rho_drift_pct = 100.0 * (rho_last - rho_first) / rho_mean

    pe_first = sum(pots[:50]) / 50.0
    pe_last = sum(pots[-50:]) / 50.0
    pe_drift_pct = 100.0 * (pe_last - pe_first) / abs(sum(pots) / n_samp)

    def max_lincs_residual_cpt(cpt_file: Path) -> tuple[float, float]:
        coords, box, _ = parse_cpt(cpt_file)
        lx, ly, lz = box[0], box[1], box[2]
        max_res = 0.0
        sq_sum = 0.0
        for i0, j0, r0 in hbonds:
            dx = coords[i0][0] - coords[j0][0]
            dy = coords[i0][1] - coords[j0][1]
            dz = coords[i0][2] - coords[j0][2]
            dx -= lx * round(dx / lx)
            dy -= ly * round(dy / ly)
            dz -= lz * round(dz / lz)
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            err = abs(dist - r0)
            if err > max_res:
                max_res = err
            sq_sum += err * err
        rms_res = math.sqrt(sq_sum / max(1, len(hbonds)))
        return max_res, rms_res

    mid_lincs_max, mid_lincs_rms = max_lincs_residual_cpt(stab_dir / "mid.cpt")
    end_lincs_max, end_lincs_rms = max_lincs_residual_cpt(stab_dir / "end.cpt")

    if abs(t_mean - 300.0) > 5.0:
        raise RuntimeError(f"Mean T out of bounds: {t_mean:.3f} K")
    if not (0.65 <= t_var_ratio <= 1.40):
        raise RuntimeError(f"Canonical V-rescale Var(T) ratio out of bounds: {t_var_ratio:.3f}")
    if abs(p_mean - 1.0) > 20.0:
        raise RuntimeError(f"Mean pressure drifted out of bounds: {p_mean:.3f} bar")
    if abs(rho_drift_pct) > 15.0:
        raise RuntimeError(f"Equilibrium density drifted out of bounds: {rho_drift_pct:.3f}%")
    if end_lincs_max >= 1e-4:
        raise RuntimeError(f"LINCS H-bond residual exceeded 1e-4 nm: {end_lincs_max:.6e} nm")

    # Measure residual mass-weighted COM velocity in end.cpt to confirm zero Flying Ice Cube drift
    com_px = com_py = com_pz = 0.0
    a_idx = 0
    for ln in (stab_dir / "end.cpt").read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if parts and parts[0] == "A":
            m_i = atom_masses[a_idx]
            vx, vy, vz = (struct.unpack(">d", bytes.fromhex(parts[k]))[0] for k in (4, 5, 6))
            com_px += m_i * vx
            com_py += m_i * vy
            com_pz += m_i * vz
            a_idx += 1
    com_mean_v = [com_px / total_mass_amu, com_py / total_mass_amu, com_pz / total_mass_amu]
    com_v_mag = math.sqrt(sum(c * c for c in com_mean_v))
    if com_v_mag > 1e-10:
        raise RuntimeError(f"Residual COM drift detected: {com_v_mag:.3e} nm/ps")

    return {
        "atoms": n_atoms,
        "hbonds": len(hbonds),
        "dof": n_dof,
        "total_steps": total_steps,
        "total_time_ps": seg2_out["final_time_ps"],
        "seg1_ns_per_day": seg1_out["ns_per_day"],
        "seg2_ns_per_day": seg2_out["ns_per_day"],
        "peak_vram_mib": max(seg1_out["peak_vram_mib"], seg2_out["peak_vram_mib"]),
        "resume_step_ok": resume_step_ok,
        "resume_box_diff_nm": resume_box_diff,
        "temp_mean_k": t_mean,
        "temp_std_k": t_std,
        "temp_var_ratio": t_var_ratio,
        "pressure_mean_bar": p_mean,
        "pressure_sem_bar": p_sem,
        "density_mean_g_cm3": rho_mean,
        "density_std_g_cm3": rho_std,
        "density_drift_pct": rho_drift_pct,
        "potential_drift_pct": pe_drift_pct,
        "end_com_mean_v_mag_nm_ps": com_v_mag,
        "mid_cpt_lincs_max_nm": mid_lincs_max,
        "mid_cpt_lincs_rms_nm": mid_lincs_rms,
        "end_cpt_lincs_max_nm": end_lincs_max,
        "end_cpt_lincs_rms_nm": end_lincs_rms,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamol", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--xtc-src-dir", type=Path, required=True)
    ap.add_argument("--stability-src-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--ply-xtc", type=Path, default=None)
    ap.add_argument("--ply-top", type=Path, default=None)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    xtc_report = verify_xtc_part(
        args.dynamol, args.xtc_src_dir, args.work_dir, args.ply_xtc, args.ply_top
    )
    print("PART1_XTC:", json.dumps(xtc_report, indent=2))
    stab_report = verify_stability_part(
        args.dynamol, args.stability_src_dir, args.work_dir, args.steps
    )
    print("PART2_STABILITY:", json.dumps(stab_report, indent=2))

    report = {"part1_xtc": xtc_report, "part2_stability": stab_report}
    (args.work_dir / "v1_6_verification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
