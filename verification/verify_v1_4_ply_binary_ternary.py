#!/usr/bin/env python3
"""
DynaMol v1.4 Generic Binary vs. Ternary OPV Verification & Production Benchmark Harness.
Zero system hardcoding: works with any user-provided GROMACS binary & ternary OPV (.gro + .top).
All external input directories are strictly READ-ONLY; all staged inputs and runs stay inside --work-dir.

Pipeline:
  Part A: Compact real-topology sub-cell parity vs. WSL GROMACS 2026.3 double (gmx_d)
          (single-point potential, per-atom forces, and full virial tensor for GPU f64 & GPU fast).
  Part B: Multi-stage `dynamol workflow` production runs (Minimize -> NVT -> 3D isotropic NPT ->
          3-segment Thermal Annealing 300->373->373->300 K) on Binary & Ternary sub-cells,
          plus `dynamol analyze --csv-dir` & `dynamol export --format pdb`.
  Part C: Full-scale GPU 3D isotropic NPT steady-state benchmark & macro-scale OPV morphology
          analysis (rho(z), selective aromatic pi-pi RDF, P2 orientation, MSD/D, interface/bulk)
          on the complete real-size Binary & Ternary systems.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_gro_atoms(gro_path: Path) -> tuple[str, list[str], list[float]]:
    raw = gro_path.read_bytes().decode("utf-8", errors="replace").splitlines()
    title = raw[0]
    natoms = int(raw[1].strip())
    atom_lines = raw[2 : 2 + natoms]
    box_vals = [float(x) for x in raw[2 + natoms].split()]
    return title, atom_lines, box_vals


def parse_gro_coords(line: str) -> tuple[float, float, float]:
    # Fixed-width GRO: x=[20:28], y=[28:36], z=[36:44]
    return float(line[20:28]), float(line[28:36]), float(line[36:44])


def rewrite_gro_line(line: str, idx1: int, dx: float, dy: float, dz: float) -> str:
    prefix = line[:15]
    x, y, z = parse_gro_coords(line)
    vel_part = line[44:] if len(line) > 44 else ""
    return f"{prefix}{idx1 % 100000:5d}{x + dx:8.3f}{y + dy:8.3f}{z + dz:8.3f}{vel_part}"


def parse_top_blocks(top_path: Path) -> tuple[str, list[tuple[str, int]]]:
    text = top_path.read_bytes().decode("utf-8", errors="replace")
    lines = text.splitlines()
    header_lines: list[str] = []
    blocks: list[tuple[str, int]] = []
    in_mols = False
    for ln in lines:
        clean = ln.split(";", 1)[0].strip()
        if clean.startswith("[") and "molecules" in clean.lower():
            in_mols = True
            header_lines.append("[ molecules ]")
            continue
        if not in_mols:
            header_lines.append(ln)
        else:
            if not clean:
                continue
            if clean.startswith("["):
                in_mols = False
                header_lines.append(ln)
                continue
            parts = clean.split()
            if len(parts) >= 2:
                blocks.append((parts[0], int(parts[1])))
    return "\n".join(header_lines) + "\n", blocks


def copy_itp_deps(src_top: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_top.parent.glob("*.itp"):
        dst = dst_dir / p.name
        if not dst.exists():
            shutil.copy2(p, dst)


def get_template_atom_counts(dynamol_exe: Path, gro: Path, top: Path, stage_dir: Path) -> dict[str, int]:
    """Read template atom counts cleanly by inspecting topology .itp files or dynamol inspect."""
    # Parse [ moleculetype ] and [ atoms ] directly from .top + included .itp files (works even if
    # .top has extra solvent counts compared to a dry annealed .gro!)
    counts: dict[str, int] = {}

    def scan_file(fpath: Path) -> None:
        txt = fpath.read_bytes().decode("utf-8", errors="replace")
        sec = ""
        cur_mol = None
        for ln in txt.splitlines():
            clean = ln.split(";", 1)[0].strip()
            if not clean:
                continue
            if clean.startswith("#include"):
                m = re.search(r'"([^"]+)"', clean)
                if m:
                    inc = fpath.parent / m.group(1)
                    if inc.exists():
                        scan_file(inc)
                continue
            if clean.startswith("[") and clean.endswith("]"):
                sec = clean[1:-1].strip().lower()
                continue
            if sec == "moleculetype":
                cur_mol = clean.split()[0]
                counts[cur_mol] = 0
            elif sec == "atoms" and cur_mol is not None:
                counts[cur_mol] += 1

    scan_file(top)
    return counts


def stage_full_system(
    src_gro: Path,
    src_top: Path,
    dst_dir: Path,
    dry_counts: list[tuple[str, int]] | None = None,
) -> tuple[Path, Path, int, list[float]]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copy_itp_deps(src_top, dst_dir)
    dst_gro = dst_dir / "system.gro"
    dst_top = dst_dir / "system.top"
    if not dst_gro.exists():
        shutil.copy2(src_gro, dst_gro)
    header, orig_blocks = parse_top_blocks(src_top)
    title, atom_lines, box = parse_gro_atoms(dst_gro)
    t_counts = get_template_atom_counts(Path(), src_gro, src_top, dst_dir)
    if dry_counts is not None:
        blocks = dry_counts
    else:
        # Match blocks sequentially up to len(atom_lines) (handles dry annealed .gro paired with wet .top)
        blocks = []
        acc = 0
        for name, cnt in orig_blocks:
            n_m = t_counts[name]
            if acc + cnt * n_m <= len(atom_lines):
                blocks.append((name, cnt))
                acc += cnt * n_m
            else:
                rem = (len(atom_lines) - acc) // n_m
                if rem > 0:
                    blocks.append((name, rem))
                    acc += rem * n_m
                break
        if acc != len(atom_lines):
            raise RuntimeError(
                f"Atom count mismatch staging {src_gro.name}: matched {acc} vs GRO {len(atom_lines)}"
            )
    top_text = header + "".join(f"{name:<10s} {cnt}\n" for name, cnt in blocks)
    dst_top.write_text(top_text, encoding="utf-8")
    return dst_gro, dst_top, len(atom_lines), box[:3]


def extract_subcell(
    src_gro: Path,
    src_top: Path,
    dst_dir: Path,
    desired_counts: list[tuple[str, int]],
    box_pad_nm: float = 0.6,
) -> tuple[Path, Path, int]:
    """
    Extract intact molecules from the real annealed .gro near the box center so their
    relative local packing is realistic, unwrap each molecule across PBC, wrap into a
    compact orthorhombic 3D PBC box with generous clearance (no clashes!), and write a
    matching .gro + .top in dst_dir.
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    copy_itp_deps(src_top, dst_dir)
    title, atom_lines, box = parse_gro_atoms(src_gro)
    lx, ly, lz = box[0], box[1], box[2]
    header, orig_blocks = parse_top_blocks(src_top)
    t_counts = get_template_atom_counts(Path(), src_gro, src_top, dst_dir)

    # Index all molecules in src_gro by template name
    mols_by_tmpl: dict[str, list[tuple[list[str], tuple[float, float, float]]]] = {}
    off = 0
    for name, cnt in orig_blocks:
        n_m = t_counts[name]
        if off + n_m > len(atom_lines):
            break
        actual_cnt = min(cnt, (len(atom_lines) - off) // n_m)
        for _ in range(actual_cnt):
            lines_m = atom_lines[off : off + n_m]
            off += n_m
            # Unwrap molecule relative to atom 0 via MIC
            x0, y0, z0 = parse_gro_coords(lines_m[0])
            cx = cy = cz = 0.0
            unwrapped: list[tuple[str, float, float, float]] = []
            for ln in lines_m:
                x, y, z = parse_gro_coords(ln)
                dx = x - x0
                dy = y - y0
                dz = z - z0
                dx -= lx * round(dx / lx)
                dy -= ly * round(dy / ly)
                dz -= lz * round(dz / lz)
                ux, uy, uz = x0 + dx, y0 + dy, z0 + dz
                cx += ux
                cy += uy
                cz += uz
                unwrapped.append((ln, ux, uy, uz))
            inv = 1.0 / n_m
            com = (cx * inv, cy * inv, cz * inv)
            # Re-encode lines with unwrapped coords relative to original box
            u_lines = [
                f"{ln[:20]}{ux:8.3f}{uy:8.3f}{uz:8.3f}{ln[44:] if len(ln) > 44 else ''}"
                for ln, ux, uy, uz in unwrapped
            ]
            mols_by_tmpl.setdefault(name, []).append((u_lines, com))

    # Pick molecules closest to the center of the real annealed box so local D/A packing is real!
    center = (0.5 * lx, 0.5 * ly, 0.5 * lz)
    chosen: list[tuple[str, list[str]]] = []
    for name, want in desired_counts:
        pool = mols_by_tmpl.get(name, [])
        if len(pool) < want:
            raise RuntimeError(f"Requested {want} copies of {name}, only {len(pool)} available")
        pool_sorted = sorted(
            pool,
            key=lambda item: (
                (item[1][0] - center[0]) ** 2
                + (item[1][1] - center[1]) ** 2
                + (item[1][2] - center[2]) ** 2
            ),
        )
        for u_lines, _ in pool_sorted[:want]:
            chosen.append((name, u_lines))

    # Compute tight bounding box across all chosen unwrapped molecules + padding (guarantee >= 3.2 nm)
    xs, ys, zs = [], [], []
    for _, u_lines in chosen:
        for ln in u_lines:
            x, y, z = parse_gro_coords(ln)
            xs.append(x)
            ys.append(y)
            zs.append(z)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    zmin, zmax = min(zs), max(zs)
    bx = max(3.2, (xmax - xmin) + 2.0 * box_pad_nm)
    by = max(3.2, (ymax - ymin) + 2.0 * box_pad_nm)
    bz = max(3.2, (zmax - zmin) + 2.0 * box_pad_nm)
    shift_x = 0.5 * (bx - (xmax - xmin)) - xmin
    shift_y = 0.5 * (by - (ymax - ymin)) - ymin
    shift_z = 0.5 * (bz - (zmax - zmin)) - zmin

    out_lines: list[str] = []
    idx1 = 1
    for _, u_lines in chosen:
        for ln in u_lines:
            out_lines.append(rewrite_gro_line(ln, idx1, shift_x, shift_y, shift_z))
            idx1 += 1

    dst_gro = dst_dir / "frame.gro"
    dst_top = dst_dir / "system.top"
    with dst_gro.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"{title} subcell\n")
        f.write(f"{len(out_lines)}\n")
        for ln in out_lines:
            f.write(ln + "\n")
        f.write(f"  {bx:10.5f}  {by:10.5f}  {bz:10.5f}\n")
    top_text = header + "".join(f"{name:<10s} {cnt}\n" for name, cnt in desired_counts)
    dst_top.write_text(top_text, encoding="utf-8", newline="\n")
    return dst_gro, dst_top, len(out_lines)


def win_to_wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def run_wsl_gmx_d_single_point(
    stage_dir: Path,
    gro: Path,
    top: Path,
    cutoff: float,
    grid: tuple[int, int, int],
    n_atoms: int,
) -> dict[str, Any]:
    """Run WSL GROMACS 2026.3 double-precision single-point energy + forces + virial."""
    gmx_dir = stage_dir / "gmx_ref"
    gmx_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gro, gmx_dir / "frame.gro")
    shutil.copy2(top, gmx_dir / "system.top")
    for p in stage_dir.glob("*.itp"):
        shutil.copy2(p, gmx_dir / p.name)

    mdp = f"""integrator               = md
nsteps                   = 0
dt                       = 0.002
nstfout                  = 1
nstenergy                = 1
cutoff-scheme            = Verlet
ns-type                  = Grid
pbc                      = xyz
rlist                    = {cutoff}
rcoulomb                 = {cutoff}
rvdw                     = {cutoff}
coulombtype              = PME
pme-order                = 4
fourier-nx               = {grid[0]}
fourier-ny               = {grid[1]}
fourier-nz               = {grid[2]}
ewald-rtol               = 1e-5
vdw-type                 = Cut-off
vdw-modifier             = Potential-shift-Verlet
DispCorr                 = no
constraints              = none
"""
    (gmx_dir / "point.mdp").write_text(mdp, encoding="utf-8", newline="\n")

    wsl_dir = win_to_wsl_path(gmx_dir)
    script = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_dir}"
"$GMX" grompp -f point.mdp -c frame.gro -p system.top -o point.tpr -maxwarn 5 >/dev/null 2>&1
"$GMX" mdrun -s point.tpr -deffnm point -ntmpi 1 -ntomp 1 -nb cpu -pme cpu -bonded cpu >/dev/null 2>&1
printf "Bond\\nAngle\\nProper-Dih.\\nPer.-Imp.-Dih.\\nLJ-14\\nCoulomb-14\\nLJ-(SR)\\nCoulomb-(SR)\\nCoul.-recip.\\nPotential\\nVir-XX\\nVir-YY\\nVir-ZZ\\nVir-XY\\nVir-XZ\\nVir-YZ\\n0\\n" | "$GMX" energy -f point.edr -o energy.xvg -dp >/dev/null 2>&1
"""
    sh_path = gmx_dir / "run_gmx.sh"
    sh_path.write_text(script, encoding="utf-8", newline="\n")
    subprocess.run(["wsl", "bash", win_to_wsl_path(sh_path)], check=True)

    # Parse energy.xvg
    names: list[str] = []
    vals: list[float] = []
    for ln in (gmx_dir / "energy.xvg").read_text(encoding="utf-8").splitlines():
        m = re.match(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', ln)
        if m:
            names.append(m.group(2))
        elif ln and not ln.startswith(("@", "#")):
            parts = ln.split()
            vals = [float(x) for x in parts[1:]]
    energies = dict(zip(names, vals))

    # Parse exact double-precision forces from point.trr (last 3*N*8 bytes, big-endian f64)
    trr_bytes = (gmx_dir / "point.trr").read_bytes()
    floats = struct.unpack(f">{3 * n_atoms}d", trr_bytes[-(3 * n_atoms * 8) :])
    forces = [list(floats[3 * i : 3 * i + 3]) for i in range(n_atoms)]
    return {"energies": energies, "forces": forces}


def run_dynamol_single_point(
    dynamol_exe: Path,
    gro: Path,
    top: Path,
    cutoff: float,
    grid: tuple[int, int, int],
    fast: bool,
) -> dict[str, Any]:
    cmd = [
        str(dynamol_exe),
        "run",
        "--device",
        "cuda",
        "--fast" if fast else "--deterministic",
        "--gro",
        str(gro),
        "--top",
        str(top),
        "--cutoff",
        str(cutoff),
        "--lj-modifier",
        "shift",
        "--spme-grid",
        f"{grid[0]},{grid[1]},{grid[2]}",
        "--ewald-rtol",
        "1e-5",
        "--ewald-zfac",
        "1.0",
        "--steps",
        "0",
        "--print-forces",
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def compare_sp(gmx: dict[str, Any], dyn: dict[str, Any]) -> dict[str, Any]:
    g_e = gmx["energies"]
    d_e = dyn["initial_energies_kj_mol"]
    g_pot = g_e["Potential"]
    d_pot = d_e["total_potential"]
    abs_du = abs(d_pot - g_pot)
    rel_du = abs_du / max(abs(g_pot), 1.0)

    g_f = gmx["forces"]
    d_f = dyn["initial_forces_kj_mol_nm"]
    sq = 0.0
    max_df = 0.0
    for a, b in zip(g_f, d_f):
        for k in range(3):
            diff = abs(a[k] - b[k])
            sq += diff * diff
            if diff > max_df:
                max_df = diff
    f_rmsd = math.sqrt(sq / (3 * len(g_f)))

    d_v = dyn["initial_virial_kj_mol"]
    vir_diffs = {
        "xx": abs(d_v[0][0] - g_e["Vir-XX"]),
        "yy": abs(d_v[1][1] - g_e["Vir-YY"]),
        "zz": abs(d_v[2][2] - g_e["Vir-ZZ"]),
        "xy": abs(d_v[0][1] - g_e["Vir-XY"]),
        "xz": abs(d_v[0][2] - g_e["Vir-XZ"]),
        "yz": abs(d_v[1][2] - g_e["Vir-YZ"]),
    }
    return {
        "gmx_potential_kj_mol": g_pot,
        "dynamol_potential_kj_mol": d_pot,
        "abs_dU_kj_mol": abs_du,
        "rel_dU": rel_du,
        "force_rmsd_kj_mol_nm": f_rmsd,
        "force_max_abs_kj_mol_nm": max_df,
        "max_abs_virial_diff_kj_mol": max(vir_diffs.values()),
        "virial_diffs_kj_mol": vir_diffs,
    }


def run_workflow_for_system(
    dynamol_exe: Path,
    name: str,
    gro: Path,
    top: Path,
    work_dir: Path,
    cutoff: float,
    grid: tuple[int, int, int],
    nvt_steps: int,
    npt_steps: int,
    anneal_scale: int,
) -> tuple[dict[str, Any], Path, Path]:
    plan = {
        "name": name,
        "gro": str(gro),
        "top": str(top),
        "work_dir": str(work_dir),
        "device": "cuda",
        "fast": True,
        "cutoff_nm": cutoff,
        "spme_grid": list(grid),
        "ewald_zfac": 1.0,
        "enable_3dc": False,
        "enable_walls": False,
        "nstlist": 20,
        "nstcouple": 10,
        "traj_compressed": True,
        "stages": [
            {
                "name": "em",
                "kind": "minimize",
                "steps": 60,
                "minimize_step_nm": 0.002,
            },
            {
                "name": "nvt_heat",
                "kind": "nvt",
                "steps": nvt_steps,
                "dt_ps": 0.002,
                "stride": max(20, nvt_steps // 20),
                "lincs": True,
                "temp_k": 150.0,
                "temp_end_k": 300.0,
                "tau_t_ps": 0.5,
            },
            {
                "name": "npt_iso_300k",
                "kind": "npt",
                "steps": npt_steps,
                "dt_ps": 0.002,
                "stride": max(40, npt_steps // 25),
                "lincs": True,
                "temp_k": 300.0,
                "tau_t_ps": 0.5,
                "pressure_bar": 1.0,
                "semiisotropic": False,
                "tau_p_ps": 1.0,
            },
            {
                "name": "anneal_ta",
                "kind": "annealing",
                "dt_ps": 0.002,
                "stride": max(50, (1000 * anneal_scale) // 40),
                "lincs": True,
                "tau_t_ps": 0.5,
                "pressure_bar": 1.0,
                "semiisotropic": False,
                "tau_p_ps": 1.0,
                "segments": [
                    {"temp_start_k": 300.0, "temp_end_k": 373.0, "steps": 300 * anneal_scale},
                    {"temp_start_k": 373.0, "temp_end_k": 373.0, "steps": 600 * anneal_scale},
                    {"temp_start_k": 373.0, "temp_end_k": 300.0, "steps": 300 * anneal_scale},
                    {"temp_start_k": 300.0, "temp_end_k": 300.0, "steps": 800 * anneal_scale},
                ],
            },
        ],
    }
    work_dir.mkdir(parents=True, exist_ok=True)
    plan_path = work_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    out = subprocess.check_output([str(dynamol_exe), "workflow", str(plan_path)], text=True)
    wf = json.loads(out)
    final_stage = wf["stages"][-1]
    return wf, Path(final_stage["trajectory"]), Path(final_stage["top_out"])


def run_analyze_and_export(
    dynamol_exe: Path,
    traj: Path,
    top: Path,
    gro_ref: Path,
    csv_dir: Path,
    export_prefix: Path | None,
    atom_types: str = "ca,cc,cd",
    z_bins: int = 24,
) -> dict[str, Any]:
    cmd = [
        str(dynamol_exe),
        "analyze",
        str(traj),
        "--top",
        str(top),
        "--rdf-atom-types",
        atom_types,
        "--z-bins",
        str(z_bins),
        "--rdf-rmax",
        "1.2",
        "--rdf-bins",
        "60",
        "--csv-dir",
        str(csv_dir),
    ]
    out = subprocess.check_output(cmd, text=True)
    res = json.loads(out)
    if export_prefix is not None:
        subprocess.run(
            [
                str(dynamol_exe),
                "export",
                str(traj),
                "--out",
                str(export_prefix),
                "--format",
                "pdb",
                "--gro",
                str(gro_ref),
                "--top",
                str(top),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    return res


def run_full_scale_npt_bench(
    dynamol_exe: Path,
    gro: Path,
    top: Path,
    out_dir: Path,
    cutoff: float,
    grid: tuple[int, int, int],
    steps: int,
    stride: int,
) -> tuple[dict[str, Any], Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "prod.dmtj"
    gro_out = out_dir / "prod_end.gro"
    cmd = [
        str(dynamol_exe),
        "run",
        "--device",
        "cuda",
        "--fast",
        "--gro",
        str(gro),
        "--top",
        str(top),
        "--cutoff",
        str(cutoff),
        "--lj-modifier",
        "shift",
        "--spme-grid",
        f"{grid[0]},{grid[1]},{grid[2]}",
        "--ewald-rtol",
        "1e-5",
        "--ewald-zfac",
        "1.0",
        "--nstlist",
        "20",
        "--nstcouple",
        "10",
        "--lincs",
        "--temp",
        "300.0",
        "--tau-t",
        "0.5",
        "--pressure",
        "1.0",
        "--tau-p",
        "1.0",
        "--dt",
        "0.002",
        "--steps",
        str(steps),
        "--stride",
        str(stride),
        "--traj-compressed",
        "--traj-out",
        str(traj_path),
        "--gro-out",
        str(gro_out),
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out), traj_path


def main() -> None:
    ap = argparse.ArgumentParser(description="DynaMol v1.4 Binary vs. Ternary OPV Verification Harness")
    ap.add_argument("--dynamol", required=True, help="Path to dynamol executable (CUDA-enabled)")
    ap.add_argument("--binary-gro", required=True, help="Read-only Binary OPV .gro")
    ap.add_argument("--binary-top", required=True, help="Read-only Binary OPV .top")
    ap.add_argument("--binary-sub-counts", default="DON:2,ACC:6", help="Compact binary sub-cell molecule counts")
    ap.add_argument("--binary-sp-counts", default="DON:1,ACC:2", help="Single-point gmx_d binary sub-cell counts")
    ap.add_argument("--ternary-gro", required=True, help="Read-only Ternary OPV .gro")
    ap.add_argument("--ternary-top", required=True, help="Read-only Ternary OPV .top")
    ap.add_argument("--ternary-sub-counts", default="PM6:2,HDO:5,BT1:1", help="Compact ternary sub-cell counts")
    ap.add_argument("--ternary-sp-counts", default="PM6:1,HDO:2,BT1:1", help="Single-point gmx_d ternary sub-cell counts")
    ap.add_argument("--work-dir", default=".cache/runs/v1_4-binary-ternary", help="Isolated output directory")
    ap.add_argument("--skip-gmx", action="store_true", help="Skip WSL gmx_d double-precision reference checks")
    ap.add_argument("--full-scale-steps", type=int, default=200, help="Production steps for full-scale systems (0 to skip)")
    ap.add_argument("--anneal-scale", type=int, default=3, help="Step multiplier for thermal annealing workflow")
    args = ap.parse_args()

    def parse_counts(spec: str) -> list[tuple[str, int]]:
        res = []
        for tok in spec.split(","):
            k, v = tok.split(":")
            res.append((k.strip(), int(v.strip())))
        return res

    exe = Path(args.dynamol).resolve()
    wdir = Path(args.work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    bin_gro_src, bin_top_src = Path(args.binary_gro).resolve(), Path(args.binary_top).resolve()
    ter_gro_src, ter_top_src = Path(args.ternary_gro).resolve(), Path(args.ternary_top).resolve()

    summary: dict[str, Any] = {"part_a_gmx_parity": {}, "part_b_workflow": {}, "part_c_full_scale": {}}

    # =========================================================================
    # PART A: Exact WSL GROMACS 2026.3 double parity on BOTH real topologies
    # =========================================================================
    for label, g_src, t_src, sp_spec in [
        ("binary", bin_gro_src, bin_top_src, parse_counts(args.binary_sp_counts)),
        ("ternary", ter_gro_src, ter_top_src, parse_counts(args.ternary_sp_counts)),
    ]:
        sp_dir = wdir / f"part_a_{label}_sp"
        sp_gro, sp_top, sp_n = extract_subcell(g_src, t_src, sp_dir, sp_spec, box_pad_nm=0.6)
        print(f"[Part A] {label.upper()} sub-cell extracted: {sp_n} atoms ({sp_spec})", flush=True)
        dyn_f64 = run_dynamol_single_point(exe, sp_gro, sp_top, 1.0, (32, 32, 32), fast=False)
        dyn_fast = run_dynamol_single_point(exe, sp_gro, sp_top, 1.0, (32, 32, 32), fast=True)
        entry: dict[str, Any] = {"atoms": sp_n, "counts": sp_spec}
        if not args.skip_gmx:
            gmx = run_wsl_gmx_d_single_point(sp_dir, sp_gro, sp_top, 1.0, (32, 32, 32), sp_n)
            c_f64 = compare_sp(gmx, dyn_f64)
            c_fast = compare_sp(gmx, dyn_fast)
            entry["gpu_f64_vs_gmx_d"] = c_f64
            entry["gpu_fast_vs_gmx_d"] = c_fast
            print(
                f"  -> {label.upper()} GPU f64  vs gmx_d: |dU|={c_f64['abs_dU_kj_mol']:.3e} kJ/mol, "
                f"F_RMSD={c_f64['force_rmsd_kj_mol_nm']:.3e}, max|dVir|={c_f64['max_abs_virial_diff_kj_mol']:.3e}",
                flush=True,
            )
            print(
                f"  -> {label.upper()} GPU fast vs gmx_d: rel_U={c_fast['rel_dU']:.3e}, "
                f"F_RMSD={c_fast['force_rmsd_kj_mol_nm']:.3e}, max|dVir|={c_fast['max_abs_virial_diff_kj_mol']:.3e}",
                flush=True,
            )
            if c_f64["abs_dU_kj_mol"] > 1e-4 or c_f64["force_rmsd_kj_mol_nm"] > 1e-4:
                raise RuntimeError(f"Part A GPU f64 vs gmx_d threshold exceeded for {label}: {c_f64}")
            if c_fast["rel_dU"] > 1e-4 or c_fast["force_rmsd_kj_mol_nm"] > 5e-3:
                raise RuntimeError(f"Part A GPU fast vs gmx_d threshold exceeded for {label}: {c_fast}")
        summary["part_a_gmx_parity"][label] = entry

    # =========================================================================
    # PART B: Multi-Stage Workflow (EM -> NVT -> 3D Iso NPT -> 3-Seg Anneal)
    # =========================================================================
    for label, g_src, t_src, sub_spec in [
        ("binary", bin_gro_src, bin_top_src, parse_counts(args.binary_sub_counts)),
        ("ternary", ter_gro_src, ter_top_src, parse_counts(args.ternary_sub_counts)),
    ]:
        wf_in = wdir / f"part_b_{label}_input"
        wf_gro, wf_top, wf_n = extract_subcell(g_src, t_src, wf_in, sub_spec, box_pad_nm=0.45)
        wf_run = wdir / f"part_b_{label}_wf"
        print(f"[Part B] Running 4-stage workflow on {label.upper()} ({wf_n} atoms, {sub_spec})...", flush=True)
        wf_rep, final_traj, final_top = run_workflow_for_system(
            exe,
            f"OPV_{label}_v1_4",
            wf_gro,
            wf_top,
            wf_run,
            cutoff=1.0,
            grid=(32, 32, 32),
            nvt_steps=1000,
            npt_steps=2000,
            anneal_scale=args.anneal_scale,
        )
        csv_dir = wf_run / "analysis_csv"
        pdb_pref = wf_run / "vis_pdb"
        an = run_analyze_and_export(
            exe,
            final_traj,
            final_top,
            Path(wf_rep["stages"][-1]["gro_out"]),
            csv_dir,
            pdb_pref,
            atom_types="ca,cc,cd",
            z_bins=20,
        )
        print(
            f"  -> {label.upper()} workflow done! Anneal speed={wf_rep['stages'][-1]['ns_per_day']:.1f} ns/day, "
            f"sel pi-pi peaks={an['selective_pi_pi_rdf']['peaks_0_30_to_0_45_nm']}",
            flush=True,
        )
        summary["part_b_workflow"][label] = {
            "atoms": wf_n,
            "counts": sub_spec,
            "workflow_report": wf_rep,
            "csv_dir": str(csv_dir),
            "pdb_prefix": str(pdb_pref),
            "analysis": {
                "frames": an["frames"],
                "selective_pi_pi_rdf": an["selective_pi_pi_rdf"],
                "msd_diffusion_by_template": an["msd_diffusion_by_template"],
                "orientation_by_template": an["orientation_by_template"],
                "inter_template_contacts_lt_0_4nm": an["inter_template_contacts_lt_0_4nm"],
                "component_distribution": an["component_distribution"],
            },
        }

    # =========================================================================
    # PART C: Full-Scale Real System GPU Benchmark + Macro-Scale Morphology
    # =========================================================================
    if args.full_scale_steps > 0:
        for label, g_src, t_src in [("binary", bin_gro_src, bin_top_src), ("ternary", ter_gro_src, ter_top_src)]:
            fdir = wdir / f"part_c_{label}_full"
            fgro, ftop, fn, fbox = stage_full_system(g_src, t_src, fdir)
            print(
                f"[Part C] Full-scale {label.upper()} ({fn} atoms, box={[round(x, 3) for x in fbox]} nm): "
                f"running {args.full_scale_steps} GPU fast isotropic NPT steps...",
                flush=True,
            )
            bench, ftraj = run_full_scale_npt_bench(
                exe,
                fgro,
                ftop,
                fdir / "run",
                cutoff=1.0,
                grid=(80, 80, 80),
                steps=args.full_scale_steps,
                stride=max(20, args.full_scale_steps // 10),
            )
            ms_step = bench["wall_ms"] / args.full_scale_steps
            ns_day = (0.002 / 1000.0) * (86_400_000.0 / ms_step)
            vram_mib = bench["peak_vram_mib"]
            print(
                f"  -> Full {label.upper()} ({fn} atoms): {ms_step:.2f} ms/step = {ns_day:.2f} ns/day @ 2 fs | "
                f"Peak VRAM = {vram_mib:.1f} MiB",
                flush=True,
            )
            fcsv = fdir / "analysis_csv"
            fan = run_analyze_and_export(
                exe,
                ftraj,
                ftop,
                fdir / "run" / "prod_end.gro",
                fcsv,
                None,
                atom_types="ca,cc,cd",
                z_bins=24,
            )
            print(
                f"  -> Full {label.upper()} macro-morphology analyzed ({fan['frames']} frames): "
                f"peaks={fan['selective_pi_pi_rdf']['peaks_0_30_to_0_45_nm']}",
                flush=True,
            )
            summary["part_c_full_scale"][label] = {
                "atoms": fn,
                "box_initial_nm": fbox,
                "steps": args.full_scale_steps,
                "wall_ms": bench["wall_ms"],
                "ms_per_step": ms_step,
                "ns_per_day_2fs": ns_day,
                "peak_vram_mib": vram_mib,
                "final_box_nm": bench["trajectory"][-1]["box_diag"],
                "final_temp_k": bench["trajectory"][-1]["temperature_k"],
                "final_potential_kj": bench["trajectory"][-1]["potential_kj"],
                "csv_dir": str(fcsv),
                "analysis": {
                    "frames": fan["frames"],
                    "selective_pi_pi_rdf": fan["selective_pi_pi_rdf"],
                    "msd_diffusion_by_template": fan["msd_diffusion_by_template"],
                    "orientation_by_template": fan["orientation_by_template"],
                    "inter_template_contacts_lt_0_4nm": fan["inter_template_contacts_lt_0_4nm"],
                    "component_distribution": fan["component_distribution"],
                },
            }

    out_json = wdir / "v1_4_binary_ternary_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
