#!/usr/bin/env python3
"""DynaMol v1.5.0 feature, performance & GROMACS 2026.3 double verification suite.

Verifies:
1. CHARMM Urey-Bradley angles (`[ angles ] funct = 5`) and general bond-length
   constraints (`[ constraints ] funct = 1`) across triclinic PBC:
   - Single-point PE, per-atom forces, and virial tensor vs WSL GROMACS 2026.3 double
     (`|dU_cpu| < 1e-5`, `|dU_gpu64| < 1e-5 kJ/mol`, `rel_fast < 1e-5`).
   - Overlapping harmonic `[ bonds ]` exclusion check when `[ constraints ] funct = 1`
     shares the same atom pair.
   - Automatic LINCS activation (no `--lincs` flag) & NVE conservation / `< 1e-6 nm`
     constraint residual across CPU `f64`, GPU `f64`, and GPU `--fast`.
2. Dense 83,930-atom PM6:HDO:BT1 (`r_cut = 1.2 nm`, 64^3 SPME, LINCS, DispCorr):
   - Steady-state throughput >= 58 ns/day @ 2 fs (`peak_vram_mib < 1536`, `rel_U < 1e-5`).
3. Organic (pentane with UB angles + `[ constraints ] funct = 1`) / TIP3P water
   (SETTLE) two-phase planar bilayer interface:
   - 10 ps NPT equilibration followed by 40 ps (20,000 steps) NVT production vs
     identical-protocol WSL `gmx_d`.
   - `dynamol analyze --csv-dir` `rho_z.csv` density profile & bulk phase densities.
   - Interfacial tension `gamma = 0.05 * <Lz * (Pzz - 0.5*(Pxx + Pyy))>` (mN/m)
     cross-checked against WSL `gmx_d` `#Surf*SurfTen`.
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

D_OH = 0.09572
D_HH = 0.15139


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def wsl_path(p: Path) -> str:
    return subprocess.check_output(
        ["wsl", "wslpath", "-a", str(p.resolve()).replace("\\", "/")],
        text=True,
    ).strip()


def gmx_env_prelude() -> str:
    """Resolve gmx_d dynamically without hardcoded user/host paths."""
    return (
        "set -euo pipefail\n"
        'GMX="${DYNAMOL_GMX_D:-}"\n'
        'if [ -z "$GMX" ] && command -v gmx_d >/dev/null 2>&1; then GMX="$(command -v gmx_d)"; fi\n'
        'if [ -z "$GMX" ]; then\n'
        '  GMX_ROOT="${DYNAMOL_GMX_ROOT:-}"\n'
        '  if [ -z "$GMX_ROOT" ] && [ -d "$HOME/.local/share/dynamol-wsl" ]; then\n'
        '    FOUND_GMX="$(find "$HOME/.local/share/dynamol-wsl" -maxdepth 6 -type f -name gmx_d 2>/dev/null | sort | tail -n 1 || true)"\n'
        '    if [ -n "$FOUND_GMX" ]; then GMX_ROOT="$(dirname "$(dirname "$(dirname "$FOUND_GMX")")")"; fi\n'
        "  fi\n"
        '  if [ -n "$GMX_ROOT" ] && [ -x "$GMX_ROOT/gmx-double/bin/gmx_d" ]; then\n'
        '    export LD_LIBRARY_PATH="$GMX_ROOT/gmx-double/lib:$GMX_ROOT/gromacs/lib:${LD_LIBRARY_PATH:-}"\n'
        '    export GMXLIB="$GMX_ROOT/gromacs/share/gromacs/top"\n'
        '    GMX="$GMX_ROOT/gmx-double/bin/gmx_d"\n'
        "  fi\n"
        "fi\n"
        'if [ -z "$GMX" ] || [ ! -x "$GMX" ]; then echo "ERROR: gmx_d not found (set DYNAMOL_GMX_D or DYNAMOL_GMX_ROOT)" >&2; exit 127; fi\n'
    )


def run_gmx_single_point(
    gro: Path, top: Path, work_dir: Path, rc: float, grid: tuple[int, int, int], dispcorr: bool = True
) -> dict:
    mdp = work_dir / "sp.mdp"
    mdp.write_text(
        "\n".join([
            "integrator = md",
            "nsteps = 0",
            "dt = 0.001",
            "cutoff-scheme = Verlet",
            "verlet-buffer-tolerance = -1",
            f"rlist = {rc:.4f}",
            "coulombtype = PME",
            f"rcoulomb = {rc:.4f}",
            "coulomb-modifier = Potential-shift-Verlet",
            "ewald-rtol = 1e-5",
            "pme-order = 4",
            f"fourier-nx = {grid[0]}",
            f"fourier-ny = {grid[1]}",
            f"fourier-nz = {grid[2]}",
            "vdwtype = Cut-off",
            f"rvdw = {rc:.4f}",
            "vdw-modifier = Potential-shift-Verlet",
            f"DispCorr = {'EnerPres' if dispcorr else 'no'}",
            "constraints = none",
            "continuation = yes",
            "nstfout = 1",
            "nstenergy = 1",
        ]) + "\n",
        encoding="utf-8",
    )
    sh = work_dir / "run_sp.sh"
    sh.write_bytes(
        (
            gmx_env_prelude()
            + f'cd "{wsl_path(work_dir)}"\n'
            + f'"$GMX" grompp -f "{wsl_path(mdp)}" -c "{wsl_path(gro)}" -p "{wsl_path(top)}" -o sp.tpr -maxwarn 5 > sp_grompp.log 2>&1\n'
            + '"$GMX" mdrun -s sp.tpr -deffnm sp -ntmpi 1 -ntomp 1 -nb cpu -pme cpu -bonded cpu > sp_mdrun.log 2>&1\n'
            + 'printf "Potential\\nVir-XX\\nVir-XY\\nVir-XZ\\nVir-YY\\nVir-YZ\\nVir-ZZ\\n0\\n" | '
            + '"$GMX" energy -f sp.edr -o sp_ener.xvg > sp_ener.log 2>&1\n'
            + '"$GMX" dump -f sp.trr > sp_trr.txt 2>/dev/null\n'
        ).encode("utf-8")
    )
    run_cmd(["wsl", "bash", wsl_path(sh)])

    pe = None
    vir = [[0.0] * 3 for _ in range(3)]
    for line in (work_dir / "sp_ener.xvg").read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("@"):
            continue
        vals = [float(x) for x in s.split()]
        if len(vals) >= 8:
            pe = vals[1]
            vir[0][0], vir[0][1], vir[0][2] = vals[2], vals[3], vals[4]
            vir[1][0], vir[1][1], vir[1][2] = vals[3], vals[5], vals[6]
            vir[2][0], vir[2][1], vir[2][2] = vals[4], vals[6], vals[7]
            break
    assert pe is not None, "Failed to parse Potential from gmx_d energy"

    trr_txt = (work_dir / "sp_trr.txt").read_text(encoding="utf-8", errors="replace")
    forces: list[list[float]] = []
    in_f = False
    for line in trr_txt.splitlines():
        if line.strip().startswith("f ("):
            in_f = True
            continue
        if in_f:
            m = re.search(r"f\[\s*\d+\]=\{\s*([-+0-9.eE]+),\s*([-+0-9.eE]+),\s*([-+0-9.eE]+)\}", line)
            if m:
                forces.append([float(m.group(1)), float(m.group(2)), float(m.group(3))])
            elif forces:
                break
    return {"potential_kj": pe, "virial": vir, "forces": forces}


def read_checkpoint_box_and_pos(cpt: Path) -> tuple[list[list[float]], list[list[float]]]:
    """Decode bit-exact f64 triclinic cell rows and atom positions from DynaMol checkpoint."""
    def hex_f64(tok: str) -> float:
        return struct.unpack(">d", int(tok, 16).to_bytes(8, "big"))[0]

    cell = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    pos: list[list[float]] = []
    for line in cpt.read_text(encoding="utf-8").splitlines():
        if line.startswith("CELL "):
            toks = [hex_f64(t) for t in line.split()[1:]]
            # diag=[ax,by,cz], tilt=[bx,cx,cy]
            cell = [
                [toks[0], 0.0, 0.0],
                [toks[3], toks[1], 0.0],
                [toks[4], toks[5], toks[2]],
            ]
        elif line.startswith("A "):
            toks = line.split()[1:]
            pos.append([hex_f64(toks[0]), hex_f64(toks[1]), hex_f64(toks[2])])
    assert pos, f"No atom records found in {cpt}"
    return cell, pos


def min_image_dist_triclinic(a: list[float], b: list[float], cell: list[list[float]]) -> float:
    """Minimum-image distance for GROMACS lower-triangular 3x3 cell (rows are box vectors a, b, c)."""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    nz = round(dz / cell[2][2])
    dx -= nz * cell[2][0]
    dy -= nz * cell[2][1]
    dz -= nz * cell[2][2]
    ny = round(dy / cell[1][1])
    dx -= ny * cell[1][0]
    dy -= ny * cell[1][1]
    nx = round(dx / cell[0][0])
    dx -= nx * cell[0][0]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _rescale_ch(local: list[tuple], pairs: list[tuple[int, int]], target: float = 0.1111) -> list[tuple]:
    pts = [list(row[4:7]) for row in local]
    for ci, hi in pairs:
        dx = pts[hi][0] - pts[ci][0]
        dy = pts[hi][1] - pts[ci][1]
        dz = pts[hi][2] - pts[ci][2]
        s = target / math.sqrt(dx * dx + dy * dy + dz * dz)
        pts[hi][0] = pts[ci][0] + dx * s
        pts[hi][1] = pts[ci][1] + dy * s
        pts[hi][2] = pts[ci][2] + dz * s
    return [(*row[:4], pts[k][0], pts[k][1], pts[k][2]) for k, row in enumerate(local)]


def build_ub_constraints_triclinic_fixture(work_dir: Path) -> tuple[Path, Path, Path, Path, list[tuple[int, int, float]]]:
    """Build 24 CHARMM-style propane-like molecules in a skewed triclinic box.

    Each 11-atom molecule uses:
    - C-C harmonic `[ bonds ]`
    - C-H `[ constraints ] funct = 1` (not duplicated in `[ bonds ]` so GROMACS & DynaMol match)
    - Urey-Bradley `[ angles ] funct = 5` on C-C-C and H-C-H / C-C-H angles (non-zero k_theta & k_ub)
    - Proper `[ dihedrals ] funct = 1` on H-C-C-H
    - LJ + Coulomb + 1-4 pairs

    Also emits:
    - `ub_mix_overlap.top`: duplicate `[ bonds ]` on constrained C-H to confirm DynaMol excludes overlapping harmonic bonds.
    - `ub_mix_virial.top`: unconstrained C-H `[ bonds ]` copy for clean step-0 conservative virial check vs `gmx_d`.
    """
    n_mol = 24
    # Lower-triangular triclinic cell vectors:
    # a = (3.60, 0, 0), b = (0.30, 4.00, 0), c = (-0.20, 0.24, 3.20)
    box_vecs = (3.60, 4.00, 3.20, 0.0, 0.0, 0.30, 0.0, -0.20, 0.24)
    a_x, b_y, c_z = 3.60, 4.00, 3.20
    b_x, c_x, c_y = 0.30, -0.20, 0.24

    # Single 11-atom propane geometry in local nm (C1-C2-C3 + 8 H)
    local = [
        ("C1", "CT3", 12.011, -0.27, 0.000, 0.000, 0.000),
        ("C2", "CT2", 12.011, -0.18, 0.145, 0.052, 0.000),
        ("C3", "CT3", 12.011, -0.27, 0.290, 0.000, 0.000),
        ("H11", "HA", 1.008, 0.09, -0.055, -0.062, 0.072),
        ("H12", "HA", 1.008, 0.09, -0.055, -0.062, -0.072),
        ("H13", "HA", 1.008, 0.09, -0.032, 0.102, 0.000),
        ("H21", "HA", 1.008, 0.09, 0.145, 0.116, 0.091),
        ("H22", "HA", 1.008, 0.09, 0.145, 0.116, -0.091),
        ("H31", "HA", 1.008, 0.09, 0.345, -0.062, 0.072),
        ("H32", "HA", 1.008, 0.09, 0.345, -0.062, -0.072),
        ("H33", "HA", 1.008, 0.09, 0.322, 0.102, 0.000),
    ]
    ch_pairs_local = [
        (0, 3), (0, 4), (0, 5),
        (1, 6), (1, 7),
        (2, 8), (2, 9), (2, 10),
    ]
    b_ch = 0.1111
    local = _rescale_ch(local, ch_pairs_local, b_ch)

    gro_lines = ["CHARMM UB + constraints funct 1 triclinic test", f"{n_mol * 11:5d}"]
    constraint_pairs: list[tuple[int, int, float]] = []
    idx = 0
    for m in range(n_mol):
        ix = m % 3
        iy = (m // 3) % 4
        iz = m // 12
        fx = (ix + 0.18) / 3.0
        fy = (iy + 0.18) / 4.0
        fz = (iz + 0.20) / 2.0
        ox = fx * a_x + fy * b_x + fz * c_x
        oy = fy * b_y + fz * c_y
        oz = fz * c_z
        # Small molecule twist so geometry isn't degenerate
        ang = 0.37 * m
        ca, sa = math.cos(ang), math.sin(ang)
        base_atom = m * 11
        for i_c, j_c in ch_pairs_local:
            constraint_pairs.append((base_atom + i_c, base_atom + j_c, b_ch))
        for name, _at, _mass, _q, lx, ly, lz in local:
            idx += 1
            rx = ox + ca * lx - sa * ly
            ry = oy + sa * lx + ca * ly
            rz = oz + lz + 0.015 * math.sin(0.5 * m)
            gro_lines.append(f"{m + 1:5d}{'PROP':<5s}{name:>5s}{idx:5d}{rx:8.3f}{ry:8.3f}{rz:8.3f}")

    # GROMACS triclinic 9-value box line: v1(x) v2(y) v3(z) v1(y) v1(z) v2(x) v2(z) v3(x) v3(y)
    gro_lines.append(" ".join(f"{v:.5f}" for v in box_vecs))
    gro_path = work_dir / "ub_mix.gro"
    gro_path.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    def make_top_text(include_overlap_bonds: bool, emit_constraints: bool = True) -> str:
        lines = [
            "[ defaults ]",
            "1 2 yes 1.0 1.0",
            "",
            "[ atomtypes ]",
            "CT3  6  12.01100  0.000  A  0.367050  0.326352",
            "CT2  6  12.01100  0.000  A  0.358141  0.234304",
            "HA   1   1.00800  0.000  A  0.238761  0.100416",
            "",
            "[ moleculetype ]",
            "PROP 3",
            "",
            "[ atoms ]",
        ]
        for ai, (name, at, mass, q, *_xyz) in enumerate(local, start=1):
            lines.append(f"  {ai:3d} {at:4s} 1 PROP {name:4s} {ai:3d} {q:7.3f} {mass:8.4f}")
        lines += [
            "",
            "[ bonds ]",
            "  1 2 1 0.1530 186188.0",
            "  2 3 1 0.1530 186188.0",
        ]
        if include_overlap_bonds:
            for a1, a2 in ch_pairs_local:
                lines.append(f"  {a1 + 1} {a2 + 1} 1 {b_ch:.4f} 269449.6")
        if emit_constraints:
            lines += [
                "",
                "[ constraints ]",
            ]
            for a1, a2 in ch_pairs_local:
                lines.append(f"  {a1 + 1} {a2 + 1} 1 {b_ch:.4f}")
        lines += [
            "",
            "[ pairs ]",
            "  4 7 1",
            "  5 8 1",
            "  6 7 1",
            "  7 9 1",
            "  8 10 1",
            "  1 9 1",
            "  1 10 1",
            "  1 11 1",
            "",
            "[ angles ]",
            "; CHARMM Urey-Bradley angles (funct = 5): theta0(deg) ktheta(kJ/mol/rad^2) r13(nm) kub(kJ/mol/nm^2)",
            "  1 2 3 5 113.60  488.273  0.25610  9338.688",
            "  2 1 4 5 110.10  288.696  0.21790 18853.104",
            "  2 1 5 5 110.10  288.696  0.21790 18853.104",
            "  2 1 6 5 110.10  288.696  0.21790 18853.104",
            "  1 2 7 5 110.10  288.696  0.21790 18853.104",
            "  1 2 8 5 110.10  288.696  0.21790 18853.104",
            "  2 3 9 5 110.10  288.696  0.21790 18853.104",
            "  2 3 10 5 110.10 288.696  0.21790 18853.104",
            "  2 3 11 5 110.10 288.696  0.21790 18853.104",
            "  4 1 5 5 108.40  297.064  0.18020  4518.720",
            "  7 2 8 5 109.00  297.064  0.18020  4518.720",
            "  9 3 10 5 108.40 297.064  0.18020  4518.720",
            "",
            "[ dihedrals ]",
            "  4 1 2 7 1 0.0 0.66944 3",
            "  5 1 2 8 1 0.0 0.66944 3",
            "  7 2 3 9 1 0.0 0.66944 3",
            "  8 2 3 10 1 0.0 0.66944 3",
            "",
            "[ system ]",
            "Triclinic CHARMM UB + constraints funct 1",
            "",
            "[ molecules ]",
            f"PROP {n_mol}",
            "",
        ]
        return "\n".join(lines)

    top_path = work_dir / "ub_mix.top"
    top_overlap_path = work_dir / "ub_mix_overlap.top"
    top_virial_path = work_dir / "ub_mix_virial.top"
    top_path.write_text(make_top_text(False, True), encoding="utf-8")
    top_overlap_path.write_text(make_top_text(True, True), encoding="utf-8")
    top_virial_path.write_text(make_top_text(True, False), encoding="utf-8")
    return gro_path, top_path, top_overlap_path, top_virial_path, constraint_pairs


def build_organic_tip3p_bilayer(work_dir: Path) -> tuple[Path, Path, float, float]:
    """Build planar pentane (UB angles + `[ constraints ] funct = 1`) / TIP3P water (SETTLE) bilayer.

    Layout in `2.70 x 2.70 x 5.10 nm` (V = 37.18 nm^3, matching ~17.2 nm^3 liquid pentane +
    ~19.7 nm^3 TIP3P water at 300 K / 1 bar):
    - Organic slab (`90` all-atom pentanes, `1530` atoms): z in `[0.25, 2.50]` nm
    - TIP3P water slab (`648` waters, `1944` atoms): z in `[2.65, 5.00]` nm
    Total: `3474` atoms, two planar interfaces normal to Z.
    Returns `(gro, top, org_atom_mass_amu, wat_atom_mass_amu)`.
    """
    lx, ly, lz = 2.70, 2.70, 5.10
    # 17-atom pentane chain oriented roughly along X in [0..0.58] nm
    pent = _rescale_ch([
        ("C1", "CT3", 12.011, -0.27, 0.000, 0.000, 0.000),
        ("C2", "CT2", 12.011, -0.18, 0.145, 0.055, 0.000),
        ("C3", "CT2", 12.011, -0.18, 0.290, 0.000, 0.000),
        ("C4", "CT2", 12.011, -0.18, 0.435, 0.055, 0.000),
        ("C5", "CT3", 12.011, -0.27, 0.580, 0.000, 0.000),
        ("H11", "HA", 1.008, 0.09, -0.055, -0.062, 0.072),
        ("H12", "HA", 1.008, 0.09, -0.055, -0.062, -0.072),
        ("H13", "HA", 1.008, 0.09, -0.032, 0.102, 0.000),
        ("H21", "HA", 1.008, 0.09, 0.145, 0.118, 0.091),
        ("H22", "HA", 1.008, 0.09, 0.145, 0.118, -0.091),
        ("H31", "HA", 1.008, 0.09, 0.290, -0.062, 0.091),
        ("H32", "HA", 1.008, 0.09, 0.290, -0.062, -0.091),
        ("H41", "HA", 1.008, 0.09, 0.435, 0.118, 0.091),
        ("H42", "HA", 1.008, 0.09, 0.435, 0.118, -0.091),
        ("H51", "HA", 1.008, 0.09, 0.635, -0.062, 0.072),
        ("H52", "HA", 1.008, 0.09, 0.635, -0.062, -0.072),
        ("H53", "HA", 1.008, 0.09, 0.612, 0.102, 0.000),
    ], [(0, 5), (0, 6), (0, 7), (1, 8), (1, 9), (2, 10), (2, 11), (3, 12), (3, 13), (4, 14), (4, 15), (4, 16)], 0.1111)
    n_org = 90  # 3 x 5 x 6 grid
    n_wat = 648  # 9 x 9 x 8 grid
    total_atoms = n_org * len(pent) + n_wat * 3

    gro_lines = ["Organic PENT (UB + constraints) / TIP3P water bilayer", f"{total_atoms:5d}"]
    res_id = 0
    atom_id = 0

    for m in range(n_org):
        res_id += 1
        ix = m % 3
        iy = (m // 3) % 5
        iz = m // 15
        ox = 0.09 + ix * 0.90
        oy = 0.24 + iy * 0.54
        oz = 0.24 + iz * 0.41
        for name, _at, _m, _q, dx, dy, dz in pent:
            atom_id += 1
            x = (ox + dx) % lx
            y = (oy + dy) % ly
            z = oz + dz
            gro_lines.append(f"{res_id:5d}{'PENT':<5s}{name:>5s}{atom_id:5d}{x:8.3f}{y:8.3f}{z:8.3f}")

    # Exact TIP3P geometry
    cos_half = 1.0 - (D_HH * D_HH) / (2.0 * D_OH * D_OH)
    half_ang = 0.5 * math.acos(cos_half)
    hx = D_OH * math.cos(half_ang)
    hy = D_OH * math.sin(half_ang)
    for w in range(n_wat):
        res_id += 1
        ix = w % 9
        iy = (w // 9) % 9
        iz = w // 81
        ox = 0.12 + ix * 0.30
        oy = 0.14 + iy * 0.30
        oz = 2.66 + iz * 0.30
        coords = [("OW", ox, oy, oz), ("HW1", ox + hx, oy + hy, oz), ("HW2", ox + hx, oy - hy, oz)]
        for name, x, y, z in coords:
            atom_id += 1
            gro_lines.append(f"{res_id:5d}{'SOL':<5s}{name:>5s}{atom_id:5d}{x % lx:8.3f}{y % ly:8.3f}{z % lz:8.3f}")

    gro_lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")
    gro_path = work_dir / "bilayer.gro"
    gro_path.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    top_lines = [
        "[ defaults ]",
        "1 2 yes 1.0 1.0",
        "",
        "[ atomtypes ]",
        "CT3  6  12.01100  0.000  A  0.367050  0.326352",
        "CT2  6  12.01100  0.000  A  0.358141  0.234304",
        "HA   1   1.00800  0.000  A  0.238761  0.100416",
        "OW   8  15.99940  0.000  A  0.315061  0.636386",
        "HW   1   1.00800  0.000  A  0.000000  0.000000",
        "",
        "[ moleculetype ]",
        "PENT 3",
        "",
        "[ atoms ]",
    ]
    for i, (name, at, mass, q, *_xyz) in enumerate(pent, start=1):
        top_lines.append(f"  {i:3d} {at:4s} 1 PENT {name:4s} {i:3d} {q:7.3f} {mass:8.4f}")
    top_lines += [
        "",
        "[ bonds ]",
        "  1 2 1 0.1530 186188.0",
        "  2 3 1 0.1530 186188.0",
        "  3 4 1 0.1530 186188.0",
        "  4 5 1 0.1530 186188.0",
        "",
        "[ constraints ]",
        "  1 6 1 0.1111", "  1 7 1 0.1111", "  1 8 1 0.1111",
        "  2 9 1 0.1111", "  2 10 1 0.1111",
        "  3 11 1 0.1111", "  3 12 1 0.1111",
        "  4 13 1 0.1111", "  4 14 1 0.1111",
        "  5 15 1 0.1111", "  5 16 1 0.1111", "  5 17 1 0.1111",
        "",
        "[ pairs ]",
        "  1 4 1", "  2 5 1",
        "",
        "[ angles ]",
        "; C-C-C backbone Urey-Bradley",
        "  1 2 3 5 113.60 488.273 0.25610 9338.688",
        "  2 3 4 5 113.60 488.273 0.25610 9338.688",
        "  3 4 5 5 113.60 488.273 0.25610 9338.688",
        "; C-C-H Urey-Bradley (all H)",
        "  2 1 6 5 110.10 288.696 0.21790 18853.104",
        "  2 1 7 5 110.10 288.696 0.21790 18853.104",
        "  2 1 8 5 110.10 288.696 0.21790 18853.104",
        "  1 2 9 5 110.10 288.696 0.21790 18853.104",
        "  1 2 10 5 110.10 288.696 0.21790 18853.104",
        "  3 2 9 5 110.10 288.696 0.21790 18853.104",
        "  3 2 10 5 110.10 288.696 0.21790 18853.104",
        "  2 3 11 5 110.10 288.696 0.21790 18853.104",
        "  2 3 12 5 110.10 288.696 0.21790 18853.104",
        "  4 3 11 5 110.10 288.696 0.21790 18853.104",
        "  4 3 12 5 110.10 288.696 0.21790 18853.104",
        "  3 4 13 5 110.10 288.696 0.21790 18853.104",
        "  3 4 14 5 110.10 288.696 0.21790 18853.104",
        "  5 4 13 5 110.10 288.696 0.21790 18853.104",
        "  5 4 14 5 110.10 288.696 0.21790 18853.104",
        "  4 5 15 5 110.10 288.696 0.21790 18853.104",
        "  4 5 16 5 110.10 288.696 0.21790 18853.104",
        "  4 5 17 5 110.10 288.696 0.21790 18853.104",
        "; H-C-H Urey-Bradley",
        "  6 1 7 5 108.40 297.064 0.18020 4518.720",
        "  6 1 8 5 108.40 297.064 0.18020 4518.720",
        "  7 1 8 5 108.40 297.064 0.18020 4518.720",
        "  9 2 10 5 109.00 297.064 0.18020 4518.720",
        "  11 3 12 5 109.00 297.064 0.18020 4518.720",
        "  13 4 14 5 109.00 297.064 0.18020 4518.720",
        "  15 5 16 5 108.40 297.064 0.18020 4518.720",
        "  15 5 17 5 108.40 297.064 0.18020 4518.720",
        "  16 5 17 5 108.40 297.064 0.18020 4518.720",
        "",
        "[ dihedrals ]",
        "  1 2 3 4 1 0.0 0.80 3",
        "  2 3 4 5 1 0.0 0.80 3",
        "",
        "[ moleculetype ]",
        "SOL 2",
        "",
        "[ atoms ]",
        "  1 OW 1 SOL OW  1 -0.834 15.9994",
        "  2 HW 1 SOL HW1 1  0.417  1.0080",
        "  3 HW 1 SOL HW2 1  0.417  1.0080",
        "",
        "[ settles ]",
        f"  1 1 {D_OH:.5f} {D_HH:.5f}",
        "",
        "[ system ]",
        "Pentane / TIP3P water bilayer",
        "",
        "[ molecules ]",
        f"PENT {n_org}",
        f"SOL  {n_wat}",
        "",
    ]
    top_path = work_dir / "bilayer.top"
    top_path.write_text("\n".join(top_lines), encoding="utf-8")
    org_atom_mass = sum(a[2] for a in pent) / len(pent)
    wat_atom_mass = (15.9994 + 2.0 * 1.0080) / 3.0
    return gro_path, top_path, org_atom_mass, wat_atom_mass


def run_gmx_nvt_interface(gro: Path, top: Path, work_dir: Path, steps: int = 20000) -> dict:
    """Run WSL GROMACS 2026.3 double NVT on bilayer & extract #Surf*SurfTen and Z-density profile."""
    mdp = work_dir / "nvt_if.mdp"
    mdp.write_text(
        "\n".join([
            "integrator = md",
            f"nsteps = {steps}",
            "dt = 0.002",
            "cutoff-scheme = Verlet",
            "coulombtype = PME",
            "rcoulomb = 1.0",
            "coulomb-modifier = Potential-shift-Verlet",
            "ewald-rtol = 1e-5",
            "pme-order = 4",
            "fourier-nx = 32",
            "fourier-ny = 32",
            "fourier-nz = 64",
            "vdwtype = Cut-off",
            "rvdw = 1.0",
            "vdw-modifier = Potential-shift-Verlet",
            "DispCorr = EnerPres",
            "tcoupl = V-rescale",
            "tc-grps = System",
            "tau-t = 0.5",
            "ref-t = 300.0",
            "pcoupl = no",
            "gen-vel = yes",
            "gen-temp = 300.0",
            "gen-seed = 202615",
            "nstenergy = 50",
            "nstxout-compressed = 500",
        ]) + "\n",
        encoding="utf-8",
    )
    sh = work_dir / "run_nvt_if.sh"
    sh.write_bytes(
        (
            gmx_env_prelude()
            + f'cd "{wsl_path(work_dir)}"\n'
            + f'"$GMX" grompp -f "{wsl_path(mdp)}" -c "{wsl_path(gro)}" -p "{wsl_path(top)}" -o nvt_if.tpr -maxwarn 5 > nvt_grompp.log 2>&1\n'
            + '"$GMX" mdrun -s nvt_if.tpr -deffnm nvt_if -ntmpi 1 -ntomp 4 > nvt_mdrun.log 2>&1\n'
            + 'printf "#Surf*SurfTen\\nTemperature\\n0\\n" | '
            + '"$GMX" energy -f nvt_if.edr -o surf_ten.xvg > surf_ten.log 2>&1\n'
        ).encode("utf-8")
    )
    run_cmd(["wsl", "bash", wsl_path(sh)])

    col_idx: dict[str, int] = {}
    surf_vals = []
    temps = []
    for line in (work_dir / "surf_ten.xvg").read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("@") and "legend \"" in s:
            m = re.match(r"@\s+s(\d+)\s+legend\s+\"([^\"]+)\"", s)
            if m:
                col_idx[m.group(2)] = int(m.group(1)) + 1
            continue
        if s.startswith("#") or s.startswith("@"):
            continue
        cols = [float(x) for x in s.split()]
        i_surf = col_idx["#Surf*SurfTen"]
        i_temp = col_idx["Temperature"]
        if len(cols) > max(i_surf, i_temp) and cols[0] >= 4.0:
            # #Surf*SurfTen is bar*nm; gamma = 0.05 * <Lz*(Pzz - 0.5*(Pxx+Pyy))> in mN/m
            surf_vals.append(0.05 * cols[i_surf])
            temps.append(cols[i_temp])
    assert surf_vals, "No #Surf*SurfTen samples collected from gmx_d"
    return {
        "gamma_mn_m": sum(surf_vals) / len(surf_vals),
        "temp_k": sum(temps) / len(temps),
        "samples": len(surf_vals),
    }


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    exe = repo / ".cache" / "cargo_target" / "release" / "dynamol.exe"
    if not exe.exists():
        raise FileNotFoundError(f"Missing release binary: {exe}")

    work = repo / ".cache" / "runs" / "v1_5_0-features"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # =========================================================================
    # CHECK 1: Urey-Bradley `[ angles ] funct = 5` & `[ constraints ] funct = 1`
    # =========================================================================
    print("=== CHECK 1: UREY-BRADLEY (funct=5) + [constraints] funct=1 (TRICLINIC) ===")
    w_ub = work / "ub_constraints"
    w_ub.mkdir()
    gro_ub, top_ub, top_ub_overlap, top_ub_virial, ch_pairs = build_ub_constraints_triclinic_fixture(w_ub)

    # Use odd SPME grid (25x25x25) on skewed triclinic cell (no Nyquist real-FFT asymmetry)
    gmx_ub = run_gmx_single_point(gro_ub, top_ub, w_ub, rc=0.95, grid=(25, 25, 25), dispcorr=True)
    r_cpu = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cpu", "--print-forces",
            "--gro", str(gro_ub), "--top", str(top_ub),
            "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
            "--dt", "0.001", "--steps", "0",
        ]).stdout
    )
    r_gpu64 = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cuda", "--deterministic", "--print-forces",
            "--gro", str(gro_ub), "--top", str(top_ub),
            "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
            "--dt", "0.001", "--steps", "0",
        ]).stdout
    )
    r_fast = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(gro_ub), "--top", str(top_ub),
            "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
            "--dt", "0.001", "--steps", "0",
        ]).stdout
    )
    r_overlap = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cpu",
            "--gro", str(gro_ub), "--top", str(top_ub_overlap),
            "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
            "--dt", "0.001", "--steps", "0",
        ]).stdout
    )
    # Clean conservative virial check vs gmx_d without step-0 LINCS velocity virial spike
    w_ub_vir = w_ub / "vir_ref"
    w_ub_vir.mkdir()
    gmx_ub_vir = run_gmx_single_point(gro_ub, top_ub_virial, w_ub_vir, rc=0.95, grid=(25, 25, 25), dispcorr=True)
    r_cpu_vir = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cpu",
            "--gro", str(gro_ub), "--top", str(top_ub_virial),
            "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
            "--dt", "0.001", "--steps", "0",
        ]).stdout
    )
    r_gpu64_vir = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cuda", "--deterministic",
            "--gro", str(gro_ub), "--top", str(top_ub_virial),
            "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
            "--dt", "0.001", "--steps", "0",
        ]).stdout
    )

    u_gmx = gmx_ub["potential_kj"]
    u_cpu = r_cpu["initial_energies_kj_mol"]["total_potential"]
    u_gpu64 = r_gpu64["initial_energies_kj_mol"]["total_potential"]
    u_fast = r_fast["initial_energies_kj_mol"]["total_potential"]
    u_overlap = r_overlap["initial_energies_kj_mol"]["total_potential"]

    du_cpu = abs(u_cpu - u_gmx)
    du_gpu64 = abs(u_gpu64 - u_gmx)
    rel_fast = abs(u_fast - u_gpu64) / max(1.0, abs(u_gpu64))
    du_overlap = abs(u_overlap - u_cpu)

    df_cpu_gmx = max(
        abs(a[k] - b[k])
        for a, b in zip(r_cpu["initial_forces_kj_mol_nm"], gmx_ub["forces"])
        for k in range(3)
    )
    df_gpu64_cpu = max(
        abs(a[k] - b[k])
        for a, b in zip(r_gpu64["initial_forces_kj_mol_nm"], r_cpu["initial_forces_kj_mol_nm"])
        for k in range(3)
    )
    dvir_cpu_gmx = max(
        abs(r_cpu_vir["initial_virial_kj_mol"][i][j] - gmx_ub_vir["virial"][i][j])
        for i in range(3) for j in range(3)
    )
    dvir_gpu64_cpu = max(
        abs(r_gpu64["initial_virial_kj_mol"][i][j] - r_cpu["initial_virial_kj_mol"][i][j])
        for i in range(3) for j in range(3)
    )
    du_vir_check = abs(r_cpu_vir["initial_energies_kj_mol"]["total_potential"] - gmx_ub_vir["potential_kj"])
    dvir_gpu64_gmx = max(
        abs(r_gpu64_vir["initial_virial_kj_mol"][i][j] - gmx_ub_vir["virial"][i][j])
        for i in range(3) for j in range(3)
    )

    print(f"  gmx_d PE      = {u_gmx:.6f} kJ/mol")
    print(f"  CPU f64 PE    = {u_cpu:.6f} kJ/mol (|dU|={du_cpu:.2e}, max|dF|={df_cpu_gmx:.2e})")
    print(f"  GPU f64 PE    = {u_gpu64:.6f} kJ/mol (|dU_gmx|={du_gpu64:.2e}, max|dF_cpu|={df_gpu64_cpu:.2e}, max|dVir_cpu|={dvir_gpu64_cpu:.2e})")
    print(f"  GPU fast PE   = {u_fast:.6f} kJ/mol (rel_U={rel_fast:.2e})")
    print(f"  UB Virial vs gmx_d: |dU|={du_vir_check:.2e}, max|dVir_cpu|={dvir_cpu_gmx:.2e}, max|dVir_gpu64|={dvir_gpu64_gmx:.2e}")
    print(f"  Overlap exclusion check: |U_overlap - U_cpu|={du_overlap:.2e}")

    assert du_cpu < 1e-5, f"CPU UB+constraints PE mismatch vs gmx_d: {du_cpu}"
    assert du_gpu64 < 1e-5, f"GPU f64 UB+constraints PE mismatch vs gmx_d: {du_gpu64}"
    assert rel_fast < 1e-5, f"GPU fast rel_U mismatch: {rel_fast}"
    df_rel_gmx = df_cpu_gmx / max(1.0, max(abs(x) for f in gmx_ub["forces"] for x in f))
    assert du_overlap < 1e-12, f"Overlapping harmonic bond was NOT excluded: {du_overlap}"
    assert df_cpu_gmx < 1e-2 and df_rel_gmx < 1e-5, f"CPU vs gmx_d force mismatch: abs={df_cpu_gmx}, rel={df_rel_gmx}"
    assert df_gpu64_cpu < 1e-8, f"GPU f64 vs CPU force mismatch: {df_gpu64_cpu}"
    assert dvir_cpu_gmx < 1e-2 and dvir_gpu64_gmx < 1e-2, f"UB virial vs gmx_d mismatch: cpu={dvir_cpu_gmx}, gpu={dvir_gpu64_gmx}"
    assert dvir_gpu64_cpu < 1e-7, f"GPU f64 vs CPU virial mismatch: {dvir_gpu64_cpu}"

    # Equilibrate stressed UB geometry briefly at 300 K, then run NVE WITHOUT `--lincs`
    # (`[ constraints ] funct = 1` must auto-activate LINCS and keep max|db_CH| < 1e-6 nm).
    gro_ub_eq = w_ub / "ub_eq.gro"
    run_cmd([
        str(exe), "run", "--device", "cuda", "--fast",
        "--gro", str(gro_ub), "--top", str(top_ub),
        "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
        "--dt", "0.001", "--steps", "1000", "--stride", "500",
        "--nstlist", "10", "--nstcouple", "10", "--temp", "300", "--tau-t", "0.1",
        "--seed", "1500", "--gro-out", str(gro_ub_eq),
    ])
    for label, dev_args in [
        ("cpu-f64", ["--device", "cpu"]),
        ("gpu-f64", ["--device", "cuda", "--deterministic"]),
        ("gpu-fast", ["--device", "cuda", "--fast"]),
    ]:
        cpt = w_ub / f"nve_{label}.cpt.json"
        r_nve = json.loads(
            run_cmd([
                str(exe), "run", *dev_args,
                "--gro", str(gro_ub_eq), "--top", str(top_ub),
                "--cutoff", "0.95", "--spme-grid", "25,25,25", "--dispcorr", "enerpres",
                "--dt", "0.001", "--steps", "200", "--stride", "20",
                "--nstlist", "10", "--seed", "1501",
                "--checkpoint-out", str(cpt),
            ]).stdout
        )
        cell, pos = read_checkpoint_box_and_pos(cpt)
        max_c_err = max(
            abs(min_image_dist_triclinic(pos[i], pos[j], cell) - b0)
            for i, j, b0 in ch_pairs
        )
        tots = [rec["total_kj"] for rec in r_nve["trajectory"]]
        # Compare 3-sample block averages at start vs end to average out leapfrog half-step KE oscillation
        drift = abs(sum(tots[-3:]) / 3.0 - sum(tots[:3]) / 3.0) / max(1.0, abs(sum(tots) / len(tots)))
        print(f"  NVE {label:8s} (auto-LINCS): max|db_CH|={max_c_err:.2e} nm, rel_dE={drift:.2e}")
        assert max_c_err < 1e-6, f"[constraints] residual {max_c_err} exceeded 1e-6 nm on {label}"
        assert drift < 1e-2, f"NVE energy drift {drift} too high on {label}"

    # =========================================================================
    # CHECK 2: 83,930-ATOM HIGH-DENSITY PM6:HDO:BT1 (r_cut = 1.2 nm) THROUGHPUT
    # =========================================================================
    print("\n=== CHECK 2: 83,930-ATOM PM6:HDO:BT1 (r_cut = 1.2 nm) BENCHMARK ===")
    bench_dir = repo / ".cache" / "runs" / "v1_2_0-84k-1ns"
    gro84 = bench_dir / "system.gro"
    top84 = bench_dir / "system.top"
    if not gro84.exists() or not top84.exists():
        raise FileNotFoundError(f"Missing isolated 84k benchmark files in {bench_dir}")

    r84_det = json.loads(
        run_cmd([
            str(exe), "run", "--gro", str(gro84), "--top", str(top84),
            "--device", "cuda", "--deterministic", "--cutoff", "1.2", "--spme-grid", "64,64,64",
            "--dispcorr", "enerpres", "--lincs", "--dt", "0.002", "--steps", "0",
        ]).stdout
    )
    r84_fast0 = json.loads(
        run_cmd([
            str(exe), "run", "--gro", str(gro84), "--top", str(top84),
            "--device", "cuda", "--fast", "--cutoff", "1.2", "--spme-grid", "64,64,64",
            "--dispcorr", "enerpres", "--lincs", "--dt", "0.002", "--steps", "0",
        ]).stdout
    )
    u84_det = r84_det["initial_energies_kj_mol"]["total_potential"]
    u84_fast = r84_fast0["initial_energies_kj_mol"]["total_potential"]
    rel_u84 = abs(u84_fast - u84_det) / max(1.0, abs(u84_det))

    r84 = json.loads(
        run_cmd([
            str(exe), "run", "--gro", str(gro84), "--top", str(top84),
            "--device", "cuda", "--fast", "--cutoff", "1.2", "--spme-grid", "64,64,64",
            "--dispcorr", "enerpres", "--lincs", "--dt", "0.002", "--steps", "5000", "--stride", "5000",
            "--nstlist", "20", "--nstcouple", "20", "--temp", "300", "--pressure", "1.0", "--seed", "1502",
        ]).stdout
    )
    ns_day = r84["ns_per_day"]
    vram_mib = r84["peak_vram_mib"]
    print(
        f"  84k throughput = {ns_day:.3f} ns/day ({r84['ms_per_step']:.3f} ms/step), "
        f"VRAM = {vram_mib:.1f} MiB, rel_U = {rel_u84:.2e}, "
        f"rebuilds={r84['gpu_nb_rebuilds']}, disp_rebuilds={r84['gpu_nb_disp_rebuilds']}"
    )
    assert rel_u84 < 1e-5, f"84k rel_U {rel_u84} >= 1e-5"
    assert ns_day >= 58.0, f"84k throughput {ns_day:.2f} ns/day < 58.0 target"
    assert vram_mib < 1536.0, f"84k peak VRAM {vram_mib:.1f} MiB >= 1536 MiB"
    assert r84["gpu_nb_rebuilds"] > 0 and r84["gpu_nb_disp_rebuilds"] == 0

    # =========================================================================
    # CHECK 3: ORGANIC / TIP3P WATER BILAYER INTERFACE (NPT -> NVT + gamma + rho(z))
    # =========================================================================
    print("\n=== CHECK 3: ORGANIC / TIP3P WATER INTERFACE (rho(z) & TENSION gamma) ===")
    w_if = work / "bilayer_interface"
    w_if.mkdir()
    bi_gro, bi_top, org_atom_mass, wat_atom_mass = build_organic_tip3p_bilayer(w_if)
    eq_gro = w_if / "bilayer_eq.gro"
    run_cmd([
        str(exe), "run", "--device", "cuda", "--fast",
        "--gro", str(bi_gro), "--top", str(bi_top),
        "--cutoff", "1.0", "--spme-grid", "32,32,64", "--dispcorr", "enerpres",
        "--dt", "0.002", "--steps", "5000", "--stride", "1000",
        "--nstlist", "10", "--nstcouple", "10",
        "--temp", "300", "--tau-t", "0.5",
        "--pressure", "1.0", "--tau-p", "1.0", "--compressibility", "4.5e-5",
        "--seed", "1503", "--gro-out", str(eq_gro),
    ])

    traj_if = w_if / "bilayer_nvt.dmtj"
    r_if_dyna = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(eq_gro), "--top", str(bi_top),
            "--cutoff", "1.0", "--spme-grid", "32,32,64", "--dispcorr", "enerpres",
            "--dt", "0.002", "--steps", "20000", "--stride", "50",
            "--nstlist", "10", "--nstcouple", "10",
            "--temp", "300", "--tau-t", "0.5", "--seed", "1504",
            "--traj-out", str(traj_if),
        ]).stdout
    )
    prod = [rec for rec in r_if_dyna["trajectory"] if rec["time_ps"] >= 4.0]
    gamma_samples = [
        0.05 * rec["box_diag"][2] * (
            rec["pressure_diag_bar"][2]
            - 0.5 * (rec["pressure_diag_bar"][0] + rec["pressure_diag_bar"][1])
        )
        for rec in prod
    ]
    gamma_dyna = sum(gamma_samples) / len(gamma_samples)
    temp_dyna = sum(rec["temperature_k"] for rec in prod) / len(prod)

    csv_dir = w_if / "csv"
    run_cmd([
        str(exe), "analyze", str(traj_if),
        "--top", str(bi_top), "--z-bins", "32", "--frame-stride", "10",
        "--csv-dir", str(csv_dir),
    ])
    rho_csv = csv_dir / "rho_z.csv"
    assert rho_csv.exists(), "analyze --csv-dir did not produce rho_z.csv"
    # rho_z.csv reports number density (atoms/nm^3); convert to mass density g/cm^3
    amu_nm3_to_g_cm3 = 1.6605390666e-3
    pent_dens = []
    wat_dens = []
    with rho_csv.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            p_key = next(k for k in row if "PENT" in k)
            s_key = next(k for k in row if "SOL" in k)
            pent_dens.append(float(row[p_key]) * org_atom_mass * amu_nm3_to_g_cm3)
            wat_dens.append(float(row[s_key]) * wat_atom_mass * amu_nm3_to_g_cm3)
    max_pent = max(pent_dens)
    max_wat = max(wat_dens)
    min_pent = min(pent_dens)
    min_wat = min(wat_dens)
    pure_org_bins = sum(1 for p, s in zip(pent_dens, wat_dens) if p > 0.40 and s < 0.05)
    pure_wat_bins = sum(1 for p, s in zip(pent_dens, wat_dens) if s > 0.75 and p < 0.05)

    w_gmx_if = w_if / "gmx_if"
    w_gmx_if.mkdir()
    gmx_if_res = run_gmx_nvt_interface(eq_gro, bi_top, w_gmx_if, steps=20000)

    print(
        f"  Density profile (32 bins): max_PENT={max_pent:.3f} (min={min_pent:.3f}), "
        f"max_TIP3P={max_wat:.3f} (min={min_wat:.3f}) g/cm^3, pure_bins=(org:{pure_org_bins}, wat:{pure_wat_bins})"
    )
    print(
        f"  Interfacial tension gamma (4..40 ps NVT): DynaMol={gamma_dyna:.2f} mN/m (T={temp_dyna:.1f} K, N={len(gamma_samples)}) "
        f"vs WSL gmx_d={gmx_if_res['gamma_mn_m']:.2f} mN/m (T={gmx_if_res['temp_k']:.1f} K)"
    )

    assert 0.50 <= max_pent <= 0.80, f"Pentane peak density out of physical range: {max_pent}"
    assert 0.88 <= max_wat <= 1.08, f"TIP3P water peak density out of physical range: {max_wat}"
    assert pure_org_bins >= 6 and pure_wat_bins >= 6, (
        f"Two-phase interface not cleanly separated: pure_org_bins={pure_org_bins}, pure_wat_bins={pure_wat_bins}"
    )
    assert 20.0 <= gamma_dyna <= 80.0, f"DynaMol interfacial tension out of physical range: {gamma_dyna}"
    assert abs(gamma_dyna - gmx_if_res["gamma_mn_m"]) < 12.0, (
        f"Interfacial tension mismatch vs gmx_d: {gamma_dyna:.2f} vs {gmx_if_res['gamma_mn_m']:.2f} mN/m"
    )
    assert abs(temp_dyna - 300.0) < 5.0 and abs(gmx_if_res["temp_k"] - 300.0) < 5.0

    print("\nALL v1.5.0 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
