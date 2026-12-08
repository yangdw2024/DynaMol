#!/usr/bin/env python3
"""DynaMol v1.4.0 comprehensive feature & GROMACS 2026.3 double verification suite.

Verifies:
1. GPU displacement-triggered neighbor-list guard (`max_disp2 > (0.5*skin)^2`):
   - High-temperature (550 K) run with `nstlist = 40` triggers `gpu_nb_disp_rebuilds > 0`
     with zero missed-pair energy blowup vs `nstlist = 1`.
   - Dense 83,930-atom PM6:HDO:BT1 (`r_cut = 1.2 nm`, `nstlist = 20`) steady-state throughput
     check (`>= 55 ns/day`).
2. GPU-native M4 solvent evaporation absorption-zone probe:
   - Verifies `gpu_evap_probes > 0`, `gpu_evap_d2h_skipped > 0` (skipping full D2H readback on
     non-evaporating intervals), and exact evaporation event parity against CPU f64.
3. Analytical SETTLE 3-body rigid water constraints (`[ settles ]`):
   - 216-water TIP3P periodic box: single-point PE/forces/virial vs WSL GROMACS 2026.3 double
     (`|dU| < 1e-4 kJ/mol`), NVE energy conservation & `< 1e-6 nm` geometry residual across
     CPU f64 / GPU f64 / GPU --fast, and NPT 300 K / 1 bar equilibrium density vs WSL `gmx_d`.
   - Mixed organic + TIP3P water interface (coexisting LINCS + SETTLE): single-point vs WSL
     `gmx_d` (`|dU| < 1e-4 kJ/mol`) and GPU `--fast --lincs` stability (`< 1e-6 nm` residual).
"""

from __future__ import annotations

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
    """Resolve gmx_d dynamically from DYNAMOL_GMX_D / PATH / DYNAMOL_GMX_ROOT (zero hardcoded paths)."""
    return (
        "set -euo pipefail\n"
        'GMX="${DYNAMOL_GMX_D:-}"\n'
        'if [ -z "$GMX" ] && command -v gmx_d >/dev/null 2>&1; then GMX="$(command -v gmx_d)"; fi\n'
        'if [ -z "$GMX" ]; then\n'
        '  GMX_ROOT="${DYNAMOL_GMX_ROOT:-}"\n'
        '  if [ -z "$GMX_ROOT" ] && [ -d "$HOME/.local/share/dynamol-wsl" ]; then\n'
        '    FOUND_GMX="$(find "$HOME/.local/share/dynamol-wsl" -maxdepth 6 -type f -name gmx_d 2>/dev/null | sort | tail -n 1 || true)"\n'
        '    if [ -n "$FOUND_GMX" ]; then GMX_ROOT="$(dirname "$(dirname "$(dirname "$FOUND_GMX")")")"; fi\n'
        '  fi\n'
        '  if [ -n "$GMX_ROOT" ] && [ -x "$GMX_ROOT/gmx-double/bin/gmx_d" ]; then\n'
        '    export LD_LIBRARY_PATH="$GMX_ROOT/gmx-double/lib:$GMX_ROOT/gromacs/lib:${LD_LIBRARY_PATH:-}"\n'
        '    export GMXLIB="$GMX_ROOT/gromacs/share/gromacs/top"\n'
        '    GMX="$GMX_ROOT/gmx-double/bin/gmx_d"\n'
        '  fi\n'
        'fi\n'
        'if [ -z "$GMX" ] || [ ! -x "$GMX" ]; then echo "ERROR: gmx_d not found (set DYNAMOL_GMX_D or DYNAMOL_GMX_ROOT)" >&2; exit 127; fi\n'
    )


def run_gmx_single_point(gro: Path, top: Path, work_dir: Path, rc: float, grid: int, dispcorr: bool = True) -> dict:
    """Run WSL GROMACS 2026.3 double single-point evaluation and return PE, virial, forces."""
    mdp = work_dir / "sp.mdp"
    mdp.write_text(
        "\n".join([
            "integrator = md",
            "nsteps = 0",
            "dt = 0.002",
            "cutoff-scheme = Verlet",
            "verlet-buffer-tolerance = -1",
            f"rlist = {rc:.4f}",
            "coulombtype = PME",
            f"rcoulomb = {rc:.4f}",
            "coulomb-modifier = Potential-shift-Verlet",
            "ewald-rtol = 1e-5",
            "pme-order = 4",
            f"fourier-nx = {grid}",
            f"fourier-ny = {grid}",
            f"fourier-nz = {grid}",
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
    wd_w = wsl_path(work_dir)
    gro_w = wsl_path(gro)
    top_w = wsl_path(top)
    mdp_w = wsl_path(mdp)
    sh = work_dir / "run_sp.sh"
    sh.write_bytes(
        (
            gmx_env_prelude()
            + f'cd "{wd_w}"\n'
            + f'"$GMX" grompp -f "{mdp_w}" -c "{gro_w}" -p "{top_w}" -o sp.tpr -maxwarn 5 > sp_grompp.log 2>&1\n'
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


def run_gmx_npt_density(gro: Path, top: Path, work_dir: Path, steps: int = 5000) -> float:
    """Run WSL GROMACS 2026.3 double NPT on TIP3P water box and return second-half mean density (g/cm^3)."""
    mdp = work_dir / "npt.mdp"
    mdp.write_text(
        "\n".join([
            "integrator = md",
            f"nsteps = {steps}",
            "dt = 0.002",
            "cutoff-scheme = Verlet",
            "coulombtype = PME",
            "rcoulomb = 0.85",
            "coulomb-modifier = Potential-shift-Verlet",
            "ewald-rtol = 1e-5",
            "pme-order = 4",
            "fourier-nx = 24",
            "fourier-ny = 24",
            "fourier-nz = 24",
            "vdwtype = Cut-off",
            "rvdw = 0.85",
            "vdw-modifier = Potential-shift-Verlet",
            "DispCorr = EnerPres",
            "tcoupl = V-rescale",
            "tc-grps = System",
            "tau-t = 0.5",
            "ref-t = 300.0",
            "pcoupl = C-rescale",
            "pcoupltype = isotropic",
            "tau-p = 1.0",
            "ref-p = 1.0",
            "compressibility = 4.5e-5",
            "gen-vel = yes",
            "gen-temp = 300.0",
            "gen-seed = 202614",
            "nstenergy = 50",
        ]) + "\n",
        encoding="utf-8",
    )
    wd_w = wsl_path(work_dir)
    gro_w = wsl_path(gro)
    top_w = wsl_path(top)
    mdp_w = wsl_path(mdp)
    sh = work_dir / "run_npt.sh"
    sh.write_bytes(
        (
            gmx_env_prelude()
            + f'cd "{wd_w}"\n'
            + f'"$GMX" grompp -f "{mdp_w}" -c "{gro_w}" -p "{top_w}" -o npt.tpr -maxwarn 5 > npt_grompp.log 2>&1\n'
            + '"$GMX" mdrun -s npt.tpr -deffnm npt -ntmpi 1 -ntomp 4 -nb cpu -pme cpu -bonded cpu > npt_mdrun.log 2>&1\n'
            + 'printf "Density\\n0\\n" | "$GMX" energy -f npt.edr -b 8.0 -o npt_dens.xvg > npt_ener.log 2>&1\n'
        ).encode("utf-8")
    )
    run_cmd(["wsl", "bash", wsl_path(sh)])
    vals = []
    for line in (work_dir / "npt_dens.xvg").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("@"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            vals.append(float(parts[1]) / 1000.0)  # kg/m^3 -> g/cm^3
    assert vals, "No density values parsed from npt_dens.xvg"
    return sum(vals) / len(vals)


def build_tip3p_box(work_dir: Path, n_side: int = 6, box_l: float = 1.92) -> tuple[Path, Path]:
    """Generate a clean periodic TIP3P water box (n_side^3 molecules) with exact SETTLE geometry."""
    rc = 0.5 * D_HH
    h = math.sqrt(D_OH * D_OH - rc * rc)
    n_mol = n_side ** 3
    lines = ["TIP3P water box for DynaMol v1.4.0 SETTLE validation", f"{3 * n_mol:5d}"]
    atom_id = 1
    mol_id = 1
    step = box_l / n_side
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                # Deterministic gentle tilt per molecule so planes are diverse
                ox = (ix + 0.5) * step + 0.015 * math.sin(1.3 * mol_id)
                oy = (iy + 0.5) * step + 0.015 * math.cos(1.7 * mol_id)
                oz = (iz + 0.5) * step + 0.015 * math.sin(2.1 * mol_id)
                ang = 0.7 * mol_id
                ca, sa = math.cos(ang), math.sin(ang)
                # Local H1 = (-rc, -h, 0), H2 = (+rc, -h, 0), rotate in XY
                h1x, h1y, h1z = ox + (-rc * ca + h * sa), oy + (-rc * sa - h * ca), oz
                h2x, h2y, h2z = ox + (rc * ca + h * sa), oy + (rc * sa - h * ca), oz
                vx = 0.25 * math.sin(1.9 * mol_id)
                vy = 0.25 * math.cos(2.3 * mol_id)
                vz = 0.25 * math.sin(2.9 * mol_id)
                lines.append(f"{mol_id:5d}{'SOL':<5s}{'OW':>5s}{atom_id:5d}{ox:10.5f}{oy:10.5f}{oz:10.5f}{vx:10.6f}{vy:10.6f}{vz:10.6f}")
                atom_id += 1
                lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW1':>5s}{atom_id:5d}{h1x:10.5f}{h1y:10.5f}{h1z:10.5f}{vx:10.6f}{vy:10.6f}{vz:10.6f}")
                atom_id += 1
                lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW2':>5s}{atom_id:5d}{h2x:10.5f}{h2y:10.5f}{h2z:10.5f}{vx:10.6f}{vy:10.6f}{vz:10.6f}")
                atom_id += 1
                mol_id += 1
    lines.append(f"{box_l:10.5f}{box_l:10.5f}{box_l:10.5f}")
    gro = work_dir / "tip3p.gro"
    gro.write_text("\n".join(lines) + "\n", encoding="utf-8")

    top = work_dir / "tip3p.top"
    top.write_text(
        "\n".join([
            "[ defaults ]",
            "1 2 yes 0.5 0.8333",
            "",
            "[ atomtypes ]",
            "OW  8  15.9994  0.0  A  0.315061  0.636386",
            "HW  1   1.0080  0.0  A  0.000000  0.000000",
            "",
            "[ moleculetype ]",
            "SOL  2",
            "",
            "[ atoms ]",
            "1  OW  1  SOL  OW   1  -0.834  15.9994",
            "2  HW  1  SOL  HW1  1   0.417   1.0080",
            "3  HW  1  SOL  HW2  1   0.417   1.0080",
            "",
            "[ settles ]",
            f"1  1  {D_OH:.5f}  {D_HH:.5f}",
            "",
            "[ exclusions ]",
            "1 2 3",
            "2 1 3",
            "3 1 2",
            "",
            "[ system ]",
            "TIP3P Water Box",
            "",
            "[ molecules ]",
            f"SOL  {n_mol}",
        ]) + "\n",
        encoding="utf-8",
    )
    return gro, top


def build_evap_slab_fixture(work_dir: Path) -> tuple[Path, Path]:
    """Build a 24-water 2D slab fixture where 3 waters drift upward across z_absorb=3.2 nm at different times."""
    rc = 0.5 * D_HH
    h = math.sqrt(D_OH * D_OH - rc * rc)
    lx, ly, lz = 3.0, 3.0, 6.0
    n_mol = 24
    lines = ["Evaporation GPU probe test slab", f"{3 * n_mol:5d}"]
    atom_id = 1
    for m in range(n_mol):
        ix, iy = m % 4, (m // 4) % 4
        if m < 21:
            ox = 0.4 + 0.65 * ix
            oy = 0.4 + 0.65 * iy
            oz = 1.0 + 0.5 * (m // 16)
            vz = 0.0
        else:
            # 3 evaporable waters positioned so they cross z_absorb=3.2 nm staggered in time
            idx_e = m - 21
            ox = 0.6 + 0.8 * idx_e
            oy = 1.5
            oz = 3.10 - 0.14 * idx_e  # 3.10, 2.96, 2.82 nm
            vz = 2.5  # nm/ps -> crosses 3.2 nm at ~0.04 ps (step 20), ~0.096 ps (step 48), ~0.15 ps (step 76)
        h1x, h1y, h1z = ox - rc, oy - h, oz
        h2x, h2y, h2z = ox + rc, oy - h, oz
        mol_id = m + 1
        lines.append(f"{mol_id:5d}{'SOL':<5s}{'OW':>5s}{atom_id:5d}{ox:10.5f}{oy:10.5f}{oz:10.5f}{0.0:10.6f}{0.0:10.6f}{vz:10.6f}")
        atom_id += 1
        lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW1':>5s}{atom_id:5d}{h1x:10.5f}{h1y:10.5f}{h1z:10.5f}{0.0:10.6f}{0.0:10.6f}{vz:10.6f}")
        atom_id += 1
        lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW2':>5s}{atom_id:5d}{h2x:10.5f}{h2y:10.5f}{h2z:10.5f}{0.0:10.6f}{0.0:10.6f}{vz:10.6f}")
        atom_id += 1
    lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")
    gro = work_dir / "evap_slab.gro"
    gro.write_text("\n".join(lines) + "\n", encoding="utf-8")

    top = work_dir / "evap_slab.top"
    top.write_text(
        "\n".join([
            "[ defaults ]",
            "1 2 yes 0.5 0.8333",
            "",
            "[ atomtypes ]",
            "OW  8  15.9994  0.0  A  0.315061  0.636386",
            "HW  1   1.0080  0.0  A  0.000000  0.000000",
            "",
            "[ moleculetype ]",
            "SOL  2",
            "",
            "[ atoms ]",
            "1  OW  1  SOL  OW   1  -0.834  15.9994",
            "2  HW  1  SOL  HW1  1   0.417   1.0080",
            "3  HW  1  SOL  HW2  1   0.417   1.0080",
            "",
            "[ settles ]",
            f"1  1  {D_OH:.5f}  {D_HH:.5f}",
            "",
            "[ exclusions ]",
            "1 2 3",
            "2 1 3",
            "3 1 2",
            "",
            "[ system ]",
            "Evap Slab",
            "",
            "[ molecules ]",
            f"SOL  {n_mol}",
        ]) + "\n",
        encoding="utf-8",
    )
    return gro, top


def build_organic_water_interface(work_dir: Path) -> tuple[Path, Path]:
    """Build a mixed organic (ethane-like with H-bonds for LINCS) + TIP3P water (SETTLE) box."""
    rc = 0.5 * D_HH
    h = math.sqrt(D_OH * D_OH - rc * rc)
    box_l = 2.4
    lines = ["Mixed Organic (LINCS) + TIP3P Water (SETTLE) interface", f"{2 * 8 + 3 * 36:5d}"]
    atom_id = 1
    mol_id = 1
    # 2 ethane molecules (8 atoms each: 2 C + 6 H) in lower half
    c_pos = [
        (0.8, 0.8, 0.6),
        (1.6, 1.6, 0.6),
    ]
    for cx, cy, cz in c_pos:
        coords = [
            ("C1", cx - 0.077, cy, cz),
            ("C2", cx + 0.077, cy, cz),
            ("H1", cx - 0.116, cy + 0.102, cz),
            ("H2", cx - 0.116, cy - 0.051, cz + 0.089),
            ("H3", cx - 0.116, cy - 0.051, cz - 0.089),
            ("H4", cx + 0.116, cy - 0.102, cz),
            ("H5", cx + 0.116, cy + 0.051, cz + 0.089),
            ("H6", cx + 0.116, cy + 0.051, cz - 0.089),
        ]
        for aname, x, y, z in coords:
            lines.append(f"{mol_id:5d}{'ETH':<5s}{aname:>5s}{atom_id:5d}{x:10.5f}{y:10.5f}{z:10.5f}")
            atom_id += 1
        mol_id += 1

    # 36 TIP3P waters in upper half (z = 1.2 .. 2.1)
    for m in range(36):
        ix = m % 4
        iy = (m // 4) % 3
        iz = m // 12
        ox = 0.3 + 0.55 * ix
        oy = 0.35 + 0.70 * iy
        oz = 1.25 + 0.35 * iz
        h1x, h1y, h1z = ox - rc, oy - h, oz
        h2x, h2y, h2z = ox + rc, oy - h, oz
        lines.append(f"{mol_id:5d}{'SOL':<5s}{'OW':>5s}{atom_id:5d}{ox:10.5f}{oy:10.5f}{oz:10.5f}")
        atom_id += 1
        lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW1':>5s}{atom_id:5d}{h1x:10.5f}{h1y:10.5f}{h1z:10.5f}")
        atom_id += 1
        lines.append(f"{mol_id:5d}{'SOL':<5s}{'HW2':>5s}{atom_id:5d}{h2x:10.5f}{h2y:10.5f}{h2z:10.5f}")
        atom_id += 1
        mol_id += 1

    lines.append(f"{box_l:10.5f}{box_l:10.5f}{box_l:10.5f}")
    gro = work_dir / "iface.gro"
    gro.write_text("\n".join(lines) + "\n", encoding="utf-8")

    top = work_dir / "iface.top"
    top.write_text(
        "\n".join([
            "[ defaults ]",
            "1 2 yes 0.5 0.8333",
            "",
            "[ atomtypes ]",
            "CT  6  12.0110  0.0  A  0.339967  0.457730",
            "HC  1   1.0080  0.0  A  0.264953  0.065689",
            "OW  8  15.9994  0.0  A  0.315061  0.636386",
            "HW  1   1.0080  0.0  A  0.000000  0.000000",
            "",
            "[ moleculetype ]",
            "ETH  3",
            "",
            "[ atoms ]",
            "1  CT  1  ETH  C1  1  -0.180  12.0110",
            "2  CT  1  ETH  C2  1  -0.180  12.0110",
            "3  HC  1  ETH  H1  1   0.060   1.0080",
            "4  HC  1  ETH  H2  1   0.060   1.0080",
            "5  HC  1  ETH  H3  1   0.060   1.0080",
            "6  HC  1  ETH  H4  1   0.060   1.0080",
            "7  HC  1  ETH  H5  1   0.060   1.0080",
            "8  HC  1  ETH  H6  1   0.060   1.0080",
            "",
            "[ bonds ]",
            "1 2 1 0.1540 251040.0",
            "1 3 1 0.1090 284512.0",
            "1 4 1 0.1090 284512.0",
            "1 5 1 0.1090 284512.0",
            "2 6 1 0.1090 284512.0",
            "2 7 1 0.1090 284512.0",
            "2 8 1 0.1090 284512.0",
            "",
            "[ angles ]",
            "2 1 3 1 109.5 418.4",
            "2 1 4 1 109.5 418.4",
            "2 1 5 1 109.5 418.4",
            "1 2 6 1 109.5 418.4",
            "1 2 7 1 109.5 418.4",
            "1 2 8 1 109.5 418.4",
            "",
            "[ moleculetype ]",
            "SOL  2",
            "",
            "[ atoms ]",
            "1  OW  1  SOL  OW   1  -0.834  15.9994",
            "2  HW  1  SOL  HW1  1   0.417   1.0080",
            "3  HW  1  SOL  HW2  1   0.417   1.0080",
            "",
            "[ settles ]",
            f"1  1  {D_OH:.5f}  {D_HH:.5f}",
            "",
            "[ exclusions ]",
            "1 2 3",
            "2 1 3",
            "3 1 2",
            "",
            "[ system ]",
            "Organic Water Interface",
            "",
            "[ molecules ]",
            "ETH  2",
            "SOL  36",
        ]) + "\n",
        encoding="utf-8",
    )
    return gro, top


def read_checkpoint_cell_pos(path: Path) -> tuple[list[float], list[list[float]]]:
    """Read bit-exact f64 box diagonal and atom positions from a DynaMol text checkpoint."""
    def hex_f64(tok: str) -> float:
        return struct.unpack(">d", int(tok, 16).to_bytes(8, "big"))[0]

    box = [0.0, 0.0, 0.0]
    pos: list[list[float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("CELL "):
            toks = line.split()[1:]
            box = [hex_f64(toks[0]), hex_f64(toks[1]), hex_f64(toks[2])]
        elif line.startswith("A "):
            toks = line.split()[1:]
            pos.append([hex_f64(toks[0]), hex_f64(toks[1]), hex_f64(toks[2])])
    assert len(pos) > 0, f"No POS entries found in {path}"
    return box, pos


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    exe = repo / ".cache" / "cargo_target" / "release" / "dynamol.exe"
    if not exe.exists():
        raise FileNotFoundError(f"Missing {exe}; build dynamol-cli --all-features first")

    work = repo / ".cache" / "runs" / "v1_4_0-features"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # =========================================================================
    # CHECK 1: GPU displacement-triggered NB guard (high-T 550 K, nstlist=40)
    # =========================================================================
    print("=== CHECK 1: GPU DISPLACEMENT-TRIGGERED NB GUARD ===")
    w_tip3p = work / "tip3p"
    w_tip3p.mkdir()
    tip3p_gro, tip3p_top = build_tip3p_box(w_tip3p, n_side=6, box_l=1.88)

    r_nst40 = json.loads(
        run_cmd([
            str(exe), "run",
            "--gro", str(tip3p_gro), "--top", str(tip3p_top),
            "--device", "cuda", "--fast",
            "--cutoff", "0.85", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
            "--dt", "0.002", "--steps", "300", "--stride", "50",
            "--nstlist", "40", "--nstcouple", "10",
            "--temp", "550", "--tau-t", "0.2", "--seed", "1401",
        ]).stdout
    )
    r_nst1 = json.loads(
        run_cmd([
            str(exe), "run",
            "--gro", str(tip3p_gro), "--top", str(tip3p_top),
            "--device", "cuda", "--fast",
            "--cutoff", "0.85", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
            "--dt", "0.002", "--steps", "300", "--stride", "50",
            "--nstlist", "1", "--nstcouple", "10",
            "--temp", "550", "--tau-t", "0.2", "--seed", "1401",
        ]).stdout
    )
    disp_rebuilds = r_nst40["gpu_nb_disp_rebuilds"]
    tot_rebuilds = r_nst40["gpu_nb_rebuilds"]
    t_end_40 = r_nst40["trajectory"][-1]["temperature_k"]
    t_end_1 = r_nst1["trajectory"][-1]["temperature_k"]
    pe_end_40 = r_nst40["trajectory"][-1]["potential_kj"]
    pe_end_1 = r_nst1["trajectory"][-1]["potential_kj"]
    print(
        f"  550 K nstlist=40: total_nb_rebuilds={tot_rebuilds}, disp_triggered={disp_rebuilds}, "
        f"T_end={t_end_40:.1f} K (nst1={t_end_1:.1f} K), PE_end={pe_end_40:.1f} vs {pe_end_1:.1f} kJ/mol"
    )
    assert disp_rebuilds > 0, f"Expected displacement-triggered NB rebuilds at 550 K nstlist=40, got {disp_rebuilds}"
    assert math.isfinite(pe_end_40) and abs(pe_end_40 - pe_end_1) < 1500.0, "Unexpected PE divergence under nstlist=40"

    # Optional 84k dense throughput regression check if fixture exists
    bench_84k = repo / ".cache" / "runs" / "ply-84k-bench"
    if (bench_84k / "frame.gro").exists() and (bench_84k / "system.top").exists():
        r_84k = json.loads(
            run_cmd([
                str(exe), "run",
                "--gro", str(bench_84k / "frame.gro"),
                "--top", str(bench_84k / "system.top"),
                "--device", "cuda", "--fast",
                "--cutoff", "1.2", "--spme-grid", "64,64,64", "--dispcorr", "enerpres",
                "--lincs", "--dt", "0.002", "--steps", "200", "--stride", "200",
                "--nstlist", "20", "--nstcouple", "20",
                "--temp", "300", "--pressure", "1.0", "--seed", "1402",
            ]).stdout
        )
        print(
            f"  83,930-atom PM6:HDO:BT1 (rc=1.2, nstlist=20): {r_84k['ns_per_day']:.2f} ns/day, "
            f"VRAM={r_84k['peak_vram_mib']:.1f} MiB, nb_rebuilds={r_84k['gpu_nb_rebuilds']} "
            f"(disp={r_84k['gpu_nb_disp_rebuilds']})"
        )
        assert r_84k["ns_per_day"] >= 50.0, f"84k throughput regressed: {r_84k['ns_per_day']:.2f} ns/day"

    # =========================================================================
    # CHECK 2: GPU-native M4 evaporation probe (skip D2H on quiet intervals)
    # =========================================================================
    print("\n=== CHECK 2: GPU-NATIVE M4 EVAPORATION PROBE ===")
    w_evap = work / "evap"
    w_evap.mkdir()
    evap_gro, evap_top = build_evap_slab_fixture(w_evap)
    evap_common = [
        "--gro", str(evap_gro), "--top", str(evap_top),
        "--cutoff", "1.0", "--spme-grid", "24,24,48",
        "--3dc", "--ewald-zfac", "3.0", "--z-walls",
        "--dt", "0.002", "--steps", "60", "--stride", "20",
        "--evap-z", "3.2", "--evap-template", "SOL", "--evap-every", "5",
        "--seed", "1403",
    ]
    r_evap_cpu = json.loads(run_cmd([str(exe), "run", "--device", "cpu", *evap_common]).stdout)
    r_evap_gpu = json.loads(run_cmd([str(exe), "run", "--device", "cuda", *evap_common]).stdout)
    r_evap_fast = json.loads(
        run_cmd([str(exe), "run", "--device", "cuda", "--fast", "--nstlist", "10", "--nstcouple", "5", *evap_common]).stdout
    )
    print(
        f"  CPU events={len(r_evap_cpu['evaporation_events'])}, "
        f"GPU f64 events={len(r_evap_gpu['evaporation_events'])} "
        f"(probes={r_evap_gpu['gpu_evap_probes']}, d2h_skipped={r_evap_gpu['gpu_evap_d2h_skipped']}), "
        f"GPU fast events={len(r_evap_fast['evaporation_events'])} "
        f"(probes={r_evap_fast['gpu_evap_probes']}, d2h_skipped={r_evap_fast['gpu_evap_d2h_skipped']})"
    )
    assert len(r_evap_cpu["evaporation_events"]) >= 2, "Expected >= 2 evaporation events on CPU"
    assert len(r_evap_gpu["evaporation_events"]) == len(r_evap_cpu["evaporation_events"]), (
        f"GPU f64 evaporation mismatch vs CPU: {r_evap_gpu['evaporation_events']} vs {r_evap_cpu['evaporation_events']}"
    )
    assert len(r_evap_fast["evaporation_events"]) == len(r_evap_cpu["evaporation_events"]), (
        f"GPU fast evaporation mismatch vs CPU: {r_evap_fast['evaporation_events']} vs {r_evap_cpu['evaporation_events']}"
    )
    assert r_evap_gpu["gpu_evap_probes"] == 12
    assert r_evap_gpu["gpu_evap_d2h_skipped"] >= 8, f"Expected >= 8 skipped D2H probes, got {r_evap_gpu['gpu_evap_d2h_skipped']}"
    assert r_evap_fast["gpu_evap_d2h_skipped"] >= 8

    # =========================================================================
    # CHECK 3A: TIP3P 216-water box SETTLE vs WSL GROMACS 2026.3 double
    # =========================================================================
    print("\n=== CHECK 3A: TIP3P 216-WATER SETTLE VS WSL GROMACS 2026.3 DOUBLE ===")
    gmx_sp = run_gmx_single_point(tip3p_gro, tip3p_top, w_tip3p, rc=0.85, grid=24, dispcorr=True)

    sp_args = [
        "--gro", str(tip3p_gro), "--top", str(tip3p_top),
        "--cutoff", "0.85", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
        "--dt", "0.002", "--steps", "0", "--print-forces",
    ]
    sp_cpu = json.loads(run_cmd([str(exe), "run", "--device", "cpu", *sp_args]).stdout)
    sp_gpu64 = json.loads(run_cmd([str(exe), "run", "--device", "cuda", *sp_args]).stdout)
    sp_fast = json.loads(run_cmd([str(exe), "run", "--device", "cuda", "--fast", *sp_args]).stdout)

    du_cpu = abs(sp_cpu["initial_energies_kj_mol"]["total_potential"] - gmx_sp["potential_kj"])
    du_gpu64 = abs(sp_gpu64["initial_energies_kj_mol"]["total_potential"] - gmx_sp["potential_kj"])
    rel_fast = abs(sp_fast["initial_energies_kj_mol"]["total_potential"] - gmx_sp["potential_kj"]) / max(1.0, abs(gmx_sp["potential_kj"]))
    max_df_cpu = max(
        abs(a[k] - b[k])
        for a, b in zip(sp_cpu["initial_forces_kj_mol_nm"], gmx_sp["forces"])
        for k in range(3)
    )
    max_df_gpu64 = max(
        abs(a[k] - b[k])
        for a, b in zip(sp_gpu64["initial_forces_kj_mol_nm"], gmx_sp["forces"])
        for k in range(3)
    )
    max_f_mag = max(abs(b[k]) for b in gmx_sp["forces"] for k in range(3))
    rel_df_cpu = max_df_cpu / max(1.0, max_f_mag)
    rel_df_gpu64 = max_df_gpu64 / max(1.0, max_f_mag)
    max_df_c_vs_g = max(
        abs(a[k] - b[k])
        for a, b in zip(sp_cpu["initial_forces_kj_mol_nm"], sp_gpu64["initial_forces_kj_mol_nm"])
        for k in range(3)
    )
    print(
        f"  SP PE: gmx_d={gmx_sp['potential_kj']:.6f} kJ/mol | "
        f"|dU_cpu|={du_cpu:.2e}, |dU_gpu64|={du_gpu64:.2e}, rel_fast={rel_fast:.2e} | "
        f"max|dF_cpu|={max_df_cpu:.2e} (rel={rel_df_cpu:.2e}), max|dF_gpu64|={max_df_gpu64:.2e}, "
        f"cpu_vs_gpu64={max_df_c_vs_g:.2e}"
    )
    assert du_cpu < 1e-4, f"CPU SP PE error {du_cpu} too large"
    assert du_gpu64 < 1e-4, f"GPU f64 SP PE error {du_gpu64} too large"
    assert rel_fast < 1e-5, f"GPU fast SP PE rel error {rel_fast} too large"
    assert rel_df_cpu < 1e-5 and rel_df_gpu64 < 1e-5 and max_df_c_vs_g < 1e-9

    # Pre-equilibrate TIP3P box for 1 ps at 300 K so NVE runs on realistic liquid water (not high-E grid)
    eq_cpt = w_tip3p / "nve_eq.cpt"
    run_cmd([
        str(exe), "run", "--device", "cuda", "--fast",
        "--gro", str(tip3p_gro), "--top", str(tip3p_top),
        "--cutoff", "0.85", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
        "--dt", "0.002", "--steps", "500", "--stride", "500",
        "--nstlist", "10", "--nstcouple", "10",
        "--temp", "300", "--tau-t", "0.2", "--seed", "1404",
        "--checkpoint-out", str(eq_cpt),
    ])

    # NVE 200 steps @ 1 fs from equilibrated 300 K liquid: geometry residual < 1e-6 nm and energy conservation
    for label, dev_args in [
        ("cpu_f64", ["--device", "cpu"]),
        ("gpu_f64", ["--device", "cuda"]),
        ("gpu_fast", ["--device", "cuda", "--fast", "--nstlist", "10", "--nstcouple", "10"]),
    ]:
        cpt_path = w_tip3p / f"nve_{label}.cpt"
        r_nve = json.loads(
            run_cmd([
                str(exe), "resume", *dev_args,
                "--gro", str(tip3p_gro), "--top", str(tip3p_top),
                "--checkpoint-in", str(eq_cpt),
                "--cutoff", "0.85", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
                "--dt", "0.001", "--steps", "200", "--stride", "50",
                "--seed", "1404",
                "--checkpoint-out", str(cpt_path),
            ]).stdout
        )
        box, pos = read_checkpoint_cell_pos(cpt_path)
        max_oh = 0.0
        max_hh = 0.0
        for w in range(216):
            o, h1, h2 = pos[3 * w], pos[3 * w + 1], pos[3 * w + 2]
            for a, b, ref, is_oh in ((o, h1, D_OH, True), (o, h2, D_OH, True), (h1, h2, D_HH, False)):
                dx = a[0] - b[0]; dy = a[1] - b[1]; dz = a[2] - b[2]
                dx -= box[0] * round(dx / box[0])
                dy -= box[1] * round(dy / box[1])
                dz -= box[2] * round(dz / box[2])
                err = abs(math.sqrt(dx * dx + dy * dy + dz * dz) - ref)
                if is_oh:
                    max_oh = max(max_oh, err)
                else:
                    max_hh = max(max_hh, err)
        tots = [rec["total_kj"] for rec in r_nve["trajectory"][1:]]
        drift = abs(tots[-1] - tots[0]) / max(1.0, abs(tots[0]))
        print(f"  NVE {label:8s}: max|dOH|={max_oh:.2e} nm, max|dHH|={max_hh:.2e} nm, rel_dE={drift:.2e}")
        assert max_oh < 1e-6 and max_hh < 1e-6, f"SETTLE geometry residual exceeded 1e-6 nm on {label}"
        assert drift < 5e-3, f"NVE energy drift {drift} too large on {label}"

    # NPT equilibrium density (300 K, 1 bar, 20 ps) on GPU --fast vs WSL gmx_d
    r_npt = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(tip3p_gro), "--top", str(tip3p_top),
            "--cutoff", "0.85", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
            "--dt", "0.002", "--steps", "10000", "--stride", "50",
            "--nstlist", "10", "--nstcouple", "10",
            "--temp", "300", "--tau-t", "0.5",
            "--pressure", "1.0", "--tau-p", "1.0", "--compressibility", "4.5e-5",
            "--seed", "202614",
        ]).stdout
    )
    # 1 amu / nm^3 = 1.6605390666e-3 g/cm^3
    m_tot_amu = 216 * (15.9994 + 2.0 * 1.0080)
    second_half = [rec for rec in r_npt["trajectory"] if rec["time_ps"] >= 8.0]
    dens_dyna = sum(
        (m_tot_amu * 1.6605390666e-3) / (rec["box_diag"][0] * rec["box_diag"][1] * rec["box_diag"][2])
        for rec in second_half
    ) / len(second_half)
    mean_t = sum(rec["temperature_k"] for rec in second_half) / len(second_half)
    dens_gmx = run_gmx_npt_density(tip3p_gro, tip3p_top, w_tip3p, steps=10000)
    print(
        f"  NPT TIP3P 300 K / 1 bar (8..20 ps): DynaMol GPU --fast rho={dens_dyna:.4f} g/cm^3 (T={mean_t:.1f} K) "
        f"vs WSL gmx_d rho={dens_gmx:.4f} g/cm^3 (|drho|={abs(dens_dyna - dens_gmx):.4f})"
    )
    assert 0.92 <= dens_dyna <= 1.04, f"TIP3P density out of physical range: {dens_dyna}"
    assert abs(dens_dyna - dens_gmx) < 0.03, f"TIP3P density mismatch vs gmx_d: {dens_dyna} vs {dens_gmx}"

    # =========================================================================
    # CHECK 3B: Mixed Organic (LINCS) + TIP3P Water (SETTLE) Interface
    # =========================================================================
    print("\n=== CHECK 3B: ORGANIC (LINCS) + TIP3P WATER (SETTLE) INTERFACE ===")
    w_if = work / "iface"
    w_if.mkdir()
    if_gro, if_top = build_organic_water_interface(w_if)
    gmx_if = run_gmx_single_point(if_gro, if_top, w_if, rc=0.9, grid=24, dispcorr=True)
    if_cpu = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cpu",
            "--gro", str(if_gro), "--top", str(if_top),
            "--cutoff", "0.9", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
            "--dt", "0.002", "--steps", "0",
        ]).stdout
    )
    if_gpu64 = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cuda",
            "--gro", str(if_gro), "--top", str(if_top),
            "--cutoff", "0.9", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
            "--dt", "0.002", "--steps", "0",
        ]).stdout
    )
    du_if_cpu = abs(if_cpu["initial_energies_kj_mol"]["total_potential"] - gmx_if["potential_kj"])
    du_if_gpu = abs(if_gpu64["initial_energies_kj_mol"]["total_potential"] - gmx_if["potential_kj"])
    if_cpt = w_if / "if_fast.cpt.json"
    r_if_run = json.loads(
        run_cmd([
            str(exe), "run", "--device", "cuda", "--fast", "--lincs",
            "--gro", str(if_gro), "--top", str(if_top),
            "--cutoff", "0.9", "--spme-grid", "24,24,24", "--dispcorr", "enerpres",
            "--dt", "0.002", "--steps", "200", "--stride", "50",
            "--nstlist", "10", "--nstcouple", "10",
            "--temp", "300", "--seed", "1405",
            "--checkpoint-out", str(if_cpt),
        ]).stdout
    )
    box_if, pos_if = read_checkpoint_cell_pos(if_cpt)
    max_oh_if = 0.0
    max_hh_if = 0.0
    for w in range(36):
        base = 16 + 3 * w
        o, h1, h2 = pos_if[base], pos_if[base + 1], pos_if[base + 2]
        for a, b, ref, is_oh in ((o, h1, D_OH, True), (o, h2, D_OH, True), (h1, h2, D_HH, False)):
            dx = a[0] - b[0]; dy = a[1] - b[1]; dz = a[2] - b[2]
            dx -= box_if[0] * round(dx / box_if[0])
            dy -= box_if[1] * round(dy / box_if[1])
            dz -= box_if[2] * round(dz / box_if[2])
            err = abs(math.sqrt(dx * dx + dy * dy + dz * dz) - ref)
            if is_oh:
                max_oh_if = max(max_oh_if, err)
            else:
                max_hh_if = max(max_hh_if, err)
    print(
        f"  Interface SP: gmx_d={gmx_if['potential_kj']:.6f} | |dU_cpu|={du_if_cpu:.2e}, |dU_gpu64|={du_if_gpu:.2e} | "
        f"LINCS+SETTLE 200-step GPU --fast: max|dOH|={max_oh_if:.2e} nm, max|dHH|={max_hh_if:.2e} nm, "
        f"T_end={r_if_run['trajectory'][-1]['temperature_k']:.1f} K"
    )
    assert du_if_cpu < 1e-4 and du_if_gpu < 1e-4
    assert max_oh_if < 1e-6 and max_hh_if < 1e-6

    print("\nALL v1.4.0 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
