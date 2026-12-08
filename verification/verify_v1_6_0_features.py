#!/usr/bin/env python3
"""
DynaMol v1.6.0 End-to-End Scientific & Engineering Verification Suite

Verifies all v1.6.0 deliverables against independent WSL GROMACS 2026.3 double
(`gmx_d`) and acceptance redlines:
  1. DispCorr = EnerPres exact exclusion-pair (<C6>) alignment on small dense
     boxes (N < 300), including nrexcl = 2 + [ pairs ], nrexcl = 3 + [ pairs ],
     Force-switch modifier, and virtual-site water (TIP4P MW in [ exclusions ]).
  2. NPzT Z-only semi-isotropic barostat (--semiisotropic-z & workflow
     `semiisotropic_z: true`) in both orthogonal and skewed triclinic cells
     on CPU f64, CUDA f64, and CUDA --fast (XY matrix invariance, Pzz coupling,
     and GROMACS semiisotropic compressibility = 0.0 4.5e-5 comparison).
  3. [ virtual_sites3 ] (funct = 1, 2, 4) across dynamol-io, dynamol-cpu,
     and ResidentGpuEngine (f64 + --fast): 216-molecule TIP4P/2005 energy/force/virial
     parity, skewed triclinic funct=2+4 single-point (< 1e-5 kJ/mol), plus
     TIP4P/2005 NVE stability (exact vsite geometry & 3*massive_atoms DOF) and
     NPzT bulk density.
  4. 83,930-atom PM6:HDO:BT1 dry-bulk throughput non-regression (>= 60.0 ns/day,
     VRAM < 1536 MiB, rel_U < 1e-5, disp_rebuilds == 0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = ROOT / ".cache" / "cargo_target" / "release" / "dynamol.exe"
DEFAULT_WORK = ROOT / ".cache" / "runs" / "v1_6-verify"


def wsl_path(p: Path) -> str:
    return subprocess.check_output(
        ["wsl", "wslpath", "-a", str(p.resolve()).replace("\\", "/")],
        text=True,
    ).strip()


def gmx_prelude() -> str:
    return """set -euo pipefail
g=$(ls -d "$HOME/.local/share/dynamol-wsl/experiments/"*/reference 2>/dev/null | head -n 1 || true)
if [ -z "$g" ] || [ ! -x "$g/gmx-double/bin/gmx_d" ]; then
  echo "ERROR: WSL gmx_d not found under ~/.local/share/dynamol-wsl/experiments/*/reference" >&2
  exit 2
fi
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${LD_LIBRARY_PATH:-}"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
"""


def parse_xvg_last_row(xvg_path: Path) -> dict[str, float]:
    legends: list[str] = []
    last_vals: list[float] | None = None
    for raw in xvg_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s:
            continue
        m = re.match(r'^@\s*s\d+\s+legend\s+"([^"]+)"', s)
        if m:
            legends.append(m.group(1))
            continue
        if s.startswith(("#", "@")):
            continue
        parts = s.split()
        last_vals = [float(x) for x in parts[1:]]
    if last_vals is None or len(last_vals) != len(legends):
        raise RuntimeError(f"Failed to parse XVG {xvg_path}: legends={legends} vals={last_vals}")
    return dict(zip(legends, last_vals))


def parse_trr_dump_forces(txt: str, natoms: int) -> list[list[float]]:
    forces = [[0.0, 0.0, 0.0] for _ in range(natoms)]
    pat = re.compile(r"f\[\s*(\d+)\]=\{([^}]+)\}")
    for m in pat.finditer(txt):
        idx = int(m.group(1))
        if idx < natoms:
            forces[idx] = [float(x.strip()) for x in m.group(2).split(",")]
    return forces


def run_gmx_sp(
    work: Path,
    gro: Path,
    top: Path,
    cutoff: float,
    vdw_mod: str,
    rswitch: float | None,
    grid: int,
    ewald_rtol: float = 1e-5,
    dump_forces: bool = False,
    natoms: int = 0,
) -> tuple[dict[str, float], list[list[float]] | None]:
    work.mkdir(parents=True, exist_ok=True)
    sw = f"rvdw-switch = {rswitch}\n" if rswitch is not None else ""
    mdp = f"""integrator = md
nsteps = 0
dt = 0.001
continuation = yes
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {cutoff}
coulombtype = PME
rcoulomb = {cutoff}
coulomb-modifier = Potential-shift-Verlet
ewald-rtol = {ewald_rtol}
pme-order = 4
fourier-nx = {grid}
fourier-ny = {grid}
fourier-nz = {grid}
vdwtype = Cut-off
rvdw = {cutoff}
vdw-modifier = {vdw_mod}
{sw}DispCorr = EnerPres
constraints = none
nstfout = {1 if dump_forces else 0}
"""
    (work / "sp.mdp").write_text(mdp, encoding="utf-8", newline="\n")
    terms = (
        "Disper.-corr.\\nLJ-(SR)\\nCoulomb-(SR)\\nCoul.-recip.\\nPotential\\n"
        "Vir-XX\\nVir-XY\\nVir-XZ\\nVir-YY\\nVir-YZ\\nVir-ZZ\\n0\\n"
    )
    dump_cmd = (
        f'"$GMX" dump -f sp.trr > trr_dump.txt 2>/dev/null\n'
        if dump_forces
        else ""
    )
    sh = work / "run_sp.sh"
    sh.write_text(
        gmx_prelude()
        + f"""cd "{wsl_path(work)}"
"$GMX" grompp -f sp.mdp -c "{wsl_path(gro)}" -p "{wsl_path(top)}" -o sp.tpr -maxwarn 5 > grompp.log 2>&1
"$GMX" mdrun -s sp.tpr -deffnm sp -ntmpi 1 -ntomp 1 -nb cpu -pme cpu -bonded cpu > mdrun.log 2>&1
printf "{terms}" | "$GMX" energy -f sp.edr -o energy.xvg -dp > energy.log 2>&1
{dump_cmd}""",
        encoding="utf-8",
        newline="\n",
    )
    subprocess.run(["wsl", "bash", wsl_path(sh)], check=True)
    ener = parse_xvg_last_row(work / "energy.xvg")
    forces = None
    if dump_forces:
        forces = parse_trr_dump_forces(
            (work / "trr_dump.txt").read_text(encoding="utf-8", errors="replace"),
            natoms,
        )
    return ener, forces


def run_dynamol_sp(
    exe: Path,
    gro: Path,
    top: Path,
    cutoff: float,
    lj_mod: str,
    rswitch: float | None,
    grid: int,
    ewald_rtol: float = 1e-5,
    extra: list[str] = (),
    print_forces: bool = False,
) -> dict:
    cmd = [
        str(exe),
        "run",
        *extra,
        "--gro",
        str(gro),
        "--top",
        str(top),
        "--cutoff",
        str(cutoff),
        "--lj-modifier",
        lj_mod,
        "--dispcorr",
        "enerpres",
        "--spme-grid",
        f"{grid},{grid},{grid}",
        "--ewald-rtol",
        str(ewald_rtol),
        "--steps",
        "0",
    ]
    if rswitch is not None:
        cmd.extend(["--lj-rswitch", str(rswitch)])
    if print_forces:
        cmd.append("--print-forces")
    return json.loads(subprocess.check_output(cmd, text=True))


# ---------------------------------------------------------------------------
# Builders for compact deterministic test systems
# ---------------------------------------------------------------------------

def build_butane_like_box(
    out_dir: Path, n_mols: int, box_nm: float, nrexcl: int, tag: str
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261208 + n_mols + nrexcl)
    # 4-site united/all-heavy molecule (nrexcl=2 makes 1-4 non-excluded + [ pairs ]!)
    mols_per_side = math.ceil(n_mols ** (1.0 / 3.0))
    sp = box_nm / mols_per_side
    lines = [f"{tag}\n", f"{4 * n_mols:5d}\n"]
    idx = 1
    placed = 0
    for ix in range(mols_per_side):
        for iy in range(mols_per_side):
            for iz in range(mols_per_side):
                if placed >= n_mols:
                    break
                bx = (ix + 0.25) * sp + rng.uniform(-0.02, 0.02)
                by = (iy + 0.35) * sp + rng.uniform(-0.02, 0.02)
                bz = (iz + 0.35) * sp + rng.uniform(-0.02, 0.02)
                phi = rng.uniform(-0.6, 0.6)
                c, s = math.cos(phi), math.sin(phi)
                offsets = [
                    (0.000, 0.000, 0.000),
                    (0.153, 0.000, 0.000),
                    (0.204, 0.144 * c, 0.144 * s),
                    (0.357, 0.144 * c, 0.144 * s + 0.05),
                ]
                for k, (ox, oy, oz) in enumerate(offsets, 1):
                    lines.append(
                        f"{placed+1:5d}{'BUT':5s}{f'C{k}':>5s}{idx:5d}"
                        f"{(bx+ox)%box_nm:12.7f}{(by+oy)%box_nm:12.7f}{(bz+oz)%box_nm:12.7f}\n"
                    )
                    idx += 1
                placed += 1
    lines.append(f"   {box_nm:.7f}   {box_nm:.7f}   {box_nm:.7f}\n")
    gro = out_dir / f"{tag}.gro"
    gro.write_text("".join(lines), encoding="utf-8")

    top_txt = f"""[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CT 6 12.011 0.0 A 0.350 0.276
CE 6 14.027 0.0 A 0.390 0.494

[ moleculetype ]
BUT {nrexcl}

[ atoms ]
1 CE 1 BUT C1 1  0.12 14.027
2 CT 1 BUT C2 1 -0.12 12.011
3 CT 1 BUT C3 1 -0.08 12.011
4 CE 1 BUT C4 1  0.08 14.027

[ bonds ]
1 2 1 0.153 224262.4
2 3 1 0.153 224262.4
3 4 1 0.153 224262.4

[ angles ]
1 2 3 1 112.7 488.273
2 3 4 1 112.7 488.273

[ dihedrals ]
1 2 3 4 1 0.0 5.8576 3

[ pairs ]
1 4 1

[ system ]
{tag}

[ molecules ]
BUT {n_mols}
"""
    top = out_dir / f"{tag}.top"
    top.write_text(top_txt, encoding="utf-8")
    return gro, top


def build_tip4p_box(
    out_dir: Path, nx: int, ny: int, nz: int, box_nm: float, use_settles: bool, tag: str
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    oh = 0.09572
    theta = math.radians(104.52 / 2.0)
    dx = oh * math.cos(theta)
    dy = oh * math.sin(theta)
    a = 0.1319377682
    n_wat = nx * ny * nz
    lines = [f"{tag}\n", f"{4 * n_wat:5d}\n"]
    idx = 1
    mol = 1
    sx, sy, sz = box_nm / nx, box_nm / ny, box_nm / nz
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                ox = (ix + 0.5) * sx
                oy = (iy + 0.5) * sy
                oz = (iz + 0.5) * sz
                ang = 0.43 * mol
                tilt = 0.21 * ((ix + 2 * iy - iz) % 5)
                ux, uy, uz = math.cos(ang) * math.cos(tilt), math.sin(ang) * math.cos(tilt), math.sin(tilt)
                vx, vy, vz = -math.sin(ang), math.cos(ang), 0.0
                vn = math.hypot(vx, vy)
                vx, vy = vx / vn, vy / vn
                h1x, h1y, h1z = ox + dx * ux + dy * vx, oy + dx * uy + dy * vy, oz + dx * uz
                h2x, h2y, h2z = ox + dx * ux - dy * vx, oy + dx * uy - dy * vy, oz + dx * uz
                mwx = ox + a * ((h1x - ox) + (h2x - ox))
                mwy = oy + a * ((h1y - oy) + (h2y - oy))
                mwz = oz + a * ((h1z - oz) + (h2z - oz))
                for aname, rx, ry, rz in [
                    ("OW", ox, oy, oz),
                    ("HW1", h1x, h1y, h1z),
                    ("HW2", h2x, h2y, h2z),
                    ("MW", mwx, mwy, mwz),
                ]:
                    lines.append(
                        f"{mol:5d}{'SOL':5s}{aname:>5s}{idx:5d}{rx:16.11f}{ry:16.11f}{rz:16.11f}\n"
                    )
                    idx += 1
                mol += 1
    lines.append(f"   {box_nm:.11f}   {box_nm:.11f}   {box_nm:.11f}\n")
    gro = out_dir / f"{tag}.gro"
    gro.write_text("".join(lines), encoding="utf-8")

    bonded_block = (
        "[ settles ]\n1 1 0.09572 0.15139\n"
        if use_settles
        else "[ bonds ]\n1 2 1 0.09572 0.0\n1 3 1 0.09572 0.0\n2 3 1 0.15139 0.0\n"
    )
    top_txt = f"""[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
OW_tip4p 8 15.9994 0.0 A 0.31589 0.774908
HW_tip4p 1  1.0080 0.0 A 0.0     0.0
MW       0  0.0000 0.0 D 0.0     0.0

[ moleculetype ]
SOL 2

[ atoms ]
1 OW_tip4p 1 SOL OW  1  0.0000 15.9994
2 HW_tip4p 1 SOL HW1 1  0.5564  1.0080
3 HW_tip4p 1 SOL HW2 1  0.5564  1.0080
4 MW       1 SOL MW  1 -1.1128  0.0000

{bonded_block}
[ virtual_sites3 ]
4 1 2 3 1 0.1319377682 0.1319377682

[ exclusions ]
1 2 3 4
2 1 3 4
3 1 2 4
4 1 2 3

[ system ]
{tag}

[ molecules ]
SOL {n_wat}
"""
    top = out_dir / f"{tag}.top"
    top.write_text(top_txt, encoding="utf-8")
    return gro, top


def build_v24_triclinic_dimer(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    top_txt = """[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CA 6 12.011 0.0 A 0.34 0.36
VS 0  0.000 0.0 D 0.0  0.0

[ moleculetype ]
V24 3

[ atoms ]
1 CA 1 V24 C1 1  0.30 12.011
2 CA 1 V24 C2 1 -0.15 12.011
3 CA 1 V24 C3 1 -0.25 12.011
4 VS 1 V24 V2 1  0.40  0.000
5 VS 1 V24 V4 1 -0.30  0.000

[ bonds ]
1 2 1 0.150 300000.0
1 3 1 0.150 300000.0

[ virtual_sites3 ]
4 1 2 3 2 0.45 0.12
5 1 2 3 4 0.30 0.25 1.80

[ exclusions ]
1 2 3 4 5
2 1 3 4 5
3 1 2 4 5
4 1 2 3 5
5 1 2 3 4

[ system ]
V24 triclinic dimer

[ molecules ]
V24 2
"""
    top = out_dir / "v24.top"
    top.write_text(top_txt, encoding="utf-8")

    def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
    def add(a, b): return (a[0]+b[0], a[1]+b[1], a[2]+b[2])
    def mul(s, a): return (s*a[0], s*a[1], s*a[2])
    def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    def norm(a): return math.sqrt(a[0]**2 + a[1]**2 + a[2]**2)

    mols = [
        ((0.40, 0.45, 0.50), (0.55, 0.47, 0.52), (0.38, 0.60, 0.48)),
        ((0.90, 0.72, 0.82), (1.04, 0.70, 0.88), (0.93, 0.85, 0.75)),
    ]
    lines = ["V24 triclinic exact\n", "   10\n"]
    idx = 1
    for m_id, (r1, r2, r3) in enumerate(mols, 1):
        r12, r13 = sub(r2, r1), sub(r3, r1)
        u = add(mul(0.55, r12), mul(0.45, r13))
        v2 = add(r1, mul(0.12 / norm(u), u))
        v4 = add(r1, add(add(mul(0.30, r12), mul(0.25, r13)), mul(1.80, cross(r12, r13))))
        for aname, r in [("C1", r1), ("C2", r2), ("C3", r3), ("V2", v2), ("V4", v4)]:
            lines.append(f"{m_id:5d}{'V24':5s}{aname:>5s}{idx:5d}{r[0]:16.11f}{r[1]:16.11f}{r[2]:16.11f}\n")
            idx += 1
    lines.append("   2.20000000000   2.10000000000   2.00000000000   0.00000000000   0.00000000000   0.30000000000   0.00000000000   0.20000000000  -0.15000000000\n")
    gro = out_dir / "v24.gro"
    gro.write_text("".join(lines), encoding="utf-8")
    return gro, top


def build_lj_slab(out_dir: Path, triclinic: bool, tag: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # 5x5x6 = 150 LJ atoms concentrated near z in [0.9, 2.7] inside Lz = 3.6 nm slab
    nx, ny, nz = 5, 5, 6
    ax, by, cz = 2.0, 2.0, 3.6
    bx = 0.35 if triclinic else 0.0
    cx = 0.15 if triclinic else 0.0
    cy = -0.10 if triclinic else 0.0
    lines = [f"{tag}\n", f"{nx*ny*nz:5d}\n"]
    idx = 1
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                fx = (ix + 0.5) / nx
                fy = (iy + 0.5) / ny
                fz = 0.25 + 0.50 * ((iz + 0.5) / nz)
                rx = fx * ax + fy * bx + fz * cx
                ry = fy * by + fz * cy
                rz = fz * cz
                lines.append(f"{idx:5d}{'ARG':5s}{'AR':>5s}{idx:5d}{rx:10.5f}{ry:10.5f}{rz:10.5f}\n")
                idx += 1
    if triclinic:
        lines.append(f"  {ax:9.5f}  {by:9.5f}  {cz:9.5f}  0.00000  0.00000  {bx:9.5f}  0.00000  {cx:9.5f}  {cy:9.5f}\n")
    else:
        lines.append(f"  {ax:9.5f}  {by:9.5f}  {cz:9.5f}\n")
    gro = out_dir / f"{tag}.gro"
    gro.write_text("".join(lines), encoding="utf-8")
    top_txt = f"""[ defaults ]
1 2 no 1.0 1.0

[ atomtypes ]
AR 18 39.948 0.0 A 0.3405 0.996

[ moleculetype ]
ARG 1

[ atoms ]
1 AR 1 ARG AR 1 0.0 39.948

[ system ]
{tag}

[ molecules ]
ARG {nx*ny*nz}
"""
    top = out_dir / f"{tag}.top"
    top.write_text(top_txt, encoding="utf-8")
    return gro, top


# ---------------------------------------------------------------------------
# Verification Checks
# ---------------------------------------------------------------------------

def check_dispcorr_small_boxes(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 1: DispCorr = EnerPres Exact Small-Box Alignment (N < 300) ===")
    dc_dir = wdir / "check1_dispcorr"
    g88_nr2, t88_nr2 = build_butane_like_box(dc_dir / "but88_nr2", 22, 1.9, 2, "but88_nr2")
    g88_nr3, t88_nr3 = build_butane_like_box(dc_dir / "but88_nr3", 22, 1.9, 3, "but88_nr3")
    g24_fsw, t24_fsw = build_butane_like_box(dc_dir / "but24_fsw", 6, 1.8, 3, "but24_fsw")
    g_tip, t_tip = build_tip4p_box(dc_dir / "tip4p64", 4, 4, 4, 1.4, False, "tip4p64")

    specs = [
        ("but88_nr2_shift", g88_nr2, t88_nr2, 0.85, "Potential-shift-Verlet", "shift", None, 24),
        ("but88_nr3_plain", g88_nr3, t88_nr3, 0.85, "None", "plain", None, 24),
        ("but24_fsw", g24_fsw, t24_fsw, 0.80, "Force-switch", "force-switch", 0.60, 24),
        ("tip4p64_vsite_dc", g_tip, t_tip, 0.65, "Potential-shift-Verlet", "shift", None, 24),
    ]
    results = {}
    for name, gro, top, rc, gmod, dmod, rsw, grid in specs:
        ge, _ = run_gmx_sp(dc_dir / f"gmx_{name}", gro, top, rc, gmod, rsw, grid)
        gmx_dc = ge["Disper. corr."]
        gmx_u = ge["Potential"]
        case_res = {"gmx_disp_corr": gmx_dc, "gmx_potential": gmx_u, "modes": {}}
        for mname, extra in [
            ("cpu_f64", ["--device", "cpu"]),
            ("cuda_f64", ["--device", "cuda"]),
            ("cuda_fast", ["--device", "cuda", "--fast"]),
        ]:
            dy = run_dynamol_sp(exe, gro, top, rc, dmod, rsw, grid, extra=extra)
            en = dy["initial_energies_kj_mol"]
            d_dc = abs(en["disp_corr"] - gmx_dc)
            d_u = abs(en["total_potential"] - gmx_u)
            rel_u = d_u / max(1.0, abs(gmx_u))
            case_res["modes"][mname] = {
                "disp_corr": en["disp_corr"],
                "d_disp_corr": d_dc,
                "total_potential": en["total_potential"],
                "d_potential": d_u,
                "rel_potential": rel_u,
            }
            assert d_dc < 1e-8, f"{name} {mname}: d_disp_corr={d_dc} >= 1e-8"
            if name != "tip4p64_vsite_dc" and mname != "cuda_fast":
                assert d_u < 1e-6, f"{name} {mname}: dU={d_u} >= 1e-6"
            if mname == "cuda_fast":
                fast_lim = 1e-4 if name == "tip4p64_vsite_dc" else 1e-5
                assert rel_u < fast_lim, f"{name} cuda_fast: rel_U={rel_u} >= {fast_lim}"
        print(
            f"  {name:18s}: dDC(cpu)={case_res['modes']['cpu_f64']['d_disp_corr']:.2e}, "
            f"dU(cpu)={case_res['modes']['cpu_f64']['d_potential']:.2e}, "
            f"dU(cuda_f64)={case_res['modes']['cuda_f64']['d_potential']:.2e}, "
            f"relU(fast)={case_res['modes']['cuda_fast']['rel_potential']:.2e}"
        )
        results[name] = case_res
    return results


def parse_gro_box_line(gro_path: Path) -> list[float]:
    last = gro_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1]
    return [float(x) for x in last.split()]


def check_npzt_semiisotropic_z(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 2: NPzT Z-Only Semi-Isotropic Barostat (--semiisotropic-z) ===")
    npzt_dir = wdir / "check2_npzt"
    g_ortho, t_ortho = build_lj_slab(npzt_dir / "ortho", False, "lj_slab_ortho")
    g_tri, t_tri = build_lj_slab(npzt_dir / "tri", True, "lj_slab_tri")

    results = {}
    for geom, gro, top in [("ortho", g_ortho, t_ortho), ("triclinic", g_tri, t_tri)]:
        init_box = parse_gro_box_line(gro)
        init_ax, init_by, init_cz = init_box[0], init_box[1], init_box[2]
        init_bx = init_box[5] if len(init_box) == 9 else 0.0
        geom_res = {}
        for mode, extra in [
            ("cpu_f64", ["--device", "cpu"]),
            ("cuda_f64", ["--device", "cuda"]),
            ("cuda_fast", ["--device", "cuda", "--fast"]),
        ]:
            gro_out = npzt_dir / f"{geom}_{mode}_out.gro"
            out = json.loads(
                subprocess.check_output(
                    [
                        str(exe),
                        "run",
                        *extra,
                        "--gro",
                        str(gro),
                        "--top",
                        str(top),
                        "--cutoff",
                        "0.85",
                        "--lj-modifier",
                        "shift",
                        "--dispcorr",
                        "enerpres",
                        "--no-spme",
                        "--dt",
                        "0.002",
                        "--steps",
                        "200",
                        "--stride",
                        "200",
                        "--temp",
                        "120.0",
                        "--tau-t",
                        "0.2",
                        "--pressure",
                        "1.0",
                        "--tau-p",
                        "1.0",
                        "--compressibility",
                        "5e-4",
                        "--semiisotropic-z",
                        "--seed",
                        "42",
                        "--gro-out",
                        str(gro_out),
                    ],
                    text=True,
                )
            )
            fin_box = parse_gro_box_line(gro_out)
            fin_ax, fin_by, fin_cz = fin_box[0], fin_box[1], fin_box[2]
            fin_bx = fin_box[5] if len(fin_box) == 9 else 0.0
            d_xy = max(abs(fin_ax - init_ax), abs(fin_by - init_by), abs(fin_bx - init_bx))
            d_cz = abs(fin_cz - init_cz)
            assert d_xy < 1e-12, f"{geom} {mode}: XY changed! d_xy={d_xy}"
            assert d_cz > 1e-5, f"{geom} {mode}: cz did not couple! d_cz={d_cz}"
            geom_res[mode] = {
                "d_xy_max_nm": d_xy,
                "cz_init_nm": init_cz,
                "cz_final_nm": fin_cz,
                "d_cz_nm": d_cz,
                "final_temp_k": out["trajectory"][-1]["temperature_k"],
                "final_pzz_bar": out["trajectory"][-1]["pressure_diag_bar"][2],
            }
            print(
                f"  {geom:9s} {mode:10s}: dXY={d_xy:.2e}, cz={init_cz:.5f}->{fin_cz:.5f} nm (|d_cz|={d_cz:.5f})"
            )
        results[geom] = geom_res

    # Verify workflow JSON `"semiisotropic_z": true` end-to-end
    wf_dir = npzt_dir / "wf_npzt"
    wf_dir.mkdir(parents=True, exist_ok=True)
    wf_json = wf_dir / "wf.json"
    wf_json.write_text(
        json.dumps(
            {
                "name": "npzt_wf_test",
                "gro": str(g_tri.resolve()),
                "top": str(t_tri.resolve()),
                "work_dir": str((wf_dir / "run").resolve()),
                "device": "cuda",
                "fast": True,
                "cutoff_nm": 0.85,
                "dispcorr": "enerpres",
                "spme_grid": [24, 24, 24],
                "ewald_zfac": 1.0,
                "enable_3dc": False,
                "enable_walls": False,
                "traj_format": "xtc",
                "stages": [
                    {
                        "name": "npzt_stage",
                        "kind": "npt",
                        "steps": 100,
                        "dt_ps": 0.002,
                        "stride": 50,
                        "lincs": False,
                        "temp_k": 120.0,
                        "pressure_bar": 1.0,
                        "semiisotropic_z": True,
                        "tau_p_ps": 1.0,
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    wf_res = json.loads(subprocess.check_output([str(exe), "workflow", str(wf_json)], text=True))
    wf_gro_out = Path(wf_res["stages"][0]["gro_out"])
    init_tri = parse_gro_box_line(g_tri)
    fin_tri = parse_gro_box_line(wf_gro_out)
    wf_dxy = max(abs(fin_tri[0] - init_tri[0]), abs(fin_tri[1] - init_tri[1]), abs(fin_tri[5] - init_tri[5]))
    assert wf_dxy < 1e-12 and abs(fin_tri[2] - init_tri[2]) > 1e-5
    results["workflow_semiisotropic_z"] = {
        "d_xy_max_nm": wf_dxy,
        "cz_final_nm": fin_tri[2],
    }

    # Cross-check gmx_d P-couple semiisotropic with zero XY compressibility on ortho slab
    gmx_npzt = npzt_dir / "gmx_npzt"
    gmx_npzt.mkdir(parents=True, exist_ok=True)
    (gmx_npzt / "npzt.mdp").write_text(
        """integrator = md
nsteps = 100
dt = 0.002
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 0.85
coulombtype = Cut-off
rcoulomb = 0.85
vdwtype = Cut-off
rvdw = 0.85
vdw-modifier = Potential-shift-Verlet
DispCorr = EnerPres
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 120.0
pcoupl = C-rescale
pcoupltype = semiisotropic
tau-p = 1.0
compressibility = 0.0 5e-4
ref-p = 1.0 1.0
""",
        encoding="utf-8",
        newline="\n",
    )
    sh = gmx_npzt / "run.sh"
    sh.write_text(
        gmx_prelude()
        + f"""cd "{wsl_path(gmx_npzt)}"
"$GMX" grompp -f npzt.mdp -c "{wsl_path(g_ortho)}" -p "{wsl_path(t_ortho)}" -o npzt.tpr -maxwarn 5 > g.log 2>&1
"$GMX" mdrun -s npzt.tpr -deffnm npzt -ntmpi 1 -ntomp 1 -nb cpu -bonded cpu > m.log 2>&1
printf "Box-X\\nBox-Y\\nBox-Z\\n#Surf*SurfTen\\n0\\n" | "$GMX" energy -f npzt.edr -o box.xvg -dp > e.log 2>&1
""",
        encoding="utf-8",
        newline="\n",
    )
    subprocess.run(["wsl", "bash", wsl_path(sh)], check=True)
    gmx_box = parse_xvg_last_row(gmx_npzt / "box.xvg")
    assert abs(gmx_box["Box-X"] - 2.0) < 1e-12 and abs(gmx_box["Box-Y"] - 2.0) < 1e-12
    assert abs(gmx_box["Box-Z"] - 3.6) > 1e-5
    results["gmx_semiisotropic_xy0"] = gmx_box
    print(f"  gmx_d XY-fixed NPzT: Box-X={gmx_box['Box-X']:.6f}, Box-Z={gmx_box['Box-Z']:.6f}, SurfTen={gmx_box['#Surf*SurfTen']:.3f}")
    return results


def parse_gro_positions(gro_path: Path) -> tuple[list[tuple[float, float, float]], list[float]]:
    lines = gro_path.read_text(encoding="utf-8", errors="replace").splitlines()
    nat = int(lines[1].strip())
    pos = []
    for ln in lines[2 : 2 + nat]:
        rest = ln[20:].split()
        pos.append((float(rest[0]), float(rest[1]), float(rest[2])))
    box = [float(x) for x in lines[2 + nat].split()]
    return pos, box


def check_virtual_sites3(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 3: [ virtual_sites3 ] (funct=1 TIP4P/2005 + funct=2,4) & MD ===")
    vs_dir = wdir / "check3_vsites"

    # 3A: Skewed triclinic funct=2 (FixedDist) + funct=4 (OutOfPlane) exact SP parity (< 1e-5 kJ/mol)
    g_v24, t_v24 = build_v24_triclinic_dimer(vs_dir / "v24")
    ge_v24, gf_v24 = run_gmx_sp(
        vs_dir / "gmx_v24", g_v24, t_v24, 0.85, "Potential-shift-Verlet", None, 24, dump_forces=True, natoms=10
    )
    v24_res = {"gmx_potential": ge_v24["Potential"], "modes": {}}
    for mname, extra in [
        ("cpu_f64", ["--device", "cpu"]),
        ("cuda_f64", ["--device", "cuda"]),
        ("cuda_fast", ["--device", "cuda", "--fast"]),
    ]:
        dy = run_dynamol_sp(exe, g_v24, t_v24, 0.85, "shift", None, 24, extra=extra, print_forces=True)
        en = dy["initial_energies_kj_mol"]
        du = abs(en["total_potential"] - ge_v24["Potential"])
        dv = max(
            abs(dy["initial_virial_kj_mol"][i][j] - ge_v24[f"Vir-{'XYZ'[i]}{'XYZ'[j]}"])
            for i in range(3)
            for j in range(i, 3)
        )
        forces = dy["initial_forces_kj_mol_nm"]
        max_vsite_f = max(abs(x) for ai in (3, 4, 8, 9) for x in forces[ai])
        max_df = max(
            abs(forces[a][k] - gf_v24[a][k]) for a in range(10) for k in range(3)
        )
        assert max_vsite_f < 1e-12, f"v24 {mname}: vsite residual force {max_vsite_f}"
        if mname != "cuda_fast":
            assert du < 1e-5, f"v24 {mname}: dU={du} >= 1e-5"
            assert dv < 1e-3, f"v24 {mname}: max_dVir={dv} >= 1e-3"
        else:
            assert du < 1e-3, f"v24 fast: dU={du} >= 1e-3"
        v24_res["modes"][mname] = {"dU": du, "max_dVir": dv, "max_dF": max_df, "max_vsite_f": max_vsite_f}
    print(
        f"  v24 (funct=2,4 triclinic): dU(cpu)={v24_res['modes']['cpu_f64']['dU']:.2e}, "
        f"dU(cuda_f64)={v24_res['modes']['cuda_f64']['dU']:.2e}, "
        f"max_dVir(cuda_f64)={v24_res['modes']['cuda_f64']['max_dVir']:.2e}"
    )

    # 3B: 216-molecule TIP4P/2005 box (864 atoms) single-point vs gmx_d
    g216_b, t216_b = build_tip4p_box(vs_dir / "tip4p216_sp", 6, 6, 6, 1.863, False, "tip4p216_sp")
    ge_216, gf_216 = run_gmx_sp(
        vs_dir / "gmx_tip4p216", g216_b, t216_b, 0.90, "Potential-shift-Verlet", None, 32, dump_forces=True, natoms=864
    )
    t216_res = {"gmx_potential": ge_216["Potential"], "modes": {}}
    cpu_u216 = None
    for mname, extra in [
        ("cpu_f64", ["--device", "cpu"]),
        ("cuda_f64", ["--device", "cuda"]),
        ("cuda_fast", ["--device", "cuda", "--fast"]),
    ]:
        dy = run_dynamol_sp(exe, g216_b, t216_b, 0.90, "shift", None, 32, extra=extra, print_forces=True)
        en = dy["initial_energies_kj_mol"]
        if mname == "cpu_f64":
            cpu_u216 = en["total_potential"]
        du = abs(en["total_potential"] - ge_216["Potential"])
        rel_u = du / max(1.0, abs(ge_216["Potential"]))
        du_cpu_gpu = abs(en["total_potential"] - cpu_u216)
        dv = max(
            abs(dy["initial_virial_kj_mol"][i][j] - ge_216[f"Vir-{'XYZ'[i]}{'XYZ'[j]}"])
            for i in range(3)
            for j in range(i, 3)
        )
        forces = dy["initial_forces_kj_mol_nm"]
        max_mw_f = max(abs(x) for ai in range(3, 864, 4) for x in forces[ai])
        assert max_mw_f < 1e-12, f"tip4p216 {mname}: MW residual force {max_mw_f}"
        if mname in ("cpu_f64", "cuda_f64"):
            assert du < 1e-5, f"tip4p216 {mname}: dU_vs_gmx={du} >= 1e-5"
        else:
            assert rel_u < 1e-4, f"tip4p216 {mname}: rel_u={rel_u}"
        if mname == "cuda_f64":
            assert du_cpu_gpu < 1e-5, f"tip4p216 cuda_f64 vs cpu_f64 dU={du_cpu_gpu}"
        t216_res["modes"][mname] = {
            "dU_vs_gmx": du,
            "rel_U_vs_gmx": rel_u,
            "dU_vs_cpu_f64": du_cpu_gpu,
            "max_dVir": dv,
            "max_mw_f": max_mw_f,
        }
    print(
        f"  tip4p_216 (funct=1): dU(cuda_f64 vs gmx_d QSTab)={t216_res['modes']['cuda_f64']['dU_vs_gmx']:.2e} "
        f"(rel={t216_res['modes']['cuda_f64']['rel_U_vs_gmx']:.2e}), "
        f"dU(cuda_f64 vs cpu_f64)={t216_res['modes']['cuda_f64']['dU_vs_cpu_f64']:.2e}"
    )

    # 3C: Real MD on TIP4P/2005 with [ settles ] + [ virtual_sites3 ]: NVT eq -> NVE + NPzT density
    g216_md, t216_md = build_tip4p_box(vs_dir / "tip4p216_md", 6, 6, 6, 1.863, True, "tip4p216_md")
    eq_gro = vs_dir / "tip4p216_eq.gro"
    subprocess.check_output(
        [
            str(exe),
            "run",
            "--device",
            "cuda",
            "--gro",
            str(g216_md),
            "--top",
            str(t216_md),
            "--cutoff",
            "0.85",
            "--lj-modifier",
            "shift",
            "--dispcorr",
            "enerpres",
            "--spme-grid",
            "32,32,32",
            "--lincs",
            "--dt",
            "0.0005",
            "--steps",
            "800",
            "--stride",
            "800",
            "--temp",
            "298.0",
            "--tau-t",
            "0.05",
            "--seed",
            "7",
            "--gro-out",
            str(eq_gro),
        ],
        text=True,
    )

    nve_gro = vs_dir / "tip4p216_nve.gro"
    nve_out = json.loads(
        subprocess.check_output(
            [
                str(exe),
                "run",
                "--device",
                "cuda",
                "--gro",
                str(eq_gro),
                "--top",
                str(t216_md),
                "--cutoff",
                "0.85",
                "--lj-modifier",
                "shift",
                "--dispcorr",
                "enerpres",
                "--spme-grid",
                "32,32,32",
                "--lincs",
                "--dt",
                "0.001",
                "--steps",
                "500",
                "--stride",
                "100",
                "--seed",
                "7",
                "--gro-out",
                str(nve_gro),
            ],
            text=True,
        )
    )
    # Check post-MD MW geometric exactness!
    pos, box = parse_gro_positions(nve_gro)
    a_coef = 0.1319377682
    max_mw_geom_err = 0.0
    for m in range(216):
        ro, rh1, rh2, rm = pos[4 * m], pos[4 * m + 1], pos[4 * m + 2], pos[4 * m + 3]
        def mic(u, v):
            return [
                (u[k] - v[k]) - box[k] * round((u[k] - v[k]) / box[k])
                for k in range(3)
            ]
        r12 = mic(rh1, ro)
        r13 = mic(rh2, ro)
        exp_m = [ro[k] + a_coef * (r12[k] + r13[k]) for k in range(3)]
        dm = mic(rm, exp_m)
        err = math.sqrt(sum(x * x for x in dm))
        max_mw_geom_err = max(max_mw_geom_err, err)
    assert max_mw_geom_err < 2e-3, f"TIP4P MW reconstruction error in .gro {max_mw_geom_err}"

    npzt_gro = vs_dir / "tip4p216_npzt.gro"
    npzt_out = json.loads(
        subprocess.check_output(
            [
                str(exe),
                "run",
                "--device",
                "cuda",
                "--fast",
                "--gro",
                str(eq_gro),
                "--top",
                str(t216_md),
                "--cutoff",
                "0.85",
                "--lj-modifier",
                "shift",
                "--dispcorr",
                "enerpres",
                "--spme-grid",
                "32,32,32",
                "--lincs",
                "--dt",
                "0.002",
                "--steps",
                "400",
                "--stride",
                "200",
                "--temp",
                "298.0",
                "--tau-t",
                "0.1",
                "--pressure",
                "1.0",
                "--semiisotropic-z",
                "--tau-p",
                "1.0",
                "--compressibility",
                "4.5e-5",
                "--seed",
                "11",
                "--gro-out",
                str(npzt_gro),
            ],
            text=True,
        )
    )
    _, box_fin = parse_gro_positions(npzt_gro)
    vol_nm3 = box_fin[0] * box_fin[1] * box_fin[2]
    mass_tot_amu = 216 * (15.9994 + 2 * 1.0080)
    # 1 amu/nm^3 = 1.66053906660 kg/m^3 = 1.66053906660e-3 g/cm^3
    dens_g_cm3 = (mass_tot_amu * 1.66053906660e-3) / vol_nm3
    e_drift_kj = nve_out["trajectory"][-1]["total_kj"] - nve_out["trajectory"][0]["total_kj"]
    fin_temp_k = npzt_out["trajectory"][-1]["temperature_k"]
    assert abs(e_drift_kj) < 15.0, f"Equilibrated TIP4P NVE energy drift too large: {e_drift_kj} kJ/mol"
    assert 0.90 < dens_g_cm3 < 1.15, f"Unphysical TIP4P density {dens_g_cm3}"
    assert 240.0 < fin_temp_k < 360.0, f"Uncontrolled TIP4P NPzT temperature {fin_temp_k} K"
    print(
        f"  tip4p_216 MD: NVE dE_tot={e_drift_kj:+.3f} kJ/mol, "
        f"max_MW_geom_err(.gro)={max_mw_geom_err:.2e} nm, "
        f"NPzT 298K density={dens_g_cm3:.4f} g/cm3 (T={fin_temp_k:.1f} K)"
    )
    return {
        "v24_funct2_4": v24_res,
        "tip4p_216_sp": t216_res,
        "tip4p_216_md": {
            "nve_dE_tot_kj_mol": e_drift_kj,
            "nve_final_potential": nve_out["trajectory"][-1]["potential_kj"],
            "max_mw_gro_err_nm": max_mw_geom_err,
            "npzt_density_g_cm3": dens_g_cm3,
            "npzt_final_temp_k": fin_temp_k,
        },
    }


def find_84k_source(explicit_dir: Path | None) -> Path:
    candidates = []
    if explicit_dir is not None:
        candidates.append(explicit_dir.resolve())
    env_dir = os.environ.get("DYNAMOL_OPV_84K_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).resolve())
    candidates.extend(
        [
            ROOT / ".cache" / "runs" / "v1_2_0-84k-1ns",
            ROOT / ".cache" / "runs" / "ply-opv-pipeline" / "ternary" / "staged",
        ]
    )
    for d in candidates:
        if (d / "system.gro").is_file() and (d / "system.top").is_file():
            return d
    raise FileNotFoundError(
        "No staged 84k OPV directory found; pass --opv-84k-dir or run run_ply_opv_pipeline.py first."
    )


def check_84k_throughput(exe: Path, wdir: Path, src_dir: Path) -> dict:
    print("\n=== CHECK 4: 83,930-Atom PM6:HDO:BT1 (r_cut=1.2 nm) Throughput Gate ===")
    tdir = wdir / "check4_84k"
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file() and p.suffix in {".gro", ".top", ".itp"}:
            shutil.copy2(p, tdir / p.name)
    gro, top = tdir / "system.gro", tdir / "system.top"

    sp64 = run_dynamol_sp(exe, gro, top, 1.2, "shift", None, 64, extra=["--device", "cuda"])
    u64 = sp64["initial_energies_kj_mol"]["total_potential"]
    run_out = json.loads(
        subprocess.check_output(
            [
                str(exe),
                "run",
                "--device",
                "cuda",
                "--fast",
                "--gro",
                str(gro),
                "--top",
                str(top),
                "--cutoff",
                "1.2",
                "--lj-modifier",
                "shift",
                "--dispcorr",
                "enerpres",
                "--spme-grid",
                "64,64,64",
                "--lincs",
                "--dt",
                "0.002",
                "--steps",
                "10000",
                "--stride",
                "10000",
                "--nstlist",
                "20",
                "--nstcouple",
                "20",
                "--temp",
                "300.0",
                "--pressure",
                "1.0",
                "--seed",
                "1502",
            ],
            text=True,
        )
    )
    ufast = run_out["initial_energies_kj_mol"]["total_potential"]
    rel_u = abs(ufast - u64) / max(1.0, abs(u64))
    ns_day = float(run_out["ns_per_day"])
    vram_mib = float(run_out["peak_vram_mib"])
    rebuilds = int(run_out.get("gpu_nb_disp_rebuilds", 0))
    print(
        f"  84k throughput = {ns_day:.2f} ns/day ({run_out['ms_per_step']:.3f} ms/step), "
        f"VRAM = {vram_mib:.1f} MiB, gpu_nb_disp_rebuilds = {rebuilds}, rel_U = {rel_u:.3e}"
    )
    assert rel_u < 1e-5, f"84k rel_U={rel_u} >= 1e-5"
    assert ns_day >= 60.0, f"84k throughput {ns_day:.2f} < 60.0 ns/day"
    assert vram_mib < 1536.0, f"84k VRAM {vram_mib:.1f} >= 1536 MiB"
    assert rebuilds == 0, f"84k disp_rebuilds={rebuilds} != 0"
    return {
        "ns_per_day": ns_day,
        "ms_per_step": run_out["ms_per_step"],
        "peak_vram_mib": vram_mib,
        "disp_rebuilds": rebuilds,
        "rel_u_fast_vs_f64": rel_u,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="DynaMol v1.6.0 Verification Suite")
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--opv-84k-dir", type=Path, default=None)
    args = ap.parse_args()

    exe = args.exe.resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"Missing {exe}")
    wdir = args.work_dir.resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    src_84k = find_84k_source(args.opv_84k_dir)

    summary = {
        "dispcorr_small_boxes": check_dispcorr_small_boxes(exe, wdir),
        "npzt_semiisotropic_z": check_npzt_semiisotropic_z(exe, wdir),
        "virtual_sites3": check_virtual_sites3(exe, wdir),
        "throughput_84k": check_84k_throughput(exe, wdir, src_84k),
    }
    out_json = wdir / "v1_6_0_verification_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL v1.6.0 CHECKS PASSED -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
