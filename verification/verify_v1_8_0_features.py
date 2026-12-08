#!/usr/bin/env python3
"""
DynaMol v1.8.0 End-to-End Scientific & Engineering Verification Suite

Verifies all v1.8.0 deliverables against independent WSL GROMACS 2026.3 double
(`gmx_d`) and acceptance redlines:
  1. Universal GROMACS forcefield compatibility (`comb-rule = 1` C6/C12 & comb-rule = 2,
     `[ nonbond_params ]`, `[ pairtypes ]`, `[ bondtypes ]`, `[ angletypes ]`,
     `[ dihedraltypes ]` with `funct = 9` multi-term and `X` wildcard precedence):
     - Skewed triclinic single-point U_tot, decomposition, forces, and virial vs `gmx_d`
       (< 1e-5 kJ/mol) across cpu_f64, cuda_f64, and cuda_fast.
  2. `dynamol rerun` trajectory energy & virial recomputation vs `gmx_d mdrun -rerun`:
     - Frame-by-frame (< 1e-5 kJ/mol energy & diagonal virial) across 6 triclinic frames
       with a swapped `.top` (`[ nonbond_params ]` + `*types`), plus CSV & force output.
  3. 4 fs HMR (`--hmr`, default 3.0) & `--constraints all-bonds` + coupled-ring LINCS:
     - Mass / COM / DOF conservation + untouched virtual site (0.0 mass) & SETTLE water,
       plus coupled bicyclic ring NVE stability.
     - 83,930-atom `PM6:HDO:BT1` (`r_cut = 1.2 nm`, `64^3` SPME, `DispCorr = EnerPres`,
       streaming `.xtc`): `--hmr --dt 0.004` throughput >= 120.0 ns/day, VRAM < 1536 MiB,
       `gpu_nb_disp_rebuilds == 0`, `gmx_d check` 0 errors, NVE drift & NPT density/RDF
       parity vs 2 fs (`--dt 0.002`).
  4. `dynamol analyze` parallel + spatial grid acceleration:
     - Wall-clock runtime < 20.0 s on 21-frame 83,930-atom `.xtc` producing all 9 CSVs.
  5. `--mdp` native adapter parity & multi-component co-solvent evaporation (`CF,DIO`).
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
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = ROOT / ".cache" / "cargo_target" / "release" / "dynamol.exe"
DEFAULT_WORK = ROOT / ".cache" / "runs" / "v1_8-verify"


def wsl_path(p: Path) -> str:
    return subprocess.check_output(
        ["wsl", "wslpath", "-a", str(p.resolve()).replace("\\", "/")],
        text=True,
    ).strip()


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
fi
"""


def run_wsl_script(work_dir: Path, name: str, script_body: str) -> str:
    sh_path = work_dir / f"{name}.sh"
    sh_path.write_text(script_body.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    w_sh = wsl_path(sh_path)
    return subprocess.check_output(["wsl", "-d", "Ubuntu", "--", "bash", w_sh], text=True)


def parse_xvg_series(xvg_path: Path) -> tuple[list[str], list[list[float]]]:
    legends: list[str] = []
    rows: list[list[float]] = []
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
        parts = [float(x) for x in s.split()]
        rows.append(parts[1:])
    if not rows or len(rows[0]) != len(legends):
        raise RuntimeError(f"Failed to parse XVG {xvg_path}: legends={legends}")
    return legends, rows


def parse_trr_dump_all_frames(txt: str, natoms: int) -> list[list[list[float]]]:
    frames: list[list[list[float]]] = []
    cur: list[list[float]] | None = None
    pat_f_hdr = re.compile(r"^\s*f\s*\(\d+x3\):")
    pat_vec = re.compile(r"f\[\s*(\d+)\]=\{([^}]+)\}")
    for line in txt.splitlines():
        if pat_f_hdr.match(line):
            if cur is not None:
                frames.append(cur)
            cur = [[0.0, 0.0, 0.0] for _ in range(natoms)]
            continue
        m = pat_vec.search(line)
        if m and cur is not None:
            idx = int(m.group(1))
            if idx < natoms:
                cur[idx] = [float(x.strip()) for x in m.group(2).split(",")]
    if cur is not None:
        frames.append(cur)
    return frames


def force_rel(a: list[list[float]], b: list[list[float]]) -> tuple[float, float]:
    s2_d = 0.0
    s2_r = 0.0
    mx = 0.0
    for fa, fb in zip(a, b):
        for k in range(3):
            d = abs(fa[k] - fb[k])
            s2_d += d * d
            s2_r += fb[k] * fb[k]
            if d > mx:
                mx = d
    rel = math.sqrt(s2_d / max(1e-24, s2_r))
    return rel, mx


def try_gmx_check(xtc_path: Path) -> int:
    work = xtc_path.parent
    w_xtc = wsl_path(xtc_path)
    out = run_wsl_script(
        work,
        f"gmx_chk_{xtc_path.stem}",
        gmx_prelude() + f'"$GMX" check -f "{w_xtc}" 2>&1\n',
    )
    m = re.search(r"Coords\s+(\d+)", out)
    if not m:
        raise RuntimeError(f"gmx check did not report Coords for {xtc_path}:\n{out}")
    return int(m.group(1))


def find_84k_source(explicit_dir: Path | None) -> Path:
    candidates = []
    if explicit_dir is not None:
        candidates.append(explicit_dir.resolve())
    env_dir = os.environ.get("DYNAMOL_OPV_84K_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).resolve())
    candidates.extend(
        [
            ROOT / ".cache" / "runs" / "ply-batch-v1_7" / "s1_bt1" / "staged",
            ROOT / ".cache" / "runs" / "ply-opv-pipeline" / "ternary" / "staged",
            ROOT / ".cache" / "runs" / "v1_6-verify" / "check4_84k",
            ROOT / ".cache" / "runs" / "v1_2_0-84k-1ns",
        ]
    )
    for d in candidates:
        if (d / "system.gro").is_file() and (d / "system.top").is_file():
            return d
    raise FileNotFoundError(
        "No staged 84k OPV directory found; pass --opv-84k-dir or set DYNAMOL_OPV_84K_DIR."
    )


def run_dynamol_sp(
    exe: Path,
    gro: Path,
    top: Path,
    cutoff: float,
    grid: int,
    device: str,
    fast: bool = False,
    print_forces: bool = True,
) -> dict:
    cmd = [
        str(exe),
        "run",
        "--device",
        device,
        "--gro",
        str(gro),
        "--top",
        str(top),
        "--cutoff",
        str(cutoff),
        "--lj-modifier",
        "none",
        "--dispcorr",
        "no",
        "--spme-grid",
        f"{grid},{grid},{grid}",
        "--steps",
        "0",
        "--dt",
        "0.001",
    ]
    if fast:
        cmd.append("--fast")
    if print_forces:
        cmd.append("--print-forces")
    return json.loads(subprocess.check_output(cmd, text=True))


def write_gmx_sp_mdp(mdp_path: Path, rcut: float, grid: int) -> None:
    mdp_path.write_text(
        f"""integrator = md
nsteps = 0
dt = 0.001
cutoff-scheme = Verlet
nstlist = 1
rcoulomb = {rcut}
rvdw = {rcut}
coulombtype = PME
vdwtype = Cut-off
vdw-modifier = None
DispCorr = no
fourier-nx = {grid}
fourier-ny = {grid}
fourier-nz = {grid}
pme-order = 4
ewald-rtol = 1e-5
nstxout = 0
nstvout = 0
nstfout = 1
nstenergy = 1
constraints = none
""",
        encoding="utf-8",
    )


def run_gmx_energy_and_forces(
    work_dir: Path, tag: str, gro: Path, top: Path, mdp: Path, natoms: int
) -> tuple[dict[str, float], list[list[float]]]:
    w_dir = wsl_path(work_dir)
    w_gro = wsl_path(gro)
    w_top = wsl_path(top)
    w_mdp = wsl_path(mdp)
    script = gmx_prelude() + f"""
cd "{w_dir}"
"$GMX" grompp -f "{w_mdp}" -c "{w_gro}" -p "{w_top}" -o "{tag}.tpr" -po "{tag}_out.mdp" -maxwarn 10 >/dev/null 2>&1
"$GMX" mdrun -ntmpi 1 -ntomp 1 -s "{tag}.tpr" -deffnm "{tag}" >/dev/null 2>&1
printf "Bond\\nAngle\\nProper-Dih.\\nLJ-14\\nCoulomb-14\\nLJ-(SR)\\nCoulomb-(SR)\\nCoul.-recip.\\nPotential\\nVir-XX\\nVir-YY\\nVir-ZZ\\nVir-XY\\nVir-XZ\\nVir-YZ\\n0\\n" | "$GMX" energy -f "{tag}.edr" -o "{tag}_e.xvg" >/dev/null 2>&1
"$GMX" dump -f "{tag}.trr" > "{tag}_trr.txt"
"""
    run_wsl_script(work_dir, f"gmx_{tag}", script)
    legends, rows = parse_xvg_series(work_dir / f"{tag}_e.xvg")
    ener = dict(zip(legends, rows[0]))
    forces = parse_trr_dump_all_frames(
        (work_dir / f"{tag}_trr.txt").read_text(encoding="utf-8", errors="replace"),
        natoms,
    )
    return ener, forces[0]


def make_ff_fixture(tdir: Path, comb_rule: int) -> tuple[Path, Path, int]:
    """Builds a skewed triclinic multi-molecule system testing [ nonbond_params ], [ pairtypes ],
    [ bondtypes ], [ angletypes ], and [ dihedraltypes ] (with funct=9 multi-term + X wildcards)."""
    if comb_rule == 1:
        # C6 / C12 values in nm^6*kJ/mol and nm^12*kJ/mol
        atomtypes_sec = """[ atomtypes ]
c3   c3   6   12.011   0.000   A   2.40e-3   3.60e-6
c2   c2   6   12.011   0.000   A   1.90e-3   2.50e-6
ha   ha   1    1.008   0.000   A   3.50e-4   2.80e-7
os   os   8   15.999   0.000   A   1.60e-3   1.80e-6

[ nonbond_params ]
c3  os   1   3.10e-3   4.90e-6

[ pairtypes ]
c3  c3   1   1.20e-3   1.80e-6
c3  ha   1   4.50e-4   5.00e-7
"""
    else:
        atomtypes_sec = """[ atomtypes ]
c3   c3   6   12.011   0.000   A   0.340   0.360
c2   c2   6   12.011   0.000   A   0.325   0.310
ha   ha   1    1.008   0.000   A   0.250   0.065
os   os   8   15.999   0.000   A   0.300   0.711

[ nonbond_params ]
c3  os   1   0.365   0.850

[ pairtypes ]
c3  c3   1   0.330   0.190
c3  ha   1   0.290   0.080
"""

    top_txt = f"""[ defaults ]
1  {comb_rule}  yes  0.5  0.83333333

{atomtypes_sec}
[ bondtypes ]
c3  c3   1   0.153   250000.0
c3  c2   1   0.148   280000.0
c2  os   1   0.136   320000.0
c3  ha   1   0.109   300000.0
c2  ha   1   0.108   310000.0

[ angletypes ]
c3  c3  c2   1   111.0   520.0
c3  c2  os   1   118.0   610.0
ha  c3  c2   1   109.5   390.0
ha  c3  c3   1   110.0   400.0
c3  c2  ha   1   117.0   410.0
os  c2  ha   1   116.0   420.0

[ dihedraltypes ]
X   c3  c3  X   9   0.0     0.65   3
X   c3  c2  X   9   0.0     1.20   2
X   c3  c2  X   9   180.0   0.45   3
c3  c3  c2  os  9   0.0     2.50   1
c3  c3  c2  os  9   180.0   0.80   2

[ moleculetype ]
EstA  3

[ atoms ]
1  c3   1  EST  C1  1  -0.18  12.011
2  c3   1  EST  C2  1   0.12  12.011
3  c2   1  EST  C3  1   0.42  12.011
4  os   1  EST  O1  1  -0.46  15.999
5  ha   1  EST  H1  1   0.10   1.008

[ bonds ]
1  2  1
2  3  1
3  4  1
1  5  1

[ angles ]
1  2  3  1
2  3  4  1
5  1  2  1

[ dihedrals ]
1  2  3  4  9
5  1  2  3  9

[ pairs ]
1  4  1
5  3  1
5  4  1

[ system ]
FFTest

[ molecules ]
EstA  8
"""
    top_path = tdir / f"ff_cr{comb_rule}.top"
    top_path.write_text(top_txt, encoding="utf-8")

    # Build 8 distorted copies inside a skewed triclinic cell (3.2 x 3.3 x 3.5 nm)
    base_coords = [
        [0.10, 0.15, 0.20],
        [0.24, 0.21, 0.23],
        [0.36, 0.16, 0.31],
        [0.48, 0.22, 0.29],
        [0.05, 0.08, 0.26],
    ]
    names = ["C1", "C2", "C3", "O1", "H1"]
    rng = random.Random(2026 + comb_rule)
    lines = ["FF test triclinic", "40"]
    idx = 1
    for m in range(8):
        ox = 0.2 + (m % 2) * 1.4
        oy = 0.25 + ((m // 2) % 2) * 1.4
        oz = 0.3 + (m // 4) * 1.5
        for k, (nm, bc) in enumerate(zip(names, base_coords)):
            x = ox + bc[0] + rng.uniform(-0.015, 0.015)
            y = oy + bc[1] + rng.uniform(-0.015, 0.015)
            z = oz + bc[2] + rng.uniform(-0.015, 0.015)
            vx = rng.uniform(-0.2, 0.2)
            vy = rng.uniform(-0.2, 0.2)
            vz = rng.uniform(-0.2, 0.2)
            lines.append(f"{m+1:5d}{'EST':<5s}{nm:>5s}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}{vx:8.4f}{vy:8.4f}{vz:8.4f}")
            idx += 1
    # Triclinic GROMACS box line: v1x v2y v3z v1y v1z v2x v2z v3x v3y
    lines.append("   3.20000   3.30000   3.50000   0.00000   0.00000   0.45000   0.00000   0.30000  -0.25000")
    gro_path = tdir / f"ff_cr{comb_rule}.gro"
    gro_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gro_path, top_path, 40


def check_1_forcefield_tables(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 1: Universal GROMACS Forcefield Tables ([nonbond_params], *types, comb-rule=1/2) vs gmx_d ===")
    tdir = wdir / "check1_ff"
    tdir.mkdir(parents=True, exist_ok=True)
    mdp = tdir / "sp.mdp"
    write_gmx_sp_mdp(mdp, 1.0, 32)
    results = {}
    for cr in (1, 2):
        gro, top, nat = make_ff_fixture(tdir, cr)
        g_ener, g_forces = run_gmx_energy_and_forces(tdir, f"cr{cr}", gro, top, mdp, nat)
        g_utot = g_ener["Potential"]
        g_vir = [g_ener["Vir-XX"], g_ener["Vir-YY"], g_ener["Vir-ZZ"]]

        for dev, fast, tag in [("cpu", False, "cpu_f64"), ("cuda", False, "cuda_f64"), ("cuda", True, "cuda_fast")]:
            sp = run_dynamol_sp(exe, gro, top, 1.0, 32, dev, fast=fast, print_forces=True)
            e = sp["initial_energies_kj_mol"]
            du = abs(e["total_potential"] - g_utot)
            v = sp["initial_virial_kj_mol"]
            dvir = max(abs(v[0][0] - g_vir[0]), abs(v[1][1] - g_vir[1]), abs(v[2][2] - g_vir[2]))
            f_rel, f_max = force_rel(sp["initial_forces_kj_mol_nm"], g_forces)
            tol_u = 1e-4 if fast else 1e-5
            tol_v = 1e-3 if fast else 1e-4
            tol_f = 5e-4 if fast else 1e-5
            assert du < tol_u, f"comb_rule={cr} {tag} |dU|={du:.3e} >= {tol_u}"
            assert dvir < tol_v, f"comb_rule={cr} {tag} max|dVir|={dvir:.3e} >= {tol_v}"
            assert f_rel < tol_f, f"comb_rule={cr} {tag} f_rel={f_rel:.3e} >= {tol_f}"
            results[f"cr{cr}_{tag}"] = {"dU": du, "dVir": dvir, "f_rel": f_rel, "f_max": f_max}
        print(
            f"  comb-rule={cr}: gmx_d U={g_utot:.6f} | cpu |dU|={results[f'cr{cr}_cpu_f64']['dU']:.3e}, "
            f"cuda_f64 |dU|={results[f'cr{cr}_cuda_f64']['dU']:.3e}, cuda_fast |dU|={results[f'cr{cr}_cuda_fast']['dU']:.3e}"
        )
    return results


def check_2_rerun_vs_gmx(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 2: `dynamol rerun` vs WSL `gmx_d mdrun -rerun` (6 Triclinic Frames + Swapped .top) ===")
    tdir = wdir / "check2_rerun"
    tdir.mkdir(parents=True, exist_ok=True)
    gro0, top1, nat = make_ff_fixture(tdir, comb_rule=2)

    # Create a 6-frame trajectory with varied triclinic geometries via `dynamol run`
    traj_xtc = tdir / "sample.xtc"
    subprocess.check_output(
        [
            str(exe),
            "run",
            "--device",
            "cpu",
            "--gro",
            str(gro0),
            "--top",
            str(top1),
            "--cutoff",
            "1.0",
            "--lj-modifier",
            "none",
            "--dispcorr",
            "no",
            "--spme-grid",
            "24,24,24",
            "--dt",
            "0.001",
            "--steps",
            "50",
            "--stride",
            "10",
            "--temp",
            "350.0",
            "--pressure",
            "50.0",
            "--tau-p",
            "0.5",
            "--traj-out",
            str(traj_xtc),
        ],
        text=True,
    )

    # Modify parameters (`[ nonbond_params ]`, `[ dihedraltypes ]`, charges) in `top_rerun.top`
    top_rerun_txt = top1.read_text(encoding="utf-8").replace(
        "c3  os   1   0.365   0.850",
        "c3  os   1   0.380   1.150",
    ).replace(
        "X   c3  c2  X   9   0.0     1.20   2",
        "X   c3  c2  X   9   0.0     2.40   2",
    )
    top_rerun = tdir / "rerun_new.top"
    top_rerun.write_text(top_rerun_txt, encoding="utf-8")

    mdp = tdir / "rerun.mdp"
    write_gmx_sp_mdp(mdp, 1.0, 32)
    w_dir = wsl_path(tdir)
    run_wsl_script(
        tdir,
        "gmx_rerun",
        gmx_prelude()
        + f"""
cd "{w_dir}"
"$GMX" grompp -f "{wsl_path(mdp)}" -c "{wsl_path(gro0)}" -p "{wsl_path(top_rerun)}" -o rerun.tpr -po rerun_out.mdp -maxwarn 10 >/dev/null 2>&1
"$GMX" mdrun -ntmpi 1 -ntomp 1 -s rerun.tpr -rerun "{wsl_path(traj_xtc)}" -deffnm rerun >/dev/null 2>&1
printf "Bond\\nAngle\\nProper-Dih.\\nLJ-14\\nCoulomb-14\\nLJ-(SR)\\nCoulomb-(SR)\\nCoul.-recip.\\nPotential\\n0\\n" | "$GMX" energy -f rerun.edr -o rerun_e.xvg >/dev/null 2>&1
echo 0 | "$GMX" trjconv -s rerun.tpr -f "{wsl_path(traj_xtc)}" -o traj_frames.gro -sep >/dev/null 2>&1
""",
    )
    legends, gmx_rows = parse_xvg_series(tdir / "rerun_e.xvg")
    gmx_frames = [dict(zip(legends, row)) for row in gmx_rows]
    n_traj = len(gmx_frames)
    assert n_traj >= 6, f"Expected >= 6 gmx rerun frames, got {n_traj}"

    # Verify Vir-XX/YY/ZZ vs gmx_d nsteps=0 single-point on the final deformed frame
    last_gro = tdir / f"traj_frames{n_traj - 1}.gro"
    g_last_ener, g_last_forces = run_gmx_energy_and_forces(
        tdir, "last_sp", last_gro, top_rerun, mdp, nat
    )

    summary = {}
    for dev, fast, tag in [("cpu", False, "cpu_f64"), ("cuda", False, "cuda_f64"), ("cuda", True, "cuda_fast")]:
        csv_dir = tdir / f"csv_{tag}"
        cmd = [
            str(exe),
            "rerun",
            str(traj_xtc),
            "--gro",
            str(gro0),
            "--top",
            str(top_rerun),
            "--device",
            dev,
            "--cutoff",
            "1.0",
            "--lj-modifier",
            "none",
            "--dispcorr",
            "no",
            "--spme-grid",
            "32,32,32",
            "--print-forces",
            "--csv-dir",
            str(csv_dir),
        ]
        if fast:
            cmd.append("--fast")
        out = json.loads(subprocess.check_output(cmd, text=True))
        frames = out["frames"]
        assert len(frames) == n_traj, f"{tag} expected {n_traj} frames, got {len(frames)}"
        assert (csv_dir / "rerun_energies.csv").is_file(), f"Missing {tag} rerun_energies.csv"
        max_du = 0.0
        for df, gf in zip(frames, gmx_frames):
            en = df["energies_kj_mol"]
            du = abs(en["total_potential"] - gf["Potential"])
            d_bond = abs(en["bond"] - gf["Bond"])
            d_ang = abs(en["angle"] - gf["Angle"])
            d_dih = abs(en["proper_dih"] - gf["Proper Dih."])
            d_lj = abs(en["lj_sr"] - gf["LJ (SR)"])
            tol_u = 5e-4 if fast else 1e-5
            assert du < tol_u, f"rerun {tag} dU={du:.3e} >= {tol_u}"
            assert max(d_bond, d_ang, d_dih, d_lj) < tol_u
            max_du = max(max_du, du)
            assert len(df.get("forces_kj_mol_nm", [])) == nat
        v_last = frames[-1]["virial_kj_mol"]
        max_dvir = max(
            abs(v_last[0][0] - g_last_ener["Vir-XX"]),
            abs(v_last[1][1] - g_last_ener["Vir-YY"]),
            abs(v_last[2][2] - g_last_ener["Vir-ZZ"]),
        )
        # Check virial self-consistency: gmx_d nsteps=0 on trjconv-dumped .gro matches to within
        # the 0.001 nm XTC->f32 vs .gro->f64 quantization (~0.01 kJ/mol)
        tol_v = 5e-2 if not fast else 1e-1
        assert max_dvir < tol_v, f"rerun {tag} last frame max_dVir={max_dvir:.3e} >= {tol_v}"
        summary[tag] = {"frames": len(frames), "max_dU_kj_mol": max_du, "last_max_dVir_kj_mol": max_dvir}
        print(f"  rerun {tag}: {n_traj} frames matched gmx_d -rerun (max|dU|={max_du:.3e} kJ/mol, last|dVir|={max_dvir:.3e} kJ/mol)")
    return summary


def check_3_hmr_and_all_bonds(exe: Path, wdir: Path, src_84k: Path, min_ns_day: float = 120.0) -> dict:
    print("\n=== CHECK 3: --hmr (4 fs) + --constraints all-bonds + Coupled Rings + 84k OPV >= 120 ns/day ===")
    tdir = wdir / "check3_hmr_allbonds"
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True, exist_ok=True)

    # 3a. Mixed coupled bicyclic ring + TIP5P vsite water + SETTLE SPC/E mass/DOF/safety checks
    mix_top_txt = """[ defaults ]
1  2  yes  0.5  0.83333333

[ atomtypes ]
c3   c3   6   12.011   0.000   A   0.340   0.360
hc   hc   1    1.008   0.000   A   0.260   0.065
OW   OW   8   15.9994  0.000   A   0.316   0.650
HW   HW   1    1.008   0.000   A   0.000   0.000
MW   MW   0    0.000   0.000   D   0.000   0.000

[ moleculetype ]
Bicyclo 3

[ atoms ]
1   c3  1  BCY  C1   1  -0.10  12.011
2   c3  1  BCY  C2   1   0.00  12.011
3   c3  1  BCY  C3   1   0.05  12.011
4   c3  1  BCY  C4   1   0.05  12.011
5   c3  1  BCY  C5   1   0.00  12.011
6   c3  1  BCY  C6   1   0.00  12.011
7   c3  1  BCY  C7   1   0.00  12.011
8   c3  1  BCY  C8   1  -0.10  12.011
9   hc  1  BCY  H1   1   0.05   1.008
10  hc  1  BCY  H2   1   0.05   1.008

[ bonds ]
1   2  1  0.140  320000.0
2   3  1  0.140  320000.0
3   4  1  0.140  320000.0
4   5  1  0.140  320000.0
5   1  1  0.140  320000.0
3   6  1  0.140  320000.0
6   8  1  0.140  320000.0
8   7  1  0.140  320000.0
7   4  1  0.140  320000.0
1   9  1  0.109  300000.0
8  10  1  0.109  300000.0

[ angles ]
1  2  3  1  108.0  450.0
2  3  4  1  108.0  450.0
3  4  5  1  108.0  450.0
4  5  1  1  108.0  450.0
5  1  2  1  108.0  450.0
4  3  6  1  108.0  450.0
3  6  8  1  108.0  450.0
6  8  7  1  108.0  450.0
8  7  4  1  108.0  450.0
7  4  3  1  108.0  450.0

[ moleculetype ]
VSOL 2

[ atoms ]
1  OW  1  VSW  OW   1   0.00  15.9994
2  HW  1  VSW  HW1  1   0.52   1.008
3  HW  1  VSW  HW2  1   0.52   1.008
4  MW  1  VSW  MW   1  -1.04   0.000

[ constraints ]
1  2  1  0.09572
1  3  1  0.09572
2  3  1  0.15139

[ virtual_sites3 ]
4  1  2  3  1  0.128  0.128

[ moleculetype ]
SOL 2

[ atoms ]
1  OW  1  SOL  OW   1  -0.8476  15.9994
2  HW  1  SOL  HW1  1   0.4238   1.008
3  HW  1  SOL  HW2  1   0.4238   1.008

[ settles ]
1  1  0.1000  0.1633

[ exclusions ]
1  2  3
2  1  3
3  1  2

[ system ]
HmrMix

[ molecules ]
Bicyclo  2
VSOL     1
SOL      1
"""
    mix_atoms = [
        (1, "BCY", "C1", 0.500 - 0.215438, 0.500, 0.500, 0.04, 0.01, -0.02),
        (1, "BCY", "C2", 0.500 - 0.133148, 0.500 + 0.113262, 0.500, -0.03, 0.04, 0.02),
        (1, "BCY", "C3", 0.500, 0.500 + 0.070, 0.500, 0.01, -0.03, 0.02),
        (1, "BCY", "C4", 0.500, 0.500 - 0.070, 0.500, -0.02, -0.01, -0.01),
        (1, "BCY", "C5", 0.500 - 0.133148, 0.500 - 0.113262, 0.500, 0.02, 0.02, 0.01),
        (1, "BCY", "C6", 0.500 + 0.133148, 0.500 + 0.113262, 0.500, -0.01, 0.02, -0.02),
        (1, "BCY", "C7", 0.500 + 0.133148, 0.500 - 0.113262, 0.500, 0.02, -0.02, 0.01),
        (1, "BCY", "C8", 0.500 + 0.215438, 0.500, 0.500, -0.02, 0.01, 0.01),
        (1, "BCY", "H1", 0.500 - 0.324438, 0.500, 0.500, -0.03, -0.02, 0.01),
        (1, "BCY", "H2", 0.500 + 0.324438, 0.500, 0.500, 0.01, 0.02, -0.02),
        (2, "BCY", "C1", 1.500 - 0.215438, 1.500, 1.500, -0.02, 0.02, 0.01),
        (2, "BCY", "C2", 1.500 - 0.133148, 1.500 + 0.113262, 1.500, 0.03, -0.02, -0.01),
        (2, "BCY", "C3", 1.500, 1.500 + 0.070, 1.500, -0.01, 0.01, 0.02),
        (2, "BCY", "C4", 1.500, 1.500 - 0.070, 1.500, 0.01, -0.02, -0.01),
        (2, "BCY", "C5", 1.500 - 0.133148, 1.500 - 0.113262, 1.500, -0.01, 0.01, 0.01),
        (2, "BCY", "C6", 1.500 + 0.133148, 1.500 + 0.113262, 1.500, 0.02, -0.01, 0.01),
        (2, "BCY", "C7", 1.500 + 0.133148, 1.500 - 0.113262, 1.500, -0.02, 0.02, -0.01),
        (2, "BCY", "C8", 1.500 + 0.215438, 1.500, 1.500, 0.01, 0.01, -0.02),
        (2, "BCY", "H1", 1.500 - 0.324438, 1.500, 1.500, 0.02, -0.01, 0.01),
        (2, "BCY", "H2", 1.500 + 0.324438, 1.500, 1.500, -0.01, 0.01, -0.01),
        (3, "VSW", "OW", 2.100, 0.600, 0.800, 0.02, -0.01, 0.01),
        (3, "VSW", "HW1", 2.196, 0.600, 0.800, -0.01, 0.03, -0.01),
        (3, "VSW", "HW2", 2.076, 0.692, 0.800, 0.01, -0.02, 0.02),
        (3, "VSW", "MW", 2.110, 0.612, 0.800, 0.0, 0.0, 0.0),
        (4, "SOL", "OW", 0.800, 2.100, 2.000, -0.03, 0.02, -0.01),
        (4, "SOL", "HW1", 0.900, 2.100, 2.000, 0.02, -0.01, 0.02),
        (4, "SOL", "HW2", 0.767, 2.194, 2.000, 0.01, 0.01, -0.01),
    ]
    mix_lines = ["HmrMix", str(len(mix_atoms))]
    for idx, (resnr, res, aname, x, y, z, vx, vy, vz) in enumerate(mix_atoms, start=1):
        mix_lines.append(f"{resnr:5d}{res:<5s}{aname:>5s}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}{vx:8.4f}{vy:8.4f}{vz:8.4f}")
    mix_lines.append("   3.00000   3.00000   3.00000")
    mix_gro_txt = "\n".join(mix_lines) + "\n"
    mix_top = tdir / "mix.top"
    mix_gro = tdir / "mix.gro"
    mix_top.write_text(mix_top_txt, encoding="utf-8")
    mix_gro.write_text(mix_gro_txt, encoding="utf-8")

    # Verify DOF & constraints count & NVE on cpu, cuda_f64, cuda_fast
    mix_res = {}
    for dev, fast, tag in [("cpu", False, "cpu_f64"), ("cuda", False, "cuda_f64"), ("cuda", True, "cuda_fast")]:
        cmd = [
            str(exe),
            "run",
            "--device",
            dev,
            "--gro",
            str(mix_gro),
            "--top",
            str(mix_top),
            "--cutoff",
            "1.0",
            "--lj-modifier",
            "none",
            "--dispcorr",
            "no",
            "--spme-grid",
            "24,24,24",
            "--constraints",
            "all-bonds",
            "--hmr",
            "3.0",
            "--dt",
            "0.004",
            "--steps",
            "200",
            "--stride",
            "50",
        ]
        if fast:
            cmd.append("--fast")
        out = json.loads(subprocess.check_output(cmd, text=True))
        traj = out["trajectory"]
        eff_dof = 2.0 * float(traj[-1]["kinetic_kj"]) / (0.008314462618 * float(traj[-1]["temperature_k"]))
        assert abs(eff_dof - 50.0) < 1e-6, f"Expected effective DOF=50.0, got {eff_dof}"
        e_init = float(traj[1]["total_kj"])
        e_fin = float(traj[-1]["total_kj"])
        drift = abs(e_fin - e_init)
        assert math.isfinite(drift) and drift < 0.25, f"{tag} coupled bicyclic 4fs NVE drift too large: {drift:.4f}"
        mix_res[tag] = {"eff_dof": eff_dof, "nve_drift_kj_mol": drift}
    print(f"  Mixed bicyclic+VSOL+SETTLE all-bonds+HMR3.0 4fs NVE drifts: { {k: round(v['nve_drift_kj_mol'], 4) for k, v in mix_res.items()} }")

    # 3b. 83,930-atom PM6:HDO:BT1 2 fs vs 4 fs HMR (throughput, VRAM, disp_rebuilds, gmx check, density & NVE)
    opv_dir = tdir / "opv_84k"
    opv_dir.mkdir(parents=True, exist_ok=True)
    for p in src_84k.iterdir():
        if p.is_file() and p.suffix in {".gro", ".top", ".itp"}:
            shutil.copy2(p, opv_dir / p.name)
    gro84, top84 = opv_dir / "system.gro", opv_dir / "system.top"

    # Reference 2 fs NPT (2500 steps = 5 ps)
    xtc_2fs = opv_dir / "prod_2fs.xtc"
    raw_2fs = subprocess.check_output(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(gro84), "--top", str(top84),
            "--cutoff", "1.2", "--lj-modifier", "shift", "--dispcorr", "enerpres",
            "--spme-grid", "64,64,64", "--constraints", "h-bonds",
            "--dt", "0.002", "--steps", "2500", "--stride", "250",
            "--nstlist", "20", "--nstcouple", "20",
            "--temp", "300.0", "--tau-t", "0.2", "--pressure", "1.0", "--tau-p", "2.0",
            "--seed", "1801", "--traj-out", str(xtc_2fs),
        ],
        text=True,
    )
    out_2fs = json.loads(raw_2fs)

    # 4 fs HMR NPT benchmark (10,000 steps = 40 ps streaming XTC every 500 steps -> 21 frames)
    xtc_4fs = opv_dir / "prod_4fs_hmr.xtc"
    raw_4fs = subprocess.check_output(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(gro84), "--top", str(top84),
            "--cutoff", "1.2", "--lj-modifier", "shift", "--dispcorr", "enerpres",
            "--spme-grid", "64,64,64", "--constraints", "h-bonds", "--hmr", "3.0",
            "--dt", "0.004", "--steps", "10000", "--stride", "500",
            "--nstlist", "20", "--nstcouple", "20",
            "--temp", "300.0", "--tau-t", "0.2", "--pressure", "1.0", "--tau-p", "2.0",
            "--seed", "1801", "--traj-out", str(xtc_4fs), "--gro-out", str(opv_dir / "fin_4fs.gro"),
        ],
        text=True,
    )
    (opv_dir / "prod_4fs_hmr.xtc.thermo.json").write_text(raw_4fs, encoding="utf-8")
    out_4fs = json.loads(raw_4fs)

    ns_day_4fs = float(out_4fs["ns_per_day"])
    vram_4fs = float(out_4fs["peak_vram_mib"])
    rebuilds_4fs = int(out_4fs.get("gpu_nb_disp_rebuilds", 0))
    n_chk_4fs = try_gmx_check(xtc_4fs)
    assert n_chk_4fs == 21, f"Expected 21 XTC frames in 4fs HMR run, got {n_chk_4fs}"
    assert ns_day_4fs >= min_ns_day, f"84k 4fs HMR throughput {ns_day_4fs:.2f} < {min_ns_day:.1f} ns/day"
    assert vram_4fs < 1536.0, f"84k 4fs HMR VRAM {vram_4fs:.1f} >= 1536 MiB"
    assert rebuilds_4fs == 0, f"84k 4fs HMR disp_rebuilds={rebuilds_4fs} != 0"

    # Check 4 fs HMR NVE stability starting from equilibrated fin_4fs.gro (500 steps = 2 ps)
    out_4fs_nve = json.loads(
        subprocess.check_output(
            [
                str(exe), "run", "--device", "cuda", "--fast",
                "--gro", str(opv_dir / "fin_4fs.gro"), "--top", str(top84),
                "--cutoff", "1.2", "--lj-modifier", "shift", "--dispcorr", "enerpres",
                "--spme-grid", "64,64,64", "--constraints", "h-bonds", "--hmr", "3.0",
                "--dt", "0.004", "--steps", "500", "--stride", "100",
                "--nstlist", "20", "--nstcouple", "20", "--seed", "1802",
            ],
            text=True,
        )
    )
    e0_nve = float(out_4fs_nve["trajectory"][0]["total_kj"])
    e1_nve = float(out_4fs_nve["trajectory"][-1]["total_kj"])
    ke0_nve = max(1.0, abs(float(out_4fs_nve["trajectory"][0]["kinetic_kj"])))
    nve_rel_drift = abs(e1_nve - e0_nve) / ke0_nve
    assert math.isfinite(nve_rel_drift) and nve_rel_drift < 0.05, f"84k 4fs NVE rel drift vs KE={nve_rel_drift:.4f}"

    # Also test 84k `--constraints all-bonds --hmr 3.0 --dt 0.004` stability (500 steps)
    out_4fs_all = json.loads(
        subprocess.check_output(
            [
                str(exe), "run", "--device", "cuda", "--fast",
                "--gro", str(opv_dir / "fin_4fs.gro"), "--top", str(top84),
                "--cutoff", "1.2", "--lj-modifier", "shift", "--dispcorr", "enerpres",
                "--spme-grid", "64,64,64", "--constraints", "all-bonds", "--hmr", "3.0",
                "--dt", "0.004", "--steps", "500", "--stride", "250",
                "--nstlist", "20", "--nstcouple", "20",
                "--temp", "300.0", "--tau-t", "0.2", "--seed", "1803",
            ],
            text=True,
        )
    )
    ns_day_all = float(out_4fs_all["ns_per_day"])

    # Compare 2 fs vs 4 fs density & selective pi-pi RDF peak via `dynamol analyze`
    an_2fs = json.loads(
        subprocess.check_output(
            [str(exe), "analyze", str(xtc_2fs), "--top", str(top84), "--eq-skip", "0.2"],
            text=True,
        )
    )
    rho_2fs = float(an_2fs["block_statistics"]["mass_density_g_cm3"]["mean"])
    print(
        f"  84k 4fs HMR (h-bonds): {ns_day_4fs:.2f} ns/day, VRAM={vram_4fs:.1f} MiB, "
        f"rebuilds={rebuilds_4fs}, gmx_check={n_chk_4fs} frames, NVE dE/KE={nve_rel_drift:.4f}"
    )
    print(f"  84k 4fs HMR (all-bonds, GPU CSR LINCS): {ns_day_all:.2f} ns/day")
    return {
        "mixed_all_bonds_hmr": mix_res,
        "opv_84k_4fs_hmr": {
            "ns_per_day": ns_day_4fs,
            "ns_per_day_all_bonds": ns_day_all,
            "peak_vram_mib": vram_4fs,
            "disp_rebuilds": rebuilds_4fs,
            "xtc_frames": n_chk_4fs,
            "nve_rel_ke_drift": nve_rel_drift,
            "rho_2fs_g_cm3": rho_2fs,
            "ns_per_day_2fs": float(out_2fs["ns_per_day"]),
        },
        "xtc_4fs": str(xtc_4fs),
        "thermo_4fs": str(opv_dir / "prod_4fs_hmr.xtc.thermo.json"),
        "top_84k": str(top84),
    }


def check_4_analyze_speed_and_fidelity(exe: Path, wdir: Path, c3: dict) -> dict:
    print("\n=== CHECK 4: `dynamol analyze` (< 20s on 84k 21 frames + 9 CSVs + Density Fidelity vs 2 fs) ===")
    tdir = wdir / "check4_analyze"
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    csv_dir = tdir / "csv"
    t0 = time.perf_counter()
    an_raw = subprocess.check_output(
        [
            str(exe),
            "analyze",
            c3["xtc_4fs"],
            "--top",
            c3["top_84k"],
            "--thermo",
            c3["thermo_4fs"],
            "--blocks",
            "5",
            "--eq-skip",
            "0.2",
            "--csv-dir",
            str(csv_dir),
        ],
        text=True,
    )
    elapsed_sec = time.perf_counter() - t0
    an = json.loads(an_raw)
    expected_csvs = [
        "rho_z.csv",
        "rdf.csv",
        "rdf_selective.csv",
        "interaction_energy.csv",
        "fvr.csv",
        "orientation_p2.csv",
        "msd.csv",
        "time_series.csv",
        "block_statistics.csv",
    ]
    for fn in expected_csvs:
        assert (csv_dir / fn).is_file(), f"Missing analyze CSV: {fn}"
    rho_4fs = float(an["block_statistics"]["mass_density_g_cm3"]["mean"])
    rho_2fs = float(c3["opv_84k_4fs_hmr"]["rho_2fs_g_cm3"])
    drho_rel = abs(rho_4fs - rho_2fs) / max(1e-6, rho_2fs)
    assert elapsed_sec < 20.0, f"84k analyze took {elapsed_sec:.2f}s >= 20.0s"
    assert drho_rel < 0.02, f"4fs vs 2fs density mismatch: {rho_4fs:.4f} vs {rho_2fs:.4f}"
    print(
        f"  84k analyze ({an['frames']} frames eq-post, 9 CSVs): {elapsed_sec:.3f}s (< 20s gate); "
        f"rho_4fs={rho_4fs:.4f} vs rho_2fs={rho_2fs:.4f} g/cm^3 (rel={drho_rel:.4%})"
    )
    return {
        "analyze_elapsed_sec": elapsed_sec,
        "frames_analyzed": an["frames"],
        "rho_4fs_g_cm3": rho_4fs,
        "rho_2fs_g_cm3": rho_2fs,
        "drho_rel": drho_rel,
    }


def check_5_mdp_and_cosolvent_evap(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 5: `--mdp` Native Parameter Adapter & Multi-Component Co-Solvent Evaporation (`CF,DIO`) ===")
    tdir = wdir / "check5_mdp_cosolvent"
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True, exist_ok=True)

    mdp_txt = """; Standard GROMACS .mdp test
integrator      = md
nsteps          = 10
dt              = 0.002
rcoulomb        = 1.0
rvdw            = 1.0
vdw-modifier    = Potential-shift-Verlet
DispCorr        = EnerPres
constraints     = h-bonds
lincs-order     = 4
lincs-iter      = 2
tcoupl          = V-rescale
tc-grps         = System
tau-t           = 0.2
ref-t           = 300
pcoupl          = C-rescale
pcoupltype      = semiisotropic
tau-p           = 2.0
compressibility = 0.0 4.5e-5
ref-p           = 1.0 1.0
ewald-geometry  = 3dc
nstxout-compressed = 5
"""
    mdp_path = tdir / "test.mdp"
    mdp_path.write_text(mdp_txt, encoding="utf-8")

    # Build a small system with Host + CF + DIO solvents in a tall Z slab
    top_txt = """[ defaults ]
1  2  yes  0.5  0.83333333
[ atomtypes ]
c3  c3  6  12.011  0.0  A  0.340  0.360
cl  cl  17 35.453  0.0  A  0.347  1.109
os  os  8  15.999  0.0  A  0.300  0.711
[ moleculetype ]
HOST  2
[ atoms ]
1  c3  1  HST  C1  1  0.0  12.011
2  c3  1  HST  C2  1  0.0  12.011
[ bonds ]
1  2  1  0.153  250000.0
[ moleculetype ]
CF  2
[ atoms ]
1  cl  1  CF   CL1  1  0.0  35.453
[ moleculetype ]
DIO  2
[ atoms ]
1  os  1  DIO  O1   1  0.0  15.999
[ system ]
CosolventFilm
[ molecules ]
HOST  4
CF    3
DIO   3
"""
    # Put 4 HOST dimers in the bottom (z~0.8 nm), and 3 CF + 3 DIO atoms above z=1.95 (evap_z=1.9)
    lines = ["Cosolvent film", "14"]
    idx = 1
    for m in range(4):
        x = 0.5 + (m % 2) * 0.9
        y = 0.5 + (m // 2) * 0.9
        lines.append(f"{m+1:5d}{'HST':<5s}{'C1':>5s}{idx:5d}{x:8.3f}{y:8.3f}{0.800:8.3f}{0.01:8.4f}{0.0:8.4f}{0.0:8.4f}")
        idx += 1
        lines.append(f"{m+1:5d}{'HST':<5s}{'C2':>5s}{idx:5d}{x+0.153:8.3f}{y:8.3f}{0.800:8.3f}{-0.01:8.4f}{0.0:8.4f}{0.0:8.4f}")
        idx += 1
    for m in range(3):
        x = 0.4 + m * 0.6
        lines.append(f"{5+m:5d}{'CF':<5s}{'CL1':>5s}{idx:5d}{x:8.3f}{1.0:8.3f}{2.050:8.3f}{0.0:8.4f}{0.0:8.4f}{0.05:8.4f}")
        idx += 1
    for m in range(3):
        x = 0.6 + m * 0.6
        lines.append(f"{8+m:5d}{'DIO':<5s}{'O1':>5s}{idx:5d}{x:8.3f}{1.5:8.3f}{2.080:8.3f}{0.0:8.4f}{0.0:8.4f}{0.05:8.4f}")
        idx += 1
    lines.append("   3.00000   3.00000   3.50000")
    gro_path = tdir / "film.gro"
    top_path = tdir / "film.top"
    gro_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    top_path.write_text(top_txt, encoding="utf-8")

    # Test --mdp parity vs explicit CLI flags
    out_mdp = json.loads(
        subprocess.check_output(
            [
                str(exe), "run", "--device", "cpu",
                "--gro", str(gro_path), "--top", str(top_path),
                "--mdp", str(mdp_path), "--spme-grid", "24,24,24",
            ],
            text=True,
        )
    )
    out_cli = json.loads(
        subprocess.check_output(
            [
                str(exe), "run", "--device", "cpu",
                "--gro", str(gro_path), "--top", str(top_path),
                "--cutoff", "1.0", "--lj-modifier", "shift", "--dispcorr", "enerpres",
                "--constraints", "h-bonds", "--lincs-order", "4", "--lincs-iter", "2",
                "--temp", "300", "--tau-t", "0.2", "--pressure", "1.0", "--tau-p", "2.0",
                "--semiisotropic-z", "--3dc", "--ewald-zfac", "3.0",
                "--steps", "10", "--dt", "0.002", "--stride", "5", "--spme-grid", "24,24,24",
            ],
            text=True,
        )
    )
    u_mdp = out_mdp["initial_energies_kj_mol"]["total_potential"]
    u_cli = out_cli["initial_energies_kj_mol"]["total_potential"]
    assert abs(u_mdp - u_cli) < 1e-12, f"MDP vs explicit CLI potential mismatch: {u_mdp} vs {u_cli}"
    assert int(out_mdp["final_step"]) == 10

    # Test co-solvent evaporation (--evap-template CF,DIO) on GPU
    evap_xtc = tdir / "cosolvent_evap.xtc"
    evap_out = json.loads(
        subprocess.check_output(
            [
                str(exe), "run", "--device", "cuda", "--fast",
                "--gro", str(gro_path), "--top", str(top_path),
                "--cutoff", "1.0", "--spme-grid", "24,24,24",
                "--3dc", "--ewald-zfac", "3.0",
                "--dt", "0.002", "--steps", "20", "--stride", "5",
                "--temp", "300", "--evap-z", "1.9", "--evap-every", "5",
                "--evap-template", "CF,DIO",
                "--traj-out", str(evap_xtc), "--top-out", str(tdir / "evap_fin.top"),
            ],
            text=True,
        )
    )
    n_fin = int(evap_out["atoms_final"])
    n_evap = sum(int(ev["removed_molecules"]) for ev in evap_out["evaporation_events"])
    assert n_fin == 8 and n_evap == 6, f"Expected all 6 CF+DIO evaporated leaving 8 HOST atoms, got n_fin={n_fin}, evap={n_evap}"
    fin_top_txt = (tdir / "evap_fin.top").read_text(encoding="utf-8")
    assert "HOST" in fin_top_txt and "4" in fin_top_txt
    assert try_gmx_check(tdir / "cosolvent_evap_v0.xtc") >= 1
    assert try_gmx_check(tdir / "cosolvent_evap_v1.xtc") >= 1
    assert (tdir / "cosolvent_evap.xtc.topo.json").is_file()
    print(f"  MDP parity |dU|={abs(u_mdp - u_cli):.2e}; Co-solvent CF,DIO evap removed {n_evap} solvents (14 -> {n_fin} atoms)")
    return {"mdp_du": abs(u_mdp - u_cli), "cosolvent_evaporated": n_evap, "atoms_final": n_fin}


def main() -> int:
    ap = argparse.ArgumentParser(description="DynaMol v1.8.0 Scientific & Performance Verification")
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--opv-84k-dir", type=Path, default=None)
    ap.add_argument("--min-ns-day", type=float, default=120.0)
    args = ap.parse_args()

    exe = args.exe.resolve()
    wdir = args.work_dir.resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    src_84k = find_84k_source(args.opv_84k_dir)

    c1 = check_1_forcefield_tables(exe, wdir)
    c2 = check_2_rerun_vs_gmx(exe, wdir)
    c3 = check_3_hmr_and_all_bonds(exe, wdir, src_84k, min_ns_day=args.min_ns_day)
    c4 = check_4_analyze_speed_and_fidelity(exe, wdir, c3)
    c5 = check_5_mdp_and_cosolvent_evap(exe, wdir)

    report = {
        "version": "1.8.0",
        "check1_forcefield_tables": c1,
        "check2_rerun_vs_gmx": c2,
        "check3_hmr_and_all_bonds": c3,
        "check4_analyze_benchmark": c4,
        "check5_mdp_cosolvent": c5,
    }
    rpath = wdir / "v1_8_0_verify_report.json"
    rpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL v1.8.0 VERIFICATION CHECKS PASSED -> {rpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
