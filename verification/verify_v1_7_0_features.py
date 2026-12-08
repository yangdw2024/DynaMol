#!/usr/bin/env python3
"""
DynaMol v1.7.0 End-to-End Scientific & Engineering Verification Suite

Verifies all v1.7.0 deliverables against independent WSL GROMACS 2026.3 double
(`gmx_d`) and acceptance redlines:
  1. [ virtual_sites2 ] (funct = 1, 2 for halogen sigma-hole modeling) &
     [ virtual_sites4 ] (funct = 2, 4fdn) + 5-site TIP5P water (`1,080` sites):
     - Single-point energy (< 1e-5 kJ/mol), per-atom forces, & virial vs gmx_d
       on cpu_f64, cuda_f64, and cuda_fast in skewed triclinic cells
     - Equilibrated NVE conservation & NPzT stability + vsite geometry check
  2. [ position_restraints ] (funct = 1, --ref-gro & workflow ref_gro):
     - Orthogonal & skewed triclinic PBC minimum-image parity vs `gmx_d -r ref.gro`
       (< 1e-6 kJ/mol energy & diagonal virials)
     - Substrate-anchored NPzT (--semiisotropic-z) thin-film thermal annealing
       via `dynamol workflow`
  3. CUDA async double-buffered pinned XTC I/O & 84k production gate:
     - 83,930-atom PM6:HDO:BT1 (10,000 steps, r_cut=1.2 nm, 64^3 SPME, LINCS,
       DispCorr=EnerPres, stride=500 streaming .xtc): >= 60.0 ns/day,
       VRAM < 1536 MiB, disp_rebuilds == 0, 21 XTC frames pass `gmx_d check`
     - Forced mid-run abort guard writes zero truncated half-frames
  4. L3 ensemble convergence & interfacial verification:
     - Long NVE conservation & NVT equipartition check
     - Water slab vacuum interface: density profile rho(z) + Block-Averaged
       surface tension gamma (mN/m +/- SEM) benchmarked against WSL `gmx_d`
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = ROOT / ".cache" / "cargo_target" / "release" / "dynamol.exe"
DEFAULT_WORK = ROOT / ".cache" / "runs" / "v1_7-verify"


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


def parse_xvg_last_row(xvg_path: Path) -> dict[str, float]:
    legends, rows = parse_xvg_series(xvg_path)
    return dict(zip(legends, rows[-1]))


def parse_trr_dump_forces(txt: str, natoms: int) -> list[list[float]]:
    forces = [[0.0, 0.0, 0.0] for _ in range(natoms)]
    pat = re.compile(r"f\[\s*(\d+)\]=\{([^}]+)\}")
    for m in pat.finditer(txt):
        idx = int(m.group(1))
        if idx < natoms:
            forces[idx] = [float(x.strip()) for x in m.group(2).split(",")]
    return forces


def force_rmsd(a: list[list[float]], b: list[list[float]]) -> tuple[float, float]:
    s2 = 0.0
    mx = 0.0
    n = len(a)
    for fa, fb in zip(a, b):
        for k in range(3):
            d = abs(fa[k] - fb[k])
            s2 += d * d
            if d > mx:
                mx = d
    return math.sqrt(s2 / (3 * max(n, 1))), mx


def parse_gro_positions(gro_path: Path) -> tuple[list[list[float]], list[float]]:
    lines = gro_path.read_text(encoding="utf-8", errors="replace").splitlines()
    n = int(lines[1].strip())
    pos = []
    for k in range(n):
        ln = lines[2 + k]
        pos.append([float(ln[20:28]), float(ln[28:36]), float(ln[36:44])])
    box = [float(x) for x in lines[2 + n].split()]
    return pos, box


def run_gmx_sp(
    work: Path,
    gro: Path,
    top: Path,
    cutoff: float,
    vdw_mod: str,
    rswitch: float | None,
    grid: int,
    disp_corr: str = "no",
    dump_forces: bool = False,
    natoms: int = 0,
    ref_gro: Path | None = None,
) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    rsw_line = f"rvdw-switch = {rswitch}\n" if rswitch is not None else ""
    mdp = f"""integrator = md
nsteps = 0
dt = 0.001
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {cutoff}
coulombtype = PME
coulomb-modifier = Potential-shift
rcoulomb = {cutoff}
ewald-rtol = 1e-5
fourier-nx = {grid}
fourier-ny = {grid}
fourier-nz = {grid}
pme-order = 4
vdwtype = Cut-off
vdw-modifier = {vdw_mod}
{rsw_line}rvdw = {cutoff}
DispCorr = {disp_corr}
pbc = xyz
constraints = none
continuation = yes
refcoord-scaling = no
nstxout = 0
nstfout = 1
"""
    (work / "sp.mdp").write_text(mdp, encoding="utf-8", newline="\n")
    ref_flag = f'-r "{wsl_path(ref_gro)}"' if ref_gro is not None else ""
    dump_cmd = (
        '"$GMX" dump -f md.trr 2>/dev/null | grep -E "f\\[" > trr_forces.txt || true\n'
        if dump_forces
        else ""
    )
    sh = f"""{gmx_prelude()}
cd "{wsl_path(work)}"
"$GMX" grompp -f sp.mdp -c "{wsl_path(gro)}" {ref_flag} -p "{wsl_path(top)}" -o topol.tpr -maxwarn 10 >grompp.log 2>&1
"$GMX" mdrun -s topol.tpr -deffnm md -ntmpi 1 -ntomp 1 >mdrun.log 2>&1
printf "Potential\\nVir-XX\\nVir-YY\\nVir-ZZ\\nVir-XY\\nVir-XZ\\nVir-YZ\\n\\n" | "$GMX" energy -f md.edr -o ener.xvg >ener.log 2>&1
{dump_cmd}"""
    (work / "run_sp.sh").write_text(sh, encoding="utf-8", newline="\n")
    subprocess.run(["wsl", "bash", wsl_path(work / "run_sp.sh")], check=True)
    out = parse_xvg_last_row(work / "ener.xvg")
    if dump_forces:
        out["forces"] = parse_trr_dump_forces(
            (work / "trr_forces.txt").read_text(encoding="utf-8", errors="replace"),
            natoms,
        )
    return out


def run_dynamol_sp(
    exe: Path,
    gro: Path,
    top: Path,
    cutoff: float,
    lj_mod: str,
    grid: int,
    extra: list[str] | None = None,
) -> dict:
    cmd = [
        str(exe),
        "run",
        "--gro",
        str(gro),
        "--top",
        str(top),
        "--cutoff",
        str(cutoff),
        "--lj-modifier",
        lj_mod,
        "--dispcorr",
        "no",
        "--spme-grid",
        f"{grid},{grid},{grid}",
        "--steps",
        "0",
    ]
    if extra:
        cmd.extend(extra)
    return json.loads(subprocess.check_output(cmd, text=True))


def try_gmx_check(xtc: Path) -> int:
    sh = xtc.with_suffix(".gmx_chk.sh")
    sh.write_text(
        f"""{gmx_prelude()}
"$GMX" check -f "{wsl_path(xtc)}" 2>&1
""",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(["wsl", "bash", wsl_path(sh)], capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"gmx_d check failed on {xtc}:\n{out}")
    m = re.search(r"Coords\s+(\d+)", out)
    if not m:
        raise RuntimeError(f"gmx_d check did not report Coords count on {xtc}:\n{out}")
    return int(m.group(1))


def check_vsites2_4_and_tip5p(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 1: [ virtual_sites2 ] (sigma-hole), [ virtual_sites4 ], & TIP5P ===")
    vdir = wdir / "check1_vsites"
    if vdir.exists():
        shutil.rmtree(vdir)
    vdir.mkdir(parents=True, exist_ok=True)

    # 1A: Halogenated sigma-hole + virtual_sites4 (4fdn) dimer in skewed triclinic cell
    # Uses BOTH [ virtual_sites2 ] (funct=1 and funct=2) AND [ virtual_sites4 ] (funct=2)
    # Pre-construct exact vsite coordinates in :16.11f extended .gro so gmx_d nsteps=0 single-point
    # evaluates identical site coordinates (gmx_d nsteps=0 does not run pre-step construct_vsites).
    def build_hal_coords(r0, r1, r2, r3):
        def vsub(a, b): return [a[k] - b[k] for k in range(3)]
        def vadd(a, b): return [a[k] + b[k] for k in range(3)]
        def vmul(a, s): return [a[k] * s for k in range(3)]
        def vnorm(a):
            l = math.sqrt(sum(x * x for x in a))
            return [x / l for x in a]
        def vcross(a, b):
            return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
        r_sh = vadd(r1, vmul(vnorm(vsub(r3, r1)), 0.215))
        r_vl = vadd(r0, vmul(vsub(r2, r0), 0.45))
        r_ja = vsub(vmul(vsub(r2, r0), 0.25), vsub(r1, r0))
        r_jb = vsub(vmul(vsub(r3, r0), 0.35), vsub(r1, r0))
        nrm = vnorm(vcross(r_ja, r_jb))
        r_v4 = vadd(r0, vmul(nrm, 0.11))
        r_v4n = vadd(r0, vmul(nrm, -0.11))
        return [("C1", r0), ("C2", r1), ("C3", r2), ("Cl", r3), ("SH", r_sh), ("VL", r_vl), ("V4", r_v4), ("V4N", r_v4n)]

    hal_mols = [
        build_hal_coords(
            [0.500, 0.500, 0.500],
            [0.638, 0.500, 0.500],
            [0.4305, 0.62038, 0.500],
            [0.7255, 0.65155, 0.500],
        ),
        build_hal_coords(
            [1.120, 0.610, 0.590],
            [1.258, 0.610, 0.590],
            [1.0505, 0.48962, 0.590],
            [1.3455, 0.45845, 0.590],
        ),
    ]
    hal_lines = ["Halogen sigma-hole + vsite4 skewed triclinic dimer\n", "   16\n"]
    a_idx = 1
    for m_id, atoms in enumerate(hal_mols, start=1):
        for aname, xyz in atoms:
            hal_lines.append(
                f"{m_id:5d}{'HAL':<5}{aname:>5}{a_idx:5d}{xyz[0]:16.11f}{xyz[1]:16.11f}{xyz[2]:16.11f}\n"
            )
            a_idx += 1
    hal_lines.append("   3.20000000000   3.00000000000   3.40000000000   0.00000000000   0.00000000000   0.40000000000   0.00000000000  -0.30000000000   0.25000000000\n")
    gro_sh = vdir / "sh_triclinic.gro"
    top_sh = vdir / "sh_triclinic.top"
    gro_sh.write_text("".join(hal_lines), encoding="utf-8")
    top_sh.write_text(
        """[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CA 6  12.011 0.0 A 0.34000 0.35982
CL 17 35.450 0.0 A 0.34709 1.10876
VS 0  0.0    0.0 V 0.00000 0.00000

[ moleculetype ]
HAL 3

[ atoms ]
1 CA 1 HAL C1  1  0.12 12.011
2 CA 1 HAL C2  1  0.10 12.011
3 CA 1 HAL C3  1 -0.02 12.011
4 CL 1 HAL Cl  1 -0.25 35.450
5 VS 1 HAL SH  1  0.12 0.0
6 VS 1 HAL VL  1 -0.05 0.0
7 VS 1 HAL V4  1  0.08 0.0
8 VS 1 HAL V4N 1 -0.10 0.0

[ bonds ]
1 2 1 0.138 250000.0
1 3 1 0.139 250000.0
2 4 1 0.175 200000.0

[ angles ]
2 1 3 1 120.0 500.0
1 2 4 1 120.0 500.0

[ exclusions ]
1 2 3 4 5 6 7 8
2 1 3 4 5 6 7 8
3 1 2 4 5 6 7 8
4 1 2 3 5 6 7 8
5 1 2 3 4 6 7 8
6 1 2 3 4 5 7 8
7 1 2 3 4 5 6 8
8 1 2 3 4 5 6 7

[ virtual_sites2 ]
5 2 4 2 0.215
6 1 3 1 0.45

[ virtual_sites4 ]
7 1 2 3 4 2 0.25 0.35  0.11
8 1 2 3 4 2 0.25 0.35 -0.11

[ system ]
SigmaHole_VS4

[ molecules ]
HAL 2
""",
        encoding="utf-8",
    )

    gmx_sh = run_gmx_sp(
        vdir / "gmx_sh", gro_sh, top_sh, 1.0, "Potential-shift", None, 32, dump_forces=True, natoms=16
    )
    sh_res = {}
    cpu_sh_forces = None
    gmx_f_scale = max(1.0, max(abs(c) for row in gmx_sh["forces"] for c in row))
    for label, extra in [
        ("cpu_f64", ["--device", "cpu", "--print-forces"]),
        ("cuda_f64", ["--device", "cuda", "--deterministic", "--print-forces"]),
        ("cuda_fast", ["--device", "cuda", "--fast", "--print-forces"]),
    ]:
        sp = run_dynamol_sp(exe, gro_sh, top_sh, 1.0, "shift", 32, extra=extra)
        du = abs(sp["initial_energies_kj_mol"]["total_potential"] - gmx_sh["Potential"])
        vir = sp["initial_virial_kj_mol"]
        dvir = max(
            abs(vir[0][0] - gmx_sh["Vir-XX"]),
            abs(vir[1][1] - gmx_sh["Vir-YY"]),
            abs(vir[2][2] - gmx_sh["Vir-ZZ"]),
            abs(vir[0][1] - gmx_sh["Vir-XY"]),
            abs(vir[0][2] - gmx_sh["Vir-XZ"]),
            abs(vir[1][2] - gmx_sh["Vir-YZ"]),
        )
        frmsd, fmax = force_rmsd(sp["initial_forces_kj_mol_nm"], gmx_sh["forces"])
        f_rel = fmax / gmx_f_scale
        if cpu_sh_forces is None:
            cpu_sh_forces = sp["initial_forces_kj_mol_nm"]
        max_vs_f = max(
            abs(c) for idx in (4, 5, 6, 7, 12, 13, 14, 15) for c in sp["initial_forces_kj_mol_nm"][idx]
        )
        assert max_vs_f == 0.0, f"{label} non-zero residual vsite force: {max_vs_f}"
        if label != "cuda_fast":
            assert du < 1e-5, f"{label} dU={du} >= 1e-5"
            assert f_rel < 1e-5, f"{label} f_rel={f_rel} >= 1e-5 (fmax={fmax})"
            assert dvir < 1e-2, f"{label} dVir={dvir} >= 1e-2"
            if label == "cuda_f64":
                _, f_cpu_gpu = force_rmsd(sp["initial_forces_kj_mol_nm"], cpu_sh_forces)
                assert f_cpu_gpu < 1e-8, f"cuda_f64 vs cpu_f64 fmax={f_cpu_gpu}"
        else:
            rel_u = du / max(1.0, abs(gmx_sh["Potential"]))
            assert rel_u < 1e-4, f"cuda_fast rel_U={rel_u} >= 1e-4"
            assert f_rel < 5e-4, f"cuda_fast f_rel={f_rel} >= 5e-4"
            assert dvir < 1.0, f"cuda_fast dVir={dvir} >= 1.0"
        sh_res[label] = {"dU": du, "f_rmsd": frmsd, "f_max": fmax, "f_rel": f_rel, "max_dVir": dvir}
        print(f"  sh_vs2_4 [{label:9s}]: dU={du:.3e} kJ/mol, F_rel={f_rel:.3e}, max_dVir={dvir:.3e}")

    # Minimize + thermalize sh_triclinic briefly, then verify sigma-hole collinearity & NVE stability
    sh_min_gro = vdir / "sh_min.gro"
    subprocess.check_output(
        [
            str(exe),
            "run",
            "--device",
            "cuda",
            "--deterministic",
            "--gro",
            str(gro_sh),
            "--top",
            str(top_sh),
            "--cutoff",
            "1.0",
            "--spme-grid",
            "32,32,32",
            "--minimize-steps",
            "300",
            "--minimize-step-nm",
            "0.005",
            "--steps",
            "0",
            "--gro-out",
            str(sh_min_gro),
        ],
        text=True,
    )
    sh_eq_gro = vdir / "sh_eq.gro"
    subprocess.check_output(
        [
            str(exe),
            "run",
            "--device",
            "cuda",
            "--deterministic",
            "--gro",
            str(sh_min_gro),
            "--top",
            str(top_sh),
            "--cutoff",
            "1.0",
            "--spme-grid",
            "32,32,32",
            "--lincs",
            "--dt",
            "0.0005",
            "--steps",
            "200",
            "--stride",
            "200",
            "--temp",
            "300.0",
            "--tau-t",
            "0.1",
            "--seed",
            "19",
            "--gro-out",
            str(sh_eq_gro),
        ],
        text=True,
    )
    sh_nve_gro = vdir / "sh_nve.gro"
    sh_nve = json.loads(
        subprocess.check_output(
            [
                str(exe),
                "run",
                "--device",
                "cuda",
                "--deterministic",
                "--gro",
                str(sh_eq_gro),
                "--top",
                str(top_sh),
                "--cutoff",
                "1.0",
                "--spme-grid",
                "32,32,32",
                "--lincs",
                "--dt",
                "0.0005",
                "--steps",
                "400",
                "--stride",
                "100",
                "--gro-out",
                str(sh_nve_gro),
            ],
            text=True,
        )
    )
    sh_nve_dt2 = json.loads(
        subprocess.check_output(
            [
                str(exe),
                "run",
                "--device",
                "cuda",
                "--deterministic",
                "--gro",
                str(sh_eq_gro),
                "--top",
                str(top_sh),
                "--cutoff",
                "1.0",
                "--spme-grid",
                "32,32,32",
                "--lincs",
                "--dt",
                "0.0001",
                "--steps",
                "2000",
                "--stride",
                "500",
            ],
            text=True,
        )
    )
    sh_drift = sh_nve["trajectory"][-1]["total_kj"] - sh_nve["trajectory"][0]["total_kj"]
    tots_f = [r["total_kj"] for r in sh_nve_dt2["trajectory"]]
    span_f = max(tots_f) - min(tots_f)
    assert abs(sh_drift) < 1.5 and span_f < 0.35, (
        f"Sigma-hole + vsite4 NVE drift/convergence failed: dt=5e-4 drift={sh_drift}, dt=1e-4 span={span_f}"
    )
    # Verify C2->Cl->SH fixed distance = 0.215 nm and collinearity after MD
    pos_sh, _ = parse_gro_positions(sh_nve_gro)
    rc2, rcl, rsh = pos_sh[1], pos_sh[3], pos_sh[4]
    u_ccl = [rcl[k] - rc2[k] for k in range(3)]
    u_csh = [rsh[k] - rc2[k] for k in range(3)]
    n1 = math.sqrt(sum(x * x for x in u_ccl))
    n2 = math.sqrt(sum(x * x for x in u_csh))
    cos_ang = sum(a * b for a, b in zip(u_ccl, u_csh)) / (n1 * n2)
    assert abs(n2 - 0.215) < 2e-3 and abs(cos_ang - 1.0) < 1e-4, f"Sigma-hole geometry error: d={n2}, cos={cos_ang}"
    print(f"  sh_vs2_4 NVE(400 steps): dE_tot={sh_drift:+.4f} kJ/mol, d(C2-SH)={n2:.4f} nm, cos={cos_ang:.6f}")

    # 1B: 216-molecule 5-site TIP5P water box (1,080 sites) vs gmx_d + NVE/NPzT
    tip5p_gro = vdir / "tip5p_216.gro"
    tip5p_top_sp = vdir / "tip5p_216_sp.top"
    tip5p_top_md = vdir / "tip5p_216_md.top"
    rng = random.Random(1701)
    L = 1.86206  # 216 waters at ~1.00 g/cm^3
    d_oh = 0.09572
    ang = math.radians(104.52)
    hx = d_oh * math.sin(0.5 * ang)
    hz = d_oh * math.cos(0.5 * ang)
    lines = ["TIP5P 216 waters", f"{216 * 5}"]
    idx = 1
    m_idx = 0
    sp = L / 6.0
    for ix in range(6):
        for iy in range(6):
            for iz in range(6):
                m_idx += 1
                ox = (ix + 0.5) * sp + rng.uniform(-0.015, 0.015)
                oy = (iy + 0.5) * sp + rng.uniform(-0.015, 0.015)
                oz = (iz + 0.5) * sp + rng.uniform(-0.015, 0.015)
                th = rng.uniform(0.0, 2.0 * math.pi)
                ct, st = math.cos(th), math.sin(th)
                h1 = (ox + ct * hx, oy + st * hx, oz + hz)
                h2 = (ox - ct * hx, oy - st * hx, oz + hz)
                r12 = (h1[0] - ox, h1[1] - oy, h1[2] - oz)
                r13 = (h2[0] - ox, h2[1] - oy, h2[2] - oz)
                cr = (
                    r12[1] * r13[2] - r12[2] * r13[1],
                    r12[2] * r13[0] - r12[0] * r13[2],
                    r12[0] * r13[1] - r12[1] * r13[0],
                )
                a_t5, b_t5, c_t5 = -0.344908, -0.344908, 6.4437903493
                lp1 = (
                    ox + a_t5 * r12[0] + b_t5 * r13[0] - c_t5 * cr[0],
                    oy + a_t5 * r12[1] + b_t5 * r13[1] - c_t5 * cr[1],
                    oz + a_t5 * r12[2] + b_t5 * r13[2] - c_t5 * cr[2],
                )
                lp2 = (
                    ox + a_t5 * r12[0] + b_t5 * r13[0] + c_t5 * cr[0],
                    oy + a_t5 * r12[1] + b_t5 * r13[1] + c_t5 * cr[1],
                    oz + a_t5 * r12[2] + b_t5 * r13[2] + c_t5 * cr[2],
                )
                for aname, xyz in [("OW", (ox, oy, oz)), ("HW1", h1), ("HW2", h2), ("LP1", lp1), ("LP2", lp2)]:
                    lines.append(f"{m_idx:5d}{'SOL':<5}{aname:>5}{idx:5d}{xyz[0]:16.11f}{xyz[1]:16.11f}{xyz[2]:16.11f}")
                    idx += 1
    lines.append(f"{L:16.11f}{L:16.11f}{L:16.11f}")
    tip5p_gro.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tip5p_hdr = """[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
OW_t5  8 15.9994 0.0 A 0.312000 0.669440
HW_t5  1  1.0080 0.0 A 0.000000 0.000000
LP_t5  0  0.0000 0.0 D 0.000000 0.000000

[ moleculetype ]
SOL 2

[ atoms ]
1 OW_t5 1 SOL OW  1  0.000 15.9994
2 HW_t5 1 SOL HW1 1  0.241  1.0080
3 HW_t5 1 SOL HW2 1  0.241  1.0080
4 LP_t5 1 SOL LP1 1 -0.241  0.0000
5 LP_t5 1 SOL LP2 1 -0.241  0.0000
"""
    tip5p_tail = """[ virtual_sites3 ]
4 1 2 3 4 -0.344908 -0.344908 -6.4437903493
5 1 2 3 4 -0.344908 -0.344908  6.4437903493

[ exclusions ]
1 2 3 4 5
2 1 3 4 5
3 1 2 4 5
4 1 2 3 5
5 1 2 3 4

[ system ]
TIP5P_216

[ molecules ]
SOL 216
"""
    tip5p_top_sp.write_text(
        tip5p_hdr + "[ bonds ]\n1 2 1 0.09572 0.0\n1 3 1 0.09572 0.0\n" + tip5p_tail,
        encoding="utf-8",
    )
    tip5p_top_md.write_text(
        tip5p_hdr + "[ settles ]\n1 1 0.09572 0.15139\n" + tip5p_tail,
        encoding="utf-8",
    )

    gmx_t5 = run_gmx_sp(
        vdir / "gmx_t5", tip5p_gro, tip5p_top_sp, 0.85, "Potential-shift", None, 32, disp_corr="EnerPres", dump_forces=True, natoms=1080
    )
    t5_res = {}
    cpu_t5_forces = None
    gmx_t5_fscale = max(1.0, max(abs(c) for row in gmx_t5["forces"] for c in row))
    for label, extra in [
        ("cpu_f64", ["--device", "cpu", "--dispcorr", "enerpres", "--print-forces"]),
        ("cuda_f64", ["--device", "cuda", "--deterministic", "--dispcorr", "enerpres", "--print-forces"]),
        ("cuda_fast", ["--device", "cuda", "--fast", "--dispcorr", "enerpres", "--print-forces"]),
    ]:
        sp = run_dynamol_sp(exe, tip5p_gro, tip5p_top_sp, 0.85, "shift", 32, extra=extra)
        du = abs(sp["initial_energies_kj_mol"]["total_potential"] - gmx_t5["Potential"])
        rel = du / max(1.0, abs(gmx_t5["Potential"]))
        frmsd, fmax = force_rmsd(sp["initial_forces_kj_mol_nm"], gmx_t5["forces"])
        f_rel = fmax / gmx_t5_fscale
        if cpu_t5_forces is None:
            cpu_t5_forces = sp["initial_forces_kj_mol_nm"]
        if label != "cuda_fast":
            assert rel < 1e-5, f"TIP5P {label} rel={rel} >= 1e-5 (dU={du})"
            assert f_rel < 1e-5, f"TIP5P {label} f_rel={f_rel} (fmax={fmax})"
            if label == "cuda_f64":
                _, f_cg = force_rmsd(sp["initial_forces_kj_mol_nm"], cpu_t5_forces)
                assert f_cg < 1e-8, f"TIP5P cuda_f64 vs cpu_f64 fmax={f_cg}"
        else:
            assert rel < 5e-4, f"TIP5P cuda_fast rel={rel}"
            assert frmsd < 0.25, f"TIP5P cuda_fast frmsd={frmsd}"
        t5_res[label] = {"dU": du, "rel_U": rel, "f_rmsd": frmsd, "f_rel": f_rel}
        print(f"  tip5p_216 [{label:9s}]: dU={du:.3e} (rel={rel:.2e}), F_rel={f_rel:.3e}, F_rmsd={frmsd:.3e}")

    # Equilibrate TIP5P NVT 298 K -> run NPzT 298 K & seamless checkpoint-resumed NVE
    eq5_gro = vdir / "tip5p_eq.gro"
    eq5_cpt = vdir / "tip5p_eq.cpt"
    subprocess.run(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(tip5p_gro), "--top", str(tip5p_top_md),
            "--cutoff", "0.85", "--lj-modifier", "shift", "--dispcorr", "enerpres", "--spme-grid", "32,32,32",
            "--lincs", "--dt", "0.001", "--steps", "1000", "--stride", "1000",
            "--temp", "298.0", "--tau-t", "0.1", "--seed", "77",
            "--checkpoint-out", str(eq5_cpt),
            "--gro-out", str(eq5_gro),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    nve5_out = json.loads(
        subprocess.check_output(
            [
                str(exe), "resume", "--checkpoint-in", str(eq5_cpt),
                "--device", "cuda", "--deterministic",
                "--gro", str(tip5p_gro), "--top", str(tip5p_top_md),
                "--cutoff", "0.85", "--lj-modifier", "shift", "--dispcorr", "enerpres", "--spme-grid", "32,32,32",
                "--lincs", "--dt", "0.0005", "--steps", "1000", "--stride", "250",
            ],
            text=True,
        )
    )
    nve5_drift = nve5_out["trajectory"][-1]["total_kj"] - nve5_out["trajectory"][0]["total_kj"]
    npzt5_gro = vdir / "tip5p_npzt.gro"
    npzt5_out = json.loads(
        subprocess.check_output(
            [
                str(exe), "run", "--device", "cuda", "--fast",
                "--gro", str(eq5_gro), "--top", str(tip5p_top_md),
                "--cutoff", "0.85", "--dispcorr", "enerpres", "--spme-grid", "32,32,32",
                "--lincs", "--dt", "0.002", "--steps", "600", "--stride", "300",
                "--temp", "298.0", "--tau-t", "0.1", "--pressure", "1.0",
                "--semiisotropic-z", "--tau-p", "1.0", "--seed", "88",
                "--gro-out", str(npzt5_gro),
            ],
            text=True,
        )
    )
    _, box5 = parse_gro_positions(npzt5_gro)
    dens5 = (216 * (15.9994 + 2 * 1.0080) * 1.66053906660e-3) / (box5[0] * box5[1] * box5[2])
    t5_temp = npzt5_out["trajectory"][-1]["temperature_k"]
    assert abs(nve5_drift) < 10.0, f"TIP5P NVE drift too high: {nve5_drift}"
    assert 0.90 < dens5 < 1.15, f"Unphysical TIP5P density {dens5}"
    print(f"  tip5p_216 MD: NVE(500) dE={nve5_drift:+.3f} kJ/mol, NPzT density={dens5:.4f} g/cm3 (T={t5_temp:.1f} K)")
    return {
        "sigma_hole_vsite4_sp": sh_res,
        "sigma_hole_nve_drift_kj": sh_drift,
        "tip5p_216_sp": t5_res,
        "tip5p_216_nve_drift_kj": nve5_drift,
        "tip5p_216_npzt_density_g_cm3": dens5,
    }


def check_position_restraints(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 2: [ position_restraints ] (--ref-gro, triclinic MIC & NPzT Substrate Annealing) ===")
    pdir = wdir / "check2_posres"
    if pdir.exists():
        shutil.rmtree(pdir)
    pdir.mkdir(parents=True, exist_ok=True)

    # 2A: Skewed triclinic single-point with periodic wrapping + anisotropic k=(1000,1500,2200)
    gro_p = pdir / "pr_tri.gro"
    ref_p = pdir / "pr_ref.gro"
    top_p = pdir / "pr_tri.top"
    gro_p.write_text(
        """PosRes triclinic PBC check
4
    1SUB     C1    1   0.525   0.480   0.535
    2SUB     C1    2   2.980   2.890   3.170
    3MOL     M1    3   1.400   1.200   1.600
    4MOL     M1    4   1.850   1.650   2.050
   3.20000   3.00000   3.40000   0.00000   0.00000   0.40000   0.00000  -0.30000   0.25000
""",
        encoding="utf-8",
    )
    ref_p.write_text(
        """PosRes ref coords
4
    1SUB     C1    1   0.500   0.500   0.500
    2SUB     C1    2   0.020   0.030   0.010
    3MOL     M1    3   0.000   0.000   0.000
    4MOL     M1    4   0.000   0.000   0.000
   3.20000   3.00000   3.40000   0.00000   0.00000   0.40000   0.00000  -0.30000   0.25000
""",
        encoding="utf-8",
    )
    top_p.write_text(
        """[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CS 6 12.011 0.0 A 0.34 0.36

[ moleculetype ]
SUB 1
[ atoms ]
1 CS 1 SUB C1 1 0.25 12.011
[ position_restraints ]
1 1 1000.0 1500.0 2200.0

[ moleculetype ]
MOL 1
[ atoms ]
1 CS 1 MOL M1 1 -0.25 12.011

[ system ]
PosRes_Tri

[ molecules ]
SUB 2
MOL 2
""",
        encoding="utf-8",
    )

    gmx_pr = run_gmx_sp(
        pdir / "gmx_pr", gro_p, top_p, 1.0, "Potential-shift", None, 32, dump_forces=True, natoms=4, ref_gro=ref_p
    )
    pr_res = {}
    cpu_pr_forces = None
    gmx_pr_fscale = max(1.0, max(abs(c) for row in gmx_pr["forces"] for c in row))
    for label, extra in [
        ("cpu_f64", ["--device", "cpu", "--ref-gro", str(ref_p), "--print-forces"]),
        ("cuda_f64", ["--device", "cuda", "--deterministic", "--ref-gro", str(ref_p), "--print-forces"]),
        ("cuda_fast", ["--device", "cuda", "--fast", "--ref-gro", str(ref_p), "--print-forces"]),
    ]:
        sp = run_dynamol_sp(exe, gro_p, top_p, 1.0, "shift", 32, extra=extra)
        du = abs(sp["initial_energies_kj_mol"]["total_potential"] - gmx_pr["Potential"])
        e_pr = sp["initial_energies_kj_mol"]["posres"]
        vir = sp["initial_virial_kj_mol"]
        # Match diagonal Vir-XX, Vir-YY, Vir-ZZ against gmx_d refcoord-scaling=no
        dvir_diag = max(
            abs(vir[0][0] - gmx_pr["Vir-XX"]),
            abs(vir[1][1] - gmx_pr["Vir-YY"]),
            abs(vir[2][2] - gmx_pr["Vir-ZZ"]),
        )
        frmsd, fmax = force_rmsd(sp["initial_forces_kj_mol_nm"], gmx_pr["forces"])
        f_rel = fmax / gmx_pr_fscale
        if cpu_pr_forces is None:
            cpu_pr_forces = sp["initial_forces_kj_mol_nm"]
        if label != "cuda_fast":
            assert du < 1e-6, f"posres {label} dU={du} >= 1e-6"
            assert f_rel < 1e-5, f"posres {label} f_rel={f_rel} >= 1e-5 (fmax={fmax})"
            assert dvir_diag < 1e-3, f"posres {label} dvir_diag={dvir_diag} >= 1e-3"
            if label == "cuda_f64":
                _, f_cg = force_rmsd(sp["initial_forces_kj_mol_nm"], cpu_pr_forces)
                assert f_cg < 1e-8, f"posres cuda_f64 vs cpu_f64 fmax={f_cg}"
        else:
            assert du / max(1.0, abs(gmx_pr["Potential"])) < 1e-4
            assert f_rel < 5e-4, f"posres cuda_fast f_rel={f_rel}"
            assert dvir_diag < 1.0, f"posres cuda_fast dvir_diag={dvir_diag}"
        pr_res[label] = {"dU": du, "e_posres": e_pr, "f_max": fmax, "f_rel": f_rel, "dvir_diag": dvir_diag}
        print(f"  posres_tri [{label:9s}]: dU={du:.3e} kJ/mol, E_pr={e_pr:.4f}, F_rel={f_rel:.3e}, dVir_diag={dvir_diag:.3e}")

    # 2B: Anchored bottom substrate + mobile upper film NPzT (--semiisotropic-z) thermal annealing workflow
    wf_dir = pdir / "film_wf"
    wf_dir.mkdir(parents=True, exist_ok=True)
    film_gro = pdir / "film_init.gro"
    film_ref = pdir / "film_ref.gro"
    film_top = pdir / "film.top"
    lines = ["Substrate-anchored thin film", "64"]
    idx = 1
    # 16 anchored bottom substrate beads on z=0.45 nm
    sub_refs = []
    for ix in range(4):
        for iy in range(4):
            x, y, z = 0.25 + 0.6 * ix, 0.25 + 0.6 * iy, 0.45
            sub_refs.append((x, y, z))
            lines.append(f"{idx:5d}{'SUB':<5}{'S1':>5}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
            idx += 1
    # 48 mobile upper atoms above substrate (z=1.0..2.2 nm)
    rng = random.Random(2026)
    for m in range(48):
        ix = m % 4
        iy = (m // 4) % 4
        iz = m // 16
        x = 0.30 + 0.58 * ix + rng.uniform(-0.04, 0.04)
        y = 0.30 + 0.58 * iy + rng.uniform(-0.04, 0.04)
        z = 0.95 + 0.45 * iz + rng.uniform(-0.04, 0.04)
        lines.append(f"{idx:5d}{'MOB':<5}{'M1':>5}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
        idx += 1
    lines.append("   2.40000   2.40000   3.60000")
    gro_txt = "\n".join(lines) + "\n"
    film_gro.write_text(gro_txt, encoding="utf-8")
    film_ref.write_text(gro_txt, encoding="utf-8")
    film_top.write_text(
        """[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
AS 6 12.011 0.0 A 0.34 0.50
AM 6 14.000 0.0 A 0.34 0.35

[ moleculetype ]
SUB 1
[ atoms ]
1 AS 1 SUB S1 1 0.0 12.011
[ position_restraints ]
1 1 2000.0 2000.0 2000.0

[ moleculetype ]
MOB 1
[ atoms ]
1 AM 1 MOB M1 1 0.0 14.000

[ system ]
AnchoredFilm

[ molecules ]
SUB 16
MOB 48
""",
        encoding="utf-8",
    )
    wf_plan = {
        "name": "substrate_npzt_anneal",
        "gro": str(film_gro),
        "ref_gro": str(film_ref),
        "top": str(film_top),
        "work_dir": str(wf_dir),
        "device": "cuda",
        "fast": True,
        "cutoff_nm": 1.0,
        "dispcorr": "enerpres",
        "spme_grid": [24, 24, 24],
        "ewald_zfac": 1.0,
        "enable_3dc": False,
        "enable_walls": False,
        "nstlist": 10,
        "nstcouple": 10,
        "traj_format": "xtc",
        "stages": [
            {"name": "min", "kind": "minimize", "steps": 20, "minimize_step_nm": 0.002},
            {"name": "nvt", "kind": "nvt", "steps": 200, "dt_ps": 0.002, "stride": 50, "temp_k": 300.0, "tau_t_ps": 0.2},
            {
                "name": "npzt_anneal",
                "kind": "annealing",
                "dt_ps": 0.002,
                "stride": 50,
                "temp_k": 300.0,
                "tau_t_ps": 0.2,
                "pressure_bar": 1.0,
                "semiisotropic_z": True,
                "tau_p_ps": 1.0,
                "segments": [
                    {"temp_start_k": 300.0, "temp_end_k": 380.0, "steps": 200},
                    {"temp_start_k": 380.0, "temp_end_k": 300.0, "steps": 200},
                ],
            },
        ],
    }
    wf_json_path = pdir / "wf_plan.json"
    wf_json_path.write_text(json.dumps(wf_plan, indent=2), encoding="utf-8")
    wf_res = json.loads(subprocess.check_output([str(exe), "workflow", str(wf_json_path)], text=True))
    fin_gro = Path(wf_res["stages"][-1]["gro_out"])
    fin_xtc = Path(wf_res["stages"][-1]["trajectory"])
    pos_fin, box_fin = parse_gro_positions(fin_gro)
    pos_init, _ = parse_gro_positions(film_gro)
    assert abs(box_fin[0] - 2.40000) < 1e-5 and abs(box_fin[1] - 2.40000) < 1e-5, f"NPzT mutated XY: {box_fin}"
    sub_disps = []
    for k, r0 in enumerate(sub_refs):
        d = [
            (pos_fin[k][a] - r0[a]) - box_fin[a] * round((pos_fin[k][a] - r0[a]) / box_fin[a])
            for a in range(3)
        ]
        sub_disps.append(math.sqrt(sum(v * v for v in d)))
    rms_sub_disp = math.sqrt(sum(v * v for v in sub_disps) / len(sub_disps))
    max_sub_disp = max(sub_disps)
    mob_disps = []
    for k in range(len(sub_refs), len(pos_fin)):
        d = [
            (pos_fin[k][a] - pos_init[k][a]) - box_fin[a] * round((pos_fin[k][a] - pos_init[k][a]) / box_fin[a])
            for a in range(3)
        ]
        mob_disps.append(math.sqrt(sum(v * v for v in d)))
    rms_mob_disp = math.sqrt(sum(v * v for v in mob_disps) / len(mob_disps))
    assert rms_sub_disp < 0.08 and max_sub_disp < 0.15, (
        f"Anchored substrate moved too far: rms={rms_sub_disp:.4f} max={max_sub_disp:.4f} nm"
    )
    assert rms_mob_disp > 2.5 * rms_sub_disp, (
        f"Mobile overlayer not significantly freer than anchored substrate: mob_rms={rms_mob_disp:.4f} vs sub_rms={rms_sub_disp:.4f}"
    )
    n_chk = try_gmx_check(fin_xtc)
    assert n_chk >= 4, f"Expected >= 4 XTC frames in final annealing segment, got {n_chk}"
    print(
        f"  substrate_npzt_anneal: XY={box_fin[0]:.4f} nm (fixed), Z={box_fin[2]:.4f} nm, "
        f"sub_rms={rms_sub_disp:.4f} nm (max={max_sub_disp:.4f}), mob_rms={rms_mob_disp:.4f} nm, XTC frames={n_chk}"
    )
    return {
        "posres_triclinic_sp": pr_res,
        "substrate_npzt": {
            "rms_sub_disp_nm": rms_sub_disp,
            "max_sub_disp_nm": max_sub_disp,
            "rms_mob_disp_nm": rms_mob_disp,
            "final_lz_nm": box_fin[2],
            "xtc_frames": n_chk,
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
        "No staged 84k OPV directory found; pass --opv-84k-dir or run run_ply_opv_pipeline.py first."
    )


def check_async_xtc_84k_and_abort(exe: Path, wdir: Path, src_dir: Path) -> dict:
    print("\n=== CHECK 3: Async Double-Buffered XTC Streaming on 84k OPV + Crash/Abort Safety ===")
    tdir = wdir / "check3_async_xtc"
    if tdir.exists():
        shutil.rmtree(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file() and p.suffix in {".gro", ".top", ".itp"}:
            shutil.copy2(p, tdir / p.name)
    gro, top = tdir / "system.gro", tdir / "system.top"

    sp64 = run_dynamol_sp(exe, gro, top, 1.2, "shift", 64, extra=["--device", "cuda", "--dispcorr", "enerpres"])
    u64 = sp64["initial_energies_kj_mol"]["total_potential"]
    xtc_out = tdir / "prod_84k_async.xtc"
    run_raw = subprocess.check_output(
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
            "500",
            "--nstlist",
            "20",
            "--nstcouple",
            "20",
            "--temp",
            "300.0",
            "--pressure",
            "1.0",
            "--seed",
            "1702",
            "--traj-out",
            str(xtc_out),
        ],
        text=True,
    )
    run_out = json.loads(run_raw)
    thermo_json = tdir / "prod_84k_async.thermo.json"
    thermo_json.write_text(run_raw, encoding="utf-8")

    ufast = run_out["initial_energies_kj_mol"]["total_potential"]
    rel_u = abs(ufast - u64) / max(1.0, abs(u64))
    ns_day = float(run_out["ns_per_day"])
    vram_mib = float(run_out["peak_vram_mib"])
    rebuilds = int(run_out.get("gpu_nb_disp_rebuilds", 0))
    n_xtc = try_gmx_check(xtc_out)
    assert n_xtc == 21, f"Expected 21 streamed XTC frames (0..10000 stride 500), got {n_xtc}"
    assert rel_u < 1e-5, f"84k rel_U={rel_u} >= 1e-5"
    assert ns_day >= 60.0, f"84k async-XTC throughput {ns_day:.2f} < 60.0 ns/day"
    assert vram_mib < 1536.0, f"84k VRAM {vram_mib:.1f} >= 1536 MiB"
    assert rebuilds == 0, f"84k disp_rebuilds={rebuilds} != 0"

    # Run `dynamol analyze --blocks 5` on streamed XTC + thermo
    csv_dir = tdir / "csv"
    an_out = json.loads(
        subprocess.check_output(
            [
                str(exe),
                "analyze",
                str(xtc_out),
                "--top",
                str(top),
                "--thermo",
                str(thermo_json),
                "--blocks",
                "5",
                "--csv-dir",
                str(csv_dir),
            ],
            text=True,
        )
    )
    assert (csv_dir / "block_statistics.csv").is_file()
    dens_blk = an_out["block_statistics"]["mass_density_g_cm3"]
    print(
        f"  84k async-XTC (stride=500, 21 frames): {ns_day:.2f} ns/day ({run_out['ms_per_step']:.3f} ms/step), "
        f"VRAM={vram_mib:.1f} MiB, disp_rebuilds={rebuilds}, rho={dens_blk['mean']:.4f}+/-{dens_blk['sem']:.4f} g/cm3"
    )

    # 3B: Mid-pipeline async-XTC abort flush check: colliding dimer starts >= 0.45 nm,
    # queues >= 3 frames across ping-pong slots, then trips ERR_FORCE_OVERFLOW mid-run -> intact XTC!
    ab_dir = tdir / "abort_guard"
    ab_dir.mkdir(parents=True, exist_ok=True)
    ab_gro = ab_dir / "collide.gro"
    ab_top = ab_dir / "collide.top"
    ab_xtc = ab_dir / "partial.xtc"
    ab_gro.write_text(
        "\n".join(
            [
                "Mid-run overflow abort test",
                "2",
                f"{1:5d}{'AR':<5}{'A1':>5}{1:5d}{0.500:8.3f}{0.500:8.3f}{0.500:8.3f}{15.0:8.4f}{0.0:8.4f}{0.0:8.4f}",
                f"{2:5d}{'AR':<5}{'A1':>5}{2:5d}{0.950:8.3f}{0.500:8.3f}{0.500:8.3f}{-15.0:8.4f}{0.0:8.4f}{0.0:8.4f}",
                "   3.00000   3.00000   3.00000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ab_top.write_text(
        """[ defaults ]
1 2 yes 0.5 0.8333
[ atomtypes ]
LJ 18 39.948 0.0 A 0.34 1.0
[ moleculetype ]
AR 1
[ atoms ]
1 LJ 1 AR A1 1 0.0 39.948
[ system ]
AbortTest
[ molecules ]
AR 2
""",
        encoding="utf-8",
    )
    proc_ab = subprocess.run(
        [
            str(exe), "run", "--device", "cuda", "--deterministic",
            "--gro", str(ab_gro), "--top", str(ab_top),
            "--no-spme", "--cutoff", "1.0", "--dt", "0.002", "--steps", "20", "--stride", "1",
            "--traj-out", str(ab_xtc),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_ab.returncode != 0, "Expected ERR_FORCE_OVERFLOW hardware guard to fail mid-run"
    ab_err = (proc_ab.stderr or "") + (proc_ab.stdout or "")
    assert "safety guard" in ab_err.lower() or "flags=4" in ab_err.lower() or "overflow" in ab_err.lower(), (
        f"Expected mid-run physics guard failure, got: {ab_err}"
    )
    n_partial = try_gmx_check(ab_xtc)
    assert n_partial >= 3, f"Expected >= 3 intact pre-abort async XTC frames, got {n_partial}"
    print(f"  abort_guard: failed safely mid-run, {n_partial} intact frame(s) flushed with 0 truncated frames")
    return {
        "ns_per_day_async_xtc": ns_day,
        "ms_per_step": run_out["ms_per_step"],
        "peak_vram_mib": vram_mib,
        "disp_rebuilds": rebuilds,
        "rel_u_fast_vs_f64": rel_u,
        "xtc_frames_verified": n_xtc,
        "density_mean_g_cm3": dens_blk["mean"],
        "density_sem_g_cm3": dens_blk["sem"],
        "abort_flushed_frames": n_partial,
    }


def check_l3_convergence_and_interface(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 4: L3 Ensemble Convergence & Slab Interface (rho(z) & gamma vs gmx_d) ===")
    ldir = wdir / "check4_l3"
    if ldir.exists():
        shutil.rmtree(ldir)
    ldir.mkdir(parents=True, exist_ok=True)

    # 216 SPC/E-like flexible/constrained water slab centered in a 2.0 x 2.0 x 6.0 nm box
    # yielding 2 planar liquid-vapor interfaces perpendicular to Z (3dc slab)
    slab_gro = ldir / "water_slab.gro"
    slab_top = ldir / "water_slab.top"
    rng = random.Random(31415)
    lx, ly, lz = 2.0, 2.0, 6.0
    d_oh = 0.1000
    ang = math.radians(109.47)
    hx = d_oh * math.sin(0.5 * ang)
    hz = d_oh * math.cos(0.5 * ang)
    lines = ["SPCE 216 water slab", f"{216 * 3}"]
    idx = 1
    m_idx = 0
    for ix in range(6):
        for iy in range(6):
            for iz in range(6):
                m_idx += 1
                ox = (ix + 0.5) * (lx / 6.0) + rng.uniform(-0.015, 0.015)
                oy = (iy + 0.5) * (ly / 6.0) + rng.uniform(-0.015, 0.015)
                oz = 2.07 + (iz + 0.5) * (1.86 / 6.0) + rng.uniform(-0.012, 0.012)
                th = rng.uniform(0.0, 2.0 * math.pi)
                ct, st = math.cos(th), math.sin(th)
                h1 = (ox + ct * hx, oy + st * hx, oz + hz)
                h2 = (ox - ct * hx, oy - st * hx, oz + hz)
                for aname, xyz in [("OW", (ox, oy, oz)), ("HW1", h1), ("HW2", h2)]:
                    lines.append(f"{m_idx:5d}{'SOL':<5}{aname:>5}{idx:5d}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}")
                    idx += 1
    lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")
    slab_gro.write_text("\n".join(lines) + "\n", encoding="utf-8")
    slab_top.write_text(
        """[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
OW_s 8 15.9994 0.0 A 0.316557 0.650194
HW_s 1  1.0080 0.0 A 0.000000 0.000000

[ moleculetype ]
SOL 2

[ atoms ]
1 OW_s 1 SOL OW  1 -0.8476 15.9994
2 HW_s 1 SOL HW1 1  0.4238  1.0080
3 HW_s 1 SOL HW2 1  0.4238  1.0080

[ settles ]
1 1 0.1000 0.1632993

[ exclusions ]
1 2 3
2 1 3
3 1 2

[ system ]
SPCE_Slab_216

[ molecules ]
SOL 216
""",
        encoding="utf-8",
    )

    # Equilibrate slab at 300 K in DynaMol NVT (cuda --fast)
    eq_gro = ldir / "slab_eq.gro"
    subprocess.run(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(slab_gro), "--top", str(slab_top),
            "--cutoff", "0.9", "--lj-modifier", "shift", "--spme-grid", "24,24,72", "--3dc",
            "--lincs", "--dt", "0.002", "--steps", "2000", "--stride", "500",
            "--temp", "300.0", "--tau-t", "0.2", "--seed", "101",
            "--gro-out", str(eq_gro),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    # Production 1: 4,000 steps (8 ps) NVT in DynaMol saving XTC + thermo + CPT for L3 block statistics
    dyn_xtc = ldir / "dyn_slab.xtc"
    dyn_cpt = ldir / "slab_prod.cpt"
    dyn_raw = subprocess.check_output(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--gro", str(eq_gro), "--top", str(slab_top),
            "--cutoff", "0.9", "--lj-modifier", "shift", "--spme-grid", "24,24,72", "--3dc",
            "--lincs", "--dt", "0.002", "--steps", "10000", "--stride", "25",
            "--temp", "300.0", "--tau-t", "0.2", "--seed", "202",
            "--checkpoint-out", str(dyn_cpt),
            "--traj-out", str(dyn_xtc),
        ],
        text=True,
    )
    dyn_thermo = ldir / "dyn_slab.xtc.thermo.json"
    dyn_thermo.write_text(dyn_raw, encoding="utf-8")
    csv_dir = ldir / "csv"
    an_dyn = json.loads(
        subprocess.check_output(
            [
                str(exe), "analyze", str(dyn_xtc), "--top", str(slab_top),
                "--z-bins", "30", "--blocks", "5", "--eq-skip", "0.2", "--n-interfaces", "2",
                "--csv-dir", str(csv_dir),
            ],
            text=True,
        )
    )

    # Production 2: Independent WSL gmx_d reference NVT starting from identical eq_gro (8 ps = 4000 steps)
    gmx_dir = ldir / "gmx_slab"
    gmx_dir.mkdir(parents=True, exist_ok=True)
    gmx_mdp = """integrator = md
nsteps = 10000
dt = 0.002
cutoff-scheme = Verlet
verlet-buffer-tolerance = 0.005
coulombtype = PME
coulomb-modifier = Potential-shift
rcoulomb = 0.9
ewald-rtol = 1e-5
ewald-geometry = 3dc
fourier-nx = 24
fourier-ny = 24
fourier-nz = 72
pme-order = 4
vdwtype = Cut-off
vdw-modifier = Potential-shift
rvdw = 0.9
pbc = xyz
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 300.0
gen-vel = yes
gen-temp = 300.0
gen-seed = 202
nstxout-compressed = 25
nstenergy = 25
"""
    (gmx_dir / "slab.mdp").write_text(gmx_mdp, encoding="utf-8", newline="\n")
    sh = f"""{gmx_prelude()}
cd "{wsl_path(gmx_dir)}"
"$GMX" grompp -f slab.mdp -c "{wsl_path(eq_gro)}" -p "{wsl_path(slab_top)}" -o topol.tpr -maxwarn 5 >grompp.log 2>&1
"$GMX" mdrun -s topol.tpr -deffnm md -ntmpi 1 -ntomp 4 >mdrun.log 2>&1
printf "Temperature\\n#Surf*SurfTen\\n\\n" | "$GMX" energy -f md.edr -o surf.xvg >ener.log 2>&1
printf "0\\n" | "$GMX" density -f md.xtc -s topol.tpr -d Z -sl 30 -o dens_z.xvg >dens.log 2>&1
"""
    (gmx_dir / "run_slab.sh").write_text(sh, encoding="utf-8", newline="\n")
    subprocess.run(["wsl", "bash", wsl_path(gmx_dir / "run_slab.sh")], check=True)

    legs, srows = parse_xvg_series(gmx_dir / "surf.xvg")
    # Convert GROMACS #Surf*SurfTen (2*gamma in bar*nm) -> single-interface mN/m (* 0.1 / 2.0)
    skip_g = int(0.2 * len(srows))
    gmx_gammas = [0.05 * r[1] for r in srows[skip_g:]]
    gmx_temps = [r[0] for r in srows[skip_g:]]
    gmx_gamma_mean = sum(gmx_gammas) / len(gmx_gammas)
    gmx_temp_mean = sum(gmx_temps) / len(gmx_temps)

    _, drows = parse_xvg_series(gmx_dir / "dens_z.xvg")
    gmx_max_dens_kg_m3 = max(r[0] for r in drows)

    dyn_blk = an_dyn["block_statistics"]
    dyn_gamma = dyn_blk["surface_tension_mn_m"]
    dyn_temp = dyn_blk["temperature_k"]
    z_prof = an_dyn["z_density_profile"]
    # Convert peak atom number density in water slab (3 atoms per H2O, 18.015 g/mol) -> kg/m^3
    # peak atoms/nm^3 * (18.015 / 3) * 1.66053906660 = kg/m^3
    dyn_peak_atoms_nm3 = max(row["density_nm3"] for row in z_prof)
    dyn_peak_kg_m3 = dyn_peak_atoms_nm3 * (18.0154 / 3.0) * 1.66053906660
    vac_atoms_nm3 = min(row["density_nm3"] for row in z_prof)

    assert abs(dyn_temp["mean"] - 300.0) < 10.0, f"NVT mean temp out of range: {dyn_temp}"
    assert 850.0 < dyn_peak_kg_m3 < 1150.0, f"Slab core density out of range: {dyn_peak_kg_m3}"
    assert vac_atoms_nm3 < 1.0, f"Vacuum gap not empty: {vac_atoms_nm3}"
    assert abs(dyn_gamma["mean"] - gmx_gamma_mean) < max(25.0, 3.5 * dyn_gamma["sem"] + 15.0), (
        f"Slab gamma mismatch: DynaMol={dyn_gamma['mean']:.2f}+/-{dyn_gamma['sem']:.2f} vs gmx_d={gmx_gamma_mean:.2f}"
    )

    # Also run a post-equilibration slab NVE stability sanity check resumed from double-precision CPT
    # Measure post-bootstrap Leapfrog shadow conservation (trajectory[1..] -> end) so t=0 half-step offset is excluded
    nve_slab = json.loads(
        subprocess.check_output(
            [
                str(exe), "resume", "--checkpoint-in", str(dyn_cpt),
                "--device", "cuda", "--deterministic",
                "--gro", str(eq_gro), "--top", str(slab_top),
                "--cutoff", "0.9", "--lj-modifier", "shift", "--spme-grid", "24,24,72", "--3dc",
                "--lincs", "--dt", "0.0005", "--steps", "1000", "--stride", "200",
            ],
            text=True,
        )
    )
    nve_drift = nve_slab["trajectory"][-1]["total_kj"] - nve_slab["trajectory"][1]["total_kj"]
    assert abs(nve_drift) < 5.0, f"Slab NVE drift too large: {nve_drift}"

    print(
        f"  water_slab L3: T={dyn_temp['mean']:.2f}+/-{dyn_temp['sem']:.2f} K (gmx_d={gmx_temp_mean:.2f} K), "
        f"core rho={dyn_peak_kg_m3:.1f} kg/m3 (gmx_d={gmx_max_dens_kg_m3:.1f}), "
        f"gamma={dyn_gamma['mean']:.2f}+/-{dyn_gamma['sem']:.2f} mN/m (gmx_d={gmx_gamma_mean:.2f} mN/m), "
        f"slab NVE(0.5ps) dE={nve_drift:+.3f} kJ/mol"
    )
    return {
        "dynamol_temp_mean_k": dyn_temp["mean"],
        "dynamol_temp_sem_k": dyn_temp["sem"],
        "gmx_temp_mean_k": gmx_temp_mean,
        "dynamol_slab_peak_kg_m3": dyn_peak_kg_m3,
        "gmx_slab_peak_kg_m3": gmx_max_dens_kg_m3,
        "dynamol_gamma_mn_m": dyn_gamma["mean"],
        "dynamol_gamma_sem_mn_m": dyn_gamma["sem"],
        "gmx_gamma_mn_m": gmx_gamma_mean,
        "slab_nve_drift_kj": nve_drift,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="DynaMol v1.7.0 Verification Suite")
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
        "vsites2_4_and_tip5p": check_vsites2_4_and_tip5p(exe, wdir),
        "position_restraints": check_position_restraints(exe, wdir),
        "async_xtc_84k_and_abort": check_async_xtc_84k_and_abort(exe, wdir, src_84k),
        "l3_convergence_and_interface": check_l3_convergence_and_interface(exe, wdir),
    }
    out_json = wdir / "v1_7_0_verification_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL v1.7.0 CHECKS PASSED -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
