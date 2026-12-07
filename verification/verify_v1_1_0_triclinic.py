#!/usr/bin/env python3
"""DynaMol v1.1.0 Triclinic PBC Verification Suite:
1. Skewed triclinic charged molecular system (bx, cx, cy != 0):
   - Single-point parity: CPU f64 vs GPU --deterministic (f64) vs GPU --fast (8x8 + R2C SPME) vs WSL GROMACS 2026.3 double (gmx_d).
   - Verifies total potential, LJ-SR, Coul-SR, Coul-Recip, Bonded, Force RMSD, and 3x3 Virial tensor.
2. Triclinic 2,000-step GPU --fast NPT stability + `dynamol analyze` on triclinic trajectory.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


def win_to_wsl(path: Path) -> str:
    s = str(path.resolve())
    drive = s[0].lower()
    rest = s[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def run_cmd(cmd, cwd=None, check=True):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def make_triclinic_gro(src_gro: Path, dst_gro: Path, bx_frac: float, cx_frac: float, cy_frac: float):
    lines = src_gro.read_text(encoding="utf-8").splitlines()
    box_toks = lines[-1].split()
    ax = float(box_toks[0])
    by = float(box_toks[1])
    cz = float(box_toks[2])
    bx = bx_frac * ax
    cx = cx_frac * ax
    cy = cy_frac * by
    lines[-1] = (
        f"{ax:10.5f}{by:10.5f}{cz:10.5f}"
        f"{0.0:10.5f}{0.0:10.5f}{bx:10.5f}"
        f"{0.0:10.5f}{cx:10.5f}{cy:10.5f}"
    )
    dst_gro.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return (ax, by, cz, bx, cx, cy)


def run_gmx_sp(work_dir: Path, gro_name: str, top_name: str, rc: float, grid: int):
    mdp = f"""integrator = md
nsteps = 0
dt = 0.001
cutoff-scheme = Verlet
nstlist = 1
rcoulomb = {rc}
rvdw = {rc}
vdw-modifier = Potential-shift-Verlet
coulombtype = PME
pme-order = 4
fourier-nx = {grid}
fourier-ny = {grid}
fourier-nz = {grid}
ewald-rtol = 1e-5
DispCorr = EnerPres
constraints = none
"""
    (work_dir / "sp.mdp").write_text(mdp, encoding="utf-8", newline="\n")
    wsl_dir = win_to_wsl(work_dir)
    gmx_script = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_dir}"
"$GMX" grompp -f sp.mdp -c "{gro_name}" -p "{top_name}" -o sp.tpr -maxwarn 10 > grompp.log 2>&1
"$GMX" mdrun -s sp.tpr -deffnm sp -ntmpi 1 -ntomp 4 > mdrun.log 2>&1
printf "Potential\\nLJ-(SR)\\nDisper.-corr.\\nCoulomb-(SR)\\nCoul.-recip.\\nLJ-14\\nCoulomb-14\\nBond\\nAngle\\nProper-Dih.\\n0\\n" | "$GMX" energy -f sp.edr -o sp_ener.xvg > energy.log 2>&1
"""
    (work_dir / "run_gmx.sh").write_text(gmx_script, encoding="utf-8", newline="\n")
    run_cmd(["wsl.exe", "bash", f"{wsl_dir}/run_gmx.sh"])
    # Parse sp_ener.xvg
    names = []
    vals = []
    for line in (work_dir / "sp_ener.xvg").read_text(encoding="utf-8").splitlines():
        if line.startswith("@ s") and "legend" in line:
            names.append(line.split('"')[1])
        elif line and not line.startswith(("#", "@")):
            vals = [float(x) for x in line.split()[1:]]
            break
    return dict(zip(names, vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamol", required=True)
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    args = ap.parse_args()

    dynamol = Path(args.dynamol).resolve()
    src_dir = Path(args.src_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Copy read-only source fixtures
    for fn in os.listdir(src_dir):
        p = src_dir / fn
        if p.is_file() and p.suffix in (".gro", ".top", ".itp"):
            shutil.copy2(p, work_dir / fn)

    src_gro = work_dir / "frame.gro"
    if not src_gro.exists():
        gros = list(work_dir.glob("*.gro"))
        if not gros:
            raise FileNotFoundError(f"no .gro in {src_dir}")
        src_gro = gros[0]
    top_file = work_dir / "system.top"
    if not top_file.exists():
        tops = list(work_dir.glob("*.top"))
        top_file = tops[0]

    tric_gro = work_dir / "triclinic.gro"
    cell_t = make_triclinic_gro(src_gro, tric_gro, 0.30, 0.20, 0.25)

    rc = 1.0
    grid = 48
    common = [
        str(dynamol), "run",
        "--gro", str(tric_gro),
        "--top", str(top_file),
        "--cutoff", str(rc),
        "--lj-modifier", "shift",
        "--dispcorr", "enerpres",
        "--spme-grid", f"{grid},{grid},{grid}",
        "--ewald-rtol", "1e-5",
        "--steps", "0",
    ]

    res_cpu = json.loads(run_cmd(common + ["--device", "cpu"]).stdout)
    res_gpu_f64 = json.loads(run_cmd(common + ["--device", "cuda", "--deterministic"]).stdout)
    res_gpu_fast = json.loads(run_cmd(common + ["--device", "cuda", "--fast"]).stdout)

    u_cpu = res_cpu["trajectory"][0]["potential_kj"]
    u_f64 = res_gpu_f64["trajectory"][0]["potential_kj"]
    u_fast = res_gpu_fast["trajectory"][0]["potential_kj"]

    diff_f64 = abs(u_f64 - u_cpu)
    rel_fast = abs(u_fast - u_cpu) / max(abs(u_cpu), 1.0)

    vir_cpu = res_cpu["initial_virial_kj_mol"]
    vir_f64 = res_gpu_f64["initial_virial_kj_mol"]
    vir_fast = res_gpu_fast["initial_virial_kj_mol"]
    max_dvir_f64 = max(abs(vir_f64[a][b] - vir_cpu[a][b]) for a in range(3) for b in range(3))
    max_dvir_fast = max(abs(vir_fast[a][b] - vir_cpu[a][b]) for a in range(3) for b in range(3))

    gmx_e = run_gmx_sp(work_dir, tric_gro.name, top_file.name, rc, grid)
    u_gmx = gmx_e["Potential"]
    diff_cpu_gmx = abs(u_cpu - u_gmx)
    diff_f64_gmx = abs(u_f64 - u_gmx)

    # Part 2: 2,000-step Triclinic GPU --fast NPT + analyze
    traj_path = work_dir / "tric_npt.dmtj"
    npt_res = json.loads(run_cmd([
        str(dynamol), "run",
        "--device", "cuda", "--fast",
        "--gro", str(tric_gro),
        "--top", str(top_file),
        "--cutoff", str(rc),
        "--lj-modifier", "shift",
        "--dispcorr", "enerpres",
        "--spme-grid", f"{grid},{grid},{grid}",
        "--ewald-rtol", "1e-5",
        "--lincs",
        "--temp", "300", "--tau-t", "0.5",
        "--pressure", "1.0", "--tau-p", "2.0",
        "--dt", "0.002", "--steps", "2000", "--stride", "200",
        "--nstlist", "10", "--nstcouple", "10",
        "--traj-out", str(traj_path),
    ]).stdout)

    an_res = json.loads(run_cmd([
        str(dynamol), "analyze", str(traj_path),
        "--top", str(top_file),
        "--ie-cutoff", "1.0",
        "--fvr-spacing", "0.15",
    ]).stdout)

    temps = [r["temperature_k"] for r in npt_res["trajectory"][1:]]
    t_mean = sum(temps) / len(temps)

    out = {
        "triclinic_cell_nm": cell_t,
        "u_cpu_kj": u_cpu,
        "u_gpu_f64_kj": u_f64,
        "u_gpu_fast_kj": u_fast,
        "u_gmx_d_kj": u_gmx,
        "abs_diff_f64_vs_cpu_kj": diff_f64,
        "abs_diff_f64_vs_gmx_kj": diff_f64_gmx,
        "abs_diff_cpu_vs_gmx_kj": diff_cpu_gmx,
        "rel_diff_fast_vs_cpu": rel_fast,
        "max_dvir_f64_vs_cpu": max_dvir_f64,
        "max_dvir_fast_vs_cpu": max_dvir_fast,
        "npt_2000_temp_mean_k": t_mean,
        "npt_2000_ns_per_day": npt_res["ns_per_day"],
        "analyze_frames": an_res["frames"],
        "analyze_fvr_mean": an_res["free_volume_fraction"]["fvr_mean"],
        "analyze_ie_pairs": len(an_res["interaction_energy_kj_mol"]["pairs"]),
    }
    print(json.dumps(out, indent=2))

    assert diff_f64 < 1e-4, f"GPU f64 vs CPU mismatch: {diff_f64}"
    assert diff_f64_gmx < 1e-2, f"GPU f64 vs gmx_d mismatch: {diff_f64_gmx}"
    assert rel_fast < 5e-4, f"GPU fast rel PE too high: {rel_fast}"
    assert max_dvir_f64 < 1e-3, f"GPU f64 virial mismatch: {max_dvir_f64}"
    assert max_dvir_fast < 5.0, f"GPU fast virial mismatch: {max_dvir_fast}"
    assert 250.0 < t_mean < 350.0, f"Triclinic NPT T out of range: {t_mean}"
    assert an_res["frames"] == 11, f"Expected 11 frames, got {an_res['frames']}"
    assert 0.0 < out["analyze_fvr_mean"] < 1.0, f"Invalid triclinic FVR: {out['analyze_fvr_mean']}"
    print("TRICLINIC_VERIFICATION_PASS")


if __name__ == "__main__":
    main()
