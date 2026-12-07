"""Round 1 end-to-end verification on a 46-atom real charged OPV mini-film (1 DIO + 4 CF):
1. Builds isolated 46-atom OPV mini-film from read-only OPV copy in .cache/runs/m5-opv-158k/
2. Runs WSL GROMACS 2026.3 double (gmx_d) with PME + 3dc + dual 9-3 Z-walls
3. Runs DynaMol `dynamol run --steps 0` and compares every energy component & max force diff
4. Runs DynaMol NVT + NPT + bit-exact checkpoint `dynamol resume` verification
"""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".cache/runs/m5-opv-158k"
RUN = ROOT / ".cache/runs/round1-opv-mini"
EXE = ROOT / ".cache/cargo_target/release/dynamol.exe"


def build_fixture():
    RUN.mkdir(parents=True, exist_ok=True)
    for name in ("DIO.itp", "CF.itp"):
        shutil.copy2(SRC / name, RUN / name)

    src_gro = (SRC / "evap_100.gro").read_text(encoding="utf-8").splitlines()
    src_top = (SRC / "evap_100.top").read_text(encoding="utf-8").splitlines()

    dio_lines = src_gro[2 + 81801 : 2 + 81827]
    cf_lines = src_gro[2 + 83023 : 2 + 83043]

    def shift_mol(lines, target_xyz):
        coords = [[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines]
        c0 = [sum(p[k] for p in coords) / len(coords) for k in range(3)]
        out = []
        for l, p in zip(lines, coords):
            nx, ny, nz = (p[k] - c0[k] + target_xyz[k] for k in range(3))
            out.append(f"{l[:20]}{nx:8.3f}{ny:8.3f}{nz:8.3f}")
        return out

    shifted = []
    shifted += shift_mol(dio_lines, [2.0, 2.0, 3.0])
    shifted += shift_mol(cf_lines[0:5], [1.2, 1.2, 0.85])
    shifted += shift_mol(cf_lines[5:10], [2.8, 2.8, 5.15])
    shifted += shift_mol(cf_lines[10:15], [1.2, 2.8, 2.20])
    shifted += shift_mol(cf_lines[15:20], [2.8, 1.2, 3.80])

    gro_out = ["Real charged OPV mini-film (1 DIO + 4 CF)", f"{len(shifted):5d}"]
    for idx, l in enumerate(shifted, 1):
        gro_out.append(f"{l[:15]}{idx:5d}{l[20:]}")
    gro_out.append("   4.00000   4.00000   6.00000")
    (RUN / "frame.gro").write_text("\n".join(gro_out) + "\n", encoding="utf-8")

    top_out = []
    for l in src_top:
        if l.strip().startswith("#include"):
            continue
        if l.strip().startswith("[ system ]"):
            break
        top_out.append(l)
    top_out += [
        '#include "DIO.itp"',
        '#include "CF.itp"',
        "[ system ]",
        "OPV mini-film 1 DIO + 4 CF",
        "[ molecules ]",
        "DIO 1",
        "CF 4",
    ]
    (RUN / "system.top").write_text("\n".join(top_out) + "\n", encoding="utf-8")

    mdp = """integrator = md
nsteps = 0
dt = 0.002
nstxout = 1
nstfout = 1
cutoff-scheme = Verlet
rlist = 1.2
coulombtype = PME
rcoulomb = 1.2
coulomb-modifier = Potential-shift-Verlet
rvdw = 1.2
vdw-modifier = Potential-shift-Verlet
DispCorr = no
ewald-rtol = 1e-5
pme-order = 4
fourier-nx = 32
fourier-ny = 32
fourier-nz = 64
pbc = xy
nwall = 2
wall-atomtype = WALL WALL
wall-type = 9-3
wall-density = 10 10
wall-r-linpot = 0.2
ewald-geometry = 3dc
wall-ewald-zfac = 3
"""
    (RUN / "point.mdp").write_text(mdp, encoding="utf-8")


def run_gmx():
    sh = """#!/usr/bin/env bash
set -euo pipefail
root="$HOME/.local/share/dynamol-wsl"
g="$root/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib" GMXLIB="$g/gromacs/share/gromacs/top" GMX_MAXBACKUP=-1 OMP_NUM_THREADS=1
work="/mnt/e/YDW/DynaMol/.cache/runs/round1-opv-mini"
cd "$work"
exe="$g/gmx-double/bin/gmx_d"
"$exe" grompp -f point.mdp -c frame.gro -p system.top -o ref.tpr -pp resolved.top >grompp.log 2>&1
"$exe" mdrun -s ref.tpr -deffnm ref -ntmpi 1 -ntomp 1 -nb cpu -pin off >mdrun.log 2>&1
printf 'Bond\\nAngle\\nProper-Dih.\\nLJ-14\\nCoulomb-14\\nLJ-(SR)\\nCoulomb-(SR)\\nCoul.-recip.\\nPotential\\n0\\n' | "$exe" energy -f ref.edr -o energies.xvg -dp >energy.log 2>&1
printf '0\\n' | "$exe" traj -f ref.trr -s ref.tpr -of forces.xvg -fp -xvg none >traj.log 2>&1
"""
    (RUN / "run_gmx.sh").write_text(sh, encoding="utf-8", newline="\n")
    subprocess.check_call(["wsl", "-d", "Ubuntu", "--", "bash", "/mnt/e/YDW/DynaMol/.cache/runs/round1-opv-mini/run_gmx.sh"])

    labels = []
    values = None
    for line in (RUN / "energies.xvg").read_text(encoding="utf-8").splitlines():
        if "legend" in line and '"' in line:
            labels.append(line.split('"')[1])
        elif line.strip() and not line.startswith(("#", "@")):
            values = [float(x) for x in line.split()][1:]
    gmx_e = dict(zip(labels, values))
    gmx_f = [float(x) for x in (RUN / "forces.xvg").read_text(encoding="utf-8").split()][1:]
    return gmx_e, gmx_f


def run_dynamol(cmd_args):
    out = subprocess.check_output([str(EXE)] + cmd_args, text=True)
    return json.loads(out)


def main():
    build_fixture()
    gmx_e, gmx_f = run_gmx()

    common = [
        "--gro", str(RUN / "frame.gro"),
        "--top", str(RUN / "system.top"),
        "--cutoff", "1.2",
        "--lj-modifier", "shift",
        "--spme-grid", "32,32,64",
        "--ewald-rtol", "1e-5",
        "--ewald-zfac", "3.0",
        "--3dc",
        "--z-walls",
        "--wall-density", "10.0",
        "--wall-r-linpot", "0.2",
        "--wall-type", "WALL",
    ]
    dm0 = run_dynamol(["run"] + common + ["--steps", "0", "--print-forces"])
    de = dm0["initial_energies_kj_mol"]
    dm_f = [v for row in dm0["initial_forces_kj_mol_nm"] for v in row]

    # Compare component-by-component (note: GROMACS sums 3dc into Coul. recip. and walls into LJ (SR) or separate)
    dm_coul_total = de["coul_direct"] + de["coul_recip"] + de["coul_self"] + de["coul_excl_14"] + de["slab_3dc"]
    gmx_coul_total = gmx_e["Coulomb (SR)"] + gmx_e["Coulomb-14"] + gmx_e["Coul. recip."]
    dm_lj_total = de["lj_sr"] + de["z_walls"]

    comparisons = {
        "Bond": (de["bond"], gmx_e["Bond"]),
        "Angle": (de["angle"], gmx_e["Angle"]),
        "Proper Dih.": (de["proper_dih"], gmx_e["Proper Dih."]),
        "LJ-14": (de["lj_14"], gmx_e["LJ-14"]),
        "LJ(SR)+Walls": (dm_lj_total, gmx_e["LJ (SR)"]),
        "Coul_Total(SR+14+Recip+3dc)": (dm_coul_total, gmx_coul_total),
        "Total_Potential": (de["total_potential"], gmx_e["Potential"]),
    }
    max_f_diff = max(abs(a - b) for a, b in zip(dm_f, gmx_f))
    f_rmsd = math.sqrt(sum((a - b) ** 2 for a, b in zip(dm_f, gmx_f)) / len(dm_f))

    # 2. NVT + NPT + Bit-exact checkpoint resume test
    cpt = RUN / "mid.cpt"
    full_20 = run_dynamol(
        ["run"] + common + ["--steps", "20", "--stride", "10", "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic", "--seed", "12345"]
    )
    _part1 = run_dynamol(
        ["run"] + common + ["--steps", "10", "--stride", "10", "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic", "--seed", "12345", "--checkpoint-out", str(cpt)]
    )
    part2 = run_dynamol(
        ["resume"] + common + ["--steps", "10", "--stride", "10", "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic", "--checkpoint-in", str(cpt)]
    )
    resume_pot_diff = abs(full_20["trajectory"][-1]["potential_kj"] - part2["trajectory"][-1]["potential_kj"])
    resume_box_diff = max(abs(a - b) for a, b in zip(full_20["final_box_diag_nm"], part2["final_box_diag_nm"]))

    report = {
        "atoms": dm0["atoms"],
        "energy_comparison_kj_mol": {
            k: {"dynamol": d, "gromacs": g, "abs_diff": abs(d - g)}
            for k, (d, g) in comparisons.items()
        },
        "force_rmsd_kj_mol_nm": f_rmsd,
        "force_max_abs_kj_mol_nm": max_f_diff,
        "npt_20step_final_T_K": full_20["trajectory"][-1]["temperature_k"],
        "npt_20step_final_box_nm": full_20["final_box_diag_nm"],
        "checkpoint_resume_bit_exact_pot_diff": resume_pot_diff,
        "checkpoint_resume_bit_exact_box_diff": resume_box_diff,
    }
    print(json.dumps(report, indent=2))
    assert resume_pot_diff == 0.0, f"resume potential mismatch: {resume_pot_diff}"
    assert resume_box_diff == 0.0, f"resume box mismatch: {resume_box_diff}"


if __name__ == "__main__":
    main()
