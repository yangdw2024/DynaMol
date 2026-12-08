"""Round 1 end-to-end verification on a 239-atom real charged OPV NFA mini-film (1 L8B + 1 DIO + 4 CF):
1. Builds isolated 239-atom OPV film (with 42 real impropers, 614+ propers, real partial charges)
   from the isolated copy in .cache/runs/m5-opv-158k/ (never touching read-only original data)
2. Runs WSL GROMACS 2026.3 double (gmx_d) with PME + 3dc + dual 9-3 Z-walls
3. Runs DynaMol `dynamol run --steps 0` and compares EVERY energy component, all 717 forces, & virial
4. Runs DynaMol NVT + semi-isotropic NPT + LINCS + bit-exact checkpoint `dynamol resume` verification
"""
import json
import math
import shutil
import subprocess
from pathlib import Path


def win_to_wsl(p: Path) -> str:
    s = p.resolve().as_posix()
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".cache/runs/m5-opv-158k"
RUN = ROOT / ".cache/runs/round1-opv-239"
EXE = ROOT / ".cache/cargo_target/release/dynamol.exe"


def build_fixture():
    RUN.mkdir(parents=True, exist_ok=True)
    for name in ("L8B.itp", "DIO.itp", "CF.itp"):
        shutil.copy2(SRC / name, RUN / name)

    src_gro = (SRC / "evap_100.gro").read_text(encoding="utf-8").splitlines()
    src_top = (SRC / "evap_100.top").read_text(encoding="utf-8").splitlines()

    # Segment boundaries (1-based): L8B starts at 43781 (193 atoms), DIO at 81802 (26), CF at 83024 (5 each)
    l8b_lines = src_gro[2 + 43780 : 2 + 43780 + 193]
    dio_lines = src_gro[2 + 81801 : 2 + 81801 + 26]
    cf_lines = src_gro[2 + 83023 : 2 + 83023 + 20]

    def unwrap_and_shift(lines, box_old, target_xyz):
        coords = [[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines]
        # Unwrap relative to first atom to keep molecule whole
        ref = coords[0][:]
        unwrapped = [ref[:]]
        for p in coords[1:]:
            u = []
            for k in range(3):
                d = p[k] - ref[k]
                d -= box_old[k] * round(d / box_old[k])
                u.append(ref[k] + d)
            unwrapped.append(u)
        c0 = [sum(p[k] for p in unwrapped) / len(unwrapped) for k in range(3)]
        out = []
        for l, p in zip(lines, unwrapped):
            nx, ny, nz = (p[k] - c0[k] + target_xyz[k] for k in range(3))
            out.append(f"{l[:20]}{nx:8.3f}{ny:8.3f}{nz:8.3f}")
        return out

    old_box = [float(x) for x in src_gro[-1].split()[:3]]
    shifted = []
    shifted += unwrap_and_shift(l8b_lines, old_box, [3.0, 3.0, 4.0])
    shifted += unwrap_and_shift(dio_lines, old_box, [1.5, 1.5, 2.2])
    shifted += unwrap_and_shift(cf_lines[0:5], old_box, [1.2, 4.5, 0.85])
    shifted += unwrap_and_shift(cf_lines[5:10], old_box, [4.8, 4.5, 7.15])
    shifted += unwrap_and_shift(cf_lines[10:15], old_box, [4.8, 1.5, 2.50])
    shifted += unwrap_and_shift(cf_lines[15:20], old_box, [1.5, 4.5, 5.50])

    gro_out = ["Real charged OPV NFA mini-film (1 L8B + 1 DIO + 4 CF)", f"{len(shifted):5d}"]
    for idx, l in enumerate(shifted, 1):
        gro_out.append(f"{l[:15]}{idx:5d}{l[20:]}")
    gro_out.append("   6.00000   6.00000   8.00000")
    (RUN / "frame.gro").write_text("\n".join(gro_out) + "\n", encoding="utf-8")

    top_out = []
    for l in src_top:
        if l.strip().startswith("#include"):
            continue
        if l.strip().startswith("[ system ]"):
            break
        top_out.append(l)
    top_out += [
        '#include "L8B.itp"',
        '#include "DIO.itp"',
        '#include "CF.itp"',
        "[ system ]",
        "OPV NFA mini-film 1 L8B + 1 DIO + 4 CF",
        "[ molecules ]",
        "L8B 1",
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
    wsl_run = win_to_wsl(RUN)
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
root="$HOME/.local/share/dynamol-wsl"
g="$root/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib" GMXLIB="$g/gromacs/share/gromacs/top" GMX_MAXBACKUP=-1 OMP_NUM_THREADS=1
work="{wsl_run}"
cd "$work"
exe="$g/gmx-double/bin/gmx_d"
"$exe" grompp -f point.mdp -c frame.gro -p system.top -o ref.tpr -pp resolved.top >grompp.log 2>&1
"$exe" mdrun -s ref.tpr -deffnm ref -ntmpi 1 -ntomp 1 -nb cpu -pin off >mdrun.log 2>&1
printf 'Bond\\nAngle\\nProper-Dih.\\nPer.-Imp.-Dih.\\nLJ-14\\nCoulomb-14\\nLJ-(SR)\\nCoulomb-(SR)\\nCoul.-recip.\\nPotential\\nVir-XX\\nVir-XY\\nVir-XZ\\nVir-YX\\nVir-YY\\nVir-YZ\\nVir-ZX\\nVir-ZY\\nVir-ZZ\\n0\\n' | "$exe" energy -f ref.edr -o energies.xvg -dp >energy.log 2>&1
printf '0\\n' | "$exe" traj -f ref.trr -s ref.tpr -of forces.xvg -fp -xvg none >traj.log 2>&1
"""
    (RUN / "run_gmx.sh").write_text(sh, encoding="utf-8", newline="\n")
    subprocess.check_call(
        ["wsl", "-d", "Ubuntu", "--", "bash", f"{wsl_run}/run_gmx.sh"]
    )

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
    dm_v = dm0["initial_virial_kj_mol"]

    dm_coul_sr_rec = de["coul_direct"] + de["coul_recip"] + de["coul_self"] + de["coul_excl"] + de["slab_3dc"]
    gmx_coul_sr_rec = gmx_e["Coulomb (SR)"] + gmx_e["Coul. recip."]
    dm_lj_total = de["lj_sr"] + de["z_walls"]

    comparisons = {
        "Bond": (de["bond"], gmx_e["Bond"]),
        "Angle": (de["angle"], gmx_e["Angle"]),
        "Proper Dih.": (de["proper_dih"], gmx_e["Proper Dih."]),
        "Per. Imp. Dih.": (de["improper_dih"], gmx_e["Per. Imp. Dih."]),
        "LJ-14": (de["lj_14"], gmx_e["LJ-14"]),
        "Coulomb-14": (de["coul_14"], gmx_e["Coulomb-14"]),
        "LJ(SR)+Walls": (dm_lj_total, gmx_e["LJ (SR)"]),
        "Coul(SR+Recip+3dc)": (dm_coul_sr_rec, gmx_coul_sr_rec),
        "Total_Potential": (de["total_potential"], gmx_e["Potential"]),
    }

    vir_keys = [
        ("Vir-XX", 0, 0), ("Vir-XY", 0, 1), ("Vir-XZ", 0, 2),
        ("Vir-YX", 1, 0), ("Vir-YY", 1, 1), ("Vir-YZ", 1, 2),
        ("Vir-ZX", 2, 0), ("Vir-ZY", 2, 1), ("Vir-ZZ", 2, 2),
    ]
    vir_comp = {
        k: {"dynamol": dm_v[r][c], "gromacs": gmx_e[k], "abs_diff": abs(dm_v[r][c] - gmx_e[k])}
        for k, r, c in vir_keys
    }
    max_vir_xy_diff = max(vir_comp[k]["abs_diff"] for k in ("Vir-XX", "Vir-XY", "Vir-YX", "Vir-YY"))
    max_f_diff = max(abs(a - b) for a, b in zip(dm_f, gmx_f))
    f_rmsd = math.sqrt(sum((a - b) ** 2 for a, b in zip(dm_f, gmx_f)) / len(dm_f))

    # NVT + semi-isotropic NPT + LINCS + bit-exact checkpoint resume
    cpt = RUN / "mid.cpt"
    full_20 = run_dynamol(
        ["run"] + common + ["--steps", "20", "--stride", "10", "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic", "--seed", "12345"]
    )
    _p1 = run_dynamol(
        ["run"] + common + ["--steps", "10", "--stride", "10", "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic", "--seed", "12345", "--checkpoint-out", str(cpt)]
    )
    p2 = run_dynamol(
        ["resume"] + common + ["--steps", "10", "--stride", "10", "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic", "--checkpoint-in", str(cpt)]
    )
    resume_pot_diff = abs(full_20["trajectory"][-1]["potential_kj"] - p2["trajectory"][-1]["potential_kj"])
    resume_box_diff = max(abs(a - b) for a, b in zip(full_20["final_box_diag_nm"], p2["final_box_diag_nm"]))

    report = {
        "atoms": dm0["atoms"],
        "energy_comparison_kj_mol": {
            k: {"dynamol": d, "gromacs": g, "abs_diff": abs(d - g)}
            for k, (d, g) in comparisons.items()
        },
        "virial_comparison_kj_mol": vir_comp,
        "virial_xy_max_abs_diff": max_vir_xy_diff,
        "force_rmsd_kj_mol_nm": f_rmsd,
        "force_max_abs_kj_mol_nm": max_f_diff,
        "npt_20step_final_T_K": full_20["trajectory"][-1]["temperature_k"],
        "npt_20step_final_box_nm": full_20["final_box_diag_nm"],
        "checkpoint_resume_bit_exact_pot_diff": resume_pot_diff,
        "checkpoint_resume_bit_exact_box_diff": resume_box_diff,
    }
    print(json.dumps(report, indent=2))

    # Strict assertions
    for k, (d, g) in comparisons.items():
        rel = abs(d - g) / max(abs(g), 1.0)
        assert rel < 1e-6, f"{k} mismatch: d={d}, g={g}, rel={rel}"
    assert f_rmsd < 1e-4, f"force RMSD too high: {f_rmsd}"
    assert resume_pot_diff == 0.0 and resume_box_diff == 0.0, "checkpoint resume not bit-exact!"


if __name__ == "__main__":
    main()
