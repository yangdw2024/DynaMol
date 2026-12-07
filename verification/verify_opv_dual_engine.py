"""Generic binary/ternary OPV thin-film dual-engine (DynaMol GPU vs WSL GROMACS 2026.3 double)
verification and morphology analysis script (zero molecule/system hardcoding).

Works on ANY GROMACS `.gro` + `.top` + `.itp` binary or ternary OPV thin-film system:
  python verification/verify_opv_dual_engine.py [--gro <frame.gro> --top <system.top> --evap-template CF]

Defaults to the isolated `.cache/runs/opv-paper-wen2025/` fixture if `--gro/--top` are omitted.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import sys


def run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout)


def run_wsl_gmx_d(work_dir: pathlib.Path, n_atoms: int, spme_grid: tuple[int, int, int], wall_type: str):
    nx, ny, nz = spme_grid
    mdp = f"""integrator               = md
nsteps                   = 0
dt                       = 0.002
cutoff-scheme            = Verlet
nstlist                  = 1
rlist                    = 1.2
coulombtype              = PME
rcoulomb                 = 1.2
coulomb-modifier         = Potential-shift-Verlet
ewald-rtol               = 1e-5
fourier-nx               = {nx}
fourier-ny               = {ny}
fourier-nz               = {nz}
pme-order                = 4
ewald-geometry           = 3dc
vdwtype                  = Cut-off
rvdw                     = 1.2
vdw-modifier             = Potential-shift-Verlet
pbc                      = xy
nwall                    = 2
wall-atomtype            = {wall_type} {wall_type}
wall-type                = 9-3
wall-r-linpot            = 0.2
wall-density             = 10 10
wall-ewald-zfac          = 3
constraints              = none
nstfout                  = 1
nstenergy                = 1
"""
    (work_dir / "dual_point.mdp").write_text(mdp, encoding="utf-8", newline="\n")
    wsl_dir = "/mnt/" + work_dir.drive[0].lower() + work_dir.as_posix()[2:]
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_dir}"
"$GMX" grompp -f dual_point.mdp -c frame.gro -p system.top -o dual_point.tpr -maxwarn 5 >/dev/null 2>&1
"$GMX" mdrun -s dual_point.tpr -deffnm dual_point -ntmpi 1 -ntomp 1 -nb cpu -pme cpu >/dev/null 2>&1
printf "Potential\\nVir-XX\\nVir-YY\\nVir-ZZ\\nVir-XY\\nVir-XZ\\nVir-YZ\\n0\\n" | "$GMX" energy -f dual_point.edr -o dual_energy.xvg -dp >/dev/null 2>&1
"""
    (work_dir / "run_dual_gmx.sh").write_text(sh, encoding="utf-8", newline="\n")
    proc = subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", f"{wsl_dir}/run_dual_gmx.sh"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL gmx_d failed:\n{proc.stderr}\n{proc.stdout}")

    names, vals = [], []
    for line in (work_dir / "dual_energy.xvg").read_text(encoding="utf-8").splitlines():
        if line.startswith("@ s") and "legend" in line:
            m = re.search(r'"([^"]+)"', line)
            if m:
                names.append(m.group(1))
        elif line and not line.startswith(("#", "@")):
            vals = [float(x) for x in line.split()[1:]]
            break
    energies = dict(zip(names, vals))

    trr_bytes = (work_dir / "dual_point.trr").read_bytes()
    raw_f = struct.unpack(f">{n_atoms * 3}d", trr_bytes[-(n_atoms * 3 * 8):])
    forces = [[raw_f[3 * i], raw_f[3 * i + 1], raw_f[3 * i + 2]] for i in range(n_atoms)]
    return energies, forces


def main() -> int:
    ap = argparse.ArgumentParser(description="Generic binary/ternary OPV dual-engine verification")
    ap.add_argument("--gro", type=pathlib.Path, default=None)
    ap.add_argument("--top", type=pathlib.Path, default=None)
    ap.add_argument("--spme-grid", default="32,32,96")
    ap.add_argument("--wall-type", default="c3")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--evap-z", type=float, default=6.0)
    ap.add_argument("--evap-template", default="CF")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    exe = root / ".cache" / "cargo_target" / "release" / ("dynamol.exe" if sys.platform == "win32" else "dynamol")
    if not exe.exists():
        raise FileNotFoundError(f"Missing CLI binary: {exe}")

    src_dir = root / ".cache" / "runs" / "opv-paper-wen2025"
    gro_in = args.gro or (src_dir / "frame.gro")
    top_in = args.top or (src_dir / "system.top")
    if not gro_in.exists() or not top_in.exists():
        raise FileNotFoundError(f"Missing input .gro/.top: {gro_in}, {top_in}")

    # Isolate in .cache/runs/dual-engine-verify so external research directories remain strictly read-only
    work_dir = root / ".cache" / "runs" / "dual-engine-verify"
    work_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gro_in, work_dir / "frame.gro")
    shutil.copy2(top_in, work_dir / "system.top")
    for itp in top_in.parent.glob("*.itp"):
        shutil.copy2(itp, work_dir / itp.name)

    n_atoms = int((work_dir / "frame.gro").read_text(encoding="utf-8").splitlines()[1].strip())
    grid_tuple = tuple(int(x) for x in args.spme_grid.split(","))
    assert len(grid_tuple) == 3

    common = [
        "--gro", str(work_dir / "frame.gro"),
        "--top", str(work_dir / "system.top"),
        "--cutoff", "1.2",
        "--spme-grid", args.spme_grid,
        "--ewald-zfac", "3.0",
        "--3dc",
        "--z-walls",
        "--wall-type", args.wall_type,
        "--wall-density", "10.0",
        "--wall-r-linpot", "0.2",
    ]

    print(f"[1] Running WSL gmx_d reference ({n_atoms} atoms)...")
    gmx_e, gmx_f = run_wsl_gmx_d(work_dir, n_atoms, grid_tuple, args.wall_type)

    print("[2] Running DynaMol GPU --deterministic & --fast single-point parity (energy, forces, virial)...")
    dy_det = run_json([str(exe), "run", "--device", "cuda", "--deterministic", "--steps", "0", "--print-forces"] + common)
    dy_fast = run_json([str(exe), "run", "--device", "cuda", "--fast", "--steps", "0", "--print-forces"] + common)

    du_gmx = abs(dy_det["initial_energies_kj_mol"]["total_potential"] - gmx_e["Potential"])
    f_det = dy_det["initial_forces_kj_mol_nm"]
    f_rmsd_gmx = math.sqrt(sum((f_det[i][a] - gmx_f[i][a]) ** 2 for i in range(n_atoms) for a in range(3)) / (3 * n_atoms))
    vd = dy_det["initial_virial_kj_mol"]
    vf = dy_fast["initial_virial_kj_mol"]
    gmx_v = [gmx_e["Vir-XX"], gmx_e["Vir-YY"], gmx_e["Vir-ZZ"], gmx_e["Vir-XY"], gmx_e["Vir-XZ"], gmx_e["Vir-YZ"]]
    det_v = [vd[0][0], vd[1][1], vd[2][2], vd[0][1], vd[0][2], vd[1][2]]
    fst_v = [vf[0][0], vf[1][1], vf[2][2], vf[0][1], vf[0][2], vf[1][2]]
    max_vir_gmx = max(abs(a - b) for a, b in zip(det_v, gmx_v))
    max_vir_fast = max(abs(a - b) for a, b in zip(det_v, fst_v))
    rel_u_fast = abs(dy_fast["initial_energies_kj_mol"]["total_potential"] - dy_det["initial_energies_kj_mol"]["total_potential"]) / max(abs(gmx_e["Potential"]), 1.0)
    print(f"    GPU det vs gmx_d : |dU|={du_gmx:.3e} kJ/mol, Force RMSD={f_rmsd_gmx:.3e}, max|dVir|={max_vir_gmx:.3e} kJ/mol")
    print(f"    GPU fast vs det  : rel_U={rel_u_fast:.3e}, max|dVir|={max_vir_fast:.3e} kJ/mol")
    assert du_gmx < 1e-4 and f_rmsd_gmx < 1e-3 and max_vir_gmx < 0.1
    assert rel_u_fast < 1e-5 and max_vir_fast < 0.05

    print(f"[3] Running DynaMol GPU --fast {args.steps}-step NPT (exact GPU virial C-rescale) + LINCS + evaporation...")
    traj = work_dir / "opv_dual.dmtj"
    cpt = work_dir / "opv_dual.cpt"
    dy_md = run_json(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--steps", str(args.steps), "--stride", str(args.stride),
            "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic",
            "--evap-z", str(args.evap_z), "--evap-every", str(args.stride), "--evap-template", args.evap_template,
            "--traj-out", str(traj), "--checkpoint-out", str(cpt),
        ]
        + common
    )
    print(
        f"    atoms: {dy_md['atoms_initial']} -> {dy_md['atoms_final']}, "
        f"ms/step={dy_md['ms_per_step']:.3f}, ns/day={dy_md['ns_per_day']:.2f}, vram={dy_md['peak_vram_mib']:.1f} MiB"
    )

    print("[4] Exporting (.gro/.pdb) and running binary/ternary OPV morphology analysis...")
    exp_pdb = run_json([str(exe), "export", str(traj), "--out", str(work_dir / "opv_vis"), "--format", "pdb", "--gro", str(work_dir / "frame.gro"), "--top", str(work_dir / "system.top")])
    ana = run_json([str(exe), "analyze", str(traj), "--top", str(work_dir / "system.top"), "--z-bins", "16"])
    print(f"    exported PDB files : {len(exp_pdb['exported_files'])}")
    print(f"    orientation (face-on/edge-on/P2): {ana['orientation_by_template']}")
    print(f"    component distribution & interface share: {list(ana['component_distribution'].keys())}")
    print(f"    pi-pi stacking peak: {ana['pi_pi_stacking_peak']}")
    print(f"    time_series frames : {len(ana['time_series'])}")
    assert len(ana["orientation_by_template"]) >= 1
    assert len(ana["component_distribution"]) >= 2
    assert len(ana["time_series"]) == ana["frames"]

    (work_dir / "dual_engine_report.json").write_text(
        json.dumps({"gmx_vs_gpu": {"du": du_gmx, "f_rmsd": f_rmsd_gmx, "max_vir_gmx": max_vir_gmx, "max_vir_fast": max_vir_fast}, "md": dy_md, "morphology": ana}, indent=2),
        encoding="utf-8",
    )
    print("ALL GENERIC BINARY/TERNARY OPV DUAL-ENGINE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
