#!/usr/bin/env python3
"""DynaMol v1.2.0 Feature Verification Suite:
1. OPLS-AA geometric combination rule (comb-rule = 3): GPU f64 & --fast vs CPU f64 & WSL gmx_d.
2. GPU LJ ForceSwitch (r_switch = 0.8, rc = 1.0): GPU f64 & --fast vs CPU f64 & WSL gmx_d.
3. Anisotropic 3x3 C-rescale (--anisotropic) on skewed triclinic box + direct native --traj-out .xtc + gmx_d check.
4. Cross-version M4 evaporation continuous MSD via stable surviving_mol_ids.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


def win_to_wsl(path: Path) -> str:
    s = str(path.resolve())
    return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"


def run_cmd(cmd, check=True):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def run_gmx_sp(work_dir: Path, tag: str, gro_name: str, top_name: str, vdw_mod: str, rswitch: float | None):
    sw_line = f"rvdw-switch = {rswitch}\n" if rswitch is not None else ""
    mdp = f"""integrator = md
nsteps = 0
dt = 0.001
cutoff-scheme = Verlet
nstlist = 1
rcoulomb = 1.0
rvdw = 1.0
vdw-modifier = {vdw_mod}
{sw_line}coulombtype = PME
pme-order = 4
fourier-nx = 32
fourier-ny = 32
fourier-nz = 32
ewald-rtol = 1e-5
DispCorr = EnerPres
constraints = none
"""
    (work_dir / f"{tag}.mdp").write_text(mdp, encoding="utf-8", newline="\n")
    wsl_dir = win_to_wsl(work_dir)
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_dir}"
"$GMX" grompp -f "{tag}.mdp" -c "{gro_name}" -p "{top_name}" -o "{tag}.tpr" -maxwarn 10 > "{tag}_grompp.log" 2>&1
"$GMX" mdrun -s "{tag}.tpr" -deffnm "{tag}" -ntmpi 1 -ntomp 4 > "{tag}_mdrun.log" 2>&1
printf "Potential\\nLJ-(SR)\\nLJ-14\\nDisper.-corr.\\n0\\n" | "$GMX" energy -f "{tag}.edr" -o "{tag}_ener.xvg" > "{tag}_ener.log" 2>&1
"""
    (work_dir / f"run_{tag}.sh").write_text(sh, encoding="utf-8", newline="\n")
    run_cmd(["wsl.exe", "bash", f"{wsl_dir}/run_{tag}.sh"])
    names, vals = [], []
    for line in (work_dir / f"{tag}_ener.xvg").read_text(encoding="utf-8").splitlines():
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

    exe = Path(args.dynamol).resolve()
    src_dir = Path(args.src_dir).resolve()
    wd = Path(args.work_dir).resolve()
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)
    for fn in src_dir.iterdir():
        if fn.is_file() and fn.suffix in (".gro", ".top", ".itp"):
            shutil.copy2(fn, wd / fn.name)

    gro = wd / "frame.gro"
    top_lb = wd / "system.top"

    # Build comb-rule = 3 (OPLS-AA geometric) copy of system.top
    top_txt = top_lb.read_text(encoding="utf-8")
    top_opls_txt = re.sub(
        r"(\[\s*defaults\s*\][^\[]*?\b1\s+)2(\s+yes)",
        r"\g<1>3\g<2>",
        top_txt,
        count=1,
        flags=re.S | re.I,
    )
    assert top_opls_txt != top_txt, "failed to patch comb-rule to 3"
    top_opls = wd / "system_opls.top"
    top_opls.write_text(top_opls_txt, encoding="utf-8")

    # 1. OPLS-AA comb-rule = 3 verification
    base_opls = [
        str(exe), "run", "--gro", str(gro), "--top", str(top_opls),
        "--cutoff", "1.0", "--lj-modifier", "shift", "--dispcorr", "enerpres",
        "--spme-grid", "32,32,32", "--ewald-rtol", "1e-5", "--steps", "0",
    ]
    r_opls_cpu = json.loads(run_cmd(base_opls + ["--device", "cpu"]).stdout)
    r_opls_f64 = json.loads(run_cmd(base_opls + ["--device", "cuda", "--deterministic"]).stdout)
    r_opls_fast = json.loads(run_cmd(base_opls + ["--device", "cuda", "--fast"]).stdout)
    g_opls = run_gmx_sp(wd, "opls", "frame.gro", "system_opls.top", "Potential-shift-Verlet", None)

    u_opls_cpu = r_opls_cpu["trajectory"][0]["potential_kj"]
    u_opls_f64 = r_opls_f64["trajectory"][0]["potential_kj"]
    u_opls_fast = r_opls_fast["trajectory"][0]["potential_kj"]
    u_opls_gmx = g_opls["Potential"]

    # 2. GPU ForceSwitch (r_switch = 0.8, rc = 1.0) verification
    base_fsw = [
        str(exe), "run", "--gro", str(gro), "--top", str(top_lb),
        "--cutoff", "1.0", "--lj-modifier", "force-switch", "--lj-rswitch", "0.8",
        "--dispcorr", "enerpres", "--spme-grid", "32,32,32", "--ewald-rtol", "1e-5", "--steps", "0",
    ]
    r_fsw_cpu = json.loads(run_cmd(base_fsw + ["--device", "cpu"]).stdout)
    r_fsw_f64 = json.loads(run_cmd(base_fsw + ["--device", "cuda", "--deterministic"]).stdout)
    r_fsw_fast = json.loads(run_cmd(base_fsw + ["--device", "cuda", "--fast"]).stdout)
    g_fsw = run_gmx_sp(wd, "fsw", "frame.gro", "system.top", "Force-switch", 0.8)

    u_fsw_cpu = r_fsw_cpu["trajectory"][0]["potential_kj"]
    u_fsw_f64 = r_fsw_f64["trajectory"][0]["potential_kj"]
    u_fsw_fast = r_fsw_fast["trajectory"][0]["potential_kj"]
    u_fsw_gmx = g_fsw["Potential"]

    # 3. Anisotropic 3x3 C-rescale on skewed triclinic cell + native direct .xtc output
    lines = gro.read_text(encoding="utf-8").splitlines()
    ax, by, cz = [float(x) for x in lines[-1].split()[:3]]
    bx, cx, cy = 0.25 * ax, 0.15 * ax, 0.20 * by
    lines[-1] = f"{ax:10.5f}{by:10.5f}{cz:10.5f}{0.0:10.5f}{0.0:10.5f}{bx:10.5f}{0.0:10.5f}{cx:10.5f}{cy:10.5f}"
    tric_gro = wd / "tric_aniso.gro"
    tric_gro.write_text("\n".join(lines) + "\n", encoding="utf-8")

    aniso_xtc = wd / "aniso_direct.xtc"
    r_aniso = json.loads(run_cmd([
        str(exe), "run", "--device", "cuda", "--fast",
        "--gro", str(tric_gro), "--top", str(top_lb),
        "--cutoff", "1.0", "--lj-modifier", "force-switch", "--lj-rswitch", "0.8",
        "--dispcorr", "enerpres", "--spme-grid", "32,32,32", "--ewald-rtol", "1e-5",
        "--lincs", "--temp", "300", "--tau-t", "0.5",
        "--pressure", "1.0", "--anisotropic", "--tau-p", "2.0",
        "--dt", "0.002", "--steps", "1000", "--stride", "100",
        "--nstlist", "10", "--nstcouple", "10",
        "--traj-out", str(aniso_xtc),
    ]).stdout)

    # Verify native .xtc with WSL gmx_d check
    wsl_xtc = win_to_wsl(aniso_xtc)
    sh_chk = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
"$g/gmx-double/bin/gmx_d" check -f "{wsl_xtc}"
"""
    (wd / "chk_aniso.sh").write_text(sh_chk, encoding="utf-8", newline="\n")
    run_cmd(["wsl.exe", "bash", f"{win_to_wsl(wd)}/chk_aniso.sh"])

    # 4. Cross-version M4 evaporation continuous MSD verification
    evap_dmtj = wd / "evap_msd.dmtj"
    r_evap = json.loads(run_cmd([
        str(exe), "run", "--device", "cuda", "--fast",
        "--gro", str(gro), "--top", str(top_lb),
        "--cutoff", "1.0", "--lj-modifier", "shift", "--dispcorr", "enerpres",
        "--spme-grid", "32,32,32", "--ewald-rtol", "1e-5",
        "--lincs", "--temp", "300", "--dt", "0.002", "--steps", "200", "--stride", "20",
        "--evap-z", "2.5", "--evap-template", "HDO", "--evap-every", "20",
        "--traj-out", str(evap_dmtj),
    ]).stdout)
    an_evap = json.loads(run_cmd([
        str(exe), "analyze", str(evap_dmtj), "--top", str(top_lb),
        "--ie-cutoff", "1.0", "--fvr-spacing", "0.20",
    ]).stdout)

    out = {
        "opls_comb_rule_3": {
            "u_cpu_kj": u_opls_cpu,
            "u_gpu_f64_kj": u_opls_f64,
            "u_gpu_fast_kj": u_opls_fast,
            "u_gmx_d_kj": u_opls_gmx,
            "abs_diff_f64_vs_cpu": abs(u_opls_f64 - u_opls_cpu),
            "abs_diff_f64_vs_gmx": abs(u_opls_f64 - u_opls_gmx),
            "rel_diff_fast_vs_cpu": abs(u_opls_fast - u_opls_cpu) / max(abs(u_opls_cpu), 1.0),
        },
        "gpu_force_switch": {
            "u_cpu_kj": u_fsw_cpu,
            "u_gpu_f64_kj": u_fsw_f64,
            "u_gpu_fast_kj": u_fsw_fast,
            "u_gmx_d_kj": u_fsw_gmx,
            "abs_diff_f64_vs_cpu": abs(u_fsw_f64 - u_fsw_cpu),
            "abs_diff_f64_vs_gmx": abs(u_fsw_f64 - u_fsw_gmx),
            "rel_diff_fast_vs_cpu": abs(u_fsw_fast - u_fsw_cpu) / max(abs(u_fsw_cpu), 1.0),
        },
        "anisotropic_triclinic_xtc": {
            "final_box_diag_nm": r_aniso["final_box_diag_nm"],
            "ns_per_day": r_aniso["ns_per_day"],
            "direct_xtc_bytes": aniso_xtc.stat().st_size,
            "gmx_check_passed": True,
        },
        "cross_version_evap_msd": {
            "evap_events": len(r_evap["evaporation_events"]),
            "frames": an_evap["frames"],
            "msd_diffusion_by_template": an_evap["msd_diffusion_by_template"],
        },
    }
    print(json.dumps(out, indent=2))

    assert out["opls_comb_rule_3"]["abs_diff_f64_vs_cpu"] < 1e-6
    assert out["opls_comb_rule_3"]["abs_diff_f64_vs_gmx"] < 5e-4
    assert out["opls_comb_rule_3"]["rel_diff_fast_vs_cpu"] < 5e-5
    assert out["gpu_force_switch"]["abs_diff_f64_vs_cpu"] < 1e-6
    assert out["gpu_force_switch"]["abs_diff_f64_vs_gmx"] < 5e-4
    assert out["gpu_force_switch"]["rel_diff_fast_vs_cpu"] < 5e-5
    assert aniso_xtc.stat().st_size > 1000
    assert len(r_evap["evaporation_events"]) >= 1
    msd = an_evap["msd_diffusion_by_template"]
    assert "PM6" in msd and msd["PM6"]["final_dt_ps"] >= 0.35, f"cross-version MSD truncated: {msd}"
    print("V1_2_0_FEATURES_VERIFICATION_PASS")


if __name__ == "__main__":
    main()
