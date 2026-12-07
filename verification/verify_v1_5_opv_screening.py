#!/usr/bin/env python3
"""
DynaMol v1.5 Generic Multi-System OPV Screening & DispCorr Verification Harness.
Zero system or drive-path hardcoding: pass arbitrary systems via repeated `--system LABEL=GRO|TOP`.
All source research directories are strictly READ-ONLY; all staged runs write exclusively inside --work-dir.

For each system:
  1. Stages intact .gro/.top/.itp copies inside --work-dir/<LABEL>/.
  2. Runs GPU `--fast` 3D isotropic NPT with `--dispcorr enerpres` and DMTJ v2 compression.
  3. Runs `dynamol analyze` to compute PLY Chapter-4 observables:
     - Inter-template Interaction Energy (E_LJ_SR, E_Coul_SR, E_total, per-minority-molecule IE)
     - Free Volume Fraction (FVR via 3D Bondi van der Waals grid rasterization)
     - Selective intermolecular aromatic (ca/cc/cd) pi-pi stacking RDF peaks
     - Third-component hetero-interface fraction & partner share, P2 orientation, and MSD/D
  4. Optionally verifies `--dispcorr enerpres` single-point energy, dispersion correction, forces,
     and virial tensor against WSL GROMACS 2026.3 double (gmx_d).
  5. Exports `screening_summary.json` and Origin/DoubaoPlot-ready `screening_comparison.csv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any


def parse_gro_info(gro_path: Path) -> tuple[int, list[float]]:
    lines = gro_path.read_bytes().decode("utf-8", errors="replace").splitlines()
    n = int(lines[1].strip())
    box = [float(x) for x in lines[2 + n].split()[:3]]
    return n, box


def stage_system(src_gro: Path, src_top: Path, dst_dir: Path) -> tuple[Path, Path, int, list[float]]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_top.parent.glob("*.itp"):
        dst = dst_dir / p.name
        if not dst.exists():
            shutil.copy2(p, dst)
    dst_gro = dst_dir / "system.gro"
    dst_top = dst_dir / "system.top"
    if not dst_gro.exists():
        shutil.copy2(src_gro, dst_gro)
    if not dst_top.exists():
        shutil.copy2(src_top, dst_top)
    n, box = parse_gro_info(dst_gro)
    return dst_gro, dst_top, n, box


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def verify_dispcorr_gmx_d(dynamol_exe: Path, gro: Path, top: Path, work_dir: Path) -> dict[str, Any]:
    """Verify DispCorr=EnerPres energy, dispersion correction, forces, and virial vs WSL gmx_d."""
    n, _ = parse_gro_info(gro)
    gdir = work_dir / "dispcorr_gmx_ref"
    gdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gro, gdir / "frame.gro")
    shutil.copy2(top, gdir / "system.top")
    for p in top.parent.glob("*.itp"):
        shutil.copy2(p, gdir / p.name)

    mdp = """integrator               = md
nsteps                   = 0
dt                       = 0.002
nstfout                  = 1
nstenergy                = 1
cutoff-scheme            = Verlet
ns-type                  = Grid
pbc                      = xyz
rlist                    = 1.0
rcoulomb                 = 1.0
rvdw                     = 1.0
coulombtype              = PME
pme-order                = 4
fourier-nx               = 32
fourier-ny               = 32
fourier-nz               = 32
ewald-rtol               = 1e-5
vdw-type                 = Cut-off
vdw-modifier             = Potential-shift-Verlet
DispCorr                 = EnerPres
constraints              = none
"""
    (gdir / "point.mdp").write_text(mdp, encoding="utf-8", newline="\n")
    wsl_d = win_to_wsl(gdir)
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_d}"
"$GMX" grompp -f point.mdp -c frame.gro -p system.top -o point.tpr -maxwarn 5 >/dev/null 2>&1
"$GMX" mdrun -s point.tpr -deffnm point -ntmpi 1 -ntomp 1 -nb cpu -pme cpu -bonded cpu >/dev/null 2>&1
printf "Disper.-corr.\\nPotential\\nPres.-DC\\nVir-XX\\nVir-YY\\nVir-ZZ\\nVir-XY\\nVir-XZ\\nVir-YZ\\n0\\n" | "$GMX" energy -f point.edr -o energy.xvg -dp >/dev/null 2>&1
"""
    (gdir / "run.sh").write_text(sh, encoding="utf-8", newline="\n")
    subprocess.run(["wsl", "bash", f"{wsl_d}/run.sh"], check=True)

    names: list[str] = []
    vals: list[float] = []
    for ln in (gdir / "energy.xvg").read_text(encoding="utf-8").splitlines():
        m = re.match(r'@\s+s(\d+)\s+legend\s+"([^"]+)"', ln)
        if m:
            names.append(m.group(2))
        elif ln and not ln.startswith(("@", "#")):
            vals = [float(x) for x in ln.split()[1:]]
    ge = dict(zip(names, vals))
    trr = (gdir / "point.trr").read_bytes()
    gf_flat = struct.unpack(f">{3 * n}d", trr[-(3 * n * 8) :])
    gf = [gf_flat[3 * i : 3 * i + 3] for i in range(n)]

    results: dict[str, Any] = {"atoms": n, "gmx_potential_kj_mol": ge["Potential"], "gmx_disp_corr_kj_mol": ge["Disper. corr."]}
    for mode_key, extra in [
        ("cpu_f64", ["--device", "cpu"]),
        ("gpu_det_f64", ["--device", "cuda", "--deterministic"]),
        ("gpu_fast", ["--device", "cuda", "--fast"]),
    ]:
        out = json.loads(
            subprocess.check_output(
                [
                    str(dynamol_exe),
                    "run",
                    *extra,
                    "--gro",
                    str(gdir / "frame.gro"),
                    "--top",
                    str(gdir / "system.top"),
                    "--cutoff",
                    "1.0",
                    "--lj-modifier",
                    "shift",
                    "--dispcorr",
                    "enerpres",
                    "--spme-grid",
                    "32,32,32",
                    "--ewald-rtol",
                    "1e-5",
                    "--ewald-zfac",
                    "1.0",
                    "--steps",
                    "0",
                    "--print-forces",
                ],
                text=True,
            )
        )
        de = out["initial_energies_kj_mol"]
        dv = out["initial_virial_kj_mol"]
        df = out["initial_forces_kj_mol_nm"]
        sq = 0.0
        for a, b in zip(gf, df):
            for k in range(3):
                d = a[k] - b[k]
                sq += d * d
        f_rmsd = math.sqrt(sq / (3 * n))
        v_max = max(
            abs(dv[0][0] - ge["Vir-XX"]),
            abs(dv[1][1] - ge["Vir-YY"]),
            abs(dv[2][2] - ge["Vir-ZZ"]),
            abs(dv[0][1] - ge["Vir-XY"]),
            abs(dv[0][2] - ge["Vir-XZ"]),
            abs(dv[1][2] - ge["Vir-YZ"]),
        )
        abs_du = abs(de["total_potential"] - ge["Potential"])
        abs_ddc = abs(de["disp_corr"] - ge["Disper. corr."])
        results[mode_key] = {
            "total_potential_kj_mol": de["total_potential"],
            "disp_corr_kj_mol": de["disp_corr"],
            "abs_dU_kj_mol": abs_du,
            "rel_dU": abs_du / max(abs(ge["Potential"]), 1.0),
            "abs_dDC_kj_mol": abs_ddc,
            "force_rmsd_kj_mol_nm": f_rmsd,
            "max_abs_virial_diff_kj_mol": v_max,
        }
        if mode_key in ("cpu_f64", "gpu_det_f64") and (abs_du > 1e-5 or abs_ddc > 1e-8):
            raise RuntimeError(f"DispCorr parity failed for {mode_key}: {results[mode_key]}")
        if mode_key == "gpu_fast" and (results[mode_key]["rel_dU"] > 1e-5 or f_rmsd > 2e-3):
            raise RuntimeError(f"DispCorr GPU fast parity failed: {results[mode_key]}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="DynaMol v1.5 Multi-System OPV Isomer Screening & DispCorr Harness")
    ap.add_argument("--dynamol", required=True, help="Path to CUDA-enabled dynamol executable")
    ap.add_argument(
        "--system",
        action="append",
        required=True,
        help="Repeatable system specification: LABEL=GRO_PATH|TOP_PATH",
    )
    ap.add_argument("--work-dir", default=".cache/runs/v1_5-opv-screening", help="Isolated output directory")
    ap.add_argument("--steps", type=int, default=200, help="GPU NPT production steps per system")
    ap.add_argument("--stride", type=int, default=20, help="Trajectory save stride")
    ap.add_argument("--cutoff", type=float, default=1.0, help="Nonbonded cutoff (nm)")
    ap.add_argument("--spme-grid", default="80,80,80", help="SPME FFT grid Nx,Ny,Nz")
    ap.add_argument("--atom-types", default="ca,cc,cd", help="Atom types for selective pi-pi RDF")
    ap.add_argument("--fvr-spacing", type=float, default=0.10, help="FVR 3D grid spacing (nm)")
    ap.add_argument("--dispcorr-gro", default="", help="Optional compact sub-cell GRO for WSL gmx_d DispCorr check")
    ap.add_argument("--dispcorr-top", default="", help="Optional compact sub-cell TOP for WSL gmx_d DispCorr check")
    args = ap.parse_args()

    exe = Path(args.dynamol).resolve()
    wdir = Path(args.work_dir).resolve()
    wdir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"dispcorr_parity": None, "systems": {}}

    if args.dispcorr_gro and args.dispcorr_top:
        print("[Step 1] Verifying DispCorr=EnerPres against WSL gmx_d...", flush=True)
        dc_res = verify_dispcorr_gmx_d(exe, Path(args.dispcorr_gro), Path(args.dispcorr_top), wdir)
        summary["dispcorr_parity"] = dc_res
        for k in ("cpu_f64", "gpu_det_f64", "gpu_fast"):
            r = dc_res[k]
            print(
                f"  -> {k:11s}: |dU|={r['abs_dU_kj_mol']:.3e}, |dDC|={r['abs_dDC_kj_mol']:.3e}, "
                f"F_RMSD={r['force_rmsd_kj_mol_nm']:.3e}, max|dVir|={r['max_abs_virial_diff_kj_mol']:.3e}",
                flush=True,
            )

    csv_rows: list[dict[str, Any]] = []
    for spec in args.system:
        label, paths = spec.split("=", 1)
        g_str, t_str = paths.split("|", 1)
        label = label.strip()
        sdir = wdir / label
        gro, top, natoms, box0 = stage_system(Path(g_str.strip()), Path(t_str.strip()), sdir)
        inspect_info = json.loads(
            subprocess.check_output([str(exe), "inspect", "--gro", str(gro), "--top", str(top)], text=True)
        )
        total_mass_amu = float(inspect_info["mass_amu"])
        blocks = [(b["template"], b["copies"]) for b in inspect_info["blocks"]]
        # Identify third component (last template block if >= 3 blocks)
        a2_name = blocks[-1][0] if len(blocks) >= 3 else blocks[-1][0]

        print(f"[Screening] {label} ({natoms} atoms, blocks={blocks}): running {args.steps} GPU NPT steps (DispCorr=EnerPres)...", flush=True)
        traj_path = sdir / "prod.dmtj"
        gro_out = sdir / "prod_end.gro"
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
                    str(args.cutoff),
                    "--lj-modifier",
                    "shift",
                    "--dispcorr",
                    "enerpres",
                    "--spme-grid",
                    args.spme_grid,
                    "--ewald-rtol",
                    "1e-5",
                    "--ewald-zfac",
                    "1.0",
                    "--nstlist",
                    "20",
                    "--nstcouple",
                    "10",
                    "--lincs",
                    "--temp",
                    "300.0",
                    "--tau-t",
                    "0.5",
                    "--pressure",
                    "1.0",
                    "--tau-p",
                    "1.0",
                    "--dt",
                    "0.002",
                    "--steps",
                    str(args.steps),
                    "--stride",
                    str(args.stride),
                    "--traj-compressed",
                    "--traj-out",
                    str(traj_path),
                    "--gro-out",
                    str(gro_out),
                ],
                text=True,
            )
        )
        ms_step = run_out["wall_ms"] / max(args.steps, 1)
        ns_day = (0.002 / 1000.0) * (86_400_000.0 / ms_step)
        box_end = run_out["final_box_diag_nm"]
        vol_end = box_end[0] * box_end[1] * box_end[2]
        # Density (g/cm^3): (mass_amu / N_A) / (vol_nm3 * 1e-21 cm^3) = mass_amu / (0.602214076 * vol_nm3) / 1000
        density_g_cm3 = (total_mass_amu / (0.602214076 * vol_end)) / 1000.0

        csv_dir = sdir / "analysis_csv"
        an = json.loads(
            subprocess.check_output(
                [
                    str(exe),
                    "analyze",
                    str(traj_path),
                    "--top",
                    str(top),
                    "--rdf-atom-types",
                    args.atom_types,
                    "--ie-cutoff",
                    str(args.cutoff),
                    "--fvr-spacing",
                    str(args.fvr_spacing),
                    "--z-bins",
                    "24",
                    "--rdf-rmax",
                    "1.2",
                    "--rdf-bins",
                    "60",
                    "--csv-dir",
                    str(csv_dir),
                ],
                text=True,
            )
        )

        fvr_mean = an["free_volume_fraction"]["fvr_mean"]
        fvr_std = an["free_volume_fraction"]["fvr_std"]
        ie_pairs = an["interaction_energy_kj_mol"]["pairs"]
        sel_peaks = an["selective_pi_pi_rdf"]["peaks_0_30_to_0_45_nm"]
        ts_frames = an["time_series"]
        a2_iface_mean = sum(
            fr["atom_interface_fraction_by_template"].get(a2_name, 0.0) for fr in ts_frames
        ) / max(len(ts_frames), 1)
        a2_share = an["component_distribution"].get(a2_name, {}).get("interface_partner_share", {})

        # Identify D, A1, A2 pair keys cleanly
        d_name = blocks[0][0]
        a1_name = blocks[1][0] if len(blocks) >= 2 else blocks[0][0]
        def pkey(x: str, y: str) -> str:
            return f"{x}--{y}" if x <= y else f"{y}--{x}"

        k_da1 = pkey(d_name, a1_name)
        k_da2 = pkey(d_name, a2_name)
        k_a1a2 = pkey(a1_name, a2_name)

        print(
            f"  -> {label}: {ns_day:.1f} ns/day | rho={density_g_cm3:.4f} g/cm3 | FVR={100*fvr_mean:.2f}% | "
            f"IE({k_da1})={ie_pairs.get(k_da1,{}).get('e_total_sr_kj_mol',0):.0f}, "
            f"IE({k_a1a2})={ie_pairs.get(k_a1a2,{}).get('e_total_sr_kj_mol',0):.0f}, "
            f"IE({k_da2})={ie_pairs.get(k_da2,{}).get('e_total_sr_kj_mol',0):.0f} kJ/mol | "
            f"{a2_name}_iface={100*a2_iface_mean:.1f}%",
            flush=True,
        )

        summary["systems"][label] = {
            "atoms": natoms,
            "blocks": blocks,
            "d_name": d_name,
            "a1_name": a1_name,
            "a2_name": a2_name,
            "box_initial_nm": box0,
            "box_final_nm": box_end,
            "density_g_cm3": density_g_cm3,
            "ms_per_step": ms_step,
            "ns_per_day_2fs": ns_day,
            "peak_vram_mib": run_out["peak_vram_mib"],
            "csv_dir": str(csv_dir),
            "fvr": an["free_volume_fraction"],
            "interaction_energy_pairs": ie_pairs,
            "selective_pi_pi_peaks": sel_peaks,
            "orientation_by_template": an["orientation_by_template"],
            "a2_atom_interface_fraction_mean": a2_iface_mean,
            "a2_partner_share": a2_share,
            "msd_diffusion_by_template": an["msd_diffusion_by_template"],
        }

        csv_rows.append(
            {
                "system": label,
                "a2_template": a2_name,
                "atoms": natoms,
                "density_g_cm3": f"{density_g_cm3:.5f}",
                "fvr_pct": f"{100.0 * fvr_mean:.4f}",
                "fvr_std_pct": f"{100.0 * fvr_std:.4f}",
                "ie_D_A1_total_kj": f"{ie_pairs.get(k_da1, {}).get('e_total_sr_kj_mol', 0.0):.2f}",
                "ie_D_A2_total_kj": f"{ie_pairs.get(k_da2, {}).get('e_total_sr_kj_mol', 0.0):.2f}",
                "ie_A1_A2_total_kj": f"{ie_pairs.get(k_a1a2, {}).get('e_total_sr_kj_mol', 0.0):.2f}",
                "ie_D_A2_per_mol_kj": f"{ie_pairs.get(k_da2, {}).get('e_per_minority_mol_kj_mol', 0.0):.2f}",
                "ie_A1_A2_per_mol_kj": f"{ie_pairs.get(k_a1a2, {}).get('e_per_minority_mol_kj_mol', 0.0):.2f}",
                "pi_pi_all_g_peak": f"{sel_peaks.get('all_selected', {}).get('g_r_peak', 0.0):.4f}",
                "pi_pi_A1_A2_g_peak": f"{sel_peaks.get(k_a1a2, {}).get('g_r_peak', 0.0):.4f}",
                "a2_iface_pct": f"{100.0 * a2_iface_mean:.3f}",
                "a2_share_A1_pct": f"{100.0 * a2_share.get(a1_name, 0.0):.3f}",
                "a2_share_D_pct": f"{100.0 * a2_share.get(d_name, 0.0):.3f}",
                "ns_per_day": f"{ns_day:.2f}",
            }
        )

    out_json = wdir / "screening_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    out_csv = wdir / "screening_comparison.csv"
    if csv_rows:
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)

    print(f"\n[DONE] Wrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
