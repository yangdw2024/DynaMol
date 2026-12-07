#!/usr/bin/env python3
"""DynaMol v1.2.0 dense 83,930-atom PM6:HDO:BT1 >= 1 ns GPU --fast annealing benchmark.

Runs a 2-stage declarative `dynamol workflow` (300 K -> 380 K -> 300 K, 1.0 bar 3D isotropic
C-rescale NPT, DispCorr=EnerPres, GPU LINCS, dt=2 fs, 2 x 250,000 steps = 1.0 ns) with direct
native GROMACS `.xtc` streaming, validates `.xtc` readability with WSL `gmx_d check`, runs
`dynamol analyze --csv-dir` for Chapter 4 OPV observables (IE, Bondi FVR, selective pi-pi RDF,
P2 orientation, MSD, interface fraction), and renders a 300-DPI summary figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def check_xtc_with_wsl_gmx(xtc_path: Path, work_dir: Path) -> dict:
    """Validate native `.xtc` readability via WSL `gmx_d check` if available."""
    if os.name != "nt":
        return {"checked": False, "reason": "non-windows host"}
    try:
        wsl_path = subprocess.check_output(
            ["wsl", "wslpath", "-a", str(xtc_path.resolve()).replace("\\", "/")],
            text=True,
        ).strip()
        script = (
            'set -e\n'
            'GMX_ROOT="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"\n'
            'export LD_LIBRARY_PATH="$GMX_ROOT/gmx-double/lib:$GMX_ROOT/gromacs/lib:${LD_LIBRARY_PATH:-}"\n'
            'GMX="$GMX_ROOT/gmx-double/bin/gmx_d"\n'
            'if [ ! -x "$GMX" ]; then echo "GMX_NOT_FOUND"; exit 0; fi\n'
            f'"$GMX" check -f "{wsl_path}" 2>&1\n'
        )
        sh_path = work_dir / f"chk_{xtc_path.stem}.sh"
        sh_path.write_bytes(script.encode("utf-8"))
        wsl_sh = subprocess.check_output(
            ["wsl", "wslpath", "-a", str(sh_path.resolve()).replace("\\", "/")],
            text=True,
        ).strip()
        proc = subprocess.run(["wsl", "bash", wsl_sh], capture_output=True, text=True)
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if "GMX_NOT_FOUND" in out:
            return {"checked": False, "reason": "gmx_d not installed in WSL"}
        passed = (proc.returncode == 0) and ("Coords" in out) and ("Item" in out)
        return {
            "checked": True,
            "passed": passed,
            "returncode": proc.returncode,
            "excerpt": "\n".join(out.splitlines()[-12:]),
        }
    except Exception as exc:
        return {"checked": False, "reason": str(exc)}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def render_summary_figure(
    out_png: Path,
    csv_dir: Path,
    analysis: dict,
    wf_report: dict,
) -> bool:
    """Render a 300-DPI 2x2 summary figure from `dynamol analyze --csv-dir` outputs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    fig.suptitle(
        "DynaMol v1.2.0 — 83,930-Atom PM6:HDO:BT1 Dense Dry-Film 1.0 ns GPU Annealing (Native XTC)",
        fontsize=11,
        fontweight="bold",
    )

    # Panel A: Selective pi-pi RDF
    ax = axes[0, 0]
    rdf_rows = read_csv_rows(csv_dir / "rdf.csv")
    rdf_sel_rows = read_csv_rows(csv_dir / "rdf_selective.csv")
    if rdf_rows:
        r = [float(row["r_center_nm"]) for row in rdf_rows]
        g_all = [float(row["g_r"]) for row in rdf_rows]
        ax.plot(r, g_all, label="All heavy", color="#1f77b4", lw=1.4)
        if rdf_sel_rows and "g_all_selected" in rdf_sel_rows[0]:
            rs = [float(row["r_center_nm"]) for row in rdf_sel_rows]
            g_ar = [float(row["g_all_selected"]) for row in rdf_sel_rows]
            ax.plot(rs, g_ar, label="Aromatic (ca-ca)", color="#d62728", lw=1.6)
        ax.set_xlim(0.2, 1.0)
        ax.set_xlabel("r (nm)")
        ax.set_ylabel("g(r)")
        ax.set_title("(a) Selective pi-pi Stacking RDF")
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
    else:
        ax.text(0.5, 0.5, "rdf.csv unavailable", ha="center", va="center")

    # Panel B: Bondi FVR & Box Volume Evolution (Cool Stage)
    ax = axes[0, 1]
    fvr_rows = read_csv_rows(csv_dir / "fvr.csv")
    if fvr_rows:
        t_ps = [float(row["time_ps"]) for row in fvr_rows]
        fvr_pct = [float(row["fvr"]) * 100.0 for row in fvr_rows]
        vol_nm3 = [float(row["box_vol_nm3"]) for row in fvr_rows]
        ax.plot(t_ps, fvr_pct, "-o", ms=3.5, color="#2ca02c", lw=1.5, label="Bondi FVR (%)")
        ax.set_xlabel("Time (ps)")
        ax.set_ylabel("Free Volume Ratio (%)", color="#2ca02c")
        ax.tick_params(axis="y", labelcolor="#2ca02c")
        ax.set_title("(b) Bondi FVR & Box Volume Evolution (380 -> 300 K)")
        ax.grid(alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(t_ps, vol_nm3, "--s", ms=3.0, color="#ff7f0e", lw=1.3, label="Box Volume (nm3)")
        ax2.set_ylabel("Box Volume (nm³)", color="#ff7f0e")
        ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    else:
        ax.text(0.5, 0.5, "fvr.csv unavailable", ha="center", va="center")

    # Panel C: Inter-template Interaction Energy decomposition
    ax = axes[1, 0]
    ie_rows = read_csv_rows(csv_dir / "interaction_energy.csv")
    if ie_rows:
        labels = [r["pair"] for r in ie_rows]
        e_lj = [float(r["e_lj_sr_kj_mol"]) / 1e3 for r in ie_rows]
        e_coul = [float(r["e_coul_sr_kj_mol"]) / 1e3 for r in ie_rows]
        x = list(range(len(labels)))
        w = 0.36
        ax.bar([i - w / 2 for i in x], e_lj, width=w, label="E_LJ", color="#4c72b0")
        ax.bar([i + w / 2 for i in x], e_coul, width=w, label="E_Coul", color="#dd8452")
        ax.axhline(0.0, color="black", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Interaction Energy (10³ kJ/mol)")
        ax.set_title("(c) Inter-Template Interaction Energy (LJ vs Coul)")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "interaction_energy.csv unavailable", ha="center", va="center")

    # Panel D: Stage throughput & summary box
    ax = axes[1, 1]
    stages = wf_report.get("stages", [])
    if stages:
        s_names = [s["name"] for s in stages]
        ns_day = [float(s["ns_per_day"]) for s in stages]
        vram = [float(s["peak_vram_mib"]) for s in stages]
        bars = ax.bar(s_names, ns_day, color=["#55a868", "#4c72b0"], width=0.45)
        for b, val, vr in zip(bars, ns_day, vram):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                val + 0.8,
                f"{val:.2f} ns/d\n({vr:.0f} MiB)",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0, max(ns_day) * 1.28)
        ax.set_ylabel("Throughput (ns/day @ 2 fs)")
        ax.set_title("(d) RTX 5060 Ti Steady-State Throughput & Peak VRAM")
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No stage metrics", ha="center", va="center")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(str(out_png), dpi=300)
    plt.close(fig)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="DynaMol v1.2.0 84k dense dry-film >= 1 ns benchmark")
    parser.add_argument(
        "--dynamol",
        default=".cache/cargo_target/release/dynamol.exe",
        help="Path to dynamol executable",
    )
    parser.add_argument(
        "--src-dir",
        default=".cache/runs/v1_5-ply-screening/BT1",
        help="Read-only staged fixture directory containing 83,930-atom PM6:HDO:BT1 files",
    )
    parser.add_argument(
        "--work-dir",
        default=".cache/runs/v1_2_0-84k-1ns",
        help="Isolated working directory under .cache/runs/",
    )
    parser.add_argument(
        "--steps-per-stage",
        type=int,
        default=250000,
        help="MD steps per stage (2 stages x 250,000 x 2 fs = 1.0 ns)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=5000,
        help="XTC trajectory frame write stride in steps",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Pass --resume to dynamol workflow to continue from completed stage checkpoints",
    )
    args = parser.parse_args()

    dynamol = Path(args.dynamol).resolve()
    src_dir = Path(args.src_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    if not dynamol.exists():
        raise FileNotFoundError(f"dynamol binary not found: {dynamol}")
    if not (src_dir / "system.gro").exists() or not (src_dir / "system.top").exists():
        raise FileNotFoundError(f"Source fixture missing system.gro/system.top: {src_dir}")

    work_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("system.gro", "system.top", "PM6.itp", "HDO.itp", "BT1.itp"):
        src_file = src_dir / fname
        if src_file.exists():
            shutil.copy2(src_file, work_dir / fname)

    wf_dir = work_dir / "workflow_out"
    plan = {
        "name": "v1_2_0_ply_bt1_84k_1ns_annealing",
        "gro": str(work_dir / "system.gro"),
        "top": str(work_dir / "system.top"),
        "work_dir": str(wf_dir),
        "device": "cuda",
        "fast": True,
        "cutoff_nm": 1.2,
        "dispcorr": "enerpres",
        "spme_grid": [64, 64, 64],
        "ewald_zfac": 1.0,
        "enable_3dc": False,
        "enable_walls": False,
        "nstlist": 10,
        "nstcouple": 10,
        "traj_format": "xtc",
        "stages": [
            {
                "name": "anneal_heat_300_to_380K",
                "kind": "npt",
                "steps": args.steps_per_stage,
                "dt_ps": 0.002,
                "stride": args.stride,
                "lincs": True,
                "temp_k": 300.0,
                "temp_end_k": 380.0,
                "tau_t_ps": 0.5,
                "pressure_bar": 1.0,
                "semiisotropic": False,
                "anisotropic": False,
                "tau_p_ps": 5.0,
            },
            {
                "name": "anneal_cool_380_to_300K",
                "kind": "npt",
                "steps": args.steps_per_stage,
                "dt_ps": 0.002,
                "stride": args.stride,
                "lincs": True,
                "temp_k": 380.0,
                "temp_end_k": 300.0,
                "tau_t_ps": 0.5,
                "pressure_bar": 1.0,
                "semiisotropic": False,
                "anisotropic": False,
                "tau_p_ps": 5.0,
            },
        ],
    }

    plan_path = work_dir / "plan_84k_1ns.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    t0 = time.perf_counter()
    wf_cmd = [str(dynamol), "workflow", str(plan_path)]
    if args.resume:
        wf_cmd.append("--resume")
    wf_proc = run_cmd(wf_cmd, cwd=work_dir)
    wall_s = time.perf_counter() - t0

    wf_report_path = wf_dir / "workflow_report.json"
    wf_report = json.loads(wf_report_path.read_text(encoding="utf-8"))

    stages = wf_report.get("stages", [])
    assert len(stages) == 2, f"Expected 2 stages, got {len(stages)}"
    total_steps = sum(int(s["steps"]) for s in stages)
    total_ns = total_steps * 0.002 / 1000.0
    assert total_ns >= 1.0 - 1e-9 or args.steps_per_stage < 250000

    # Check native XTC outputs with WSL gmx_d check
    xtc_checks = {}
    for s in stages:
        xtc_p = Path(s["trajectory"])
        assert xtc_p.suffix.lower() == ".xtc", f"Expected .xtc trajectory, got {xtc_p}"
        assert xtc_p.exists() and xtc_p.stat().st_size > 1024, f"Missing/empty XTC: {xtc_p}"
        chk = check_xtc_with_wsl_gmx(xtc_p, work_dir)
        xtc_checks[s["name"]] = {
            "path": str(xtc_p),
            "bytes": xtc_p.stat().st_size,
            "gmx_check": chk,
        }
        if chk.get("checked"):
            assert chk.get("passed"), f"gmx_d check failed on {xtc_p}: {chk}"

    # Run dynamol analyze on Stage 2 (cooling trajectory, native XTC direct read)
    cool_xtc = Path(stages[1]["trajectory"])
    csv_dir = work_dir / "analysis_csv"
    an_proc = run_cmd(
        [
            str(dynamol),
            "analyze",
            str(cool_xtc),
            "--top",
            str(work_dir / "system.top"),
            "--frame-stride",
            "5",
            "--ie-cutoff",
            "1.0",
            "--fvr-spacing",
            "0.15",
            "--csv-dir",
            str(csv_dir),
        ],
        cwd=work_dir,
    )
    analysis = json.loads(an_proc.stdout)

    fig_path = work_dir / "fig_v1_2_0_84k_1ns.png"
    fig_ok = render_summary_figure(fig_path, csv_dir, analysis, wf_report)

    summary = {
        "system": "PM6:HDO:BT1 (83,930 atoms dense dry film)",
        "total_steps": total_steps,
        "total_ns": total_ns,
        "wall_seconds": wall_s,
        "workflow_stages": stages,
        "xtc_checks": xtc_checks,
        "cool_stage_analysis_summary": {
            "frames_analyzed": analysis.get("frames_analyzed"),
            "mean_density_g_cm3": analysis.get("mean_density_g_cm3"),
            "mean_fvr_fraction": analysis.get("mean_fvr_fraction"),
            "pi_pi_peak_nm": analysis.get("pi_pi_peak_nm"),
            "aromatic_pi_pi_peak_nm": analysis.get("aromatic_pi_pi_peak_nm"),
            "interaction_energies": analysis.get("interaction_energies"),
            "msd_diffusion_by_template": analysis.get("msd_diffusion_by_template"),
        },
        "figure_rendered": fig_ok,
        "figure_path": str(fig_path) if fig_ok else None,
    }
    summary_path = work_dir / "summary_v1_2_0_84k_1ns.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("V1_2_0_84K_1NS_BENCHMARK_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
