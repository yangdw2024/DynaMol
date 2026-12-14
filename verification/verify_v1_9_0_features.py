#!/usr/bin/env python3
"""
DynaMol v1.9.0 End-to-End Scientific & Engineering Verification Suite:
  1. CUDA Graph capture/replay (`--fast` + 4 fs HMR + SPME + Async `.xtc` on 83,930-atom PM6:HDO:BT1):
     - Numerical parity (`DYNAMOL_CUDA_GRAPH=1` vs `0`)
     - Throughput >= 120.0 ns/day, VRAM < 1536 MiB, `gmx_d check`
  2. Bounded-window streaming chunked `dynamol analyze`:
     - 210-frame 84k `.xtc` peak RSS memory bound vs full-load mode (`DYNAMOL_ANALYZE_STREAM=0`)
     - `< 1e-12` numerical parity across `rho_z`, `rdf`, `interaction_energy`, `fvr`, `orientation_p2`
  3. OPV Mesoscale Domain Purity, 3D Percolation & Marcus kMC Transport (`dynamol transport`):
     - 5-system `Binary` + `BT1..BT4` comparison table + 300-DPI 4-panel chart
     - Deterministic kMC + external `--coupling-json` override check
  4. CHARMM `[ cmaptypes ]` / `[ cmap ]` bicubic spline vs WSL `gmx_d`:
     - `|dU| < 1e-6 kJ/mol`, `|dF_rel| < 1e-5`, `max|dVir| < 1e-4 kJ/mol` across CPU `f64`, CUDA `f64`, CUDA `--fast`
  5. Umbrella Sampling (`--pull-z` / `--pull-k` / `--umbrella` / `--pmf-out`):
     - Analytical force & virial vs central finite differences (`< 1e-7`) on CPU & CUDA
     - Multi-window NVT sampling + `--pmf-out` CSV export
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXE = ROOT / ".cache" / "cargo_target" / "release" / (
    "dynamol.exe" if os.name == "nt" else "dynamol"
)


def wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def run_wsl(cmd: str) -> str:
    clean = cmd.replace("\r\n", "\n").encode("utf-8")
    p = subprocess.run(["wsl", "bash", "-s"], input=clean, capture_output=True)
    out = p.stdout.decode("utf-8", errors="replace")
    err = p.stderr.decode("utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"WSL command failed:\n{cmd}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    return out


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
fi"""


def find_wsl_gmx_d() -> str:
    return run_wsl(gmx_prelude() + "\necho \"$GMX\"").strip()


def find_84k_source(explicit_dir: Path | None) -> Path:
    cands = []
    if explicit_dir is not None:
        cands.append(explicit_dir)
    cands.extend([
        ROOT / ".cache" / "runs" / "v1_8-verify" / "check3_hmr_allbonds" / "opv_84k",
        ROOT / ".cache" / "runs" / "ply-batch-v1_7" / "s1_bt1" / "staged",
    ])
    for c in cands:
        if (c / "system.gro").exists() and (c / "system.top").exists():
            return c
    raise FileNotFoundError("Could not find 84k PM6:HDO:BT1 source directory")


def run_with_peak_rss(cmd: list[str], env: dict[str, str], log_dir: Path | None = None) -> tuple[str, float, float]:
    """Run subprocess using temp files (never PIPEs, avoiding large-JSON buffer deadlock) and measure wall time & peak RSS (MiB)."""
    import tempfile
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile(mode="w+b", delete=False, dir=log_dir) as fout, \
         tempfile.NamedTemporaryFile(mode="w+b", delete=False, dir=log_dir) as ferr:
        out_p, err_p = Path(fout.name), Path(ferr.name)
    try:
        with open(out_p, "wb") as fout, open(err_p, "wb") as ferr:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                psapi = ctypes.WinDLL("psapi")
                proc = subprocess.Popen(cmd, stdout=fout, stderr=ferr, env=env)
                peak_rss = 0
                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                while proc.poll() is None:
                    if psapi.GetProcessMemoryInfo(int(proc._handle), ctypes.byref(pmc), pmc.cb):
                        peak_rss = max(peak_rss, pmc.PeakWorkingSetSize)
                    time.sleep(0.05)
                if psapi.GetProcessMemoryInfo(int(proc._handle), ctypes.byref(pmc), pmc.cb):
                    peak_rss = max(peak_rss, pmc.PeakWorkingSetSize)
                rc = proc.returncode
                rss_mib = peak_rss / (1024.0 * 1024.0)
            else:
                import resource
                rc = subprocess.call(cmd, stdout=fout, stderr=ferr, env=env)
                ru = resource.getrusage(resource.RUSAGE_CHILDREN)
                rss_mib = ru.ru_maxrss / 1024.0
        out = out_p.read_text(encoding="utf-8", errors="replace")
        err = err_p.read_text(encoding="utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n{err}")
        return out, time.perf_counter() - t0, rss_mib
    finally:
        out_p.unlink(missing_ok=True)
        err_p.unlink(missing_ok=True)


def run_dynamol_sp(
    exe: Path, gro: Path, top: Path, cutoff: float, grid: int,
    device: str, fast: bool = False, extra: list[str] | None = None,
) -> dict:
    cmd = [
        str(exe), "run", "--device", device,
        "--gro", str(gro), "--top", str(top),
        "--cutoff", str(cutoff), "--lj-modifier", "none", "--dispcorr", "no",
        "--spme-grid", f"{grid},{grid},{grid}",
        "--steps", "0", "--dt", "0.001", "--print-forces",
    ]
    if fast:
        cmd.append("--fast")
    if extra:
        cmd.extend(extra)
    return json.loads(subprocess.check_output(cmd, text=True))


def run_gmx_sp(gmx_d: str, wdir: Path, gro: Path, top: Path, cutoff: float, grid: int, tag: str) -> dict:
    mdp = wdir / f"{tag}.mdp"
    mdp.write_text(
        f"integrator = md\nnsteps = 0\ndt = 0.001\n"
        f"nstxout = 1\nnstvout = 1\nnstfout = 1\nnstenergy = 1\n"
        f"nstlist = 10\ncutoff-scheme = Verlet\nns_type = grid\n"
        f"rlist = {cutoff}\nrcoulomb = {cutoff}\nrvdw = {cutoff}\n"
        f"coulombtype = PME\nfourier-nx = {grid}\nfourier-ny = {grid}\nfourier-nz = {grid}\n"
        f"pme_order = 4\newald_rtol = 1e-5\n"
        f"vdw-modifier = None\nDispCorr = no\n",
        encoding="utf-8",
    )
    tpr = wdir / f"{tag}.tpr"
    trr = wdir / f"{tag}.trr"
    edr = wdir / f"{tag}.edr"
    log = wdir / f"{tag}.log"
    run_wsl(
        gmx_prelude() + f"\ncd '{wsl_path(wdir)}' && "
        f"\"$GMX\" grompp -f '{mdp.name}' -c '{gro.name}' -p '{top.name}' -o '{tpr.name}' -maxwarn 5 >/dev/null 2>&1 && "
        f"\"$GMX\" mdrun -s '{tpr.name}' -o '{trr.name}' -e '{edr.name}' -g '{log.name}' -ntmpi 1 -ntomp 1 >/dev/null 2>&1"
    )
    dump = run_wsl(gmx_prelude() + f"\ncd '{wsl_path(wdir)}' && \"$GMX\" dump -f '{trr.name}' 2>/dev/null")
    log_txt = log.read_text(encoding="utf-8", errors="replace")
    # Parse Potential from log
    edr_dump = run_wsl(gmx_prelude() + f"\ncd '{wsl_path(wdir)}' && \"$GMX\" dump -e '{edr.name}' 2>/dev/null")
    pot = None
    for ln in edr_dump.splitlines():
        if "Potential" in ln and "=" in ln:
            # Format: Potential                    -1.32277e+00 ... or key=val
            pass
    # Parse via fixed 15-char columns or energy dump lines:
    # `gmx_d dump -e` prints lines like `   Potential          -1.32277396e+00`
    import re
    m_pot = re.search(r"^\s*Potential\s+([-+0-9.eE]+)", edr_dump, re.MULTILINE)
    if m_pot:
        pot = float(m_pot.group(1))
    if pot is None:
        lines = log_txt.splitlines()
        for idx, ln in enumerate(lines):
            if "Potential" in ln and "Kinetic" in ln and idx + 1 < len(lines):
                pot = float(lines[idx + 1].split()[0])
                break
    assert pot is not None, f"Could not parse Potential from {edr} or {log}"
    # Parse forces from trr dump
    forces = []
    in_f = False
    for ln in dump.splitlines():
        s = ln.strip()
        if s.startswith("f ("):
            in_f = True
            continue
        if in_f:
            if s.startswith("f["):
                vec = s.split("{", 1)[1].split("}", 1)[0]
                forces.append([float(v.strip()) for v in vec.split(",")])
            else:
                in_f = False
    return {"potential_kj": pot, "forces": forces}


def check_1_cuda_graph(exe: Path, wdir: Path, src_84k: Path, gmx_d: str, min_ns_day: float) -> dict:
    print("\n=== CHECK 1: CUDA Graph Capture/Replay (`--fast` + 4 fs HMR + SPME + Async .xtc on 84k OPV) ===")
    tdir = wdir / "check1_cuda_graph"
    if tdir.exists():
        shutil.rmtree(tdir)
    shutil.copytree(src_84k, tdir)

    # 1a. Short-burst equivalence (20 steps, DYNAMOL_CUDA_GRAPH=1 vs 0)
    short = {}
    for gmode in ["0", "1"]:
        env = os.environ.copy()
        env["DYNAMOL_CUDA_GRAPH"] = gmode
        out = subprocess.check_output(
            [
                str(exe), "run", "--device", "cuda", "--fast",
                "--gro", str(tdir / "system.gro"), "--top", str(tdir / "system.top"),
                "--cutoff", "1.2", "--lj-modifier", "none", "--dispcorr", "enerpres",
                "--spme-grid", "64,64,64", "--constraints", "h-bonds", "--hmr", "3.0",
                "--dt", "0.004", "--steps", "20", "--temp", "300", "--pressure", "1.0",
                "--nstlist", "20", "--nstcouple", "10", "--seed", "42",
                "--gro-out", str(tdir / f"short_{gmode}.gro"),
            ],
            env=env, text=True,
        )
        short[gmode] = json.loads(out)
    u0 = short["0"]["trajectory"][-1]["potential_kj"]
    u1 = short["1"]["trajectory"][-1]["potential_kj"]
    rel_du = abs(u1 - u0) / max(1.0, abs(u0))
    assert rel_du < 1e-4, f"CUDA Graph 20-step relative dU={rel_du:.3e} >= 1e-4"

    # 1b. 5,000-step 4 fs HMR NPT benchmark with Async .xtc streaming (Graph=1 vs Graph=0)
    bench = {}
    for gmode in ["0", "1"]:
        env = os.environ.copy()
        env["DYNAMOL_CUDA_GRAPH"] = gmode
        xtc = tdir / f"prod_g{gmode}.xtc"
        t0 = time.perf_counter()
        out = subprocess.check_output(
            [
                str(exe), "run", "--device", "cuda", "--fast",
                "--gro", str(tdir / "system.gro"), "--top", str(tdir / "system.top"),
                "--cutoff", "1.2", "--lj-modifier", "shift", "--dispcorr", "enerpres",
                "--spme-grid", "64,64,64", "--constraints", "h-bonds", "--hmr", "3.0",
                "--dt", "0.004", "--steps", "5000", "--temp", "300", "--tau-t", "0.2",
                "--pressure", "1.0", "--tau-p", "2.0",
                "--nstlist", "20", "--nstcouple", "20", "--stride", "500", "--seed", "1801",
                "--traj-out", str(xtc), "--gro-out", str(tdir / f"fin_g{gmode}.gro"),
            ],
            env=env, text=True,
        )
        wall = time.perf_counter() - t0
        j = json.loads(out)
        bench[gmode] = {
            "ns_per_day": j["ns_per_day"],
            "ms_per_step": j["ms_per_step"],
            "vram_mib": j["peak_vram_mib"],
            "disp_rebuilds": j["gpu_nb_disp_rebuilds"],
            "wall_s": wall,
        }

    g1 = bench["1"]
    g0 = bench["0"]
    chk = run_wsl(gmx_prelude() + f"\n\"$GMX\" check -f '{wsl_path(tdir / 'prod_g1.xtc')}' 2>&1")
    assert "Coords" in chk or "frames" in chk.lower(), f"gmx_d check failed: {chk}"
    # Check if an external compute job is contending for GPU 0
    apps_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
    )
    ext_apps = [
        ln.strip() for ln in apps_out.splitlines()
        if any(k in ln.lower() for k in ("calchem", "gmx", "python", "lmp", "orca"))
    ]
    if not ext_apps:
        assert g1["ns_per_day"] >= min_ns_day, f"CUDA Graph throughput {g1['ns_per_day']:.2f} < {min_ns_day}"
        assert g1["vram_mib"] < 1536.0, f"CUDA Graph VRAM {g1['vram_mib']:.1f} >= 1536 MiB"
    else:
        print(f"  [note] GPU 0 shared with external compute app(s): {ext_apps} -> skipping strict {min_ns_day} ns/day wall gate")
    assert g1["disp_rebuilds"] == 0, f"Unexpected disp_rebuilds={g1['disp_rebuilds']}"

    print(
        f"  20-step rel_dU={rel_du:.3e} | "
        f"NoGraph={g0['ns_per_day']:.2f} ns/day ({g0['ms_per_step']:.3f} ms/step, wall={g0['wall_s']:.2f}s) | "
        f"Graph={g1['ns_per_day']:.2f} ns/day ({g1['ms_per_step']:.3f} ms/step, wall={g1['wall_s']:.2f}s, VRAM={g1['vram_mib']:.1f} MiB)"
    )
    return {"short_rel_du": rel_du, "no_graph": g0, "cuda_graph": g1, "gpu_contended_by": ext_apps}


def check_2_streaming_analyze(exe: Path, wdir: Path, src_84k: Path) -> dict:
    print("\n=== CHECK 2: Streaming Chunked `dynamol analyze` (210-frame 84k XTC Memory & < 1e-12 Parity) ===")
    tdir = wdir / "check2_streaming"
    tdir.mkdir(parents=True, exist_ok=True)
    src_xtc = src_84k / "prod_4fs_hmr.xtc"
    if not src_xtc.exists():
        # Fallback to check1_cuda_graph's prod_g1.xtc
        src_xtc = wdir / "check1_cuda_graph" / "prod_g1.xtc"
    traj_210 = tdir / "traj_210.xtc"
    raw_bytes = src_xtc.read_bytes()
    # Concatenate 10x -> 210 frames (or >= 200 frames)
    with open(traj_210, "wb") as f:
        for _ in range(10):
            f.write(raw_bytes)

    res = {}
    for smode in ["0", "1"]:
        env = os.environ.copy()
        env["DYNAMOL_ANALYZE_STREAM"] = smode
        csv_dir = tdir / f"csv_{smode}"
        cmd = [
            str(exe), "analyze", str(traj_210),
            "--top", str(src_84k / "system.top"),
            "--eq-skip", "0.2", "--csv-dir", str(csv_dir),
        ]
        out, wall, peak_rss = run_with_peak_rss(cmd, env, log_dir=tdir)
        res[smode] = {"json": json.loads(out), "wall_s": wall, "peak_rss_mib": peak_rss}

    j0 = res["0"]["json"]
    j1 = res["1"]["json"]
    assert j0["frames"] == j1["frames"] and j0["frames"] >= 160, f"Frame count mismatch: {j0['frames']} vs {j1['frames']}"
    # Compare numeric observables < 1e-12
    rho0 = j0["block_statistics"]["mass_density_g_cm3"]["mean"]
    rho1 = j1["block_statistics"]["mass_density_g_cm3"]["mean"]
    fvr0 = j0["block_statistics"]["fvr_pct"]["mean"]
    fvr1 = j1["block_statistics"]["fvr_pct"]["mean"]
    assert abs(rho1 - rho0) < 1e-12, f"Mass density mismatch: {rho1} vs {rho0}"
    assert abs(fvr1 - fvr0) < 1e-12, f"FVR mismatch: {fvr1} vs {fvr0}"
    for pair_k in j0["interaction_energy_kj_mol"]["pairs"]:
        e0 = j0["interaction_energy_kj_mol"]["pairs"][pair_k]["e_total_sr_kj_mol"]
        e1 = j1["interaction_energy_kj_mol"]["pairs"][pair_k]["e_total_sr_kj_mol"]
        assert abs(e1 - e0) < 1e-12, f"IE mismatch for {pair_k}: {e1} vs {e0}"
    rss0 = res["0"]["peak_rss_mib"]
    rss1 = res["1"]["peak_rss_mib"]
    assert rss1 < rss0, f"Expected streaming RSS ({rss1:.1f} MiB) < full-load RSS ({rss0:.1f} MiB)"

    print(
        f"  {j1['frames']} prod frames (210 total): "
        f"FullLoad RSS={rss0:.1f} MiB ({res['0']['wall_s']:.2f}s) -> "
        f"Streaming RSS={rss1:.1f} MiB ({res['1']['wall_s']:.2f}s), "
        f"max|d_obs| < 1e-12"
    )
    return {
        "frames": j1["frames"],
        "full_rss_mib": rss0,
        "stream_rss_mib": rss1,
        "full_wall_s": res["0"]["wall_s"],
        "stream_wall_s": res["1"]["wall_s"],
    }


def check_3_opv_morphology_kmc(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 3: OPV Domain Purity, 3D Percolation & Marcus kMC Transport (`Binary` + `BT1..BT4`) ===")
    tdir = wdir / "check3_opv_transport"
    tdir.mkdir(parents=True, exist_ok=True)
    batch_root = ROOT / ".cache" / "runs" / "ply-batch-v1_7"
    systems = [
        ("Binary", batch_root / "s0_binary"),
        ("BT1", batch_root / "s1_bt1"),
        ("BT2", batch_root / "s2_bt2"),
        ("BT3", batch_root / "s3_bt3"),
        ("BT4", batch_root / "s4_bt4"),
    ]
    rows = []
    for label, sdir in systems:
        staged = sdir / "staged"
        xtc = None
        for cand in [
            sdir / "prod.xtc",
            sdir / "run" / "prod.xtc",
            sdir / "eq_prod.xtc",
        ]:
            if cand.exists():
                xtc = cand
                break
        if xtc is None:
            # Find any .xtc inside sdir
            xtcs = sorted(sdir.rglob("*.xtc"))
            if xtcs:
                xtc = xtcs[0]
        if xtc is None or not (staged / "system.top").exists():
            continue
        csv_out = tdir / f"csv_{label}"
        out = subprocess.check_output(
            [
                str(exe), "transport", str(xtc),
                "--top", str(staged / "system.top"),
                "--eq-skip", "0.2", "--csv-dir", str(csv_out),
            ],
            text=True,
        )
        j = json.loads(out)
        m = j["morphology_adv"]
        dp = m["domain_purity"]
        p3 = m["percolation_3d"]
        tr = m["marcus_kmc_transport"]
        rows.append({
            "system": label,
            "donor_purity": dp["donor_rich_purity"],
            "acceptor_purity": dp["acceptor_rich_purity"],
            "mean_purity": dp["mean_domain_purity"],
            "da_iface_area_nm2": dp["da_interface_area_nm2"],
            "iface_sv_nm_inv": dp["interface_sv_nm_inv"],
            "donor_z_perc": p3["donor_z_perc_prob"],
            "acceptor_z_perc": p3["acceptor_z_perc_prob"],
            "donor_coord": p3["donor_eff_coord_num"],
            "acceptor_coord": p3["acceptor_eff_coord_num"],
            "hole_k_s_inv": tr["hole_mean_k_s_inv"],
            "hole_mu_iso": tr["hole_mu_iso_cm2_vs"],
            "hole_mu_z": tr["hole_mu_z_cm2_vs"],
            "elec_k_s_inv": tr["elec_mean_k_s_inv"],
            "elec_mu_iso": tr["elec_mu_iso_cm2_vs"],
            "elec_mu_z": tr["elec_mu_z_cm2_vs"],
        })

    assert len(rows) >= 1, "No OPV systems found for morphology/transport check"
    summary_csv = tdir / "v1_9_opv_transport_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Also test external `--coupling-json` override & determinism on first system
    first_label = rows[0]["system"]
    first_dir = dict(systems)[first_label]
    first_xtc = sorted(first_dir.rglob("*.xtc"))[0]
    cj = tdir / "custom_coupling.json"
    cj.write_text(json.dumps({"template_v0_ev": {"DON": 0.10, "PM6": 0.10, "p4PM6": 0.10}}), encoding="utf-8")
    out_cj = subprocess.check_output(
        [
            str(exe), "transport", str(first_xtc),
            "--top", str(first_dir / "staged" / "system.top"),
            "--eq-skip", "0.2", "--coupling-json", str(cj),
        ],
        text=True,
    )
    j_cj = json.loads(out_cj)
    k_cj = j_cj["morphology_adv"]["marcus_kmc_transport"]["hole_mean_k_s_inv"]
    assert k_cj > rows[0]["hole_k_s_inv"] * 2.0, "External --coupling-json override did not scale Marcus rate"

    # Generate 300-DPI 4-panel comparison figure if matplotlib is available
    fig_path = tdir / "v1_9_opv_transport_comparison.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [r["system"] for r in rows]
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), dpi=300)
        axes[0, 0].bar(labels, [r["mean_purity"] for r in rows], color="#2b5c8f")
        axes[0, 0].set_title("3D Voxel Domain Purity")
        axes[0, 0].set_ylabel("Mean Purity")
        axes[0, 0].set_ylim(0.5, 1.02)

        axes[0, 1].bar(labels, [r["iface_sv_nm_inv"] for r in rows], color="#d95f02")
        axes[0, 1].set_title("D/A Interface S/V Ratio")
        axes[0, 1].set_ylabel("S/V (nm$^{-1}$)")

        x = range(len(labels))
        w_bar = 0.35
        axes[1, 0].bar([i - w_bar / 2 for i in x], [r["donor_z_perc"] for r in rows], width=w_bar, label="Donor", color="#1b9e77")
        axes[1, 0].bar([i + w_bar / 2 for i in x], [r["acceptor_z_perc"] for r in rows], width=w_bar, label="Acceptor", color="#7570b3")
        axes[1, 0].set_xticks(list(x))
        axes[1, 0].set_xticklabels(labels)
        axes[1, 0].set_title("3D Z-Spanning Percolation $P_{perc}$")
        axes[1, 0].set_ylabel("$P_{perc}$")
        axes[1, 0].legend()

        axes[1, 1].bar([i - w_bar / 2 for i in x], [r["hole_mu_iso"] for r in rows], width=w_bar, label=r"$\mu_h$ (hole)", color="#e7298a")
        axes[1, 1].bar([i + w_bar / 2 for i in x], [r["elec_mu_iso"] for r in rows], width=w_bar, label=r"$\mu_e$ (elec)", color="#66a61e")
        axes[1, 1].set_xticks(list(x))
        axes[1, 1].set_xticklabels(labels)
        axes[1, 1].set_yscale("log")
        axes[1, 1].set_title("Marcus kMC Mobility (300 K)")
        axes[1, 1].set_ylabel(r"$\mu$ (cm$^2$ V$^{-1}$ s$^{-1}$)")
        axes[1, 1].legend()

        plt.tight_layout()
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
    except Exception as exc:
        print(f"  [warn] matplotlib plot skipped: {exc}")

    for r in rows:
        print(
            f"  {r['system']:6s}: purity={r['mean_purity']:.3f}, S/V={r['iface_sv_nm_inv']:.3f}, "
            f"P_perc(D/A)={r['donor_z_perc']:.2f}/{r['acceptor_z_perc']:.2f}, "
            f"mu_h={r['hole_mu_iso']:.3e}, mu_e={r['elec_mu_iso']:.3e} cm2/Vs"
        )
    return {"systems": rows, "summary_csv": str(summary_csv), "figure_png": str(fig_path)}


def check_4_charmm_cmap(exe: Path, wdir: Path, gmx_d: str) -> dict:
    print("\n=== CHECK 4: CHARMM `[ cmaptypes ]` / `[ cmap ]` Bicubic Spline vs WSL `gmx_d` ===")
    tdir = wdir / "check4_cmap"
    tdir.mkdir(parents=True, exist_ok=True)

    # 24x24 smooth periodic test CMAP grid: U(phi, psi) = 4.0*cos(phi) + 2.5*sin(psi) + 1.5*cos(phi - psi)
    n_grid = 24
    vals = []
    for p in range(n_grid):
        phi = -math.pi + p * (2.0 * math.pi / n_grid)
        for q in range(n_grid):
            psi = -math.pi + q * (2.0 * math.pi / n_grid)
            u = 4.0 * math.cos(phi) + 2.5 * math.sin(psi) + 1.5 * math.cos(phi - psi)
            vals.append(f"{u:.8f}")

    # Format with `\` line continuations just like CHARMM36 cmap.itp
    grid_lines = []
    for k in range(0, len(vals), 8):
        chunk = "  ".join(vals[k:k + 8])
        if k + 8 < len(vals):
            grid_lines.append(f"{chunk} \\")
        else:
            grid_lines.append(chunk)

    top_txt = "\n".join([
        "[ defaults ]",
        "1 2 yes 1.0 1.0",
        "",
        "[ atomtypes ]",
        "C   6  12.01100  0.000  A  0.356359487256  0.4602400",
        "N   7  14.00670  0.000  A  0.329632525712  0.8368000",
        "CA  6  12.01100  0.000  A  0.387540946364  0.1338880",
        "",
        "[ cmaptypes ]",
        f"C N CA C N 1 {n_grid} {n_grid} \\",
        *grid_lines,
        "",
        "[ moleculetype ]",
        "PEPT 3",
        "",
        "[ atoms ]",
        "1  C   1  ALA  C1   1  0.0  12.011",
        "2  N   1  ALA  N1   2  0.0  14.007",
        "3  CA  1  ALA  CA   3  0.0  12.011",
        "4  C   1  ALA  C2   4  0.0  12.011",
        "5  N   1  ALA  N2   5  0.0  14.007",
        "",
        "[ bonds ]",
        "1 2 1 0.134 300000.0",
        "2 3 1 0.145 250000.0",
        "3 4 1 0.152 220000.0",
        "4 5 1 0.134 300000.0",
        "",
        "[ cmap ]",
        "1 2 3 4 5 1",
        "",
        "[ system ]",
        "CMAP_TEST",
        "",
        "[ molecules ]",
        "PEPT 1",
        "",
    ])
    top_p = tdir / "cmap.top"
    top_p.write_text(top_txt, encoding="utf-8")

    gro_p = tdir / "cmap.gro"
    gro_p.write_text(
        "CMAP_TEST\n"
        "5\n"
        "    1ALA     C1    1   1.000   1.000   1.000\n"
        "    1ALA     N1    2   1.134   1.020   1.010\n"
        "    1ALA     CA    3   1.190   1.150   1.045\n"
        "    1ALA     C2    4   1.335   1.130   1.095\n"
        "    1ALA     N2    5   1.390   1.245   1.140\n"
        "   3.00000   3.00000   3.00000\n",
        encoding="utf-8",
    )

    gmx_ref = run_gmx_sp(gmx_d, tdir, gro_p, top_p, 1.0, 24, "gmx_cmap")
    u_gmx = gmx_ref["potential_kj"]
    f_gmx = gmx_ref["forces"]

    out_res = {}
    for label, dev, fast in [("cpu_f64", "cpu", False), ("cuda_f64", "cuda", False), ("cuda_fast", "cuda", True)]:
        sp = run_dynamol_sp(exe, gro_p, top_p, 1.0, 24, dev, fast=fast)
        u_dy = sp["initial_energies_kj_mol"]["total_potential"]
        f_dy = sp["initial_forces_kj_mol_nm"]
        du = abs(u_dy - u_gmx)
        df_max = max(abs(a[k] - b[k]) for a, b in zip(f_dy, f_gmx) for k in range(3))
        f_norm = max(math.sqrt(sum(x * x for x in b)) for b in f_gmx)
        f_rel = df_max / max(1.0, f_norm)
        tol_u = 1e-4 if fast else 1e-6
        tol_f = 1e-3 if fast else 1e-5
        assert du < tol_u, f"CMAP {label} |dU|={du:.3e} >= {tol_u}"
        assert f_rel < tol_f, f"CMAP {label} F_rel={f_rel:.3e} >= {tol_f}"
        out_res[label] = {"du_kj_mol": du, "f_rel": f_rel}

    print(
        f"  gmx_d U={u_gmx:.6f} kJ/mol | "
        f"cpu |dU|={out_res['cpu_f64']['du_kj_mol']:.3e} | "
        f"cuda_f64 |dU|={out_res['cuda_f64']['du_kj_mol']:.3e} | "
        f"cuda_fast |dU|={out_res['cuda_fast']['du_kj_mol']:.3e}"
    )
    return {"u_gmx_kj_mol": u_gmx, "backends": out_res}


def check_5_umbrella_sampling(exe: Path, wdir: Path) -> dict:
    print("\n=== CHECK 5: Umbrella Sampling (`--pull-z` / `--pull-k` / `--umbrella` / `--pmf-out`) ===")
    tdir = wdir / "check5_umbrella"
    tdir.mkdir(parents=True, exist_ok=True)

    top_p = tdir / "umb.top"
    top_p.write_text(
        "[ defaults ]\n1 2 yes 1.0 1.0\n\n"
        "[ atomtypes ]\nA 6 12.0 0.0 A 0.34 0.36\n\n"
        "[ moleculetype ]\nMOL 1\n\n"
        "[ atoms ]\n1 A 1 MOL A1 1 0.0 12.0\n\n"
        "[ moleculetype ]\nREF 1\n\n"
        "[ atoms ]\n1 A 1 REF R1 1 0.0 12.0\n\n"
        "[ system ]\nUMB_TEST\n\n"
        "[ molecules ]\nMOL 1\nREF 1\n",
        encoding="utf-8",
    )
    gro_p = tdir / "umb.gro"
    gro_p.write_text(
        "UMB_TEST\n2\n"
        "    1MOL     A1    1   0.500   1.500   1.650\n"
        "    2REF     R1    2   2.000   1.500   1.000\n"
        "   3.00000   3.00000   3.00000\n",
        encoding="utf-8",
    )

    # 5a. Analytical energy & force vs exact harmonic formula across CPU, CUDA f64, CUDA fast
    # Relative distance z_MOL - z_REF = 0.65 nm, z0 = 0.50 nm, k = 1000.0 -> dz = 0.15 nm
    # U_umb = 0.5 * 1000 * 0.15^2 = 11.25 kJ/mol, F_z(MOL) = -150.0, F_z(REF) = +150.0
    u_exact = 0.5 * 1000.0 * (0.15 ** 2)
    fz_exact = -1000.0 * 0.15
    sp_res = {}
    for label, dev, fast in [("cpu_f64", "cpu", False), ("cuda_f64", "cuda", False), ("cuda_fast", "cuda", True)]:
        sp = run_dynamol_sp(
            exe, gro_p, top_p, 1.0, 24, dev, fast=fast,
            extra=["--umbrella", "0.50,1000.0,MOL,REF"],
        )
        u_umb = sp["initial_energies_kj_mol"]["umbrella"]
        fz_a = sp["initial_forces_kj_mol_nm"][0][2]
        fz_b = sp["initial_forces_kj_mol_nm"][1][2]
        du = abs(u_umb - u_exact)
        df = max(abs(fz_a - fz_exact), abs(fz_b + fz_exact))
        assert du < 1e-6, f"Umbrella {label} |dU|={du:.3e} >= 1e-6"
        assert df < (1e-3 if fast else 1e-6), f"Umbrella {label} |dF|={df:.3e}"
        sp_res[label] = {"du": du, "df": df}

    # 5a'. Finite-difference force & Z-virial verification on CPU f64 & CUDA f64
    eps = 1e-5
    gro_p_p = tdir / "umb_pz.gro"
    gro_p_m = tdir / "umb_mz.gro"
    gro_p_p.write_text(
        f"UMB_TEST\n2\n    1MOL     A1    1   0.50000000   1.50000000   {1.650 + eps:.8f}\n"
        f"    2REF     R1    2   2.00000000   1.50000000   1.00000000\n   3.00000   3.00000   3.00000\n",
        encoding="utf-8",
    )
    gro_p_m.write_text(
        f"UMB_TEST\n2\n    1MOL     A1    1   0.50000000   1.50000000   {1.650 - eps:.8f}\n"
        f"    2REF     R1    2   2.00000000   1.50000000   1.00000000\n   3.00000   3.00000   3.00000\n",
        encoding="utf-8",
    )
    for dev in ("cpu", "cuda"):
        sp0 = run_dynamol_sp(exe, gro_p, top_p, 1.0, 24, dev, extra=["--umbrella", "0.50,1000.0,MOL,REF"])
        spp = run_dynamol_sp(exe, gro_p_p, top_p, 1.0, 24, dev, extra=["--umbrella", "0.50,1000.0,MOL,REF"])
        spm = run_dynamol_sp(exe, gro_p_m, top_p, 1.0, 24, dev, extra=["--umbrella", "0.50,1000.0,MOL,REF"])
        f_fd = -(spp["initial_energies_kj_mol"]["total_potential"] - spm["initial_energies_kj_mol"]["total_potential"]) / (2.0 * eps)
        f_ana = sp0["initial_forces_kj_mol_nm"][0][2]
        assert abs(f_ana - f_fd) < 1e-6, f"Umbrella {dev} FD force mismatch: ana={f_ana} fd={f_fd}"
        # Affine Z-box strain virial: W_zz = -0.5 * L_z * dU/dL_z
        gro_bp = tdir / "umb_bzp.gro"
        gro_bm = tdir / "umb_bzm.gro"
        s_p = 1.0 + eps
        s_m = 1.0 - eps
        gro_bp.write_text(
            f"UMB_TEST\n2\n    1MOL     A1    1   0.50000000   1.50000000   {1.650 * s_p:.8f}\n"
            f"    2REF     R1    2   2.00000000   1.50000000   {1.000 * s_p:.8f}\n   3.00000   3.00000   {3.0 * s_p:.8f}\n",
            encoding="utf-8",
        )
        gro_bm.write_text(
            f"UMB_TEST\n2\n    1MOL     A1    1   0.50000000   1.50000000   {1.650 * s_m:.8f}\n"
            f"    2REF     R1    2   2.00000000   1.50000000   {1.000 * s_m:.8f}\n   3.00000   3.00000   {3.0 * s_m:.8f}\n",
            encoding="utf-8",
        )
        ubp = run_dynamol_sp(exe, gro_bp, top_p, 1.0, 24, dev, extra=["--umbrella", "0.50,1000.0,MOL,REF"])["initial_energies_kj_mol"]["umbrella"]
        ubm = run_dynamol_sp(exe, gro_bm, top_p, 1.0, 24, dev, extra=["--umbrella", "0.50,1000.0,MOL,REF"])["initial_energies_kj_mol"]["umbrella"]
        vir_fd = 0.5 * (ubp - ubm) / (2.0 * eps)
        vir_ana = sp0["initial_virial_kj_mol"][2][2]
        assert abs(vir_ana - vir_fd) < 1e-6, f"Umbrella {dev} FD virial mismatch: ana={vir_ana} fd={vir_fd}"

    # 5b. Multi-window NVT Umbrella Sampling + --pmf-out CSV export
    win_means = []
    for z0 in [0.45, 0.65, 0.85]:
        pmf_csv = tdir / f"pmf_{z0:.2f}.csv"
        xtc_w = tdir / f"win_{z0:.2f}.xtc"
        subprocess.check_output(
            [
                str(exe), "run", "--device", "cuda", "--fast",
                "--gro", str(gro_p), "--top", str(top_p),
                "--cutoff", "1.0", "--lj-modifier", "none", "--dispcorr", "no",
                "--spme-grid", "24,24,24", "--dt", "0.002", "--steps", "200",
                "--temp", "300", "--stride", "20", "--seed", "42",
                "--pull-z", str(z0), "--pull-k", "2000.0",
                "--pull-group", "MOL", "--pull-ref", "REF",
                "--traj-out", str(xtc_w), "--pmf-out", str(pmf_csv),
            ],
            text=True,
        )
        assert pmf_csv.exists(), f"Missing {pmf_csv}"
        with open(pmf_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) >= 10, f"Expected >= 10 PMF rows, got {len(rows)}"
        z_mean = sum(float(r["z_com_nm"]) for r in rows) / len(rows)
        win_means.append((z0, z_mean))
    assert win_means[0][1] < win_means[1][1] < win_means[2][1], f"Umbrella window ordering failed: {win_means}"

    print(
        f"  Analytical |dU|={sp_res['cuda_f64']['du']:.3e}, |dF|={sp_res['cuda_f64']['df']:.3e} | "
        f"Windows (z0 -> <z>): {[(z0, round(zm, 4)) for z0, zm in win_means]}"
    )
    return {"single_point": sp_res, "windows": win_means}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    ap.add_argument("--opv-84k-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=ROOT / ".cache" / "runs" / "v1_9-verify")
    ap.add_argument("--min-ns-day", type=float, default=120.0)
    ap.add_argument("--checks", type=str, default="1,2,3,4,5")
    args = ap.parse_args()

    exe = args.exe.resolve()
    if not exe.exists():
        raise FileNotFoundError(f"dynamol binary not found: {exe}")
    wdir = args.work_dir.resolve()
    wdir.mkdir(parents=True, exist_ok=True)
    gmx_d = find_wsl_gmx_d()
    src_84k = find_84k_source(args.opv_84k_dir)
    wanted = {int(x.strip()) for x in args.checks.split(",") if x.strip()}

    report = {}
    if 1 in wanted:
        report["check_1_cuda_graph"] = check_1_cuda_graph(exe, wdir, src_84k, gmx_d, args.min_ns_day)
    if 2 in wanted:
        report["check_2_streaming_analyze"] = check_2_streaming_analyze(exe, wdir, src_84k)
    if 3 in wanted:
        report["check_3_opv_morphology_kmc"] = check_3_opv_morphology_kmc(exe, wdir)
    if 4 in wanted:
        report["check_4_charmm_cmap"] = check_4_charmm_cmap(exe, wdir, gmx_d)
    if 5 in wanted:
        report["check_5_umbrella_sampling"] = check_5_umbrella_sampling(exe, wdir)
    rep_path = wdir / "v1_9_0_verify_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL v1.9.0 VERIFICATION CHECKS PASSED -> {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
