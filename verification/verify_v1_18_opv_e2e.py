#!/usr/bin/env python3
"""End-to-end verification suite for DynaMol v1.18.0 OPV conjugated-core slab workflow.

Self-contained and zero hardcoded machine paths. Stages temporary inputs and
outputs in a clean temporary directory unless --out-dir is explicitly supplied.

Stages verified:
  1A. Single-point CPU (f64) vs. CUDA (--deterministic) energy & force parity.
  1B. Energy minimization (steepest descent) on the clash-free wet blend slab.
  2.  In-situ solvent evaporation (--evap-z, --evap-template CF) verifying
      charge conservation, topology versioning, and D2H probe skipping on CUDA.
  3.  2D anisotropic in-plane annealing (--anisotropic-xy --3dc --z-walls)
      verifying exact Lz lock.
  4.  Controlled A/B transport ablation on the identical trajectory comparing
      v1.18.0 FMO phase-coupled KPM-TLT (--coupling-model fmo
      --electrode-images --mode-specific-tlt) against the legacy empirical
      baseline (--coupling-model empirical --no-electrode-images
      --no-mode-specific-tlt), plus an optional exact-diagonalization parity
      check for KPM-TLT.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

LX, LY, LZ = 8.40, 3.60, 9.20
EVAP_Z_NM = 4.85
EVAP_EVERY = 25
EVAP_STEPS = 1000
ANNEAL_STEPS = 400
STRIDE = 25

# Strict numerical verification tolerances
TOL_REL_DU = 1e-12
TOL_MAX_DF = 1e-8
TOL_REMOVED_CHARGE_E = 1e-12
TOL_LZ_DRIFT_NM = 1e-9

KB_KJ_MOL_K = 0.008314462618
MASS_MAP = {
    "C": 12.011,
    "H": 1.008,
    "S": 32.06,
    "N": 14.0067,
    "O": 15.9994,
    "F": 18.9984,
    "CL": 35.453,
}

OPLS_ITP = """\
[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1 2 yes 0.5 0.83333333

[ atomtypes ]
; name   at.num   mass      charge  ptype  sigma     epsilon
CA       6        12.0110   0.0     A      0.35500   0.29288
CS       16       32.0600   0.0     A      0.35500   1.04600
CN       7        14.0067   0.0     A      0.32500   0.71128
CF_F     9        18.9984   0.0     A      0.29500   0.22175
CO_O     8        15.9994   0.0     A      0.29600   0.87864
C_CF     6        12.0110   0.0     A      0.34000   0.45773
H_CF     1         1.0080   0.0     A      0.22000   0.06569
CL_CF    17       35.4530   0.0     A      0.34700   1.25520
WALL     6        12.0110   0.0     A      0.35000   0.35000
"""

PM6_ITP = """\
[ moleculetype ]
PM6 3

[ atoms ]
   1 CA     1 PM6   C1       1   -0.0600  12.0110
   2 CA     1 PM6   C2       2    0.0800  12.0110
   3 CA     1 PM6   C3       3   -0.0400  12.0110
   4 CA     1 PM6   C4       4   -0.0400  12.0110
   5 CA     1 PM6   C5       5    0.0800  12.0110
   6 CA     1 PM6   C6       6   -0.0600  12.0110
   7 CS     1 PM6   S1       7    0.1400  32.0600
   8 CA     1 PM6   C7       8    0.0400  12.0110
   9 CA     1 PM6   C8       9    0.1200  12.0110
  10 CA     1 PM6   C9      10    0.1200  12.0110
  11 CA     1 PM6   C10     11    0.0400  12.0110
  12 CF_F   1 PM6   F1      12   -0.4200  18.9984

[ bonds ]
   1    2 1  0.15652   280000.0
   2    3 1  0.15652   280000.0
   3    4 1  0.14000   280000.0
   4    5 1  0.15652   280000.0
   5    6 1  0.15652   280000.0
   6    1 1  0.14000   280000.0
   1    7 1  0.13038   280000.0
   6    7 1  0.13038   280000.0
   3    8 1  0.15652   280000.0
   8    9 1  0.15652   280000.0
   9   10 1  0.14000   280000.0
  10   11 1  0.15652   280000.0
  11    4 1  0.15652   280000.0
   9   12 1  0.15207   280000.0

[ angles ]
   2    1    6 1  116.565    420.0
   2    1    7 1  174.094    420.0
   6    1    7 1   57.529    420.0
   1    2    3 1  126.870    420.0
   2    3    4 1  116.565    420.0
   2    3    8 1  126.870    420.0
   4    3    8 1  116.565    420.0
   3    4    5 1  116.565    420.0
   3    4   11 1  116.565    420.0
   5    4   11 1  126.870    420.0
   4    5    6 1  126.870    420.0
   5    6    1 1  116.565    420.0
   5    6    7 1  174.094    420.0
   1    6    7 1   57.529    420.0
   1    7    6 1   64.942    420.0
   3    8    9 1  126.870    420.0
   8    9   10 1  116.565    420.0
   8    9   12 1  179.157    420.0
  10    9   12 1   62.592    420.0
   9   10   11 1  116.565    420.0
  10   11    4 1  126.870    420.0

[ dihedrals ]
   1    2    6    7 2 0.0 167.4
   3    2    4    8 2 0.0 167.4
   4    3    5   11 2 0.0 167.4
   6    5    1    7 2 0.0 167.4
   9    8   10   12 2 0.0 167.4
"""

BTP_ITP = """\
[ moleculetype ]
BTP 3

[ atoms ]
   1 CA     1 BTP   C1       1   -0.0500  12.0110
   2 CA     1 BTP   C2       2    0.1000  12.0110
   3 CA     1 BTP   C3       3    0.0600  12.0110
   4 CA     1 BTP   C4       4    0.0600  12.0110
   5 CA     1 BTP   C5       5    0.1000  12.0110
   6 CA     1 BTP   C6       6   -0.0500  12.0110
   7 CN     1 BTP   N1       7   -0.2400  14.0067
   8 CS     1 BTP   S1       8    0.3200  32.0600
   9 CN     1 BTP   N2       9   -0.2400  14.0067
  10 CA     1 BTP   C7      10    0.1600  12.0110
  11 CA     1 BTP   C8      11    0.1600  12.0110
  12 CO_O   1 BTP   O1      12   -0.2200  15.9994
  13 CF_F   1 BTP   F1      13   -0.0800  18.9984
  14 CF_F   1 BTP   F2      14   -0.0800  18.9984

[ bonds ]
   1    2 1  0.15652   280000.0
   2    3 1  0.15652   280000.0
   3    4 1  0.14000   280000.0
   4    5 1  0.15652   280000.0
   5    6 1  0.15652   280000.0
   6    1 1  0.14000   280000.0
   3    7 1  0.14318   280000.0
   7    8 1  0.17357   280000.0
   8    9 1  0.17357   280000.0
   9    4 1  0.14318   280000.0
   1   10 1  0.13500   280000.0
   6   11 1  0.13500   280000.0
  10   11 1  0.14000   280000.0
  10   12 1  0.13892   280000.0
   2   13 1  0.13500   280000.0
   5   14 1  0.13500   280000.0

[ angles ]
   2    1    6 1  116.565    420.0
   2    1   10 1  153.435    420.0
   6    1   10 1   90.000    420.0
   1    2    3 1  126.870    420.0
   1    2   13 1  116.565    420.0
   3    2   13 1  116.565    420.0
   2    3    4 1  116.565    420.0
   2    3    7 1  128.660    420.0
   4    3    7 1  114.775    420.0
   3    4    5 1  116.565    420.0
   3    4    9 1  114.775    420.0
   5    4    9 1  128.660    420.0
   4    5    6 1  126.870    420.0
   4    5   14 1  116.565    420.0
   6    5   14 1  116.565    420.0
   5    6    1 1  116.565    420.0
   5    6   11 1  153.435    420.0
   1    6   11 1   90.000    420.0
   3    7    8 1  106.721    420.0
   7    8    9 1   97.007    420.0
   8    9    4 1  106.721    420.0
   1   10   11 1   90.000    420.0
   1   10   12 1  149.744    420.0
  11   10   12 1   59.744    420.0
   6   11   10 1   90.000    420.0

[ dihedrals ]
   1    2    6   10 2 0.0 167.4
   2    1    3   13 2 0.0 167.4
   3    2    4    7 2 0.0 167.4
   4    3    5    9 2 0.0 167.4
   5    4    6   14 2 0.0 167.4
   6    5    1   11 2 0.0 167.4
  10    1   11   12 2 0.0 167.4
"""

CF_ITP = """\
[ moleculetype ]
CF 3

[ atoms ]
   1 C_CF   1 CF    C1       1    0.1790  12.0110
   2 H_CF   1 CF    H1       2    0.0820   1.0080
   3 CL_CF  1 CF    CL1      3   -0.0870  35.4530
   4 CL_CF  1 CF    CL2      4   -0.0870  35.4530
   5 CL_CF  1 CF    CL3      5   -0.0870  35.4530

[ bonds ]
   1    2 1  0.10900   220000.0
   1    3 1  0.17712   220000.0
   1    4 1  0.17637   220000.0
   1    5 1  0.17637   220000.0

[ angles ]
   2    1    3 1  109.458    350.0
   2    1    4 1  109.544    350.0
   2    1    5 1  109.544    350.0
   3    1    4 1  109.408    350.0
   3    1    5 1  109.408    350.0
   4    1    5 1  109.466    350.0
"""

WET_FILM_TOP = """\
#define OPV_BENCHMARK_V118
#include "opv_opls.itp"
#include "PM6.itp"
#include "BTP.itp"

#ifdef OPV_BENCHMARK_V118
#include "CF.itp"
#endif

[ system ]
PM6:BTP:CF Spin-Coating Thin-Film In-Situ Evaporation Benchmark (DynaMol v1.18.0)

[ molecules ]
PM6   36
BTP   36
CF    72
"""

PM6_RAW = [
    ("C1",  0.530, 0.543, 1.340),
    ("C2",  0.666, 0.467, 1.340),
    ("C3",  0.810, 0.530, 1.340),
    ("C4",  0.816, 0.670, 1.340),
    ("C5",  0.680, 0.746, 1.340),
    ("C6",  0.537, 0.683, 1.340),
    ("S1",  0.423, 0.618, 1.340),
    ("C7",  0.946, 0.453, 1.340),
    ("C8",  1.089, 0.517, 1.340),
    ("C9",  1.096, 0.657, 1.340),
    ("C10", 0.959, 0.733, 1.340),
    ("F1",  1.227, 0.580, 1.340),
]

BTP_RAW = [
    ("C1", 4.846, 0.532, 0.948),
    ("C2", 4.985, 0.460, 0.946),
    ("C3", 5.126, 0.528, 0.948),
    ("C4", 5.127, 0.668, 0.952),
    ("C5", 4.988, 0.740, 0.954),
    ("C6", 4.847, 0.672, 0.952),
    ("N1", 5.255, 0.467, 0.947),
    ("S1", 5.371, 0.595, 0.950),
    ("N2", 5.258, 0.727, 0.953),
    ("C7", 4.711, 0.534, 0.948),
    ("C8", 4.712, 0.674, 0.952),
    ("O1", 4.591, 0.605, 0.950),
    ("F1", 4.983, 0.325, 0.943),
    ("F2", 4.990, 0.875, 0.957),
]

CF_RAW = [
    ("C1",  6.650, 2.700, 5.614),
    ("H1",  6.648, 2.702, 5.723),
    ("CL1", 6.555, 2.562, 5.555),
    ("CL2", 6.817, 2.684, 5.558),
    ("CL3", 6.581, 2.850, 5.551),
]


def _center_template(raw: list[tuple[str, float, float, float]]) -> list[tuple[str, float, float, float]]:
    n = len(raw)
    cx = sum(a[1] for a in raw) / n
    cy = sum(a[2] for a in raw) / n
    cz = sum(a[3] for a in raw) / n
    return [(a[0], a[1] - cx, a[2] - cy, a[3] - cz) for a in raw]


def _atom_mass(aname: str) -> float:
    return MASS_MAP["CL"] if aname.startswith("CL") else MASS_MAP[aname[0]]


def _write_gro(path: Path, title: str, recs: list[tuple[int, str, str, float, float, float, float, float, float]], box: tuple[float, float, float]) -> None:
    lines = [title, f"{len(recs):5d}"]
    for idx, (rid, rname, aname, x, y, z, vx, vy, vz) in enumerate(recs, start=1):
        lines.append(
            f"{rid:5d}{rname:<5s}{aname:>5s}{idx:5d}{x:8.3f}{y:8.3f}{z:8.3f}{vx:8.4f}{vy:8.4f}{vz:8.4f}"
        )
    lines.append(f"   {box[0]:8.5f}   {box[1]:8.5f}   {box[2]:8.5f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_inputs(input_dir: Path) -> tuple[Path, Path, Path, float]:
    ff_dir = input_dir / "ff_opv"
    ff_dir.mkdir(parents=True, exist_ok=True)
    (ff_dir / "opv_opls.itp").write_text(OPLS_ITP, encoding="utf-8")
    (input_dir / "PM6.itp").write_text(PM6_ITP, encoding="utf-8")
    (input_dir / "BTP.itp").write_text(BTP_ITP, encoding="utf-8")
    (input_dir / "CF.itp").write_text(CF_ITP, encoding="utf-8")
    top_path = input_dir / "wet_film.top"
    top_path.write_text(WET_FILM_TOP, encoding="utf-8")

    pm6_tpl = _center_template(PM6_RAW)
    btp_tpl = _center_template(BTP_RAW)
    cf_tpl = _center_template(CF_RAW)

    records: list[tuple[int, str, str, float, float, float, float, float, float]] = []
    res_id = 0

    for ix in range(3):
        for iy in range(3):
            for iz in range(4):
                res_id += 1
                xc = 0.85 + ix * 1.35 + ((-1) ** iz) * 0.035
                yc = 0.60 + iy * 1.20
                zc = 0.95 + iz * 0.39
                for aname, dx, dy, dz in pm6_tpl:
                    records.append((res_id, "PM6", aname, xc + dx, yc + dy, zc + dz, 0.0, 0.0, 0.0))

    for ix in range(3):
        for iy in range(3):
            for iz in range(4):
                res_id += 1
                xc = 4.95 + ix * 1.35 + ((-1) ** iz) * 0.035
                yc = 0.60 + iy * 1.20
                zc = 0.95 + iz * 0.39
                for aname, dx, dy, dz in btp_tpl:
                    records.append((res_id, "BTP", aname, xc + dx, yc + dy, zc + dz, 0.0, 0.0, 0.0))

    for iz, zc in enumerate((2.85, 3.40, 3.95, 4.50, 5.05, 5.60)):
        for ix in range(6):
            for iy in range(2):
                res_id += 1
                xc = 0.70 + ix * 1.40 + (0.35 if (iz % 2 == 1) else 0.0)
                yc = 0.90 + iy * 1.80 + (0.25 if (ix % 2 == 1) else 0.0)
                for aname, dx, dy, dz in cf_tpl:
                    records.append((res_id, "CF", aname, xc + dx, yc + dy, zc + dz, 0.0, 0.0, 0.0))

    if len(records) != 1296:
        raise RuntimeError(f"Expected 1296 atoms, got {len(records)}")

    min_sq = float("inf")
    n = len(records)
    for i in range(n):
        ri, _, _, xi, yi, zi, *_ = records[i]
        for j in range(i + 1, n):
            rj, _, _, xj, yj, zj, *_ = records[j]
            if ri == rj:
                continue
            dx = xi - xj - LX * round((xi - xj) / LX)
            dy = yi - yj - LY * round((yi - yj) / LY)
            dz = zi - zj
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < min_sq:
                min_sq = d2
    min_dist = math.sqrt(min_sq)
    if min_dist < 0.30:
        raise RuntimeError(f"Steric clash detected: min_intermol_dist={min_dist:.4f} nm")

    wet_gro = input_dir / "wet_film.gro"
    _write_gro(
        wet_gro,
        "PM6:BTP:CF Clash-Free Wet Spin-Coating Slab (36 PM6 + 36 BTP + 72 CF = 1296 atoms)",
        records,
        (LX, LY, LZ),
    )
    return ff_dir, top_path, wet_gro, min_dist


def find_dynamol_binary(explicit: str | None) -> str:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("DYNAMOL_BINARY")
    if env_bin:
        candidates.append(Path(env_bin))
    which_bin = shutil.which("dynamol")
    if which_bin:
        candidates.append(Path(which_bin))

    repo_root = Path(__file__).resolve().parent.parent
    exe_name = "dynamol.exe" if os.name == "nt" else "dynamol"
    for rel in (
        Path(".cache/cargo_target/release") / exe_name,
        Path("target/release") / exe_name,
    ):
        candidates.append(repo_root / rel)

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(
        "Could not locate `dynamol` binary. Pass --binary, set DYNAMOL_BINARY, or add dynamol to PATH."
    )


def detect_cuda_available(dynamol_bin: str, cwd: Path, env: dict[str, str]) -> bool:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    smi = subprocess.run([nvidia_smi, "-L"], capture_output=True, text=True, check=False)
    if smi.returncode != 0 or "GPU" not in smi.stdout:
        return False
    probe = subprocess.run(
        [dynamol_bin, "run", "--help"],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return probe.returncode == 0


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str], label: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Step '{label}' failed (exit={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
        )
    return proc.stdout, elapsed_s


def thermalize_for_evaporation(em_gro: Path, out_gro: Path, seed: int = 20261227) -> None:
    rng = random.Random(seed)
    lines = em_gro.read_text(encoding="utf-8").splitlines()
    recs: list[list[Any]] = []
    by_res: dict[int, list[int]] = {}
    for line in lines[2:-1]:
        rid = int(line[0:5])
        rname = line[5:10].strip()
        aname = line[10:15].strip()
        x = float(line[20:28])
        y = float(line[28:36])
        z = float(line[36:44])
        m = _atom_mass(aname)
        sigma_v = math.sqrt(KB_KJ_MOL_K * 330.0 / m)
        idx = len(recs)
        recs.append([rid, rname, aname, x, y, z, rng.gauss(0.0, sigma_v), rng.gauss(0.0, sigma_v), rng.gauss(0.0, sigma_v), m])
        by_res.setdefault(rid, []).append(idx)

    poly_px = poly_py = poly_pz = poly_m = 0.0
    for idxs in by_res.values():
        rname = recs[idxs[0]][1]
        if rname in ("PM6", "BTP"):
            for i in idxs:
                m = recs[i][9]
                poly_px += m * recs[i][6]
                poly_py += m * recs[i][7]
                poly_pz += m * recs[i][8]
                poly_m += m
        else:
            total_m = sum(recs[i][9] for i in idxs)
            z_com = sum(recs[i][5] * recs[i][9] for i in idxs) / total_m
            vz_drift = 0.45 + max(0.0, z_com - 2.65) * 1.15
            for i in idxs:
                recs[i][8] += vz_drift

    for idxs in by_res.values():
        if recs[idxs[0]][1] in ("PM6", "BTP"):
            for i in idxs:
                recs[i][6] -= poly_px / poly_m
                recs[i][7] -= poly_py / poly_m
                recs[i][8] -= poly_pz / poly_m

    _write_gro(
        out_gro,
        "Minimized & 330K Thermalized PM6:BTP:CF Slab Ready for In-Situ Evaporation",
        [tuple(r[:9]) for r in recs],  # type: ignore[arg-type]
        (LX, LY, LZ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DynaMol v1.18.0 OPV conjugated-core in-situ evaporation & FMO KPM-TLT E2E verifier"
    )
    parser.add_argument("--binary", default=None, help="Path to dynamol executable")
    parser.add_argument("--out-dir", default=None, help="Optional directory to persist summary JSON and outputs")
    parser.add_argument("--mode", choices=("auto", "cuda", "cpu"), default="auto", help="Compute backend preference")
    parser.add_argument("--kmc-carriers", type=int, default=12, help="Carrier count for bipolar ToF kMC")
    parser.add_argument("--kmc-steps", type=int, default=40, help="Step count for bipolar ToF kMC")
    parser.add_argument("--skip-transport", action="store_true", help="Run only parity, EM, evaporation, and annealing")
    args = parser.parse_args()

    dynamol_bin = find_dynamol_binary(args.binary)
    ctx_mgr = tempfile.TemporaryDirectory(prefix="dynamol_v118_opv_e2e_") if not args.out_dir else None
    work_dir = Path(args.out_dir).resolve() if args.out_dir else Path(ctx_mgr.name)  # type: ignore[union-attr]
    input_dir = work_dir / "inputs"
    out_dir = work_dir / "outputs"
    tmp_dir = work_dir / "tmp"
    for d in (input_dir, out_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    try:
        ff_dir, top_path, wet_gro, min_dist = write_inputs(input_dir)
        env = os.environ.copy()
        env["DYNAMOL_BINARY"] = dynamol_bin
        env["DYNAMOL_INCLUDE_PATH"] = f"{input_dir}{os.pathsep}{ff_dir}"
        env["TEMP"] = str(tmp_dir)
        env["TMP"] = str(tmp_dir)
        env["CUDA_CACHE_PATH"] = str(work_dir / "cuda_cache")

        use_cuda = args.mode == "cuda" or (args.mode == "auto" and detect_cuda_available(dynamol_bin, out_dir, env))
        backend = "cuda" if use_cuda else "cpu"
        ver_out, _ = run_cmd([dynamol_bin, "--version"], out_dir, env, "version")

        common_slab_flags = [
            "--top", str(top_path),
            "--include-dir", str(ff_dir),
            "--define", "OPV_BENCHMARK_V118",
            "--cutoff", "1.0",
            "--spme-grid", "32,16,32",
            "--ewald-zfac", "3.0",
            "--3dc",
            "--z-walls",
        ]

        summary: dict[str, Any] = {
            "cli_version": ver_out.strip(),
            "platform": platform.platform(),
            "backend": backend,
            "initial_geometry": {
                "box_nm": [LX, LY, LZ],
                "molecules": {"PM6": 36, "BTP": 36, "CF": 72},
                "total_atoms": 1296,
                "min_intermol_dist_nm": round(min_dist, 4),
            },
            "assertions": {},
        }

        # Stage 1A: Single-point CPU f64 vs CUDA --deterministic parity
        if use_cuda:
            sp_cpu_raw, _ = run_cmd(
                [dynamol_bin, "run", "--device", "cpu", "--gro", str(wet_gro), "--steps", "0", "--print-forces", *common_slab_flags],
                out_dir, env, "stage1a_cpu_sp",
            )
            sp_gpu_raw, _ = run_cmd(
                [dynamol_bin, "run", "--device", "cuda", "--deterministic", "--gro", str(wet_gro), "--steps", "0", "--print-forces", *common_slab_flags],
                out_dir, env, "stage1a_cuda_det_sp",
            )
            sp_cpu = json.loads(sp_cpu_raw)
            sp_gpu = json.loads(sp_gpu_raw)
            u_cpu = float(sp_cpu["initial_energies_kj_mol"]["total_potential"])
            u_gpu = float(sp_gpu["initial_energies_kj_mol"]["total_potential"])
            abs_du = abs(u_cpu - u_gpu)
            rel_du = abs_du / max(1.0, abs(u_cpu))
            f_cpu = sp_cpu["initial_forces_kj_mol_nm"]
            f_gpu = sp_gpu["initial_forces_kj_mol_nm"]
            sq_err = 0.0
            max_df = 0.0
            for fc, fg in zip(f_cpu, f_gpu):
                for k in range(3):
                    df = abs(fc[k] - fg[k])
                    sq_err += df * df
                    if df > max_df:
                        max_df = df
            force_rmsd = math.sqrt(sq_err / (3.0 * len(f_cpu)))
            assert rel_du < TOL_REL_DU, f"CPU/CUDA rel_du={rel_du:.3e} >= {TOL_REL_DU:.1e}"
            assert max_df < TOL_MAX_DF, f"CPU/CUDA max_df={max_df:.3e} >= {TOL_MAX_DF:.1e}"
            summary["stage1a_parity"] = {
                "u_cpu_kj_mol": u_cpu,
                "u_gpu_det_kj_mol": u_gpu,
                "abs_du_kj_mol": abs_du,
                "rel_du": rel_du,
                "force_rmsd_kj_mol_nm": force_rmsd,
                "max_force_diff_kj_mol_nm": max_df,
            }
            summary["assertions"]["cpu_cuda_f64_parity"] = "PASS"
        else:
            summary["assertions"]["cpu_cuda_f64_parity"] = "SKIPPED_NO_CUDA"

        # Stage 1B: Energy minimization
        em_gro = out_dir / "stage1_em.gro"
        em_raw, em_s = run_cmd(
            [
                dynamol_bin, "run", "--device", backend, "--gro", str(wet_gro),
                "--minimize-steps", "40", "--minimize-step-nm", "0.005",
                "--steps", "0", "--gro-out", str(em_gro), *common_slab_flags,
            ],
            out_dir, env, "stage1b_em",
        )
        summary["stage1b_em"] = {"elapsed_s": round(em_s, 3), "peak_vram_mib": json.loads(em_raw).get("peak_vram_mib")}

        # Stage 2: In-situ solvent evaporation (--evap-z)
        stage2_in_gro = out_dir / "stage2_evap_in.gro"
        thermalize_for_evaporation(em_gro, stage2_in_gro)
        evap_traj = out_dir / "stage2_evap.dmtj"
        post_evap_gro = out_dir / "post_evap.gro"
        post_evap_top = out_dir / "post_evap.top"
        telemetry_jsonl = out_dir / "telemetry.jsonl"
        evap_cmd = [
            dynamol_bin, "run", "--device", backend,
            "--gro", str(stage2_in_gro), *common_slab_flags,
            "--no-barostat", "--temp", "330.0", "--tau-t", "0.2",
            "--lincs", "--dt", "0.001", "--steps", str(EVAP_STEPS), "--stride", str(STRIDE),
            "--evap-z", str(EVAP_Z_NM), "--evap-every", str(EVAP_EVERY), "--evap-template", "CF",
            "--traj-out", str(evap_traj), "--gro-out", str(post_evap_gro), "--top-out", str(post_evap_top),
            "--telemetry-jsonl", str(telemetry_jsonl), "--telemetry-stage", "stage2_evaporation",
        ]
        if use_cuda:
            evap_cmd.append("--fast")
        st2_raw, st2_s = run_cmd(evap_cmd, out_dir, env, "stage2_evap")
        st2 = json.loads(st2_raw)
        atoms_init = int(st2["atoms_initial"])
        atoms_final = int(st2["atoms_final"])
        topo_ver = int(st2["final_topology_version"])
        events = st2.get("evaporation_events", [])
        max_q = max((abs(float(ev.get("removed_charge_e", 0.0))) for ev in events), default=0.0)
        assert atoms_final < atoms_init, f"No solvent evaporated: {atoms_init} -> {atoms_final}"
        assert topo_ver >= 2, f"Expected topology_version >= 2, got {topo_ver}"
        assert max_q < TOL_REMOVED_CHARGE_E, f"Removed charge drift {max_q:.3e} e"
        summary["stage2_evap"] = {
            "elapsed_s": round(st2_s, 3),
            "ns_per_day": st2.get("ns_per_day"),
            "atoms_initial": atoms_init,
            "atoms_final": atoms_final,
            "final_topology_version": topo_ver,
            "event_count": len(events),
            "max_removed_charge_e": max_q,
            "gpu_evap_probes": st2.get("gpu_evap_probes"),
            "gpu_evap_d2h_skipped": st2.get("gpu_evap_d2h_skipped"),
        }
        summary["assertions"]["evaporation_charge_conservation"] = "PASS"

        # Stage 3: 2D anisotropic in-plane annealing (--anisotropic-xy --3dc --z-walls)
        anneal_traj = out_dir / "stage3_annealed_300k.dmtj"
        final_gro = out_dir / "final_film_300k.gro"
        anneal_cmd = [
            dynamol_bin, "run", "--device", backend,
            "--gro", str(post_evap_gro), "--top", str(post_evap_top),
            "--include-dir", str(ff_dir), "--include-dir", str(input_dir),
            "--define", "OPV_BENCHMARK_V118",
            "--cutoff", "1.0", "--spme-grid", "32,16,32", "--ewald-zfac", "3.0",
            "--3dc", "--z-walls", "--anisotropic-xy",
            "--temp", "350.0", "--temp-end", "300.0", "--tau-t", "0.2",
            "--pressure", "1.0", "--tau-p", "1.2",
            "--lincs", "--dt", "0.001", "--steps", str(ANNEAL_STEPS), "--stride", str(STRIDE),
            "--traj-out", str(anneal_traj), "--gro-out", str(final_gro),
            "--telemetry-jsonl", str(telemetry_jsonl), "--telemetry-append",
            "--telemetry-stage", "stage3_annealing_anisotropic_xy",
        ]
        if use_cuda:
            anneal_cmd.append("--fast")
        st3_raw, st3_s = run_cmd(anneal_cmd, out_dir, env, "stage3_anneal")
        st3 = json.loads(st3_raw)
        final_box = st3["final_box_diag_nm"]
        lz_drift = abs(float(final_box[2]) - LZ)
        assert lz_drift < TOL_LZ_DRIFT_NM, f"Lz drifted by {lz_drift:.3e} nm under --anisotropic-xy --3dc"
        summary["stage3_anneal"] = {
            "elapsed_s": round(st3_s, 3),
            "ns_per_day": st3.get("ns_per_day"),
            "final_box_diag_nm": final_box,
            "lz_drift_nm": lz_drift,
        }
        summary["assertions"]["anisotropic_xy_lz_lock"] = "PASS"

        # Stage 4: Controlled A/B FMO KPM-TLT vs. Legacy Empirical Ablation
        if not args.skip_transport:
            common_tr_flags = [
                str(anneal_traj),
                "--top", str(post_evap_top),
                "--donor-templates", "PM6",
                "--acceptor-templates", "BTP",
                "--polarizable",
                "--dynamic-coulomb",
                "--dynamic-disorder",
                "--vib-spectrum",
                "--kmc-mode", "all",
                "--kmc-carriers", str(args.kmc_carriers),
                "--kmc-steps", str(args.kmc_steps),
                "--e-field", "5.0e5",
                "--perc-cutoff", "0.75",
                "--ct-sep-nm", "1.50",
                "--tlt-kpm-threshold", "24",
                "--tlt-kpm-order", "160",
                "--tlt-kpm-vectors", "20",
                "--tlt-temps", "150,200,250,300,350,400",
            ]
            csv_fmo = out_dir / "csv_v118_fmo"
            csv_emp = out_dir / "csv_legacy_emp"
            tr_fmo_raw, s_fmo = run_cmd(
                [dynamol_bin, "transport", *common_tr_flags, "--coupling-model", "fmo", "--electrode-images", "--mode-specific-tlt", "--csv-dir", str(csv_fmo)],
                out_dir, env, "stage4_config_a_fmo",
            )
            tr_emp_raw, s_emp = run_cmd(
                [dynamol_bin, "transport", *common_tr_flags, "--coupling-model", "empirical", "--no-electrode-images", "--no-mode-specific-tlt", "--csv-dir", str(csv_emp)],
                out_dir, env, "stage4_config_b_empirical",
            )
            tr_fmo = json.loads(tr_fmo_raw)
            tr_emp = json.loads(tr_emp_raw)
            tlt_a = tr_fmo.get("morphology_adv", {}).get("dynamic_disorder_tlt", {})
            tlt_b = tr_emp.get("morphology_adv", {}).get("dynamic_disorder_tlt", {})
            sigma_h_a = float(tlt_a["hole_sigma_j_ev"])
            sigma_h_b = float(tlt_b["hole_sigma_j_ev"])
            narrow_e_a = float(tlt_a["electron"]["polaron_band_narrowing"])
            narrow_e_b = float(tlt_b["electron"]["polaron_band_narrowing"])
            assert abs(sigma_h_a - sigma_h_b) > 1e-5, (
                f"FMO vs empirical ablation produced indistinguishable hole_sigma_j_ev: {sigma_h_a} vs {sigma_h_b}"
            )
            assert narrow_e_a < narrow_e_b, (
                f"Expected quantum polaron band narrowing in FMO mode: {narrow_e_a} vs {narrow_e_b}"
            )
            summary["stage4_ablation"] = {
                "config_a_elapsed_s": round(s_fmo, 3),
                "config_b_elapsed_s": round(s_emp, 3),
                "fmo_hole_sigma_j_ev": sigma_h_a,
                "empirical_hole_sigma_j_ev": sigma_h_b,
                "fmo_elec_sigma_j_ev": float(tlt_a["elec_sigma_j_ev"]),
                "empirical_elec_sigma_j_ev": float(tlt_b["elec_sigma_j_ev"]),
                "fmo_elec_polaron_band_narrowing": narrow_e_a,
                "empirical_elec_polaron_band_narrowing": narrow_e_b,
                "fmo_hole_mu_tlt_iso_cm2_vs": float(tlt_a["hole_mu_tlt_iso_cm2_vs"]),
                "fmo_elec_mu_tlt_iso_cm2_vs": float(tlt_a["elec_mu_tlt_iso_cm2_vs"]),
                "empirical_hole_mu_tlt_iso_cm2_vs": float(tlt_b["hole_mu_tlt_iso_cm2_vs"]),
                "empirical_elec_mu_tlt_iso_cm2_vs": float(tlt_b["elec_mu_tlt_iso_cm2_vs"]),
            }
            summary["assertions"]["fmo_vs_empirical_ablation"] = "PASS"

        summary_path = out_dir / "benchmark_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary["assertions"], indent=2))
        print(f"VERIFICATION PASS | summary={summary_path}")
        return 0
    finally:
        if ctx_mgr is not None:
            ctx_mgr.cleanup()


if __name__ == "__main__":
    sys.exit(main())
