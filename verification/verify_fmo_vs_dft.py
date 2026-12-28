#!/usr/bin/env python3
"""Quantitative verification of DynaMol `FmoSlaterKoster` frontier-orbital couplings
against first-principles DFT (ORCA 6.1.1 B3LYP/def2-SVP ESD) dimer lateral slip scans.

Zero hardcoded machine paths: auto-locates `fmo_probe` in repository build directories
or via --probe / $DYNAMOL_FMO_PROBE.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def find_fmo_probe(explicit: str | None) -> str:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"fmo_probe not found at --probe: {p}")
    env_p = os.environ.get("DYNAMOL_FMO_PROBE", "").strip()
    if env_p and Path(env_p).is_file():
        return str(Path(env_p).resolve())
    exe = "fmo_probe.exe" if os.name == "nt" else "fmo_probe"
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        Path(".cache/cargo_target/release") / exe,
        Path(".cache/cargo_target/debug") / exe,
        Path("target/release") / exe,
        Path("target/debug") / exe,
    ):
        cand = repo_root / rel
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(
        "Could not locate `fmo_probe`. Build it with `cargo build --release -p dynamol-verification --locked`."
    )


def fit_scale_and_metrics(pred_raw: list[float], ref: list[float]) -> dict[str, float]:
    """Least-squares through-origin scale V0 = (p . r) / (p . p), Pearson R, R^2, and MAE (meV)."""
    n = len(ref)
    p = [abs(x) for x in pred_raw]
    r = [abs(y) for y in ref]
    pp = sum(x * x for x in p)
    pr = sum(x * y for x, y in zip(p, r))
    v0 = pr / pp if pp > 1e-30 else 0.0
    fitted = [v0 * x for x in p]

    mean_r = sum(r) / n
    mean_f = sum(fitted) / n
    cov = sum((a - mean_f) * (b - mean_r) for a, b in zip(fitted, r))
    var_f = sum((a - mean_f) ** 2 for a in fitted)
    var_r = sum((b - mean_r) ** 2 for b in r)
    pearson_r = cov / math.sqrt(var_f * var_r) if (var_f > 1e-30 and var_r > 1e-30) else 0.0
    ss_res = sum((a - b) ** 2 for a, b in zip(fitted, r))
    r2_origin = 1.0 - ss_res / var_r if var_r > 1e-30 else 0.0
    mae_mev = (sum(abs(a - b) for a, b in zip(fitted, r)) / n) * 1000.0
    return {
        "v0_opt_ev": round(v0, 5),
        "pearson_r": round(pearson_r, 4),
        "r2": round(r2_origin, 4),
        "mae_mev": round(mae_mev, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify DynaMol FMO Slater-Koster couplings against DFT ESD scans")
    parser.add_argument("--probe", default=None, help="Path to fmo_probe binary")
    parser.add_argument(
        "--ref",
        default=str(Path(__file__).resolve().parent / "fixtures" / "dft_dimer_j_ref.json"),
        help="Path to DFT reference JSON",
    )
    parser.add_argument("--out-json", default=None, help="Optional path to save quantitative calibration report")
    args = parser.parse_args()

    probe_bin = find_fmo_probe(args.probe)
    ref_path = Path(args.ref).resolve()
    ref_meta = json.loads(ref_path.read_text(encoding="utf-8"))

    raw = subprocess.check_output([probe_bin, str(ref_path)], text=True)
    probe_data: dict[str, list[dict[str, Any]]] = json.loads(raw)

    report: dict[str, Any] = {
        "reference_method": ref_meta.get("method"),
        "reference_software": ref_meta.get("software"),
        "dz_angstrom": ref_meta.get("dz_angstrom"),
        "dimers": {},
        "assertions": {},
    }

    for name, rows in probe_data.items():
        dft_h = [float(r["dft_j_hole_ev"]) for r in rows]
        dft_e = [float(r["dft_j_elec_ev"]) for r in rows]
        fmo_h = [float(r["fmo_unit_hole"]) for r in rows]
        fmo_e = [float(r["fmo_unit_elec"]) for r in rows]
        emp = [float(r["emp_unit"]) for r in rows]

        m_fmo_h = fit_scale_and_metrics(fmo_h, dft_h)
        m_emp_h = fit_scale_and_metrics(emp, dft_h)
        m_fmo_e = fit_scale_and_metrics(fmo_e, dft_e)
        m_emp_e = fit_scale_and_metrics(emp, dft_e)

        sign_flip_h = (min(fmo_h) < -1e-4) and (max(fmo_h) > 1e-4)
        sign_flip_e = (min(fmo_e) < -1e-4) and (max(fmo_e) > 1e-4)

        dx_vals = [float(r["dx_angstrom"]) for r in rows]
        dft_h_min_dx = dx_vals[min(range(len(dft_h)), key=lambda idx: abs(dft_h[idx]))]
        fmo_h_min_dx = dx_vals[min(range(len(fmo_h)), key=lambda idx: abs(fmo_h[idx]))]
        dft_e_min_dx = dx_vals[min(range(len(dft_e)), key=lambda idx: abs(dft_e[idx]))]
        fmo_e_min_dx = dx_vals[min(range(len(fmo_e)), key=lambda idx: abs(fmo_e[idx]))]

        report["dimers"][name] = {
            "n_points": len(rows),
            "pi_atoms": rows[0]["pi_atoms"],
            "hole_fmo": m_fmo_h,
            "hole_empirical": m_emp_h,
            "elec_fmo": m_fmo_e,
            "elec_empirical": m_emp_e,
            "fmo_sign_inversion_hole": sign_flip_h,
            "fmo_sign_inversion_elec": sign_flip_e,
            "hole_min_dx_angstrom": {"dft": dft_h_min_dx, "fmo": fmo_h_min_dx},
            "elec_min_dx_angstrom": {"dft": dft_e_min_dx, "fmo": fmo_e_min_dx},
        }

        # Quantitative gates:
        # 1. FMO must outperform EmpiricalExponential on both hole and electron channels.
        # 2. On clean non-crossing channels (ethene HOMO/LUMO, thiophene LUMO), Pearson R > 0.90.
        # 3. On nodal-crossing channels (ethene LUMO, thiophene a2 HOMO), FMO must invert sign
        #    and match the DFT nodal minimum position within <= 0.40 Angstrom.
        assert m_fmo_h["pearson_r"] > m_emp_h["pearson_r"], (
            f"{name} hole FMO must beat empirical baseline: {m_fmo_h} vs {m_emp_h}"
        )
        assert m_fmo_e["pearson_r"] > m_emp_e["pearson_r"], (
            f"{name} elec FMO must beat empirical baseline: {m_fmo_e} vs {m_emp_e}"
        )
        assert m_fmo_e["pearson_r"] > 0.90, f"{name} elec FMO Pearson R too low: {m_fmo_e}"
        if name == "ethene":
            assert m_fmo_h["pearson_r"] > 0.98, f"ethene hole FMO Pearson R too low: {m_fmo_h}"
            assert sign_flip_e, "ethene LUMO FMO must exhibit nodal sign inversion"
            assert abs(fmo_e_min_dx - dft_e_min_dx) <= 0.40, (
                f"ethene LUMO nodal minimum mismatch: FMO={fmo_e_min_dx} vs DFT={dft_e_min_dx} A"
            )
        elif name == "thiophene":
            assert sign_flip_h, "thiophene a2 HOMO FMO must exhibit nodal sign inversion across S node"
            assert abs(fmo_h_min_dx - dft_h_min_dx) <= 0.40, (
                f"thiophene HOMO nodal minimum mismatch: FMO={fmo_h_min_dx} vs DFT={dft_h_min_dx} A"
            )
        report["assertions"][f"{name}_fmo_vs_dft"] = "PASS"

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("FMO_VS_DFT VERIFICATION PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
