#!/usr/bin/env python3
"""
Publication-grade 2x2 multi-isomer OPV screening plotter for DynaMol v1.5.
Reads `screening_summary.json` (and per-system `rdf_selective.csv`) produced by
`verification/verify_v1_5_opv_screening.py` and renders a 300-DPI 4-panel comparison figure:
  (a) Per-minority-molecule Interaction Energy decomposition (D--A2 vs A1--A2, LJ + Coul)
  (b) Free Volume Fraction (FVR %) & Equilibrium Bulk Density (g/cm^3)
  (c) Selective intermolecular aromatic (ca/cc/cd) pi-pi stacking RDF overlay
  (d) Third-component (A2) hetero-interface fraction (%) & A1 vs D interface partner share (%)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = ["#1B4F72", "#C0392B", "#1E8449", "#D68910", "#6C3483", "#117A65"]


def read_rdf_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rs, gs = [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rs.append(float(row["r_center_nm"]))
            gs.append(float(row["g_all_selected"]))
    return np.array(rs), np.array(gs)


def pkey(a: str, b: str) -> str:
    return f"{a}--{b}" if a <= b else f"{b}--{a}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot multi-isomer OPV screening results from DynaMol v1.5")
    ap.add_argument("--summary", required=True, help="Path to screening_summary.json")
    ap.add_argument("--out", required=True, help="Output PNG path")
    ap.add_argument("--title", default="DynaMol v1.5 Ternary OPV Halogen-Isomer Screening", help="Figure title")
    ap.add_argument("--dpi", type=int, default=300, help="Output DPI")
    args = ap.parse_args()

    data = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    systems: dict = data["systems"]
    labels = list(systems.keys())
    x = np.arange(len(labels))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.linewidth": 1.0,
            "legend.fontsize": 8.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Per-minority-molecule Interaction Energy (D--A2 vs A1--A2 vs D--A1)
    ie_da2 = []
    ie_a1a2 = []
    ie_da1 = []
    for lbl in labels:
        s = systems[lbl]
        ie = s["interaction_energy_pairs"]
        k_da1 = pkey(s["d_name"], s["a1_name"])
        k_da2 = pkey(s["d_name"], s["a2_name"])
        k_a1a2 = pkey(s["a1_name"], s["a2_name"])
        ie_da1.append(ie.get(k_da1, {}).get("e_per_minority_mol_kj_mol", 0.0))
        ie_da2.append(ie.get(k_da2, {}).get("e_per_minority_mol_kj_mol", 0.0))
        ie_a1a2.append(ie.get(k_a1a2, {}).get("e_per_minority_mol_kj_mol", 0.0))

    w = 0.26
    ax_a.bar(x - w, ie_da1, w, color="#1B4F72", label="D–A1 (per D mol)")
    ax_a.bar(x, ie_a1a2, w, color="#1E8449", label="A1–A2 (per A2 mol)")
    ax_a.bar(x + w, ie_da2, w, color="#C0392B", label="D–A2 (per A2 mol)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels)
    ax_a.set_ylabel("Interaction Energy (kJ/mol per mol)")
    ax_a.set_title("(a) Inter-Component Interaction Energy (LJ-SR + Coul-SR)")
    ax_a.grid(axis="y", alpha=0.25, linestyle=":")
    ax_a.legend(frameon=True, framealpha=0.9)

    # (b) Free Volume Fraction (FVR %) & Bulk Density (g/cm^3)
    fvr_vals = [100.0 * systems[l]["fvr"]["fvr_mean"] for l in labels]
    fvr_err = [100.0 * systems[l]["fvr"]["fvr_std"] for l in labels]
    rho_vals = [systems[l]["density_g_cm3"] for l in labels]
    ax_b.bar(x, fvr_vals, 0.50, yerr=fvr_err, capsize=3, color="#5DADE2", edgecolor="#1B4F72", label="FVR (%)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels)
    ax_b.set_ylabel("Free Volume Fraction FVR (%)", color="#1B4F72")
    ax_b.tick_params(axis="y", colors="#1B4F72")
    ax_b.set_ylim(0, max(fvr_vals) * 1.28)
    ax_b2 = ax_b.twinx()
    ax_b2.plot(x, rho_vals, "s-", color="#C0392B", linewidth=2.0, markersize=6, label="Density (g/cm$^3$)")
    ax_b2.set_ylabel("Bulk Density (g/cm$^3$)", color="#C0392B")
    ax_b2.tick_params(axis="y", colors="#C0392B")
    ymin_r, ymax_r = min(rho_vals), max(rho_vals)
    pad_r = max(0.02, (ymax_r - ymin_r) * 0.4)
    ax_b2.set_ylim(ymin_r - pad_r, ymax_r + pad_r)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.9)
    ax_b.set_title("(b) Free Volume Fraction (FVR) & Bulk Density")
    ax_b.grid(axis="y", alpha=0.25, linestyle=":")

    # (c) Selective Intermolecular Aromatic pi-pi Stacking RDF Overlay
    ax_c.axvspan(0.30, 0.45, color="#F9E79F", alpha=0.45, label="$\\pi$-$\\pi$ window (0.30–0.45 nm)")
    for idx, lbl in enumerate(labels):
        rdf_path = Path(systems[lbl]["csv_dir"]) / "rdf_selective.csv"
        if rdf_path.exists():
            r, g = read_rdf_csv(rdf_path)
            ax_c.plot(r, g, linewidth=1.9, color=PALETTE[idx % len(PALETTE)], label=f"{lbl} (aromatic)")
    ax_c.set_xlim(0.25, 1.15)
    ax_c.set_xlabel("r (nm)")
    ax_c.set_ylabel("g(r)")
    ax_c.set_title("(c) Selective Intermolecular Aromatic $\\pi$-$\\pi$ RDF")
    ax_c.grid(alpha=0.25, linestyle=":")
    ax_c.legend(frameon=True, framealpha=0.9)

    # (d) Third-Component (A2) Hetero-Interface Fraction & Partner Share (A1 vs D)
    iface_pct = [100.0 * systems[l]["a2_atom_interface_fraction_mean"] for l in labels]
    share_a1 = [100.0 * systems[l]["a2_partner_share"].get(systems[l]["a1_name"], 0.0) for l in labels]
    share_d = [100.0 * systems[l]["a2_partner_share"].get(systems[l]["d_name"], 0.0) for l in labels]
    ax_d.bar(x - 0.18, share_a1, 0.34, color="#1E8449", label="A2 Share w/ A1 (HDO) %")
    ax_d.bar(x + 0.18, share_d, 0.34, color="#E67E22", label="A2 Share w/ D (PM6) %")
    ax_d.plot(x, iface_pct, "o-", color="#1B4F72", linewidth=2.0, markersize=6, label="A2 Total Interface %")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels)
    ax_d.set_ylim(0, 100)
    ax_d.set_ylabel("Fraction (%)")
    ax_d.set_title("(d) Third-Component (A2) Interface Enrichment & Partner Share")
    ax_d.grid(axis="y", alpha=0.25, linestyle=":")
    ax_d.legend(frameon=True, framealpha=0.9, fontsize=7.8)

    fig.suptitle(args.title, fontsize=12.0, fontweight="bold")
    out_png = Path(args.out)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=args.dpi)
    plt.close(fig)
    print(f"Saved screening comparison figure: {out_png}")


if __name__ == "__main__":
    main()
