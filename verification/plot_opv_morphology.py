#!/usr/bin/env python3
"""
Publication-grade multi-panel OPV morphology plotter for `dynamol analyze --csv-dir`.
Reads standard CSV tables produced by DynaMol (`rho_z.csv`, `rdf_selective.csv`,
`orientation_p2.csv`, `msd.csv`, `time_series.csv`) for Binary and Ternary OPV systems
and renders a 2x2 high-DPI comparison figure (PNG + optional PDF/SVG) plus an
Origin / DoubaoPlot friendly unified comparison CSV bundle.

Zero hardcoded paths: pass `--binary-csv`, `--ternary-csv`, and `--out`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pub_plot_style import (
    PALETTES,
    apply_publication_style,
    polish_axis,
    save_publication_figure,
)


PALETTE = PALETTES["okabe-ito"]


def read_csv_dict(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    if not path.exists():
        return [], {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        cols: dict[str, list[str]] = {k: [] for k in fields}
        for row in reader:
            for k in fields:
                cols[k].append(row[k])
    return fields, cols


def to_float(vals: list[str]) -> np.ndarray:
    return np.array([float(v) for v in vals], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot Binary vs. Ternary OPV morphology from DynaMol CSV outputs")
    ap.add_argument("--binary-csv", required=True, help="Directory containing Binary dynamol analyze --csv-dir files")
    ap.add_argument("--ternary-csv", required=True, help="Directory containing Ternary dynamol analyze --csv-dir files")
    ap.add_argument("--binary-label", default="Binary (p4PM6:ClFFCl)", help="Legend label for binary system")
    ap.add_argument("--ternary-label", default="Ternary (PM6:HDO:BT1)", help="Legend label for ternary system")
    ap.add_argument("--out", required=True, help="Output PNG path (e.g., figure.png)")
    ap.add_argument("--dpi", type=int, default=600, help="Output DPI (default 600)")
    ap.add_argument(
        "--preset",
        default="acs-bold",
        choices=["acs-bold", "nature-clean", "transparent-pub"],
        help="WaveCraft-aligned publication chart style preset",
    )
    ap.add_argument(
        "--palette",
        default="okabe-ito",
        choices=list(PALETTES.keys()),
        help="Colorblind-safe publication palette",
    )
    ap.add_argument("--svg", action="store_true", help="Also emit editable vector .svg beside PNG")
    args = ap.parse_args()

    bdir = Path(args.binary_csv)
    tdir = Path(args.ternary_csv)
    out_png = Path(args.out)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    cfg, palette_colors = apply_publication_style(preset=args.preset, palette=args.palette, dpi=args.dpi)
    global PALETTE
    PALETTE = palette_colors

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # -------------------------------------------------------------------------
    # Panel (a): Component Density Profile rho_i(z)
    # -------------------------------------------------------------------------
    b_rf, b_rho = read_csv_dict(bdir / "rho_z.csv")
    t_rf, t_rho = read_csv_dict(tdir / "rho_z.csv")
    if b_rf:
        zb = to_float(b_rho["z_center_nm"])
        cidx = 0
        for col in b_rf:
            if col.endswith("_density_nm3") and col != "total_density_nm3":
                tmpl = col.replace("_density_nm3", "")
                ax_a.plot(
                    zb,
                    to_float(b_rho[col]),
                    linestyle="--",
                    linewidth=1.6,
                    color=PALETTE[cidx % len(PALETTE)],
                    label=f"Bin: {tmpl}",
                )
                cidx += 1
    if t_rf:
        zt = to_float(t_rho["z_center_nm"])
        cidx = 0
        for col in t_rf:
            if col.endswith("_density_nm3") and col != "total_density_nm3":
                tmpl = col.replace("_density_nm3", "")
                ax_a.plot(
                    zt,
                    to_float(t_rho[col]),
                    linestyle="-",
                    linewidth=2.0,
                    color=PALETTE[(cidx + 2) % len(PALETTE)],
                    label=f"Ter: {tmpl}",
                )
                cidx += 1
    polish_axis(ax_a, "(a)", r"Component Spatial Density $\rho_i(z)$", preset=args.preset)
    ax_a.set_xlabel(r"$z$ (nm)")
    ax_a.set_ylabel(r"Number Density ($\mathrm{nm}^{-3}$)")
    ax_a.legend(frameon=False, ncol=2)

    # -------------------------------------------------------------------------
    # Panel (b): Selective Intermolecular Aromatic pi-pi Stacking RDF g(r)
    # -------------------------------------------------------------------------
    b_sf, b_srdf = read_csv_dict(bdir / "rdf_selective.csv")
    t_sf, t_srdf = read_csv_dict(tdir / "rdf_selective.csv")
    ax_b.axvspan(0.30, 0.45, color="#F9E79F", alpha=0.45, label="$\\pi$-$\\pi$ window (0.30–0.45 nm)")
    if b_sf:
        rb = to_float(b_srdf["r_center_nm"])
        ax_b.plot(
            rb,
            to_float(b_srdf["g_all_selected"]),
            linestyle="--",
            linewidth=2.0,
            color="#2C3E50",
            label=f"{args.binary_label} (all aromatic)",
        )
        # Plot hetero D--A pair if present
        for col in b_sf[2:]:
            pair = col[2:]
            a, b = pair.split("--")
            if a != b:
                ax_b.plot(rb, to_float(b_srdf[col]), linestyle=":", linewidth=1.6, color="#7F8C8D", label=f"Bin {pair}")
    if t_sf:
        rt = to_float(t_srdf["r_center_nm"])
        ax_b.plot(
            rt,
            to_float(t_srdf["g_all_selected"]),
            linestyle="-",
            linewidth=2.2,
            color="#C0392B",
            label=f"{args.ternary_label} (all aromatic)",
        )
        cidx = 0
        for col in t_sf[2:]:
            pair = col[2:]
            a, b = pair.split("--")
            if a != b:
                ax_b.plot(
                    rt,
                    to_float(t_srdf[col]),
                    linestyle="-",
                    linewidth=1.5,
                    color=PALETTE[(cidx + 2) % len(PALETTE)],
                    label=f"Ter {pair}",
                )
                cidx += 1
    ax_b.set_xlim(0.20, 1.15)
    polish_axis(ax_b, "(b)", r"Selective Aromatic $\pi$-$\pi$ RDF", preset=args.preset)
    ax_b.set_xlabel(r"$r$ (nm)")
    ax_b.set_ylabel(r"$g(r)$")
    ax_b.legend(frameon=False, fontsize=7.8)

    # -------------------------------------------------------------------------
    # Panel (c): Conjugated Plane Orientation (Face-on / Tilted / Edge-on + P2)
    # -------------------------------------------------------------------------
    labels_c: list[str] = []
    face_vals: list[float] = []
    tilt_vals: list[float] = []
    edge_vals: list[float] = []
    p2_vals: list[float] = []

    for pref, d in [("Bin:", bdir), ("Ter:", tdir)]:
        of, oc = read_csv_dict(d / "orientation_p2.csv")
        if of:
            for idx, tmpl in enumerate(oc["template"]):
                labels_c.append(f"{pref}\n{tmpl}")
                face_vals.append(100.0 * float(oc["face_on_frac"][idx]))
                tilt_vals.append(100.0 * float(oc["tilted_frac"][idx]))
                edge_vals.append(100.0 * float(oc["edge_on_frac"][idx]))
                p2_vals.append(float(oc["hermans_p2"][idx]))

    if labels_c:
        x = np.arange(len(labels_c))
        w = 0.56
        f_arr = np.array(face_vals)
        t_arr = np.array(tilt_vals)
        e_arr = np.array(edge_vals)
        ax_c.bar(x, f_arr, w, label="Face-on (0–30°)", color="#1B4F72")
        ax_c.bar(x, t_arr, w, bottom=f_arr, label="Tilted (30–60°)", color="#5DADE2")
        ax_c.bar(x, e_arr, w, bottom=f_arr + t_arr, label="Edge-on (60–90°)", color="#E67E22")
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(labels_c, fontsize=8.5)
        ax_c.set_ylim(0, 118)
        ax_c.set_ylabel("Population (%)")
        ax_c2 = ax_c.twinx()
        ax_c2.plot(x, p2_vals, "o-", color="#C0392B", linewidth=1.8, markersize=6, label="Herman's $P_2$")
        ax_c2.axhline(0.0, color="#95A5A6", linestyle="--", linewidth=0.9)
        ax_c2.set_ylim(-0.6, 1.1)
        ax_c2.set_ylabel("Herman's $P_2$", color="#C0392B")
        ax_c2.tick_params(axis="y", colors="#C0392B")
        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=True, framealpha=0.9)
    polish_axis(ax_c, "(c)", r"Conjugated-Plane Orientation & Herman's $P_2$", minor_x=False, preset=args.preset)

    # -------------------------------------------------------------------------
    # Panel (d): Component Interface Atom Fraction Evolution (Binary vs Ternary)
    # -------------------------------------------------------------------------
    b_tf, b_ts = read_csv_dict(bdir / "time_series.csv")
    t_tf, t_ts = read_csv_dict(tdir / "time_series.csv")
    has_iface = False
    if b_tf:
        tb = to_float(b_ts["time_ps"])
        tb = tb - tb[0]
        cidx = 0
        for col in b_tf:
            if col.startswith("atom_iface_frac_"):
                tmpl = col.replace("atom_iface_frac_", "")
                ax_d.plot(
                    tb,
                    100.0 * to_float(b_ts[col]),
                    linestyle="--",
                    linewidth=1.6,
                    color=PALETTE[cidx % len(PALETTE)],
                    label=f"Bin {tmpl} iface %",
                )
                cidx += 1
                has_iface = True
    if t_tf:
        tt = to_float(t_ts["time_ps"])
        tt = tt - tt[0]
        cidx = 0
        for col in t_tf:
            if col.startswith("atom_iface_frac_"):
                tmpl = col.replace("atom_iface_frac_", "")
                ax_d.plot(
                    tt,
                    100.0 * to_float(t_ts[col]),
                    linestyle="-",
                    linewidth=2.0,
                    color=PALETTE[(cidx + 2) % len(PALETTE)],
                    label=f"Ter {tmpl} iface %",
                )
                cidx += 1
                has_iface = True
    polish_axis(ax_d, "(d)", r"Hetero-Interface Atom Fraction ($< 0.40\;\mathrm{nm}$)", preset=args.preset)
    ax_d.set_xlabel(r"Elapsed Time $\Delta t$ (ps)")
    ax_d.set_ylabel("Heavy Atoms at Hetero-Interface (%)")
    if has_iface:
        ax_d.legend(frameon=False, ncol=2, fontsize=7.8)

    fig.suptitle(
        f"DynaMol OPV Morphology Comparison: {args.binary_label} vs. {args.ternary_label}",
        fontsize=11.5,
        fontweight="bold",
    )
    save_publication_figure(fig, out_png, dpi=args.dpi, also_svg=args.svg, transparent=cfg["transparent"])
    plt.close(fig)

    # Also emit an Origin / DoubaoPlot friendly summary CSV bundle right next to the figure
    bundle_csv = out_png.with_suffix(".origin_summary.csv")
    with bundle_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "template", "face_on_pct", "tilted_pct", "edge_on_pct", "hermans_p2"])
        for lbl, fv, tv, ev, p2 in zip(labels_c, face_vals, tilt_vals, edge_vals, p2_vals):
            sys_tag, tmpl = lbl.split("\n")
            w.writerow([sys_tag.rstrip(":"), tmpl, f"{fv:.3f}", f"{tv:.3f}", f"{ev:.3f}", f"{p2:.6f}"])

    print(f"Saved publication figure: {out_png}")
    print(f"Saved Origin/DoubaoPlot summary CSV: {bundle_csv}")


if __name__ == "__main__":
    main()
