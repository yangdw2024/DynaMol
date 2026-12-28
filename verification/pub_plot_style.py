"""
Unified Publication-Grade Chart Style Engine for DynaMol (`ecofig.style.v1`).

Directly aligned with WaveCraft's `frontend/src/utils/chartTheme.ts`,
GROMACS-Studio's `ecofig.style.v1` contract, and ACS / JACS / JPCL / Nature /
Adv. Mater. / CN-Thesis print-scale typography rules:
- Pure white (#FFFFFF) or Alpha-transparent publication canvas (never dark chrome bleed)
- Bold Arial / Helvetica sans-serif + crisp STIX/sans-serif math typography
- WaveCraft canonical palettes (`okabe-ito`, `classic-br`, `teal-violet`, `origin-ink`)
- Four-spine closed box (`acs-bold`, `cn-thesis`) or clean L-axes (`nature-clean`) with inward ticks
- Simultaneous 300/600 DPI 1:1 print-scale (`6.50 in` full-width) raster PNG + vector SVG export
- Batch OPV `analyze` / `transport` CSV & `.xvg` multi-panel suite CLI
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator
except ModuleNotFoundError:  # pragma: no cover - headless JSON contract validation without matplotlib
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    AutoMinorLocator = None  # type: ignore[assignment]

ECOFIG_STYLE_SCHEMA = "ecofig.style.v1"

PALETTES: dict[str, list[str]] = {
    # WaveCraft canonical Okabe-Ito colorblind-safe Nature/Science palette
    "okabe-ito": [
        "#0072B2",  # deep blue
        "#D55E00",  # vermilion orange
        "#009E73",  # bluish green
        "#CC79A7",  # reddish purple
        "#E69F00",  # golden amber
        "#56B4E9",  # sky blue
        "#334155",  # neutral slate
    ],
    # WaveCraft Classic Blue/Red (ACS/JPCL)
    "classic-br": [
        "#0284C7",
        "#E11D48",
        "#10B981",
        "#7C3AED",
        "#D97706",
        "#0F172A",
    ],
    # WaveCraft Teal/Violet
    "teal-violet": [
        "#0D9488",
        "#7C3AED",
        "#F59E0B",
        "#0284C7",
        "#E11D48",
        "#334155",
    ],
    # WaveCraft Origin Ink
    "origin-ink": [
        "#0F172A",
        "#DC2626",
        "#2563EB",
        "#059669",
        "#D97706",
        "#64748B",
    ],
}

PRESETS: dict[str, dict[str, Any]] = {
    "acs-bold": {
        "bg": "#FFFFFF",
        "transparent": False,
        "ink": "#000000",
        "sub_ink": "#1E293B",
        "spine_lw": 1.25,
        "tick_w": 1.15,
        "box_frame": True,
        "grid": False,
        "grid_alpha": 0.22,
        "font_weight": "bold",
        "font_size": 9.5,
        "title_size": 10.5,
        "label_size": 9.8,
        "tick_size": 8.6,
        "legend_size": 8.2,
    },
    "nature-clean": {
        "bg": "#FFFFFF",
        "transparent": False,
        "ink": "#0F172A",
        "sub_ink": "#334155",
        "spine_lw": 1.1,
        "tick_w": 1.0,
        "box_frame": False,
        "grid": False,
        "grid_alpha": 0.16,
        "font_weight": "semibold",
        "font_size": 9.2,
        "title_size": 10.2,
        "label_size": 9.5,
        "tick_size": 8.4,
        "legend_size": 8.0,
    },
    "cn-thesis": {
        "bg": "#FFFFFF",
        "transparent": False,
        "ink": "#000000",
        "sub_ink": "#1E293B",
        "spine_lw": 1.20,
        "tick_w": 1.10,
        "box_frame": True,
        "grid": False,
        "grid_alpha": 0.20,
        "font_weight": "semibold",
        "font_size": 9.8,
        "title_size": 10.5,
        "label_size": 10.0,
        "tick_size": 8.8,
        "legend_size": 8.4,
    },
    "transparent-pub": {
        "bg": "none",
        "transparent": True,
        "ink": "#000000",
        "sub_ink": "#1E293B",
        "spine_lw": 1.25,
        "tick_w": 1.15,
        "box_frame": True,
        "grid": False,
        "grid_alpha": 0.18,
        "font_weight": "bold",
        "font_size": 9.5,
        "title_size": 10.5,
        "label_size": 9.8,
        "tick_size": 8.6,
        "legend_size": 8.2,
    },
}


def export_ecofig_style_v1(
    preset: str = "acs-bold",
    palette: str = "okabe-ito",
    dpi: int = 600,
    width_in: float = 6.50,
) -> dict[str, Any]:
    """Serialize an `ecofig.style.v1` JSON manifest compatible across WaveCraft, GROMACS-Studio, and DynaMol."""
    cfg = PRESETS.get(preset, PRESETS["acs-bold"])
    colors = PALETTES.get(palette, PALETTES["okabe-ito"])
    return {
        "schema": ECOFIG_STYLE_SCHEMA,
        "preset": preset if preset in PRESETS else "acs-bold",
        "palette": palette if palette in PALETTES else "okabe-ito",
        "colors": colors,
        "canvas": {
            "background": cfg["bg"],
            "transparent": bool(cfg["transparent"]),
            "dpi": int(dpi),
            "full_width_in": float(width_in),
            "single_col_in": 3.33,
        },
        "typography": {
            "font_sans": ["Arial", "Helvetica", "DejaVu Sans", "Microsoft YaHei"],
            "font_weight": cfg["font_weight"],
            "font_size_pt": cfg["font_size"],
            "title_size_pt": cfg["title_size"],
            "label_size_pt": cfg["label_size"],
            "tick_size_pt": cfg["tick_size"],
            "legend_size_pt": cfg["legend_size"],
        },
        "axes": {
            "box_frame": bool(cfg["box_frame"]),
            "spine_linewidth_pt": cfg["spine_lw"],
            "tick_width_pt": cfg["tick_w"],
            "tick_direction": "in",
            "minor_ticks": True,
            "grid": bool(cfg["grid"]),
        },
    }


def load_ecofig_style_v1(style_json_path: Path) -> tuple[str, str, int, float]:
    """Load `(preset, palette, dpi, width_in)` from an `ecofig.style.v1` JSON file."""
    payload = json.loads(style_json_path.read_text(encoding="utf-8"))
    schema = payload.get("schema", "")
    if schema != ECOFIG_STYLE_SCHEMA:
        raise ValueError(f"Unsupported ecofig schema '{schema}' (expected {ECOFIG_STYLE_SCHEMA})")
    preset = str(payload.get("preset", "acs-bold"))
    palette = str(payload.get("palette", "okabe-ito"))
    canvas = payload.get("canvas") or {}
    dpi = int(canvas.get("dpi", 600))
    width_in = float(canvas.get("full_width_in", 6.50))
    return preset, palette, dpi, width_in


def apply_publication_style(
    preset: str = "acs-bold",
    palette: str = "okabe-ito",
    dpi: int = 300,
) -> tuple[dict[str, Any], list[str]]:
    """Configure Matplotlib rcParams to WaveCraft/ACS publication standards."""
    cfg = PRESETS.get(preset, PRESETS["acs-bold"])
    colors = PALETTES.get(palette, PALETTES["okabe-ito"])

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "DejaVu Sans",
                "Microsoft YaHei",
            ],
            "axes.unicode_minus": False,
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "regular",
            "font.size": cfg["font_size"],
            "font.weight": cfg["font_weight"],
            "axes.facecolor": "#FFFFFF" if not cfg["transparent"] else "none",
            "figure.facecolor": "#FFFFFF" if not cfg["transparent"] else "none",
            "savefig.facecolor": "#FFFFFF" if not cfg["transparent"] else "none",
            "axes.edgecolor": cfg["ink"],
            "axes.labelcolor": cfg["ink"],
            "axes.linewidth": cfg["spine_lw"],
            "axes.titlesize": cfg["title_size"],
            "axes.titleweight": "bold",
            "axes.titlepad": 8.0,
            "axes.labelsize": cfg["label_size"],
            "axes.labelweight": cfg["font_weight"],
            "axes.labelpad": 5.0,
            "axes.spines.top": cfg["box_frame"],
            "axes.spines.right": cfg["box_frame"],
            "xtick.color": cfg["ink"],
            "ytick.color": cfg["ink"],
            "xtick.labelsize": cfg["tick_size"],
            "ytick.labelsize": cfg["tick_size"],
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": cfg["box_frame"],
            "ytick.right": cfg["box_frame"],
            "xtick.major.width": cfg["tick_w"],
            "ytick.major.width": cfg["tick_w"],
            "xtick.minor.width": cfg["tick_w"] * 0.75,
            "ytick.minor.width": cfg["tick_w"] * 0.75,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "xtick.minor.size": 2.4,
            "ytick.minor.size": 2.4,
            "legend.fontsize": cfg["legend_size"],
            "legend.frameon": False,
            "lines.linewidth": 1.85,
            "lines.markersize": 4.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
        }
    )
    return cfg, colors


def polish_axis(
    ax: plt.Axes,
    panel_label: str | None = None,
    title: str | None = None,
    *,
    minor_x: bool = True,
    minor_y: bool = True,
    grid_axis: str | None = None,
    preset: str = "acs-bold",
) -> None:
    """Apply consistent journal spine weights, minor ticks, and top-left panel badge."""
    cfg = PRESETS.get(preset, PRESETS["acs-bold"])
    for side in ("left", "bottom", "top", "right"):
        sp = ax.spines[side]
        sp.set_linewidth(cfg["spine_lw"])
        sp.set_color(cfg["ink"])
    if not cfg["box_frame"]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(top=False, right=False)
    else:
        ax.tick_params(top=True, right=True, which="both")

    if minor_x and ax.get_xscale() == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y and ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    if grid_axis in {"x", "y", "both"}:
        ax.grid(
            True,
            axis=grid_axis,
            linestyle="--",
            linewidth=0.65,
            color="#CBD5E1",
            alpha=0.75,
            zorder=0,
        )
        ax.set_axisbelow(True)
    else:
        ax.grid(False)

    if panel_label and title:
        ax.set_title(f"{panel_label}  {title}", loc="left", pad=8.0)
    elif title:
        ax.set_title(title, loc="left", pad=8.0)
    elif panel_label:
        ax.set_title(panel_label, loc="left", pad=8.0)


def add_callout(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "left",
    va: str = "top",
    fontsize: float = 8.0,
) -> None:
    """Add a clean high-contrast journal annotation badge."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="semibold",
        color="#0F172A",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#F8FAFC",
            edgecolor="#94A3B8",
            linewidth=0.85,
            alpha=0.95,
        ),
        zorder=10,
    )


def save_publication_figure(
    fig: plt.Figure,
    out_png: Path,
    *,
    dpi: int = 300,
    also_svg: bool = False,
    transparent: bool = False,
) -> Path:
    """Save crisp raster PNG (and optional vector SVG) with tight journal margins."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_png,
        dpi=dpi,
        transparent=transparent,
        facecolor="none" if transparent else "#FFFFFF",
        bbox_inches="tight",
        pad_inches=0.08,
    )
    if also_svg:
        fig.savefig(
            out_png.with_suffix(".svg"),
            transparent=transparent,
            facecolor="none" if transparent else "#FFFFFF",
            bbox_inches="tight",
            pad_inches=0.08,
        )
    return out_png


def _read_numeric_csv(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    lines = [
        ln
        for ln in csv_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        return [], []
    reader = csv.DictReader(lines)
    headers = list(reader.fieldnames or [])
    rows = [dict(r) for r in reader]
    return headers, rows


def _read_xvg_xy(xvg_path: Path) -> tuple[str, str, list[float], list[float]]:
    title = xvg_path.stem
    ylabel = "Value"
    xs: list[float] = []
    ys: list[float] = []
    for raw in xvg_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("@"):
            if "title" in ln and '"' in ln:
                parts = ln.split('"')
                if len(parts) >= 2:
                    title = parts[1]
            elif "yaxis" in ln and "label" in ln and '"' in ln:
                parts = ln.split('"')
                if len(parts) >= 2:
                    ylabel = parts[1]
            continue
        cols = ln.split()
        if len(cols) >= 2:
            try:
                xs.append(float(cols[0]))
                ys.append(float(cols[1]))
            except ValueError:
                continue
    return title, ylabel, xs, ys


def _try_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        v = float(str(val).strip())
        return v if v == v else None
    except ValueError:
        return None


def render_opv_csv_suite(
    csv_dir: Path,
    out_png: Path,
    *,
    xvg_dir: Path | None = None,
    preset: str = "acs-bold",
    palette: str = "okabe-ito",
    dpi: int = 600,
    width_in: float = 6.50,
    also_svg: bool = True,
) -> dict[str, Any]:
    """
    Auto-discover DynaMol `analyze` / `transport` CSVs (and optional `.xvg` files)
    and render a 1:1 print-scale (`6.50 in` full-text-width, 600 DPI) multi-panel figure.
    """
    cfg, colors = apply_publication_style(preset=preset, palette=palette, dpi=dpi)
    transparent = bool(cfg["transparent"])

    panels: list[tuple[str, str, str, list[tuple[str, list[float], list[float]]]]] = []

    # 1. Thermodynamic XVG curves if provided
    if xvg_dir is not None and xvg_dir.is_dir():
        for xvg_name in ("potential.xvg", "temperature.xvg", "density.xvg"):
            xp = xvg_dir / xvg_name
            if xp.is_file():
                t, yl, xs, ys = _read_xvg_xy(xp)
                if len(xs) >= 2:
                    panels.append((t, "Time (ps)", yl, [(xp.stem, xs, ys)]))
                    if len(panels) >= 2:
                        break

    # 2. Canonical OPV morphology & transport CSVs
    csv_specs = [
        ("time_series.csv", "MD Trajectory Time Series", "Time (ps)", "Observable"),
        ("rho_z.csv", "Vertical Density Profile", "z (nm)", "Density (kg/m$^3$)"),
        ("rdf.csv", "Radial Distribution g(r)", "r (nm)", "g(r)"),
        ("msd.csv", "Mean-Square Displacement", "Lag Time (ps)", "MSD (nm$^2$)"),
        ("orientation_p2.csv", "Orientational Order P$_2$", "z or Frame", "P$_2$"),
        ("marcus_kmc_transport.csv", "Charge-Carrier Mobility", "Component", "Mobility (cm$^2$ V$^{-1}$ s$^{-1}$)"),
        ("exciton_dynamics.csv", "Exciton Diffusion", "Time / Species", "Value"),
        ("peierls_conductivity.csv", "KPM-TLT Optical Conductivity", "Energy (eV)", r"$\sigma_1(\omega)$"),
        ("tlt_temperature_dependence.csv", "TLT Mobility vs T", "Temperature (K)", r"$\mu_{\mathrm{TLT}}$"),
    ]

    if csv_dir.is_dir():
        used_names: set[str] = set()
        for fname, title, default_xl, default_yl in csv_specs:
            cp = csv_dir / fname
            if not cp.is_file():
                continue
            headers, rows = _read_numeric_csv(cp)
            if len(headers) < 2 or not rows:
                continue
            used_names.add(fname)
            x_col = headers[0]
            xs_num = [_try_float(r.get(x_col)) for r in rows]
            if all(v is not None for v in xs_num) and len(rows) >= 2:
                xs = [float(v) for v in xs_num if v is not None]
                series_list: list[tuple[str, list[float], list[float]]] = []
                for y_col in headers[1:5]:
                    ys_raw = [_try_float(r.get(y_col)) for r in rows]
                    if all(v is not None for v in ys_raw):
                        series_list.append((y_col, xs, [float(v) for v in ys_raw if v is not None]))
                if series_list:
                    panels.append((title, x_col, default_yl, series_list))
            else:
                # Categorical / single-row summary CSV -> numeric bar points
                bar_xs: list[float] = []
                bar_ys: list[float] = []
                for idx, h in enumerate(headers):
                    v = _try_float(rows[0].get(h))
                    if v is not None:
                        bar_xs.append(float(idx))
                        bar_ys.append(v)
                if bar_xs:
                    panels.append((title, "Metric Index", default_yl, [(fname.replace(".csv", ""), bar_xs, bar_ys)]))
            if len(panels) >= 4:
                break

        # Fallback to any remaining numeric CSV in csv_dir if fewer than 2 panels matched
        if len(panels) < 2:
            for cp in sorted(csv_dir.glob("*.csv")):
                if cp.name in used_names:
                    continue
                headers, rows = _read_numeric_csv(cp)
                if len(headers) >= 2 and len(rows) >= 2:
                    xs_num = [_try_float(r.get(headers[0])) for r in rows]
                    ys_num = [_try_float(r.get(headers[1])) for r in rows]
                    if all(v is not None for v in xs_num) and all(v is not None for v in ys_num):
                        panels.append(
                            (
                                cp.stem.replace("_", " ").title(),
                                headers[0],
                                headers[1],
                                [
                                    (
                                        headers[1],
                                        [float(v) for v in xs_num if v is not None],
                                        [float(v) for v in ys_num if v is not None],
                                    )
                                ],
                            )
                        )
                if len(panels) >= 4:
                    break

    if not panels:
        raise ValueError(f"No plottable numeric CSV or XVG curves found in {csv_dir}")

    n_panels = min(len(panels), 4)
    ncols = 2 if n_panels >= 2 else 1
    nrows = (n_panels + ncols - 1) // ncols
    row_h = 2.45 if ncols == 2 else 2.75
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width_in, row_h * nrows),
        squeeze=False,
    )
    flat_axes = [ax for row in axes for ax in row]
    badges = ["(a)", "(b)", "(c)", "(d)"]

    plotted_titles: list[str] = []
    for idx in range(len(flat_axes)):
        ax = flat_axes[idx]
        if idx >= n_panels:
            ax.set_visible(False)
            continue
        title, xl, yl, series_list = panels[idx]
        plotted_titles.append(title)
        for s_idx, (label, xs, ys) in enumerate(series_list):
            c = colors[s_idx % len(colors)]
            if len(xs) <= 12:
                ax.plot(xs, ys, marker="o", color=c, label=label)
            else:
                ax.plot(xs, ys, color=c, label=label)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        polish_axis(ax, panel_label=badges[idx], title=title, preset=preset)
        if len(series_list) > 1:
            ax.legend(loc="best")

    fig.tight_layout(pad=0.85)
    saved_png = save_publication_figure(
        fig,
        out_png,
        dpi=dpi,
        also_svg=also_svg,
        transparent=transparent,
    )
    plt.close(fig)
    return {
        "schema": ECOFIG_STYLE_SCHEMA,
        "preset": preset,
        "palette": palette,
        "dpi": dpi,
        "width_in": width_in,
        "panels": plotted_titles,
        "png": str(saved_png),
        "svg": str(saved_png.with_suffix(".svg")) if also_svg else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="DynaMol ecofig.style.v1 600 DPI Publication Plotter for OPV analyze/transport CSV & XVG outputs"
    )
    parser.add_argument("--csv-dir", type=Path, help="Directory containing DynaMol analyze/transport CSV files")
    parser.add_argument("--xvg-dir", type=Path, default=None, help="Optional directory containing DynaMol .xvg files")
    parser.add_argument("--out", type=Path, help="Output PNG figure path (e.g. outputs/opv_suite_600dpi.png)")
    parser.add_argument("--preset", default="acs-bold", choices=sorted(PRESETS.keys()))
    parser.add_argument("--palette", default="okabe-ito", choices=sorted(PALETTES.keys()))
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--width-in", type=float, default=6.50)
    parser.add_argument("--svg", action="store_true", help="Also emit vector .svg alongside raster .png")
    parser.add_argument("--style-json", type=Path, default=None, help="Load ecofig.style.v1 JSON settings")
    parser.add_argument("--export-style-json", type=Path, default=None, help="Export ecofig.style.v1 JSON manifest")
    args = parser.parse_args()

    preset = args.preset
    palette = args.palette
    dpi = args.dpi
    width_in = args.width_in
    if args.style_json is not None:
        preset, palette, dpi, width_in = load_ecofig_style_v1(args.style_json)

    if args.export_style_json is not None:
        args.export_style_json.parent.mkdir(parents=True, exist_ok=True)
        manifest = export_ecofig_style_v1(preset=preset, palette=palette, dpi=dpi, width_in=width_in)
        args.export_style_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.csv_dir is not None and args.out is not None:
        summary = render_opv_csv_suite(
            args.csv_dir,
            args.out,
            xvg_dir=args.xvg_dir,
            preset=preset,
            palette=palette,
            dpi=dpi,
            width_in=width_in,
            also_svg=args.svg,
        )
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
