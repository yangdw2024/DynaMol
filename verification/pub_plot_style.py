"""
Unified Publication-Grade Chart Style Engine for DynaMol (`ecofig.style.v1`).

Directly aligned with WaveCraft's `frontend/src/utils/chartTheme.ts` and
ACS / JACS / JPCL / Nature / Adv. Mater. print-scale typography rules:
- Pure white (#FFFFFF) or Alpha-transparent publication canvas (never dark chrome bleed)
- Bold Arial / Helvetica sans-serif + crisp STIX/sans-serif math typography
- WaveCraft canonical palettes (`okabe-ito`, `classic-br`, `teal-violet`, `origin-ink`)
- Four-spine closed box (`acs-bold`) or clean L-axes (`nature-clean`) with inward ticks
- Simultaneous 300/600 DPI raster PNG + optional true vector SVG/PDF export
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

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
            "lines.linewidth": 2.0,
            "lines.markersize": 5.2,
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
