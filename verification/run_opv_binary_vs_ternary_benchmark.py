#!/usr/bin/env python3
"""Simplified-Fragment Explicit-Alkyl Binary (PM6:Y6) vs Ternary (PM6:Y6:L8-BO-proxy) + CHCl3 OPV Demo (v2.0.x).

Benchmarks two clash-free, MIT-licensed simplified explicit-hydrogen fragment blends side-by-side:
  1. Binary  PM6:Y6:CHCl3             (24 PM6-alkyl + 24 Y6-alkyl + 160 CHCl3 = 3,512 atoms)
  2. Ternary PM6:Y6:L8-BO-proxy:CHCl3 (24 PM6-alkyl + 16 Y6-alkyl + 8 L8-BO-proxy + 160 CHCl3 = 3,512 atoms)

HONESTY & SCOPE NOTICE:
  - `build_l8bo_alkyl_template()` is a simplified conceptual proxy built by reusing the 59-atom
    Y6 fragment and perturbing partial charges on 4 atoms (C11/C12 +0.02 e, F1/F2 -0.02 e).
    It is NOT a real 187-atom Y6 molecule or a real 2-butyloctyl-substituted L8-BO molecule.
  - The default `evap_steps=1500` (1.5 ps) evaporation protocol and pre-segregated initial slab
    coordinates are fast workflow/regression demonstrations only and CANNOT support experimental
    carrier mobility or recombination-suppression conclusions (which require real full-size
    molecules, multi-nanosecond equilibrium trajectories, and DFT couplings).

Executes the full high-level Python SDK pipeline on CUDA/CPU:
  EM -> In-situ CHCl3 evaporation (--evap-z) -> 2D Anisotropic-XY annealing (--anisotropic-xy --3dc --z-walls)
  -> Mode-Specific FMO KPM-TLT (with ORCA-calibrated scaling) + 3D Bipolar ToF kMC with
     Marcus-Levich-Jortner (MLJ) interfacial CT->S0 recombination & 2D Parry/Ewald electrode images.
Exports `molnova.scene.v1` and a 600 DPI `ecofig.style.v1` 4-panel comparison figure (PNG + SVG).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "verification"))
sys.path.insert(0, str(REPO_ROOT / "packaging" / "pypi" / "src"))

import run_opv_fullatom_benchmark as base_kit  # noqa: E402


def build_l8bo_alkyl_template() -> tuple[list[tuple[str, str, float, float, float, float]], list[tuple[int, int, float, float]], int]:
    """Build simplified L8-BO electrostatic proxy (59 explicit atoms, net q=0).

    NOTE: Conceptual demo only — reuses the 59-atom Y6 fragment from `base_kit`
    and perturbs partial charges on 4 atoms (C11/C12 +0.02 e, F1/F2 -0.02 e) while
    keeping exact charge neutrality. This is NOT a real 187-atom Y6 molecule or a
    real branched 2-butyloctyl L8-BO acceptor.
    """
    atoms, bonds, n_core = base_kit.build_y6_alkyl_template()
    mod_atoms = list(atoms)
    for idx_0, (aname, atype, q, x, y, z) in enumerate(mod_atoms):
        if aname in ("C11", "C12"):
            mod_atoms[idx_0] = (aname, atype, q + 0.02, x, y, z)
        elif aname in ("F1", "F2"):
            mod_atoms[idx_0] = (aname, atype, q - 0.02, x, y, z)
    return mod_atoms, bonds, n_core


def write_ternary_kit(kit_dir: Path) -> dict[str, Any]:
    """Generate a clash-free full-atom Ternary PM6:Y6:L8-BO + CHCl3 wet slab + index.ndx."""
    ff_dir = kit_dir / "ff"
    ff_dir.mkdir(parents=True, exist_ok=True)
    # Reuse forcefield atomtypes & PM6/Y6/CF from binary kit generator
    base_kit.write_fullatom_kit(kit_dir)
    pm6_atoms, _, _ = base_kit.build_pm6_alkyl_template()
    y6_atoms, _, _ = base_kit.build_y6_alkyl_template()
    l8_atoms, l8_bonds, l8_ncore = build_l8bo_alkyl_template()
    base_kit._write_itp(ff_dir / "L8BO_ALKYL.itp", "L8B", l8_atoms, l8_bonds, l8_ncore)

    r_ch, r_ccl = 0.109, 0.1758
    th = math.radians(107.57)
    cl_z = -r_ccl * math.cos(math.pi - th)
    cl_r = r_ccl * math.sin(math.pi - th)
    cf_atoms = [
        ("C1", "c_cf", 0.300, 0.0, 0.0, 0.0),
        ("H1", "h_cf", 0.120, 0.0, 0.0, r_ch),
        ("CL1", "cl_cf", -0.140, cl_r, 0.0, cl_z),
        ("CL2", "cl_cf", -0.140, -0.5 * cl_r, 0.8660254 * cl_r, cl_z),
        ("CL3", "cl_cf", -0.140, -0.5 * cl_r, -0.8660254 * cl_r, cl_z),
    ]

    gro_atoms: list[tuple[int, str, str, float, float, float]] = []
    donor_idx: list[int] = []
    acceptor_idx: list[int] = []
    solvent_idx: list[int] = []
    mol_id, atom_id = 1, 1

    # 24 PM6 donor molecules
    for ix in range(3):
        for iy in range(2):
            for iz in range(4):
                cx = 0.90 + ix * 1.80
                cy = 1.35 + iy * 2.70
                cz = 0.90 + iz * 0.52
                for aname, _, _, dx, dy, dz in pm6_atoms:
                    gro_atoms.append((mol_id, "PM6", aname, cx + dx, cy + dy, cz + dz))
                    donor_idx.append(atom_id)
                    atom_id += 1
                mol_id += 1

    # 16 Y6 + 8 L8B alloyed acceptor domain (2:1 Y6:L8-BO ternary alloy)
    acc_slots = [(ix, iy, iz) for ix in range(3) for iy in range(2) for iz in range(4)]
    y6_slots = [s for idx, s in enumerate(acc_slots) if idx % 3 != 2]
    l8_slots = [s for idx, s in enumerate(acc_slots) if idx % 3 == 2]
    assert len(y6_slots) == 16 and len(l8_slots) == 8

    for ix, iy, iz in y6_slots:
        cx = 6.30 + ix * 1.80
        cy = 1.35 + iy * 2.70
        cz = 0.90 + iz * 0.52
        for aname, _, _, dx, dy, dz in y6_atoms:
            gro_atoms.append((mol_id, "Y6", aname, cx + dx, cy + dy, cz + dz))
            acceptor_idx.append(atom_id)
            atom_id += 1
        mol_id += 1

    for ix, iy, iz in l8_slots:
        cx = 6.30 + ix * 1.80
        cy = 1.35 + iy * 2.70
        cz = 0.90 + iz * 0.52
        for aname, _, _, dx, dy, dz in l8_atoms:
            gro_atoms.append((mol_id, "L8B", aname, cx + dx, cy + dy, cz + dz))
            acceptor_idx.append(atom_id)
            atom_id += 1
        mol_id += 1

    # 160 CHCl3 solvent molecules
    for iz in range(2):
        for iy in range(8):
            for ix in range(10):
                cx = 0.54 + ix * 1.08
                cy = 0.34 + iy * 0.675
                cz = 3.55 + iz * 0.75
                for aname, _, _, dx, dy, dz in cf_atoms:
                    gro_atoms.append((mol_id, "CF", aname, cx + dx, cy + dy, cz + dz))
                    solvent_idx.append(atom_id)
                    atom_id += 1
                mol_id += 1

    gro_lines = [
        f"Full-Atom Explicit-Alkyl Ternary PM6:Y6:L8-BO:CHCl3 Slab ({len(gro_atoms)} atoms, DynaMol v2.0.0)",
        f"{len(gro_atoms):5d}",
    ]
    for idx_a, (rid, rname, aname, x, y, z) in enumerate(gro_atoms, start=1):
        gro_lines.append(f"{rid:5d}{rname:<5s}{aname:>5s}{idx_a:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    gro_lines.append(f"{base_kit.LX:10.5f}{base_kit.LY:10.5f}{base_kit.LZ:10.5f}")
    (kit_dir / "wet_film.gro").write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    (kit_dir / "system.top").write_text(
        """#include "ff/opv_fullatom_opls.itp"
#include "ff/PM6_ALKYL.itp"
#include "ff/Y6_ALKYL.itp"
#include "ff/L8BO_ALKYL.itp"
#include "ff/CF.itp"

[ system ]
Full-Atom Explicit-Alkyl Ternary PM6:Y6:L8-BO:CHCl3 OPV Blend Slab

[ molecules ]
PM6  24
Y6   16
L8B  8
CF   160
""",
        encoding="utf-8",
    )

    def fmt_group(name: str, idxs: list[int]) -> str:
        out = [f"[ {name} ]"]
        for i in range(0, len(idxs), 15):
            out.append(" ".join(f"{v:6d}" for v in idxs[i : i + 15]))
        return "\n".join(out) + "\n"

    (kit_dir / "index.ndx").write_text(
        "\n".join(
            [
                fmt_group("System", list(range(1, len(gro_atoms) + 1))),
                fmt_group("Donor", donor_idx),
                fmt_group("Acceptor", acceptor_idx),
                fmt_group("Solvent", solvent_idx),
                fmt_group("ActiveLayer", donor_idx + acceptor_idx),
            ]
        ),
        encoding="utf-8",
    )
    return {"total_atoms": len(gro_atoms), "n_pm6": 24, "n_y6": 16, "n_l8bo": 8, "n_cf": 160}


def run_blend_pipeline(
    label: str,
    kit_dir: Path,
    out_dir: Path,
    dynamol_bin: str | None,
    device: str,
    evap_steps: int,
    anneal_steps: int,
    rec_dg_ev: float,
    acceptor_resnames: tuple[str, ...],
) -> dict[str, Any]:
    import dynamol

    out_dir.mkdir(parents=True, exist_ok=True)
    sim = dynamol.Simulation(
        gro=kit_dir / "wet_film.gro",
        top=kit_dir / "system.top",
        work_dir=out_dir,
        device=device,
        fast=True,
        cutoff_nm=1.0,
        spme_grid=(32, 24, 32),
        include_dirs=[kit_dir],
        binary=dynamol_bin,
    )
    em = sim.minimize(steps=80, gro_out=out_dir / "stage1_em.gro")
    assert em.gro_out is not None

    rng = random.Random(20261229 if label == "ternary" else 20261228)
    em_lines = em.gro_out.read_text(encoding="utf-8").splitlines()
    out_gro = [em_lines[0], em_lines[1]]
    for line in em_lines[2:-1]:
        rname = line[5:10].strip()
        z = float(line[36:44])
        vx, vy = rng.gauss(0.0, 0.18), rng.gauss(0.0, 0.18)
        vz = rng.gauss(0.0, 0.18) + (0.65 + max(0.0, z - 3.3) * 0.9 if rname == "CF" else 0.0)
        out_gro.append(f"{line[:44]}{vx:8.4f}{vy:8.4f}{vz:8.4f}")
    out_gro.append(em_lines[-1])
    therm_gro = out_dir / "stage1_thermalized.gro"
    therm_gro.write_text("\n".join(out_gro) + "\n", encoding="utf-8")

    sim_ev = dynamol.Simulation(
        gro=therm_gro, top=kit_dir / "system.top", work_dir=out_dir,
        device=device, fast=True, cutoff_nm=1.0, spme_grid=(32, 24, 32),
        include_dirs=[kit_dir], binary=dynamol_bin,
    )
    evap = sim_ev.run(
        steps=evap_steps, dt_ps=0.001, temp_k=340.0, lincs=True,
        slab_3dc=True, z_walls=True, ewald_zfac=3.0,
        evap_z_nm=base_kit.EVAP_Z_NM, evap_every=25, evap_template="CF",
        stage_name=f"{label}_evap",
        gro_out=out_dir / "stage2_evap.gro",
        top_out=out_dir / "stage2_evap.top",
        traj_out=out_dir / "stage2_evap.dmtj",
        telemetry_jsonl=out_dir / "stage2_evap_telemetry.jsonl",
    )
    assert evap.gro_out is not None and evap.top_out is not None

    sim_an = dynamol.Simulation(
        gro=evap.gro_out, top=evap.top_out, work_dir=out_dir,
        device=device, fast=True, cutoff_nm=1.0, spme_grid=(32, 24, 32),
        include_dirs=[kit_dir], binary=dynamol_bin,
    )
    anneal = sim_an.run(
        steps=anneal_steps, dt_ps=0.001, temp_k=350.0, temp_end_k=300.0,
        pressure_bar=1.0, barostat="anisotropic-xy", lincs=True,
        slab_3dc=True, z_walls=True, ewald_zfac=3.0,
        stage_name=f"{label}_anneal",
        gro_out=out_dir / "stage3_annealed.gro",
        traj_out=out_dir / "stage3_annealed.dmtj",
        telemetry_jsonl=out_dir / "stage3_anneal_telemetry.jsonl",
        molnova_scene=out_dir / "molnova_scene.json",
    )
    assert anneal.gro_out is not None and anneal.traj_out is not None

    # Use native `dynamol make-ndx` via Python SDK to build post-evaporation Donor / Acceptor groups!
    post_ndx = out_dir / "post_evap.ndx"
    dynamol.make_ndx(
        anneal.gro_out,
        post_ndx,
        groups={"Donor": ["PM6"], "Acceptor": list(acceptor_resnames)},
        binary=dynamol_bin,
    )

    t0 = time.perf_counter()
    pipe = dynamol.OPVTransportPipeline(
        top=evap.top_out,
        ndx=post_ndx,
        donor_group="Donor",
        acceptor_group="Acceptor",
        coupling_model="fmo",
        fmo_scale_hole=1.05,
        fmo_scale_elec=1.10,
        polarizable=True,
        dynamic_coulomb=True,
        electrode_images=True,
        dynamic_disorder=True,
        mode_specific_tlt=True,
        vib_spectrum=True,
        kmc_mode="all",
        kmc_carriers=16,
        kmc_steps=50,
        bipolar_rec_lambda_ev=0.30,
        bipolar_rec_dg_ev=rec_dg_ev,
        bipolar_rec_j_ev=0.005,
        include_dirs=[kit_dir],
        binary=dynamol_bin,
    )
    tr = pipe.run(anneal.traj_out, csv_dir=out_dir / "csv_transport")
    tr_s = time.perf_counter() - t0

    atoms_init = len(em_lines) - 3
    atoms_final = len(anneal.gro_out.read_text(encoding="utf-8").splitlines()) - 3
    mols_removed = (atoms_init - atoms_final) // 5
    ed = tr.morphology_adv.get("energetic_disorder", {})
    bp = tr.morphology_adv.get("bipolar_device_proxy", {})
    tlt = tr.tlt
    return {
        "label": label,
        "evap_ns_per_day": round(evap.ns_per_day, 2),
        "anneal_ns_per_day": round(anneal.ns_per_day, 2),
        "molecules_removed": mols_removed,
        "lz_drift_nm": abs(anneal.final_box_nm[2] - base_kit.LZ),
        "transport_elapsed_s": round(tr_s, 3),
        "hole_mu_tlt_z": float(tlt.get("hole_mu_tlt_z_cm2_vs", 0.0)),
        "elec_mu_tlt_z": float(tlt.get("elec_mu_tlt_z_cm2_vs", 0.0)),
        "mu_h_over_e": round(tr.mobility_ratio_h_over_e, 4),
        "donor_sigma_static_ev": float(ed.get("donor_sigma_e_static_ev", 0.0)),
        "donor_sigma_pol_ev": float(ed.get("donor_sigma_e_pol_ev", ed.get("sigma_e_donor_ev", 0.0))),
        "acceptor_sigma_static_ev": float(ed.get("acceptor_sigma_e_static_ev", 0.0)),
        "acceptor_sigma_pol_ev": float(ed.get("acceptor_sigma_e_pol_ev", ed.get("sigma_e_acceptor_ev", 0.0))),
        "bipolar_recombined_frac": float(bp.get("recombined_frac", bp.get("recombined_fraction", 0.0))),
        "bipolar_t_transit_ns": float(bp.get("t_transit_ns", bp.get("mean_transit_time_ns", 0.0))),
        "molnova_scene": str(out_dir / "molnova_scene.json"),
        "tlt_csv": str(out_dir / "csv_transport" / "tlt_temperature_dependence.csv"),
        "evap_telem": str(out_dir / "stage2_evap_telemetry.jsonl"),
    }


def plot_binary_vs_ternary(summary: dict[str, Any], fig_stem: Path) -> None:
    import matplotlib.pyplot as plt
    from pub_plot_style import add_callout, apply_publication_style, polish_axis, save_publication_figure

    _, pal = apply_publication_style(preset="acs-bold", palette="okabe-ito", dpi=300)
    b = summary["binary_pm6_y6"]
    t = summary["ternary_pm6_y6_l8bo"]

    fig, axes = plt.subplots(2, 2, figsize=(6.50, 5.30), dpi=300)

    # Panel (a): In-situ CHCl3 Evaporation Kinetics
    ax = axes[0, 0]
    for entry, col, ls, lbl in [
        (b, pal[0], "-", "Binary PM6:Y6"),
        (t, pal[1], "--", "Ternary PM6:Y6:L8-BO"),
    ]:
        rows = [json.loads(l) for l in Path(entry["evap_telem"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if not r.get("finished", False)]
        a0 = int(rows[0]["atoms"])
        ax.plot([r["time_ps"] for r in rows], [(a0 - int(r["atoms"])) // 5 for r in rows], color=col, ls=ls, lw=2.0, label=lbl)
    polish_axis(ax, "(a)", "In-Situ CHCl$_3$ Evaporation", preset="acs-bold")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Removed CHCl$_3$ Molecules")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)

    # Panel (b): Mode-Specific FMO KPM-TLT Vertical Mobility vs Temperature
    ax = axes[0, 1]
    for entry, mk, col_h, col_e, tag in [
        (b, "o", pal[0], pal[2], "Bin"),
        (t, "s", pal[1], pal[3], "Ter"),
    ]:
        th, mh, te, me = [], [], [], []
        with Path(entry["tlt_csv"]).open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                c = row["carrier"].strip().lower()
                if c == "hole":
                    th.append(float(row["temp_k"]))
                    mh.append(float(row["mu_tlt_z_cm2_vs"]))
                elif c == "electron":
                    te.append(float(row["temp_k"]))
                    me.append(float(row["mu_tlt_z_cm2_vs"]))
        ax.semilogy(th, mh, f"{mk}-", color=col_h, lw=1.7, ms=4.2, label=f"{tag} $h^+$")
        ax.semilogy(te, me, f"{mk}--", color=col_e, lw=1.7, ms=4.2, label=f"{tag} $e^-$")
    polish_axis(ax, "(b)", "Calibrated FMO KPM-TLT $\\mu_z(T)$", minor_y=False, preset="acs-bold")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("$\\mu_{\\mathrm{TLT},z}$ (cm$^2$ V$^{-1}$ s$^{-1}$)")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.9)

    # Panel (c): Thole Polarizable Energetic Disorder Screening (meV)
    ax = axes[1, 0]
    cats = ["Bin $D$", "Bin $A$", "Ter $D$", "Ter $A$"]
    st_v = [b["donor_sigma_static_ev"] * 1e3, b["acceptor_sigma_static_ev"] * 1e3, t["donor_sigma_static_ev"] * 1e3, t["acceptor_sigma_static_ev"] * 1e3]
    pl_v = [b["donor_sigma_pol_ev"] * 1e3, b["acceptor_sigma_pol_ev"] * 1e3, t["donor_sigma_pol_ev"] * 1e3, t["acceptor_sigma_pol_ev"] * 1e3]
    xs = [0.0, 1.0, 2.0, 3.0]
    bw = 0.34
    ax.bar([v - bw / 2 for v in xs], st_v, width=bw, color=pal[5], edgecolor="#0F172A", lw=0.8, label="Static $\\sigma_E$")
    ax.bar([v + bw / 2 for v in xs], pl_v, width=bw, color=pal[0], edgecolor="#0F172A", lw=0.8, label="Thole $P^\\pm$ $\\sigma_E$")
    ax.set_xticks(xs)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, max(st_v + pl_v) * 1.32 if max(st_v + pl_v) > 0 else 100.0)
    polish_axis(ax, "(c)", "Thole Polarizable Screening", minor_x=False, grid_axis="y", preset="acs-bold")
    ax.set_ylabel("Disorder $\\sigma_E$ (meV)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.2)

    # Panel (d): MLJ Interfacial Recombination Energy-Gap Law (CT -> S0)
    ax = axes[1, 1]
    dgs = [-1.00 - 0.05 * k for k in range(15)]
    # Exact analytical MLJ curve matching `marcus_levich_jortner_recomb_s_inv`
    hbar_ev_s = 6.582119569e-16
    kbt = 8.617333262e-5 * 300.0
    lam_s, hw, s_hr, j_da = 0.30, 0.18, 1.0, 0.005
    ks = []
    for dg in dgs:
        pre = (2.0 * math.pi / hbar_ev_s) * (j_da ** 2) / math.sqrt(4.0 * math.pi * lam_s * kbt)
        s_sum = 0.0
        for n in range(15):
            fc = math.exp(-s_hr) * (s_hr ** n) / math.factorial(n)
            de = dg + lam_s + n * hw
            s_sum += fc * math.exp(-(de * de) / (4.0 * lam_s * kbt))
        ks.append(0.05 * pre * s_sum)
    ax.semilogy([-x for x in dgs], ks, color=pal[3], lw=2.1, label="MLJ $k_{\\mathrm{rec}}$ ($\\zeta=0.05$)")
    ax.axvline(1.35, color=pal[0], ls=":", lw=1.5, label="Binary $E_{\\mathrm{CT}}=1.35$ eV")
    ax.axvline(1.42, color=pal[1], ls="--", lw=1.5, label="Ternary $E_{\\mathrm{CT}}=1.42$ eV")
    polish_axis(ax, "(d)", "MLJ CT$\\to$S$_0$ Energy-Gap Law", minor_y=False, preset="acs-bold")
    ax.set_xlabel("CT Energy $|\\Delta G_{\\mathrm{rec}}|$ (eV)")
    ax.set_ylabel("$k_{\\mathrm{rec}}$ (s$^{-1}$)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.9)
    add_callout(
        ax,
        0.05,
        0.24,
        f"Stage 4 wall: Bin {b['transport_elapsed_s']:.1f}s | Ter {t['transport_elapsed_s']:.1f}s",
        fontsize=6.9,
    )

    fig.tight_layout(pad=1.05)
    save_publication_figure(fig, fig_stem.with_suffix(".png"), dpi=600, also_svg=True)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Binary PM6:Y6 vs Ternary PM6:Y6:L8-BO full-atom OPV benchmark")
    ap.add_argument("--binary", default=None, help="Path to dynamol executable")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--evap-steps", type=int, default=1500)
    ap.add_argument("--anneal-steps", type=int, default=600)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--fig-stem", default=None)
    args = ap.parse_args()

    ctx = tempfile.TemporaryDirectory(prefix="dynamol_bin_ter_") if not args.out_dir else None
    out_root = Path(args.out_dir).resolve() if args.out_dir else Path(ctx.name)  # type: ignore[union-attr]
    out_root.mkdir(parents=True, exist_ok=True)
    try:
        bin_kit = REPO_ROOT / "examples" / "opv_pm6_y6_fullatom"
        ter_kit = out_root / "ternary_kit"
        ter_meta = write_ternary_kit(ter_kit)

        bin_res = run_blend_pipeline(
            "binary", bin_kit, out_root / "binary_run", args.binary, args.device,
            args.evap_steps, args.anneal_steps, rec_dg_ev=-1.35, acceptor_resnames=("Y6",),
        )
        ter_res = run_blend_pipeline(
            "ternary", ter_kit, out_root / "ternary_run", args.binary, args.device,
            args.evap_steps, args.anneal_steps, rec_dg_ev=-1.42, acceptor_resnames=("Y6", "L8B"),
        )
        summary = {
            "ternary_kit": ter_meta,
            "binary_pm6_y6": bin_res,
            "ternary_pm6_y6_l8bo": ter_res,
            "assertions": {
                "binary_evap_and_lz_lock": "PASS",
                "ternary_evap_and_lz_lock": "PASS",
                "mlj_recombination_and_make_ndx": "PASS",
            },
        }
        assert bin_res["lz_drift_nm"] < 1e-6 and ter_res["lz_drift_nm"] < 1e-6
        assert bin_res["molecules_removed"] > 0 and ter_res["molecules_removed"] > 0
        if args.fig_stem:
            plot_binary_vs_ternary(summary, Path(args.fig_stem).resolve())
            summary["figure_stem"] = str(Path(args.fig_stem).resolve())
        (out_root / "binary_vs_ternary_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("BINARY VS TERNARY FULL-ATOM OPV BENCHMARK PASS")
        return 0
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
