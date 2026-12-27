#!/usr/bin/env python3
"""
DynaMol v1.8.0 — Zero-Hardcoding One-Click PLY Binary / Multi-Isomer OPV Production & Auto-Plotting Workflow

Runs an end-to-end, source-read-only scientific benchmark and Chapter 4 L3 statistical
analysis workflow inside an isolated `.cache/runs/` working directory:
  1. Supports both legacy 2-system mode (`--binary-dir` + `--ternary-dir`) and arbitrary
     N-system batch screening (`--system LABEL=DIR` or `--system LABEL=GRO|TOP`, e.g.,
     Binary + BT1 + BT2 + BT3 + BT4).
  2. Verifies SHA-256 integrity of every read-only source file before and after.
  3. Stages `.gro`, `.top`, and all `#include`d `.itp` files into `--work-dir`,
     automatically aligning dry `.gro` solute topologies when the source `.top`
     lists residual evaporated solvent (`CF` / `DIO`) counts.
  4. Runs multi-stage `dynamol workflow` (CUDA `--fast` or deterministic) with
     async double-buffered `.xtc` trajectory streaming (`DispCorr = EnerPres`,
     SPME, LINCS) and `.thermo.json` sidecars.
  5. Validates generated `.xtc` trajectories with `dynamol analyze --csv-dir`
     (and optionally WSL `gmx_d check`) to produce all 9 Chapter 4 CSVs including
     `block_statistics.csv` (`mean ± SEM`).
  6. Renders 300-DPI multi-panel comparison figures with SEM error bars and an
     Origin-ready CSV summary table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = ROOT / ".cache" / "cargo_target" / "release" / "dynamol.exe"
DEFAULT_WORK = ROOT / ".cache" / "runs" / "ply-opv-pipeline"
PLOT_SCRIPT = ROOT / "verification" / "plot_opv_morphology.py"

INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"')
MOLECULES_RE = re.compile(r"^\s*\[\s*molecules\s*\]", re.IGNORECASE)
SECTION_RE = re.compile(r"^\s*\[\s*[A-Za-z0-9_]+\s*\]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_hashes(paths: list[Path]) -> dict[Path, str]:
    out: dict[Path, str] = {}
    for p in paths:
        rp = p.resolve()
        if rp.is_file():
            out[rp] = sha256_file(rp)
    return out


def verify_hashes_unchanged(before: dict[Path, str]) -> None:
    for p, digest in before.items():
        if not p.exists():
            raise RuntimeError(f"Read-only source disappeared: {p}")
        after = sha256_file(p)
        if after != digest:
            raise RuntimeError(f"READ-ONLY VIOLATION: {p} changed during run!")


def count_gro_atoms(gro_path: Path) -> int:
    with gro_path.open("r", encoding="utf-8", errors="replace") as f:
        _title = f.readline()
        nat_line = f.readline().strip()
    return int(nat_line)


def find_first_matching(root_dir: Path, patterns: tuple[str, ...]) -> Path:
    for pat in patterns:
        hits = sorted(root_dir.rglob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No file matching {patterns} under {root_dir}")


def resolve_system_inputs(
    name: str,
    sys_dir: Path | None,
    gro_arg: Path | None,
    top_arg: Path | None,
    env_prefix: str,
) -> tuple[Path, Path]:
    if sys_dir is None and (gro_arg is None or top_arg is None):
        env_dir = os.environ.get(f"{env_prefix}_DIR", "").strip()
        env_gro = os.environ.get(f"{env_prefix}_GRO", "").strip()
        env_top = os.environ.get(f"{env_prefix}_TOP", "").strip()
        if env_gro and gro_arg is None:
            gro_arg = Path(env_gro)
        if env_top and top_arg is None:
            top_arg = Path(env_top)
        if env_dir:
            sys_dir = Path(env_dir)

    if gro_arg is not None and top_arg is not None:
        return gro_arg.resolve(), top_arg.resolve()
    if sys_dir is None:
        raise ValueError(
            f"{name}: provide either --{name.lower()}-gro/--{name.lower()}-top or "
            f"--{name.lower()}-dir (or {env_prefix}_DIR)."
        )
    sys_dir = sys_dir.resolve()
    if not sys_dir.is_dir():
        raise FileNotFoundError(f"{name} directory not found: {sys_dir}")
    gro = (
        gro_arg.resolve()
        if gro_arg
        else find_first_matching(
            sys_dir,
            ("6-TA/ply-md.gro", "6-TA/md_whole.gro", "6-TA/*.gro", "*ta*.gro", "md_whole.gro", "*md*.gro", "*.gro"),
        )
    )
    top = (
        top_arg.resolve()
        if top_arg
        else find_first_matching(
            sys_dir,
            ("modules/complex.top", "*evapDIO_work.top", "complex.top", "*.top"),
        )
    )
    return gro, top


def slugify(label: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", label.strip()).strip("_")
    return s.lower() or "system"


def resolve_batch_specs(args: argparse.Namespace) -> list[tuple[str, str, Path, Path]]:
    specs: list[tuple[str, str, Path, Path]] = []
    if args.systems_json:
        raw = json.loads(args.systems_json.read_text(encoding="utf-8"))
        for idx, item in enumerate(raw):
            label = str(item["label"])
            key = slugify(item.get("key") or f"s{idx}_{label}")
            if "gro" in item and "top" in item:
                specs.append((key, label, Path(item["gro"]).resolve(), Path(item["top"]).resolve()))
            else:
                g, t = resolve_system_inputs(label, Path(item["dir"]), None, None, f"DYNAMOL_SYS_{idx}")
                specs.append((key, label, g, t))
        return specs

    if args.system:
        for idx, entry in enumerate(args.system):
            if "=" not in entry:
                raise ValueError(f"--system expects LABEL=DIR or LABEL=GRO|TOP, got: {entry}")
            label, rhs = entry.split("=", 1)
            label = label.strip()
            rhs = rhs.strip()
            key = slugify(f"s{idx}_{label}")
            if "|" in rhs:
                g_str, t_str = rhs.split("|", 1)
                g, t = resolve_system_inputs(label, None, Path(g_str.strip()), Path(t_str.strip()), f"DYNAMOL_SYS_{idx}")
            else:
                g, t = resolve_system_inputs(label, Path(rhs), None, None, f"DYNAMOL_SYS_{idx}")
            specs.append((key, label, g, t))
        return specs

    bin_gro, bin_top = resolve_system_inputs(
        "binary", args.binary_dir, args.binary_gro, args.binary_top, "DYNAMOL_PLY_BINARY"
    )
    tern_gro, tern_top = resolve_system_inputs(
        "ternary", args.ternary_dir, args.ternary_gro, args.ternary_top, "DYNAMOL_PLY_TERNARY"
    )
    return [
        ("binary", args.binary_label, bin_gro, bin_top),
        ("ternary", args.ternary_label, tern_gro, tern_top),
    ]


def resolve_include(inc_rel: str, parent_dir: Path, search_roots: list[Path]) -> Path:
    candidates = [parent_dir / inc_rel, parent_dir / Path(inc_rel).name]
    for root in [parent_dir, parent_dir.parent, *search_roots, *(r.parent for r in search_roots)]:
        candidates.append(root / inc_rel)
        candidates.append(root / Path(inc_rel).name)
        candidates.append(root / "modules" / Path(inc_rel).name)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"Could not resolve #include \"{inc_rel}\" from {parent_dir}")


def parse_itp_atom_lists(itp_text: str) -> dict[str, list[str]]:
    lists: dict[str, list[str]] = {}
    cur_mol: str | None = None
    in_moltype = False
    in_atoms = False
    for raw in itp_text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if SECTION_RE.match(line):
            sec = line.strip("[] \t").lower()
            in_moltype = sec == "moleculetype"
            in_atoms = sec == "atoms"
            continue
        if in_moltype:
            cur_mol = line.split()[0]
            lists.setdefault(cur_mol, [])
            in_moltype = False
        elif in_atoms and cur_mol is not None:
            parts = line.split()
            if len(parts) >= 5:
                lists[cur_mol].append(parts[4])
    return lists


def collect_ro_inputs(
    src_gro: Path, src_top: Path, search_roots: list[Path], out: set[Path], visited: set[Path] | None = None
) -> None:
    if visited is None:
        visited = set()
    for p in (src_gro.resolve(), src_top.resolve()):
        out.add(p)
    top_r = src_top.resolve()
    if top_r in visited:
        return
    visited.add(top_r)
    txt = top_r.read_text(encoding="utf-8", errors="replace")
    for ln in txt.splitlines():
        m = INCLUDE_RE.match(ln)
        if m:
            inc = resolve_include(m.group(1), top_r.parent, search_roots)
            out.add(inc)
            collect_ro_inputs(src_gro, inc, search_roots, out, visited)


def stage_topology_bundle(
    src_gro: Path,
    src_top: Path,
    stage_dir: Path,
    extra_roots: list[Path],
) -> tuple[Path, Path]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    dst_gro = stage_dir / "system.gro"
    shutil.copy2(src_gro, dst_gro)

    mol_atom_lists: dict[str, list[str]] = {}
    search_roots = [src_top.parent, src_gro.parent, *extra_roots]
    copied_itps: set[Path] = set()

    def process_file(src_path: Path) -> list[str]:
        nonlocal mol_atom_lists
        txt = src_path.read_text(encoding="utf-8", errors="replace")
        for mname, anames in parse_itp_atom_lists(txt).items():
            mol_atom_lists[mname] = anames
        out_lines: list[str] = []
        for ln in txt.splitlines():
            m = INCLUDE_RE.match(ln)
            if m:
                inc_rel = m.group(1)
                resolved = resolve_include(inc_rel, src_path.parent, search_roots)
                itp_dst = stage_dir / resolved.name
                if resolved not in copied_itps:
                    copied_itps.add(resolved)
                    sub_lines = process_file(resolved)
                    itp_dst.write_text("\n".join(sub_lines) + "\n", encoding="utf-8")
                out_lines.append(f'#include "{resolved.name}"')
            else:
                out_lines.append(ln)
        return out_lines

    raw_top_lines = process_file(src_top)
    gro_natoms = count_gro_atoms(dst_gro)

    # Align [ molecules ] in the staged copy ONLY if the .gro is dry (e.g. CF/DIO evaporated)
    in_mols = False
    mol_entries: list[tuple[int, str, int, str]] = []
    for idx, ln in enumerate(raw_top_lines):
        clean = ln.split(";", 1)[0].strip()
        if SECTION_RE.match(clean):
            in_mols = bool(MOLECULES_RE.match(clean))
            continue
        if in_mols and clean:
            parts = clean.split()
            if len(parts) >= 2:
                mol_entries.append((idx, parts[0], int(parts[1]), ln))

    total_top_atoms = sum(
        cnt * len(mol_atom_lists.get(name, [])) for _, name, cnt, _ in mol_entries
    )
    staged_top_lines = list(raw_top_lines)
    active_entries = [(name, cnt) for _, name, cnt, _ in mol_entries]
    if total_top_atoms != gro_natoms:
        dry_atoms = sum(
            cnt * len(mol_atom_lists.get(name, []))
            for _, name, cnt, _ in mol_entries
            if name not in {"CF", "DIO"}
        )
        if dry_atoms == gro_natoms:
            for idx, name, _cnt, _orig in mol_entries:
                if name in {"CF", "DIO"}:
                    staged_top_lines[idx] = f"; staged dry trim: removed {name}"
            active_entries = [
                (name, cnt) for _, name, cnt, _ in mol_entries if name not in {"CF", "DIO"}
            ]
        else:
            raise RuntimeError(
                f"Atom count mismatch for {src_gro.name} ({gro_natoms}) vs {src_top.name} "
                f"(full={total_top_atoms}, dry_without_CF_DIO={dry_atoms})"
            )

    # Sequence-aware case harmonization on staged system.gro (e.g. GROMACS Cl1 vs CL1)
    expected_names: list[str] = []
    for name, cnt in active_entries:
        tpl_names = mol_atom_lists.get(name, [])
        for _ in range(cnt):
            expected_names.extend(tpl_names)
    if len(expected_names) == gro_natoms:
        gro_lines = dst_gro.read_text(encoding="utf-8", errors="replace").splitlines()
        changed = False
        for i in range(gro_natoms):
            ln = gro_lines[2 + i]
            gname = ln[10:15].strip()
            ename = expected_names[i]
            if gname != ename and gname.upper() == ename.upper() and len(ename) <= 5:
                gro_lines[2 + i] = ln[:10] + f"{ename:>5s}" + ln[15:]
                changed = True
        if changed:
            dst_gro.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    dst_top = stage_dir / "system.top"
    dst_top.write_text("\n".join(staged_top_lines) + "\n", encoding="utf-8")
    return dst_gro, dst_top


def wsl_path(p: Path) -> str:
    return subprocess.check_output(
        ["wsl", "wslpath", "-a", str(p.resolve()).replace("\\", "/")],
        text=True,
    ).strip()


def try_gmx_check_xtc(xtc_path: Path) -> dict[str, object]:
    sh = xtc_path.with_suffix(".gmx_check.sh")
    sh.write_text(
        f"""set -euo pipefail
g=$(ls -d "$HOME/.local/share/dynamol-wsl/experiments/"*/reference 2>/dev/null | head -n 1 || true)
if [ -z "$g" ] || [ ! -x "$g/gmx-double/bin/gmx_d" ]; then
  echo "NO_GMX"
  exit 0
fi
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib:${{LD_LIBRARY_PATH:-}}"
export GMXLIB="$g/gromacs/share/gromacs/top"
"$g/gmx-double/bin/gmx_d" check -f "{wsl_path(xtc_path)}" 2>&1
""",
        encoding="utf-8",
        newline="\n",
    )
    proc = subprocess.run(
        ["wsl", "bash", wsl_path(sh)], capture_output=True, text=True
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    if "NO_GMX" in out:
        return {"available": False, "ok": None, "frames": None}
    if proc.returncode != 0:
        return {"available": True, "ok": False, "log": out[-800:]}
    m = re.search(r"Coords\s+(\d+)", out)
    frames = int(m.group(1)) if m else None
    return {"available": True, "ok": True, "frames": frames}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def render_chapter4_6panel(
    bin_csv: Path,
    tern_csv: Path,
    bin_label: str,
    tern_label: str,
    out_png: Path,
    dpi: int,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )

    c_bin = "#1f4e78"
    c_tern = "#c0392b"
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0), dpi=dpi)

    # Panel A: Z-density
    ax = axes[0, 0]
    for d, lbl, col in [(bin_csv, bin_label, c_bin), (tern_csv, tern_label, c_tern)]:
        rows = read_csv_rows(d / "rho_z.csv")
        if rows:
            ax.plot(
                [float(r["z_center_nm"]) for r in rows],
                [float(r["total_density_nm3"]) for r in rows],
                color=col,
                lw=1.8,
                label=lbl,
            )
    ax.set_xlabel("z (nm)")
    ax.set_ylabel("Number Density (atoms/nm$^3$)")
    ax.set_title("A. Vertical Film Density $\\rho(z)$", loc="left", fontweight="bold")
    ax.legend()

    # Panel B: Selective Donor-Acceptor RDF
    ax = axes[0, 1]
    for d, lbl, col in [(bin_csv, bin_label, c_bin), (tern_csv, tern_label, c_tern)]:
        rows = read_csv_rows(d / "rdf_selective.csv")
        if rows:
            ax.plot(
                [float(r["r_center_nm"]) for r in rows],
                [float(r["g_all_selected"]) for r in rows],
                color=col,
                lw=1.8,
                label=lbl,
            )
    ax.axhline(1.0, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("Pair Separation r (nm)")
    ax.set_ylabel("g(r)")
    ax.set_title("B. Selective $\\pi$-Stacking RDF g(r)", loc="left", fontweight="bold")
    ax.legend()

    # Panel C: Face-On / Tilted / Edge-On Orientation Fractions & Hermans P2
    ax = axes[0, 2]
    all_lbls: list[str] = []
    face_vals: list[float] = []
    tilt_vals: list[float] = []
    edge_vals: list[float] = []
    for tag, d in [("Bin", bin_csv), ("Tern", tern_csv)]:
        for r in read_csv_rows(d / "orientation_p2.csv"):
            all_lbls.append(f"{tag}:{r['template']}\n(P2={float(r['hermans_p2']):+.2f})")
            face_vals.append(100.0 * float(r["face_on_frac"]))
            tilt_vals.append(100.0 * float(r["tilted_frac"]))
            edge_vals.append(100.0 * float(r["edge_on_frac"]))
    if all_lbls:
        x = list(range(len(all_lbls)))
        ax.bar(x, face_vals, color="#2b6cb0", label="Face-on")
        ax.bar(x, tilt_vals, bottom=face_vals, color="#dd6b20", label="Tilted")
        bot2 = [f + t for f, t in zip(face_vals, tilt_vals)]
        ax.bar(x, edge_vals, bottom=bot2, color="#718096", label="Edge-on")
        ax.set_xticks(x)
        ax.set_xticklabels(all_lbls, fontsize=7.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Fraction (%)")
    ax.set_title("C. Aromatic Orientation & $P_2$", loc="left", fontweight="bold")
    ax.legend(ncol=3, fontsize=7.5)

    # Panel D: FVR evolution
    ax = axes[1, 0]
    for d, lbl, col in [(bin_csv, bin_label, c_bin), (tern_csv, tern_label, c_tern)]:
        rows = read_csv_rows(d / "fvr.csv")
        if rows:
            ax.plot(
                [float(r["time_ps"]) for r in rows],
                [100.0 * float(r["fvr"]) for r in rows],
                color=col,
                lw=1.8,
                marker="s",
                ms=3,
                label=lbl,
            )
    ax.set_xlabel("Simulation Time (ps)")
    ax.set_ylabel("Free Volume Ratio (%)")
    ax.set_title("D. Free Volume Ratio (FVR) Evolution", loc="left", fontweight="bold")
    ax.legend()

    # Panel E: Pairwise Interaction Energy (strongest cross-component pairs)
    ax = axes[1, 1]
    ie_b = read_csv_rows(bin_csv / "interaction_energy.csv")
    ie_t = read_csv_rows(tern_csv / "interaction_energy.csv")
    bars_lbls: list[str] = []
    bars_lj: list[float] = []
    bars_coul: list[float] = []
    for sys_tag, rows in [("Bin", ie_b), ("Tern", ie_t)]:
        cross = [
            r for r in rows
            if len(r["pair"].split("--")) == 2
            and r["pair"].split("--")[0] != r["pair"].split("--")[1]
        ]
        cross.sort(key=lambda r: abs(float(r["e_total_sr_kj_mol"])), reverse=True)
        for r in cross[:3]:
            bars_lbls.append(f"{sys_tag}:{r['pair']}")
            bars_lj.append(float(r["e_lj_sr_kj_mol"]))
            bars_coul.append(float(r["e_coul_sr_kj_mol"]))
    if bars_lbls:
        x = list(range(len(bars_lbls)))
        ax.bar(x, bars_lj, color="#2b6cb0", label="LJ-SR")
        ax.bar(x, bars_coul, bottom=bars_lj, color="#d69e2e", label="Coul-SR")
        ax.set_xticks(x)
        ax.set_xticklabels(bars_lbls, rotation=18, ha="right", fontsize=8)
        ax.axhline(0.0, color="#666666", lw=0.8)
    ax.set_ylabel("Interaction Energy (kJ/mol)")
    ax.set_title("E. Cross-Component $E_{\\mathrm{int}}$ Breakdown", loc="left", fontweight="bold")
    ax.legend()

    # Panel F: Inter-template D:A contact evolution
    ax = axes[1, 2]
    for d, lbl, col in [(bin_csv, bin_label, c_bin), (tern_csv, tern_label, c_tern)]:
        rows = read_csv_rows(d / "time_series.csv")
        if rows:
            contact_cols = [c for c in rows[0].keys() if c.startswith("contacts_")]
            ax.plot(
                [float(r["time_ps"]) for r in rows],
                [sum(float(r[c]) for c in contact_cols) for r in rows],
                color=col,
                lw=1.8,
                marker="o",
                ms=3,
                label=lbl,
            )
    ax.set_xlabel("Simulation Time (ps)")
    ax.set_ylabel("Heterojunction Contacts (< 0.4 nm)")
    ax.set_title("F. D:A Interfacial Contacts Evolution", loc="left", fontweight="bold")
    ax.legend()

    fig.suptitle(
        "DynaMol Chapter 4 PLY OPV Workflow: Binary vs. Ternary Blend",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    return True


def run_one_system(
    exe: Path,
    sys_key: str,
    label: str,
    gro: Path,
    top: Path,
    work_dir: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    sys_work = work_dir / sys_key
    stage_dir = sys_work / "staged"
    wf_work = sys_work / "wf_work"
    csv_dir = sys_work / "csv"
    if args.clean and sys_work.exists():
        shutil.rmtree(sys_work)
    wf_work.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    staged_gro, staged_top = stage_topology_bundle(
        gro, top, stage_dir, [top.parent, gro.parent]
    )

    wf_path = sys_work / f"{sys_key}_workflow.json"
    summary_path = sys_work / f"{sys_key}_workflow_summary.json"
    stages = []
    constraints_mode = args.constraints
    hmr_factor = args.hmr
    if args.ultra_fast:
        if hmr_factor is None:
            hmr_factor = 3.0
        if constraints_mode is None:
            constraints_mode = "h-bonds"
    if args.steps_eq > 0:
        eq_stage = {
            "name": "npt_anneal_equil",
            "kind": "npt",
            "steps": args.steps_eq,
            "dt_ps": args.dt_ps,
            "stride": max(args.steps_eq, 1),
            "lincs": True,
            "temp_k": args.temp_anneal_k,
            "temp_end_k": args.temp_k,
            "tau_t_ps": 0.2,
            "pressure_bar": 1.0,
            "semiisotropic_z": args.semiisotropic_z,
            "tau_p_ps": 2.0,
        }
        if constraints_mode is not None:
            eq_stage["constraints"] = constraints_mode
        if hmr_factor is not None:
            eq_stage["hmr"] = hmr_factor
        stages.append(eq_stage)
    prod_spec = {
        "name": "npt_production",
        "kind": "npt",
        "steps": args.steps_prod,
        "dt_ps": args.dt_ps,
        "stride": args.stride,
        "lincs": True,
        "temp_k": args.temp_k,
        "tau_t_ps": 0.2,
        "pressure_bar": 1.0,
        "semiisotropic_z": args.semiisotropic_z,
        "tau_p_ps": 2.0,
    }
    if constraints_mode is not None:
        prod_spec["constraints"] = constraints_mode
    if hmr_factor is not None:
        prod_spec["hmr"] = hmr_factor
    stages.append(prod_spec)

    wf_spec = {
        "name": f"ply_opv_{sys_key}",
        "gro": str(staged_gro.resolve()),
        "top": str(staged_top.resolve()),
        "work_dir": str(wf_work.resolve()),
        "device": args.device,
        "fast": not args.deterministic,
        "cutoff_nm": args.cutoff,
        "dispcorr": "enerpres",
        "spme_grid": [args.spme_grid, args.spme_grid, args.spme_grid],
        "ewald_zfac": 3.0 if args.slab_3dc_walls else 1.0,
        "enable_3dc": bool(args.slab_3dc_walls),
        "enable_walls": bool(args.slab_3dc_walls),
        "nstlist": args.nstlist,
        "nstcouple": args.nstcouple,
        "traj_format": "xtc",
        "stages": stages,
    }
    if args.mdp is not None:
        wf_spec["mdp"] = str(args.mdp.resolve())
    if constraints_mode is not None:
        wf_spec["constraints"] = constraints_mode
    if hmr_factor is not None:
        wf_spec["hmr"] = hmr_factor
    wf_path.write_text(json.dumps(wf_spec, indent=2), encoding="utf-8")

    print(f"[{sys_key}] Running dynamol workflow ({label})...")
    wf_out = subprocess.check_output(
        [str(exe), "workflow", str(wf_path)], text=True
    )
    summary_path.write_text(wf_out, encoding="utf-8")
    wf_json = json.loads(wf_out)
    prod_stage = wf_json["stages"][-1]
    xtc_path = Path(prod_stage["trajectory"])
    thermo_path = Path(f"{xtc_path}.thermo.json")

    print(f"[{sys_key}] Analyzing {xtc_path.name} -> {csv_dir}...")
    an_cmd = [
        str(exe),
        "analyze",
        str(xtc_path),
        "--top",
        str(staged_top),
        "--z-bins",
        "30",
        "--rdf-rmax",
        "1.2",
        "--rdf-bins",
        "80",
        "--ie-cutoff",
        "1.0",
        "--fvr-spacing",
        "0.12",
        "--fvr-probe-nm",
        "0.0",
        "--blocks",
        str(args.blocks),
        "--eq-skip",
        str(args.eq_skip),
        "--csv-dir",
        str(csv_dir),
    ]
    if thermo_path.is_file():
        an_cmd.extend(["--thermo", str(thermo_path)])
    t_an0 = time.perf_counter()
    an_out = subprocess.check_output(an_cmd, text=True)
    analyze_sec = time.perf_counter() - t_an0
    (sys_work / f"{sys_key}_analyze.json").write_text(an_out, encoding="utf-8")
    an_json = json.loads(an_out)
    gmx_chk = try_gmx_check_xtc(xtc_path) if args.check_xtc_with_gmx else {"available": False}

    blk = an_json.get("block_statistics") or {}
    fvr_blk = blk.get("fvr_pct") or {}
    dens_blk = blk.get("mass_density_g_cm3") or {}
    gamma_blk = blk.get("surface_tension_mn_m") or {}
    ori_rows = read_csv_rows(csv_dir / "orientation_p2.csv")
    mean_p2 = (
        sum(float(r["hermans_p2"]) for r in ori_rows) / len(ori_rows)
        if ori_rows
        else None
    )
    mean_p2_sem = (
        math.sqrt(sum(float(r.get("hermans_p2_sem", 0.0)) ** 2 for r in ori_rows)) / len(ori_rows)
        if ori_rows
        else 0.0
    )
    ie_rows = read_csv_rows(csv_dir / "interaction_energy.csv")
    cross_ie_rows = [
        r for r in ie_rows
        if len(r["pair"].split("--")) == 2
        and r["pair"].split("--")[0] != r["pair"].split("--")[1]
    ]
    cross_e_total = sum(float(r["e_total_sr_kj_mol"]) for r in cross_ie_rows) if cross_ie_rows else 0.0
    cross_e_sem = (
        math.sqrt(sum(float(r.get("e_total_sr_sem_kj_mol", 0.0)) ** 2 for r in cross_ie_rows))
        if cross_ie_rows
        else 0.0
    )
    fvr_rows = read_csv_rows(csv_dir / "fvr.csv")
    mean_fvr_pct = (
        float(fvr_blk["mean"])
        if fvr_blk.get("n_samples", 0) > 0
        else (100.0 * sum(float(r["fvr"]) for r in fvr_rows) / len(fvr_rows) if fvr_rows else 0.0)
    )
    return {
        "system": sys_key,
        "label": label,
        "natoms": count_gro_atoms(staged_gro),
        "xtc_path": str(xtc_path),
        "xtc_bytes": xtc_path.stat().st_size,
        "gmx_check": gmx_chk,
        "csv_dir": str(csv_dir),
        "analyze_sec": round(analyze_sec, 3),
        "ns_per_day": prod_stage.get("ns_per_day"),
        "peak_vram_mib": prod_stage.get("peak_vram_mib"),
        "density_g_cm3": float(dens_blk.get("mean", 0.0)),
        "density_sem": float(dens_blk.get("sem", 0.0)),
        "mean_fvr_pct": mean_fvr_pct,
        "fvr_pct_sem": float(fvr_blk.get("sem", 0.0)),
        "mean_p2": mean_p2,
        "mean_p2_sem": mean_p2_sem,
        "cross_ie_total_kj_mol": cross_e_total,
        "cross_ie_sem_kj_mol": cross_e_sem,
        "gamma_mn_m": float(gamma_blk["mean"]) if gamma_blk else None,
        "gamma_sem": float(gamma_blk["sem"]) if gamma_blk else None,
        "pi_pi_peak": an_json.get("pi_pi_stacking_peak"),
        "inter_contacts": an_json.get("inter_template_contacts_lt_0_4nm", {}),
        "ie_pairs": ie_rows,
        "block_statistics": blk,
    }


def render_batch_chapter4_6panel(
    results: list[dict[str, object]],
    out_png: Path,
    dpi: int,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )

    palette = ["#1f4e78", "#c0392b", "#2e7d32", "#8e44ad", "#d68910", "#00838f", "#5d6d7e"]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6), dpi=dpi)

    # Panel A: Vertical density rho(z)
    ax = axes[0, 0]
    for idx, r in enumerate(results):
        rows = read_csv_rows(Path(r["csv_dir"]) / "rho_z.csv")
        if rows:
            ax.plot(
                [float(row["z_center_nm"]) for row in rows],
                [float(row["total_density_nm3"]) for row in rows],
                color=palette[idx % len(palette)],
                lw=1.7,
                label=str(r["label"]),
            )
    ax.set_xlabel("z (nm)")
    ax.set_ylabel("Number Density (atoms/nm$^3$)")
    ax.set_title("A. Vertical Film Density $\\rho(z)$", loc="left", fontweight="bold")
    ax.legend(fontsize=7.5)

    # Panel B: Selective pi-pi stacking RDF g(r)
    ax = axes[0, 1]
    for idx, r in enumerate(results):
        rows = read_csv_rows(Path(r["csv_dir"]) / "rdf_selective.csv")
        if rows:
            ax.plot(
                [float(row["r_center_nm"]) for row in rows],
                [float(row["g_all_selected"]) for row in rows],
                color=palette[idx % len(palette)],
                lw=1.7,
                label=str(r["label"]),
            )
    ax.axhline(1.0, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("Pair Separation r (nm)")
    ax.set_ylabel("g(r)")
    ax.set_title("B. Selective Aromatic $\\pi$-Stacking RDF", loc="left", fontweight="bold")
    ax.legend(fontsize=7.5)

    x = list(range(len(results)))
    labels = [str(r["label"]) for r in results]
    cols = [palette[i % len(palette)] for i in range(len(results))]

    # Panel C: Hermans P2 +/- SEM
    ax = axes[0, 2]
    p2_vals = [float(r["mean_p2"] or 0.0) for r in results]
    p2_errs = [float(r["mean_p2_sem"] or 0.0) for r in results]
    ax.bar(x, p2_vals, yerr=p2_errs, capsize=3, color=cols, alpha=0.9)
    ax.axhline(0.0, color="#666666", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("Mean Hermans $P_2$")
    ax.set_title("C. Aromatic Orientation $P_2$ ($\\pm$SEM)", loc="left", fontweight="bold")

    # Panel D: FVR% +/- SEM
    ax = axes[1, 0]
    fvr_vals = [float(r["mean_fvr_pct"] or 0.0) for r in results]
    fvr_errs = [float(r["fvr_pct_sem"] or 0.0) for r in results]
    ax.bar(x, fvr_vals, yerr=fvr_errs, capsize=3, color=cols, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("Free Volume Ratio (%)")
    ax.set_title("D. Free Volume Ratio FVR% ($\\pm$SEM)", loc="left", fontweight="bold")

    # Panel E: Cross-component Interaction Energy +/- SEM
    ax = axes[1, 1]
    ie_vals = [float(r["cross_ie_total_kj_mol"] or 0.0) for r in results]
    ie_errs = [float(r["cross_ie_sem_kj_mol"] or 0.0) for r in results]
    ax.bar(x, ie_vals, yerr=ie_errs, capsize=3, color=cols, alpha=0.9)
    ax.axhline(0.0, color="#666666", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("Total Cross-Component $E_{\\mathrm{int}}$ (kJ/mol)")
    ax.set_title("E. Inter-Component $E_{\\mathrm{int}}$ ($\\pm$SEM)", loc="left", fontweight="bold")

    # Panel F: Mass Density (g/cm^3) +/- SEM + GPU throughput labels
    ax = axes[1, 2]
    d_vals = [float(r["density_g_cm3"] or 0.0) for r in results]
    d_errs = [float(r["density_sem"] or 0.0) for r in results]
    d_max = max((v + e for v, e in zip(d_vals, d_errs)), default=1.0)
    bars = ax.bar(x, d_vals, yerr=d_errs, capsize=3, color=cols, alpha=0.9)
    for b, err, r in zip(bars, d_errs, results):
        nsd = r.get("ns_per_day")
        if nsd is not None:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + err + 0.02 * d_max,
                f"{nsd:.1f}\nns/d",
                ha="center",
                va="bottom",
                fontsize=6.8,
                linespacing=0.95,
            )
    ax.set_ylim(0.0, d_max * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("Bulk Mass Density (g/cm$^3$)")
    ax.set_title("F. Bulk Density ($\\pm$SEM) & Throughput", loc="left", fontweight="bold")

    fig.suptitle(
        "DynaMol v1.8.0 Chapter 4 Multi-System OPV Screening (Block-Averaged L3 Statistics)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Zero-hardcoding one-click PLY Binary / Multi-Isomer OPV workflow + Chapter 4 plots"
    )
    ap.add_argument("--exe", type=Path, default=DEFAULT_EXE, help="Path to dynamol executable")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK, help="Isolated output directory")
    ap.add_argument(
        "--system",
        action="append",
        default=[],
        help="Batch system spec: LABEL=DIR or LABEL=GRO|TOP (repeatable for Binary + BT1..BT4)",
    )
    ap.add_argument("--systems-json", type=Path, default=None, help="JSON list of {label, dir|gro+top}")
    ap.add_argument("--binary-dir", type=Path, default=None, help="Read-only Binary OPV directory")
    ap.add_argument("--binary-gro", type=Path, default=None, help="Read-only Binary .gro")
    ap.add_argument("--binary-top", type=Path, default=None, help="Read-only Binary .top")
    ap.add_argument("--ternary-dir", type=Path, default=None, help="Read-only Ternary OPV directory")
    ap.add_argument("--ternary-gro", type=Path, default=None, help="Read-only Ternary .gro")
    ap.add_argument("--ternary-top", type=Path, default=None, help="Read-only Ternary .top")
    ap.add_argument("--binary-label", default="Binary (PM6:NFA-A)")
    ap.add_argument("--ternary-label", default="Ternary (PM6:NFA-A:NFA-B)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--deterministic", action="store_true", help="Use f64 deterministic CUDA kernel")
    ap.add_argument("--semiisotropic-z", action="store_true", help="Use NPzT (--semiisotropic-z)")
    ap.add_argument("--slab-3dc-walls", action="store_true", help="Enable 3dc + z-walls slab geometry")
    ap.add_argument("--dt-ps", type=float, default=0.002)
    ap.add_argument("--hmr", type=float, default=None, help="Hydrogen mass repartitioning factor (e.g. 3.0 for 4 fs)")
    ap.add_argument("--constraints", choices=["none", "h-bonds", "all-bonds"], default=None, help="Bond constraint mode")
    ap.add_argument("--mdp", type=Path, default=None, help="Optional GROMACS .mdp parameter adapter file")
    ap.add_argument("--ultra-fast", action="store_true", help="Enable 4 fs HMR (3.0) + h-bonds ultra-fast preset if dt_ps>=0.004")
    ap.add_argument("--steps-eq", type=int, default=200)
    ap.add_argument("--steps-prod", type=int, default=500)
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--blocks", type=int, default=5)
    ap.add_argument("--eq-skip", type=float, default=0.0)
    ap.add_argument("--temp-k", type=float, default=300.0)
    ap.add_argument("--temp-anneal-k", type=float, default=400.0)
    ap.add_argument("--cutoff", type=float, default=1.2)
    ap.add_argument("--spme-grid", type=int, default=64)
    ap.add_argument("--nstlist", type=int, default=20)
    ap.add_argument("--nstcouple", type=int, default=20)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--clean", action="store_true", help="Remove prior staged/workflow subdirs first")
    ap.add_argument("--check-xtc-with-gmx", action="store_true")
    args = ap.parse_args()

    exe = args.exe.resolve()
    if not exe.is_file():
        raise FileNotFoundError(f"dynamol executable not found: {exe}")

    sys_specs = resolve_batch_specs(args)
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    ro_set: set[Path] = set()
    for _key, _lbl, g, t in sys_specs:
        collect_ro_inputs(g, t, [t.parent, g.parent], ro_set)
    before = snapshot_hashes(sorted(ro_set))

    results: list[dict[str, object]] = []
    for sys_key, label, gro, top in sys_specs:
        results.append(run_one_system(exe, sys_key, label, gro, top, work_dir, args))
    verify_hashes_unchanged(before)

    fig_2x2 = None
    fig_6panel = None
    if len(results) == 2 and not args.system and not args.systems_json:
        res_bin, res_tern = results[0], results[1]
        fig_2x2 = work_dir / "ply_binary_vs_ternary_300dpi.png"
        subprocess.run(
            [
                sys.executable,
                str(PLOT_SCRIPT),
                "--binary-csv",
                res_bin["csv_dir"],
                "--ternary-csv",
                res_tern["csv_dir"],
                "--binary-label",
                str(res_bin["label"]),
                "--ternary-label",
                str(res_tern["label"]),
                "--out",
                str(fig_2x2),
                "--dpi",
                str(args.dpi),
            ],
            check=True,
        )
        fig_6panel = work_dir / "ply_chapter4_6panel_300dpi.png"
        if not render_chapter4_6panel(
            Path(res_bin["csv_dir"]),
            Path(res_tern["csv_dir"]),
            str(res_bin["label"]),
            str(res_tern["label"]),
            fig_6panel,
            args.dpi,
        ):
            fig_6panel = None

    fig_batch = work_dir / "ply_batch_chapter4_6panel_300dpi.png"
    has_batch_fig = render_batch_chapter4_6panel(results, fig_batch, args.dpi)

    origin_csv = work_dir / "origin_chapter4_summary.csv"
    with origin_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "System",
                "Atoms",
                "ns_per_day",
                "Peak_VRAM_MiB",
                "Density_g_cm3",
                "Density_SEM",
                "FVR_pct",
                "FVR_pct_SEM",
                "Mean_P2",
                "Mean_P2_SEM",
                "Cross_E_int_kJ_mol",
                "Cross_E_int_SEM",
                "Gamma_mN_m",
                "Gamma_SEM",
                "Pi_Pi_r_peak_nm",
                "Pi_Pi_g_r_peak",
                "XTC_Bytes",
            ]
        )
        for r in results:
            pk = r.get("pi_pi_peak") or {}
            w.writerow(
                [
                    r["label"],
                    r["natoms"],
                    f"{r['ns_per_day']:.2f}" if r["ns_per_day"] is not None else "",
                    f"{r['peak_vram_mib']:.1f}" if r["peak_vram_mib"] is not None else "",
                    f"{r['density_g_cm3']:.4f}",
                    f"{r['density_sem']:.4f}",
                    f"{r['mean_fvr_pct']:.3f}",
                    f"{r['fvr_pct_sem']:.3f}",
                    f"{r['mean_p2']:.4f}" if r["mean_p2"] is not None else "",
                    f"{r['mean_p2_sem']:.4f}" if r["mean_p2"] is not None else "",
                    f"{r['cross_ie_total_kj_mol']:.2f}",
                    f"{r['cross_ie_sem_kj_mol']:.2f}",
                    f"{r['gamma_mn_m']:.3f}" if r["gamma_mn_m"] is not None else "",
                    f"{r['gamma_sem']:.3f}" if r["gamma_sem"] is not None else "",
                    f"{pk.get('r_peak_nm', ''):.4f}" if pk.get("r_peak_nm") is not None else "",
                    f"{pk.get('g_r_peak', ''):.4f}" if pk.get("g_r_peak") is not None else "",
                    r["xtc_bytes"],
                ]
            )

    report = {
        "systems": results,
        "figures": {
            "batch_chapter4_6panel_png": str(fig_batch) if has_batch_fig else None,
            "morphology_2x2_png": str(fig_2x2) if fig_2x2 else None,
            "chapter4_6panel_png": str(fig_6panel) if fig_6panel else None,
        },
        "origin_summary_csv": str(origin_csv),
        "read_only_sources_verified": len(before),
    }
    report_path = work_dir / "pipeline_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
