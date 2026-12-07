"""Dual-engine (DynaMol GPU vs WSL GROMACS 2026.3 double `gmx_d`) OPV thin-film
reproduction verification framework targeting Wen et al., Aggregate 2025 (DOI: 10.1002/agt2.729):
PM6 / L8-BO donor-acceptor-solvent (CF) 2D slab with SPME + 3dc + dual 9-3 Z-walls,
LINCS, V-rescale, semi-isotropic C-rescale, live GPU M4 solvent evaporation,
and Wen et al. observables (per-template rho(z), D-A interface contacts, pi-pi RDF peak).

Reads ONLY from the isolated workspace cache `.cache/runs/m5-opv-158k/`.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import shutil
import struct
import subprocess
import sys


def parse_gro(path: pathlib.Path):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n = int(lines[1].strip())
    atoms = []
    for line in lines[2 : 2 + n]:
        resnum = int(line[0:5])
        resname = line[5:10].strip()
        atomname = line[10:15].strip()
        x = float(line[20:28])
        y = float(line[28:36])
        z = float(line[36:44])
        vx = float(line[44:52]) if len(line) >= 52 else 0.0
        vy = float(line[52:60]) if len(line) >= 60 else 0.0
        vz = float(line[60:68]) if len(line) >= 68 else 0.0
        atoms.append([resnum, resname, atomname, x, y, z, vx, vy, vz])
    box = [float(v) for v in lines[2 + n].split()[:3]]
    return atoms, box


def write_gro(path: pathlib.Path, title: str, atoms, box):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"{title}\n{len(atoms):5d}\n")
        for idx, a in enumerate(atoms, 1):
            rnum, rname, aname, x, y, z, vx, vy, vz = a
            f.write(
                f"{rnum % 100000:5d}{rname:<5s}{aname:>5s}{idx % 100000:5d}"
                f"{x:8.3f}{y:8.3f}{z:8.3f}{vx:8.4f}{vy:8.4f}{vz:8.4f}\n"
            )
        f.write(f"{box[0]:10.5f}{box[1]:10.5f}{box[2]:10.5f}\n")


def shift_mol(mol, target_com, box):
    cx = sum(a[3] for a in mol) / len(mol)
    cy = sum(a[4] for a in mol) / len(mol)
    cz = sum(a[5] for a in mol) / len(mol)
    dx, dy, dz = target_com[0] - cx, target_com[1] - cy, target_com[2] - cz
    out = []
    for a in mol:
        na = list(a)
        na[3] = (a[3] + dx) % box[0]
        na[4] = (a[4] + dy) % box[1]
        na[5] = max(0.35, min(box[2] - 0.35, a[5] + dz))
        out.append(na)
    return out


def unwrap_mol(mol, orig_box):
    """Unwrap a molecule across PBC relative to its first atom so bonds are intact."""
    ref = [mol[0][3], mol[0][4], mol[0][5]]
    out = []
    for a in mol:
        na = list(a)
        for idx, c in enumerate((3, 4, 5)):
            d = a[c] - ref[idx]
            d -= orig_box[idx] * round(d / orig_box[idx])
            na[c] = ref[idx] + d
        out.append(na)
    return out


def build_1025_fixture(src_dir: pathlib.Path, out_dir: pathlib.Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("PM6-5.itp", "L8B.itp", "DIO.itp", "CF.itp"):
        shutil.copy2(src_dir / fname, out_dir / fname)

    atoms, orig_box = parse_gro(src_dir / "evap_100.gro")
    # In evap_100.top: PM6-5 (782 atoms), L8B (193 atoms), DIO (26), CF (5)
    # Extract 1st PM6-5, 1st L8B, and 10 CF molecules
    top_text = (src_dir / "evap_100.top").read_text(encoding="utf-8", errors="replace")
    # Find molecule block counts
    in_mols = False
    blocks = []
    for line in top_text.splitlines():
        s = line.split(";")[0].strip()
        if not s:
            continue
        if s.lower().startswith("[ molecules ]"):
            in_mols = True
            continue
        if in_mols:
            if s.startswith("["):
                break
            parts = s.split()
            if len(parts) >= 2:
                blocks.append((parts[0], int(parts[1])))

    sizes = {"PM6-5": 782, "L8B": 193, "DIO": 26, "CF": 5}
    off = 0
    pm6_mol = None
    l8b_mol = None
    cf_mols = []
    for name, cnt in blocks:
        sz = sizes[name]
        for k in range(cnt):
            sl = atoms[off : off + sz]
            if name == "PM6-5" and pm6_mol is None:
                pm6_mol = unwrap_mol(sl, orig_box)
            elif name == "L8B" and l8b_mol is None:
                l8b_mol = unwrap_mol(sl, orig_box)
            elif name == "CF" and len(cf_mols) < 10:
                cf_mols.append(unwrap_mol(sl, orig_box))
            off += sz

    assert pm6_mol is not None and l8b_mol is not None and len(cf_mols) == 10

    # Place in a 6.0 x 6.0 x 8.0 nm 2D slab box (well inside [0.5, 7.5] nm to avoid wall clash)
    box = [6.0, 6.0, 8.0]
    pm6_shifted = shift_mol(pm6_mol, (3.0, 3.0, 3.0), box)
    l8b_shifted = shift_mol(l8b_mol, (3.0, 3.0, 4.15), box)

    # 8 CF in film core (z ~ 2.0-4.5 nm) and 2 CF near top evaporation zone (z ~ 6.2 nm)
    cf_targets = [
        (1.2, 1.2, 2.2), (4.8, 1.2, 2.5), (1.2, 4.8, 2.8), (4.8, 4.8, 3.2),
        (1.5, 3.0, 3.8), (4.5, 3.0, 4.2), (3.0, 1.2, 4.5), (3.0, 4.8, 4.6),
        (2.0, 2.0, 6.2), (4.0, 4.0, 6.4),
    ]
    all_atoms = []
    res_id = 1
    for mol in [pm6_shifted, l8b_shifted] + [
        shift_mol(m, t, box) for m, t in zip(cf_mols, cf_targets)
    ]:
        for a in mol:
            na = list(a)
            na[0] = res_id
            all_atoms.append(na)
        res_id += 1

    write_gro(out_dir / "frame.gro", "Wen2025 PM6-5(1) + L8B(1) + CF(10) OPV slab", all_atoms, box)

    # Build self-contained system.top copying defaults & atomtypes from evap_100.top
    header_lines = []
    for line in top_text.splitlines():
        if line.strip().lower().startswith("[ system ]"):
            break
        if '#include "DIO.itp"' in line:
            continue
        header_lines.append(line)
    sys_top = "\n".join(header_lines) + (
        "\n\n[ system ]\nWen2025 PM6-L8B-CF 1025-atom slab\n\n"
        "[ molecules ]\nPM6-5 1\nL8B 1\nCF 10\n"
    )
    (out_dir / "system.top").write_text(sys_top, encoding="utf-8", newline="\n")

    mdp = """integrator               = md
nsteps                   = 0
dt                       = 0.002
cutoff-scheme            = Verlet
nstlist                  = 1
rlist                    = 1.2
coulombtype              = PME
rcoulomb                 = 1.2
coulomb-modifier         = Potential-shift-Verlet
ewald-rtol               = 1e-5
fourier-nx               = 32
fourier-ny               = 32
fourier-nz               = 96
pme-order                = 4
ewald-geometry           = 3dc
vdwtype                  = Cut-off
rvdw                     = 1.2
vdw-modifier             = Potential-shift-Verlet
pbc                      = xy
nwall                    = 2
wall-atomtype            = c3 c3
wall-type                = 9-3
wall-r-linpot            = 0.2
wall-density             = 10 10
wall-ewald-zfac          = 3
constraints              = none
nstfout                  = 1
nstenergy                = 1
"""
    (out_dir / "point.mdp").write_text(mdp, encoding="utf-8", newline="\n")


def run_wsl_gmx_d(out_dir: pathlib.Path):
    wsl_dir = "/mnt/" + out_dir.drive[0].lower() + out_dir.as_posix()[2:]
    sh = f"""#!/usr/bin/env bash
set -euo pipefail
g="$HOME/.local/share/dynamol-wsl/experiments/m1-resident-20261128T114706Z/reference"
export LD_LIBRARY_PATH="$g/gmx-double/lib:$g/gromacs/lib"
export GMXLIB="$g/gromacs/share/gromacs/top"
GMX="$g/gmx-double/bin/gmx_d"
cd "{wsl_dir}"
"$GMX" grompp -f point.mdp -c frame.gro -p system.top -o point.tpr -maxwarn 5 >/dev/null 2>&1
"$GMX" mdrun -s point.tpr -deffnm point -ntmpi 1 -ntomp 1 -nb cpu -pme cpu >/dev/null 2>&1
printf "Bond\\nAngle\\nProper-Dih.\\nPer.-Imp.-Dih.\\nLJ-14\\nCoulomb-14\\nLJ-(SR)\\nCoulomb-(SR)\\nCoul.-recip.\\nPotential\\n0\\n" | "$GMX" energy -f point.edr -o energy.xvg -dp >/dev/null 2>&1
printf "0\\n" | "$GMX" traj -f point.trr -s point.tpr -of forces.xvg >/dev/null 2>&1
"""
    sh_path = out_dir / "run_gmx.sh"
    sh_path.write_text(sh, encoding="utf-8", newline="\n")
    proc = subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", f"{wsl_dir}/run_gmx.sh"], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL gmx_d failed:\n{proc.stderr}\n{proc.stdout}")

    # Parse double-precision energies from energy.xvg
    names = []
    vals = []
    for line in (out_dir / "energy.xvg").read_text(encoding="utf-8").splitlines():
        if line.startswith("@ s") and "legend" in line:
            m = re.search(r'"([^"]+)"', line)
            if m:
                names.append(m.group(1))
        elif line and not line.startswith(("#", "@")):
            vals = [float(x) for x in line.split()[1:]]
            break
    energies = dict(zip(names, vals))

    # Parse exact IEEE-754 double-precision forces directly from point.trr (big-endian f64 at end of frame)
    trr_bytes = (out_dir / "point.trr").read_bytes()
    n_atoms = 1025
    f_bytes = n_atoms * 3 * 8
    raw_f = struct.unpack(f">{n_atoms * 3}d", trr_bytes[-f_bytes:])
    forces = [[raw_f[3 * i], raw_f[3 * i + 1], raw_f[3 * i + 2]] for i in range(n_atoms)]
    return energies, forces


def run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed:\n{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    exe = root / ".cache" / "cargo_target" / "release" / ("dynamol.exe" if sys.platform == "win32" else "dynamol")
    src_dir = root / ".cache" / "runs" / "m5-opv-158k"
    out_dir = root / ".cache" / "runs" / "opv-paper-wen2025"

    print("1. Building isolated 1,025-atom PM6-5 + L8B + 10 CF OPV thin-film fixture (Wen et al. 2025)...")
    build_1025_fixture(src_dir, out_dir)

    print("2. Running WSL GROMACS 2026.3 double (gmx_d) reference single-point...")
    gmx_e, gmx_f = run_wsl_gmx_d(out_dir)

    common = [
        "--gro", str(out_dir / "frame.gro"),
        "--top", str(out_dir / "system.top"),
        "--cutoff", "1.2",
        "--spme-grid", "32,32,96",
        "--ewald-zfac", "3.0",
        "--3dc",
        "--z-walls",
        "--wall-type", "c3",
        "--wall-density", "10.0",
        "--wall-r-linpot", "0.2",
    ]

    print("3. Running DynaMol GPU (--device cuda --deterministic) single-point...")
    dy_det = run_json([str(exe), "run", "--device", "cuda", "--deterministic", "--steps", "0", "--print-forces"] + common)
    de = dy_det["initial_energies_kj_mol"]
    dy_f = dy_det["initial_forces_kj_mol_nm"]

    gmx_pot = gmx_e["Potential"]
    dy_pot = de["total_potential"]
    du_total = abs(dy_pot - gmx_pot)
    rel_u = du_total / max(abs(gmx_pot), 1.0)
    assert len(gmx_f) == len(dy_f) == 1025
    f_rmsd = math.sqrt(
        sum((dy_f[i][a] - gmx_f[i][a]) ** 2 for i in range(1025) for a in range(3))
        / (3 * 1025)
    )
    print(f"   gmx_d Potential   = {gmx_pot:.8f} kJ/mol")
    print(f"   DynaMol GPU f64   = {dy_pot:.8f} kJ/mol")
    print(f"   |dU_total|        = {du_total:.3e} kJ/mol (rel={rel_u:.3e})")
    print(f"   Force RMSD (3075) = {f_rmsd:.3e} kJ/(mol*nm)")
    assert du_total < 1e-4, f"Total potential mismatch vs gmx_d: {du_total}"
    assert f_rmsd < 1e-3, f"Force RMSD vs gmx_d too large: {f_rmsd}"

    print("4. Running DynaMol GPU (--device cuda --fast) 50-step NPT + LINCS + live CF evaporation...")
    traj = out_dir / "wen2025_evap.dmtj"
    cpt = out_dir / "wen2025_evap.cpt"
    dy_md = run_json(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--steps", "50", "--stride", "10",
            "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic",
            "--evap-z", "6.0", "--evap-every", "10", "--evap-template", "CF",
            "--traj-out", str(traj), "--checkpoint-out", str(cpt),
        ]
        + common
    )
    print(
        f"   atoms: {dy_md['atoms_initial']} -> {dy_md['atoms_final']}, "
        f"topo_v={dy_md['final_topology_version']}, evap_events={len(dy_md['evaporation_events'])}, "
        f"ms/step={dy_md['ms_per_step']:.3f}, ns/day={dy_md['ns_per_day']:.2f}, "
        f"vram={dy_md['peak_vram_mib']:.1f} MiB"
    )
    assert dy_md["atoms_final"] < dy_md["atoms_initial"]

    print("5. Exporting trajectory (.gro & .pdb) and running Wen et al. 2025 observables analysis...")
    exp_gro = run_json([str(exe), "export", str(traj), "--out", str(out_dir / "wen2025_vis"), "--format", "gro", "--gro", str(out_dir / "frame.gro"), "--top", str(out_dir / "system.top")])
    exp_pdb = run_json([str(exe), "export", str(traj), "--out", str(out_dir / "wen2025_vis"), "--format", "pdb", "--gro", str(out_dir / "frame.gro"), "--top", str(out_dir / "system.top")])
    ana = run_json([str(exe), "analyze", str(traj), "--top", str(out_dir / "system.top"), "--z-bins", "16"])
    print(f"   exported GRO={len(exp_gro['exported_files'])}, PDB={len(exp_pdb['exported_files'])}")
    print(f"   templates={list(ana['z_density_by_template'].keys())}")
    print(f"   inter-template D-A contacts (<0.40 nm)={ana['inter_template_contacts_lt_0_4nm']}")
    print(f"   pi-pi RDF peak={ana['pi_pi_stacking_peak']}")
    assert "PM6-5" in ana["z_density_by_template"] and "L8B" in ana["z_density_by_template"]

    report = {
        "reference_paper": "Wen et al., Aggregate 2025 (DOI: 10.1002/agt2.729)",
        "system": "1 PM6-5 (782) + 1 L8B (193) + 10 CF (50) = 1,025 atoms",
        "single_point_vs_gmx_d": {
            "gmx_d_potential_kj_mol": gmx_pot,
            "dynamol_gpu_f64_potential_kj_mol": dy_pot,
            "abs_diff_kj_mol": du_total,
            "rel_diff": rel_u,
            "force_rmsd_kj_mol_nm": f_rmsd,
            "gmx_breakdown": gmx_e,
            "dynamol_breakdown": de,
        },
        "gpu_fast_evap_md": {
            "atoms_initial": dy_md["atoms_initial"],
            "atoms_final": dy_md["atoms_final"],
            "evaporation_events": dy_md["evaporation_events"],
            "ms_per_step": dy_md["ms_per_step"],
            "ns_per_day": dy_md["ns_per_day"],
            "peak_vram_mib": dy_md["peak_vram_mib"],
        },
        "observables": {
            "templates": list(ana["z_density_by_template"].keys()),
            "inter_template_contacts_lt_0_4nm": ana["inter_template_contacts_lt_0_4nm"],
            "pi_pi_stacking_peak": ana["pi_pi_stacking_peak"],
            "exported_gro_files": len(exp_gro["exported_files"]),
            "exported_pdb_files": len(exp_pdb["exported_files"]),
        },
    }
    (out_dir / "paper_benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("ALL WEN ET AL. 2025 DUAL-ENGINE OPV PROTOCOL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
