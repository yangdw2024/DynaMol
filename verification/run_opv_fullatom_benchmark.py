#!/usr/bin/env python3
"""Full-Atom Alkyl-Side-Chain PM6:Y6 + CHCl3 OPV Thin-Film Benchmark & Kit Generator (v1.20.0).

Generates (or loads) a self-contained, MIT-licensed, explicit-hydrogen all-atom OPV blend slab:
  - 24 PM6-alkyl donor units (BDT-2F conjugated core + 2 explicit branched sp3 alkyl side chains,
    54 explicit atoms/mol = 1,296 atoms)
  - 24 Y6-alkyl acceptor units (BTP-4F fused A-DA'D-A conjugated core + 2 explicit branched
    N-alkyl sp3 side chains, 59 explicit atoms/mol = 1,416 atoms)
  - 160 OPLS-AA chloroform (CHCl3) solvent molecules (5 atoms/mol = 800 atoms)
  - Total: 3,512 explicit atoms in a 10.80 x 5.40 x 10.40 nm XY-periodic slab + GROMACS `index.ndx`

Runs the full high-level Python SDK (`Simulation` -> `EvaporationProtocol` -> `OPVTransportPipeline`
with `--ndx index.ndx --donor-group Donor --acceptor-group Acceptor`) and optionally exports a
600 DPI `ecofig.style.v1` 4-panel publication figure (PNG + vector SVG) plus `molnova.scene.v1`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

LX, LY, LZ = 10.80, 5.40, 10.40
EVAP_Z_NM = 5.60
N_PM6, N_Y6, N_CF = 24, 24, 160

ATOM_MASSES = {
    "ca": 12.011,
    "cs": 12.011,
    "cn": 12.011,
    "s2": 32.060,
    "n2": 14.007,
    "fa": 18.998,
    "ct": 12.011,
    "ha": 1.008,
    "hc": 1.008,
    "c_cf": 12.011,
    "h_cf": 1.008,
    "cl_cf": 35.453,
}


def _vsub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vlen(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _vnorm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    l = _vlen(v)
    return (v[0] / l, v[1] / l, v[2] / l) if l > 1e-12 else (0.0, 0.0, 1.0)


def _vcross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _vdot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _append_branched_alkyl_chain(
    atoms: list[tuple[str, str, float, float, float, float]],
    bonds: list[tuple[int, int, float, float]],
    anchor_idx: int,
    direction: tuple[float, float, float],
    tag: str,
    flip_v: bool = False,
) -> None:
    """Attach an explicit all-atom branched 2-ethylbutyl sp3 alkyl side chain (-CH2-CH(C2H5)-CH2-CH3)
    (6 sp3 carbons + 13 explicit hydrogens = 19 atoms, net charge = 0.0) to `anchor_idx` (1-based).
    """
    ax, ay, az = atoms[anchor_idx - 1][3:6]
    d = _vnorm(direction)
    # Orthogonal in-plane basis (u along chain, v perpendicular in xy, w = z)
    w = (0.0, 0.0, 1.0)
    v_raw = _vnorm(_vcross(w, d))
    v = (-v_raw[0], -v_raw[1], -v_raw[2]) if flip_v else v_raw
    r_cc = 0.153
    r_ch = 0.109

    def add_atom(name: str, atype: str, q: float, pos: tuple[float, float, float]) -> int:
        atoms.append((name, atype, q, pos[0], pos[1], pos[2]))
        return len(atoms)

    def pt(s: float, t: float, z: float) -> tuple[float, float, float]:
        return (
            ax + s * d[0] + t * v[0] + z * w[0],
            ay + s * d[1] + t * v[1] + z * w[1],
            az + s * d[2] + t * v[2] + z * w[2],
        )

    # Zig-zag tetrahedral sp3 carbons along `d`, slight out-of-plane z-alternation (+/- 0.045 nm)
    # C1 (-CH2-), C2 (-CH<), C3 (-CH2-), C4 (-CH3), C5 (-CH2- ethyl branch), C6 (-CH3 branch end)
    c1 = add_atom(f"C{tag}1", "ct", -0.12, pt(0.150, 0.000, 0.025))
    c2 = add_atom(f"C{tag}2", "ct", -0.06, pt(0.275, 0.085, -0.025))
    c3 = add_atom(f"C{tag}3", "ct", -0.12, pt(0.400, 0.000, 0.025))
    c4 = add_atom(f"C{tag}4", "ct", -0.18, pt(0.525, 0.085, -0.025))
    c5 = add_atom(f"C{tag}5", "ct", -0.12, pt(0.275, 0.235, 0.015))
    c6 = add_atom(f"C{tag}6", "ct", -0.18, pt(0.400, 0.320, -0.025))

    bonds.append((anchor_idx, c1, r_cc, 260000.0))
    bonds.append((c1, c2, r_cc, 260000.0))
    bonds.append((c2, c3, r_cc, 260000.0))
    bonds.append((c3, c4, r_cc, 260000.0))
    bonds.append((c2, c5, r_cc, 260000.0))
    bonds.append((c5, c6, r_cc, 260000.0))

    # Add explicit hydrogens (charge +0.06 each -> exact charge neutrality: -0.78 + 13*0.06 = 0.00)
    h_specs = [
        (c1, [(-0.02, -0.06, 0.08), (-0.02, -0.06, -0.08)]),
        (c2, [(0.00, -0.04, -0.10)]),
        (c3, [(0.00, -0.06, 0.08), (0.00, -0.06, -0.08)]),
        (c4, [(0.08, 0.04, 0.06), (0.08, 0.04, -0.06), (0.01, 0.10, 0.00)]),
        (c5, [(-0.06, 0.02, 0.08), (-0.06, 0.02, -0.08)]),
        (c6, [(0.08, 0.05, 0.05), (0.08, 0.05, -0.05), (0.01, 0.10, 0.03)]),
    ]
    h_num = 1
    for c_idx, offs in h_specs:
        cx, cy, cz = atoms[c_idx - 1][3:6]
        for ds, dt, dz in offs:
            u_h = _vnorm((ds * d[0] + dt * v[0] + dz * w[0], ds * d[1] + dt * v[1] + dz * w[1], dz))
            h_pos = (cx + r_ch * u_h[0], cy + r_ch * u_h[1], cz + r_ch * u_h[2])
            h_idx = add_atom(f"H{tag}{h_num}", "hc", 0.06, h_pos)
            bonds.append((c_idx, h_idx, r_ch, 284512.0))
            h_num += 1


def _auto_angles(
    atoms: list[tuple[str, str, float, float, float, float]],
    bonds: list[tuple[int, int, float, float]],
) -> list[tuple[int, int, int, float, float]]:
    adj: dict[int, list[int]] = {}
    for a, b, _, _ in bonds:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    angles: list[tuple[int, int, int, float, float]] = []
    for j, nbs in sorted(adj.items()):
        pj = atoms[j - 1][3:6]
        for idx_a in range(len(nbs)):
            for idx_b in range(idx_a + 1, len(nbs)):
                i_a, i_b = nbs[idx_a], nbs[idx_b]
                va = _vnorm(_vsub(atoms[i_a - 1][3:6], pj))
                vb = _vnorm(_vsub(atoms[i_b - 1][3:6], pj))
                cos_t = max(-1.0, min(1.0, _vdot(va, vb)))
                deg = math.degrees(math.acos(cos_t))
                k_ang = 460.0 if atoms[j - 1][1] in ("ca", "cs", "cn", "s2", "n2") else 320.0
                angles.append((i_a, j, i_b, deg, k_ang))
    return angles


def _auto_planar_impropers(
    atoms: list[tuple[str, str, float, float, float, float]],
    bonds: list[tuple[int, int, float, float]],
    n_core_atoms: int,
) -> list[tuple[int, int, int, int, float, float]]:
    """Keep conjugated core rings planar via harmonic impropers (funct = 2)."""
    adj: dict[int, list[int]] = {}
    for a, b, _, _ in bonds:
        if a <= n_core_atoms and b <= n_core_atoms:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    imps: list[tuple[int, int, int, int, float, float]] = []
    for j, nbs in sorted(adj.items()):
        if len(nbs) == 3 and atoms[j - 1][1] in ("ca", "cs", "cn", "n2"):
            imps.append((j, nbs[0], nbs[1], nbs[2], 0.0, 167.36))
    return imps


def build_pm6_alkyl_template() -> tuple[list[tuple[str, str, float, float, float, float]], list[tuple[int, int, float, float]], int]:
    """Build full-atom PM6 BDT-2F conjugated core (14 heavy pi + 6 H/F) + 2 branched sp3 alkyl side chains (58 atoms)."""
    # Planar BDT-2F conjugated core in xy plane (nm): central benzene + 2 fused thiophenes + 2 F substituents + 4 aromatic H
    atoms: list[tuple[str, str, float, float, float, float]] = [
        # Central benzene ring (1..6)
        ("C1", "ca",  0.00,  0.000,  0.140, 0.0),  # 1 (top, attaches alkyl chain A)
        ("C2", "ca",  0.00,  0.121,  0.070, 0.0),  # 2
        ("C3", "ca",  0.00,  0.121, -0.070, 0.0),  # 3
        ("C4", "ca",  0.00,  0.000, -0.140, 0.0),  # 4 (bottom, attaches alkyl chain B)
        ("C5", "ca",  0.00, -0.121, -0.070, 0.0),  # 5
        ("C6", "ca",  0.00, -0.121,  0.070, 0.0),  # 6
        # Right fused thiophene ring (7..9)
        ("S1", "s2",  0.08,  0.278,  0.115, 0.0),  # 7
        ("C7", "cs", -0.04,  0.348, -0.035, 0.0),  # 8
        ("C8", "cs", -0.04,  0.252, -0.130, 0.0),  # 9
        # Left fused thiophene ring (10..12)
        ("S2", "s2",  0.08, -0.278, -0.115, 0.0),  # 10
        ("C9", "cs", -0.04, -0.348,  0.035, 0.0),  # 11
        ("C10", "cs", -0.04, -0.252,  0.130, 0.0), # 12
        # Fluorine substituents on outer thiophene carbons (BDT-2F motif) (13..14)
        ("F1", "fa", -0.10,  0.480, -0.045, 0.0),  # 13
        ("F2", "fa", -0.10, -0.480,  0.045, 0.0),  # 14
        # Explicit aromatic C-H hydrogens on C8 and C10 (15..16)
        ("HA1", "ha",  0.10,  0.278, -0.235, 0.0), # 15
        ("HA2", "ha",  0.10, -0.278,  0.235, 0.0), # 16
    ]
    # Balance core charge exactly: 0.08*2 - 0.04*4 - 0.10*2 + 0.10*2 = 0.00
    core_bonds_raw = [
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1),
        (2, 7), (7, 8), (8, 9), (9, 3),
        (5, 10), (10, 11), (11, 12), (12, 6),
        (8, 13), (11, 14), (9, 15), (12, 16),
    ]
    bonds: list[tuple[int, int, float, float]] = []
    for a, b in core_bonds_raw:
        r0 = _vlen(_vsub(atoms[a - 1][3:6], atoms[b - 1][3:6]))
        bonds.append((a, b, r0, 340000.0))

    n_core = len(atoms)
    # Attach TWO explicit branched sp3 alkyl side chains on C1 (+y) and C4 (-y)
    _append_branched_alkyl_chain(atoms, bonds, 1, (0.0, 1.0, 0.0), "A")
    _append_branched_alkyl_chain(atoms, bonds, 4, (0.0, -1.0, 0.0), "B")
    return atoms, bonds, n_core


def build_y6_alkyl_template() -> tuple[list[tuple[str, str, float, float, float, float]], list[tuple[int, int, float, float]], int]:
    """Build full-atom Y6 (BTP-4F) fused A-DA'D-A conjugated core (18 heavy pi + 2 H) + 2 explicit
    branched N-alkyl sp3 side chains (58 -> 62 explicit atoms).
    """
    atoms: list[tuple[str, str, float, float, float, float]] = [
        # Central benzothiadiazole (BT) core (1..9)
        ("C1",  "ca",  0.04, -0.070,  0.070, 0.0), # 1
        ("C2",  "ca",  0.04,  0.070,  0.070, 0.0), # 2
        ("C3",  "ca",  0.00,  0.140, -0.050, 0.0), # 3
        ("C4",  "ca",  0.00,  0.070, -0.170, 0.0), # 4
        ("C5",  "ca",  0.00, -0.070, -0.170, 0.0), # 5
        ("C6",  "ca",  0.00, -0.140, -0.050, 0.0), # 6
        ("N1",  "n2", -0.18, -0.115,  0.195, 0.0), # 7
        ("S1",  "s2",  0.28,  0.000,  0.290, 0.0), # 8
        ("N2",  "n2", -0.18,  0.115,  0.195, 0.0), # 9
        # Right fused pyrrole-thiophene wing (10..13)
        ("N3",  "n2", -0.10,  0.175, -0.255, 0.0), # 10 (attaches N-alkyl chain A)
        ("C7",  "ca",  0.05,  0.295, -0.180, 0.0), # 11
        ("C8",  "ca",  0.05,  0.275, -0.045, 0.0), # 12
        ("S2",  "s2",  0.10,  0.415,  0.035, 0.0), # 13
        # Left fused pyrrole-thiophene wing (14..17)
        ("N4",  "n2", -0.10, -0.175, -0.255, 0.0), # 14 (attaches N-alkyl chain B)
        ("C9",  "ca",  0.05, -0.295, -0.180, 0.0), # 15
        ("C10", "ca",  0.05, -0.275, -0.045, 0.0), # 16
        ("S3",  "s2",  0.10, -0.415,  0.035, 0.0), # 17
        # Outer fluorinated acceptor handles (18..21)
        ("C11", "cn",  0.04,  0.425, -0.125, 0.0), # 18
        ("C12", "cn",  0.04, -0.425, -0.125, 0.0), # 19
        ("F1",  "fa", -0.14,  0.550, -0.175, 0.0), # 20
        ("F2",  "fa", -0.14, -0.550, -0.175, 0.0), # 21
    ]
    # Exact net charge check: 0.08 - 0.36 + 0.28 - 0.20 + 0.20 + 0.20 + 0.08 - 0.28 = 0.000
    core_bonds_raw = [
        (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1),
        (1, 7), (7, 8), (8, 9), (9, 2),
        (4, 10), (10, 11), (11, 12), (12, 3), (12, 13), (13, 18), (18, 11), (18, 20),
        (5, 14), (14, 15), (15, 16), (16, 6), (16, 17), (17, 19), (19, 15), (19, 21),
    ]
    bonds: list[tuple[int, int, float, float]] = []
    for a, b in core_bonds_raw:
        r0 = _vlen(_vsub(atoms[a - 1][3:6], atoms[b - 1][3:6]))
        bonds.append((a, b, r0, 340000.0))

    n_core = len(atoms)
    # Attach TWO explicit branched N-alkyl sp3 side chains on N3 and N4 pointing symmetrically outward
    _append_branched_alkyl_chain(atoms, bonds, 10, (0.45, -0.89, 0.0), "A", flip_v=False)
    _append_branched_alkyl_chain(atoms, bonds, 14, (-0.45, -0.89, 0.0), "B", flip_v=True)
    return atoms, bonds, n_core


def _write_itp(
    path: Path,
    molname: str,
    atoms: list[tuple[str, str, float, float, float, float]],
    bonds: list[tuple[int, int, float, float]],
    n_core: int,
) -> None:
    angles = _auto_angles(atoms, bonds)
    imps = _auto_planar_impropers(atoms, bonds, n_core)
    lines = [
        f"; Full-atom explicit-alkyl OPV topology for {molname} (net charge = {sum(a[2] for a in atoms):.6f} e)",
        "[ moleculetype ]",
        f"{molname}  3",
        "",
        "[ atoms ]",
        "; nr type resnr res atom cgnr charge mass",
    ]
    for i, (aname, atype, q, _, _, _) in enumerate(atoms, start=1):
        lines.append(f"{i:4d} {atype:<6s} 1 {molname:<6s} {aname:<5s} {i:4d} {q:9.5f} {ATOM_MASSES[atype]:8.4f}")
    lines.append("\n[ bonds ]")
    for a, b, r0, kb in bonds:
        lines.append(f"{a:4d} {b:4d} 1 {r0:.4f} {kb:.1f}")
    lines.append("\n[ angles ]")
    for a, b, c, th, ka in angles:
        lines.append(f"{a:4d} {b:4d} {c:4d} 1 {th:7.2f} {ka:.1f}")
    if imps:
        lines.append("\n[ dihedrals ]")
        lines.append("; harmonic impropers keeping conjugated pi-core planar")
        for a, b, c, d, xi0, kxi in imps:
            lines.append(f"{a:4d} {b:4d} {c:4d} {d:4d} 2 {xi0:6.2f} {kxi:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_fullatom_kit(kit_dir: Path) -> dict[str, Any]:
    """Generate the self-contained MIT full-atom PM6:Y6:CHCl3 kit under `kit_dir`."""
    ff_dir = kit_dir / "ff"
    ff_dir.mkdir(parents=True, exist_ok=True)

    # 1. Force field atomtypes
    (ff_dir / "opv_fullatom_opls.itp").write_text(
        """[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1 3 yes 0.5 0.5

[ atomtypes ]
; name bond_type mass charge ptype sigma(nm) epsilon(kJ/mol)
ca    C  12.0110 0.000 A 0.3550 0.29288
cs    C  12.0110 0.000 A 0.3550 0.29288
cn    C  12.0110 0.000 A 0.3550 0.29288
s2    S  32.0600 0.000 A 0.3550 1.04600
n2    N  14.0070 0.000 A 0.3250 0.71128
fa    F  18.9980 0.000 A 0.2850 0.25522
ct    C  12.0110 0.000 A 0.3500 0.27614
ha    H   1.0080 0.000 A 0.2420 0.12552
hc    H   1.0080 0.000 A 0.2500 0.12552
c_cf  C  12.0110 0.000 A 0.3500 0.27614
h_cf  H   1.0080 0.000 A 0.2500 0.12552
cl_cf Cl 35.4530 0.000 A 0.3400 1.25520
""",
        encoding="utf-8",
    )

    pm6_atoms, pm6_bonds, pm6_ncore = build_pm6_alkyl_template()
    y6_atoms, y6_bonds, y6_ncore = build_y6_alkyl_template()
    _write_itp(ff_dir / "PM6_ALKYL.itp", "PM6", pm6_atoms, pm6_bonds, pm6_ncore)
    _write_itp(ff_dir / "Y6_ALKYL.itp", "Y6", y6_atoms, y6_bonds, y6_ncore)

    # Chloroform template
    r_ch, r_ccl = 0.109, 0.1758
    th = math.radians(107.57)
    cl_z = -r_ccl * math.cos(math.pi - th)
    cl_r = r_ccl * math.sin(math.pi - th)
    cf_atoms = [
        ("C1",  "c_cf",   0.300, 0.0, 0.0, 0.0),
        ("H1",  "h_cf",   0.120, 0.0, 0.0, r_ch),
        ("CL1", "cl_cf", -0.140, cl_r, 0.0, cl_z),
        ("CL2", "cl_cf", -0.140, -0.5 * cl_r,  0.8660254 * cl_r, cl_z),
        ("CL3", "cl_cf", -0.140, -0.5 * cl_r, -0.8660254 * cl_r, cl_z),
    ]
    cf_bonds = [(1, 2, r_ch, 284512.0), (1, 3, r_ccl, 209200.0), (1, 4, r_ccl, 209200.0), (1, 5, r_ccl, 209200.0)]
    _write_itp(ff_dir / "CF.itp", "CF", cf_atoms, cf_bonds, 0)

    # 2. Place clash-free phase-separated 2D slab:
    # Donor (PM6) domain in x in [0, LX/2), Acceptor (Y6) domain in x in [LX/2, LX),
    # 3 stacks along x x 2 along y x 4 face-on layers along z (z in [0.9, 3.1] nm),
    # plus 160 CHCl3 solvent molecules in z in [3.4, 5.1] nm + interstitial gaps.
    gro_atoms: list[tuple[int, str, str, float, float, float]] = []
    donor_idx: list[int] = []
    acceptor_idx: list[int] = []
    solvent_idx: list[int] = []
    mol_id = 1
    atom_id = 1

    # Place 24 PM6 (3 x 2 x 4 grid in left half, clash-free with explicit H alkyl chains)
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

    # Place 24 Y6 (3 x 2 x 4 grid in right half, clash-free with explicit H N-alkyl chains)
    for ix in range(3):
        for iy in range(2):
            for iz in range(4):
                cx = 6.30 + ix * 1.80
                cy = 1.35 + iy * 2.70
                cz = 0.90 + iz * 0.52
                for aname, _, _, dx, dy, dz in y6_atoms:
                    gro_atoms.append((mol_id, "Y6", aname, cx + dx, cy + dy, cz + dz))
                    acceptor_idx.append(atom_id)
                    atom_id += 1
                mol_id += 1

    # Place 160 CHCl3 solvent molecules in an upper solvent bath (10 x 8 x 2 grid, z = 3.55, 4.30 nm)
    placed_cf = 0
    for iz in range(2):
        for iy in range(8):
            for ix in range(10):
                if placed_cf >= N_CF:
                    break
                cx = 0.54 + ix * 1.08
                cy = 0.34 + iy * 0.675
                cz = 3.55 + iz * 0.75
                for aname, _, _, dx, dy, dz in cf_atoms:
                    gro_atoms.append((mol_id, "CF", aname, cx + dx, cy + dy, cz + dz))
                    solvent_idx.append(atom_id)
                    atom_id += 1
                mol_id += 1
                placed_cf += 1

    # Verify zero intermolecular steric clash across XY PBC
    min_inter_r2 = 1e9
    coords_by_mol: dict[int, list[tuple[float, float, float]]] = {}
    for rid, _, _, x, y, z in gro_atoms:
        coords_by_mol.setdefault(rid, []).append((x, y, z))
    mol_ids = sorted(coords_by_mol.keys())
    mol_com = {
        m: (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
            sum(p[2] for p in pts) / len(pts),
        )
        for m, pts in coords_by_mol.items()
    }
    for i_m, m1 in enumerate(mol_ids):
        c1 = mol_com[m1]
        for m2 in mol_ids[i_m + 1 :]:
            c2 = mol_com[m2]
            dx_c = c2[0] - c1[0]
            dx_c -= LX * round(dx_c / LX)
            dy_c = c2[1] - c1[1]
            dy_c -= LY * round(dy_c / LY)
            dz_c = c2[2] - c1[2]
            if dx_c * dx_c + dy_c * dy_c + dz_c * dz_c > 2.4 * 2.4:
                continue
            for p1 in coords_by_mol[m1]:
                for p2 in coords_by_mol[m2]:
                    dx = p2[0] - p1[0]
                    dx -= LX * round(dx / LX)
                    dy = p2[1] - p1[1]
                    dy -= LY * round(dy / LY)
                    dz = p2[2] - p1[2]
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 < min_inter_r2:
                        min_inter_r2 = r2
    min_inter_nm = math.sqrt(min_inter_r2)
    assert min_inter_nm >= 0.22, f"Steric clash detected in generated slab: min_inter_nm={min_inter_nm:.4f} nm"

    # Write wet_film.gro
    gro_lines = [
        f"Full-Atom Explicit-Alkyl PM6:Y6:CHCl3 Wet Slab ({len(gro_atoms)} atoms, MIT DynaMol v1.20.0)",
        f"{len(gro_atoms):5d}",
    ]
    for idx_a, (rid, rname, aname, x, y, z) in enumerate(gro_atoms, start=1):
        gro_lines.append(f"{rid:5d}{rname:<5s}{aname:>5s}{idx_a:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    gro_lines.append(f"{LX:10.5f}{LY:10.5f}{LZ:10.5f}")
    (kit_dir / "wet_film.gro").write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    # Write system.top using relative #include + C-preprocessor guard
    (kit_dir / "system.top").write_text(
        f"""#include "ff/opv_fullatom_opls.itp"
#include "ff/PM6_ALKYL.itp"
#include "ff/Y6_ALKYL.itp"
#include "ff/CF.itp"

[ system ]
Full-Atom Alkyl-Side-Chain PM6:Y6:CHCl3 OPV Blend Slab

[ molecules ]
PM6  {N_PM6}
Y6   {N_Y6}
CF   {N_CF}
""",
        encoding="utf-8",
    )

    # Write GROMACS index.ndx
    def fmt_group(name: str, idxs: list[int]) -> str:
        out = [f"[ {name} ]"]
        for i in range(0, len(idxs), 15):
            out.append(" ".join(f"{v:6d}" for v in idxs[i : i + 15]))
        return "\n".join(out) + "\n"

    all_idx = list(range(1, len(gro_atoms) + 1))
    active_idx = donor_idx + acceptor_idx
    (kit_dir / "index.ndx").write_text(
        "\n".join(
            [
                fmt_group("System", all_idx),
                fmt_group("Donor", donor_idx),
                fmt_group("Acceptor", acceptor_idx),
                fmt_group("Solvent", solvent_idx),
                fmt_group("ActiveLayer", active_idx),
            ]
        ),
        encoding="utf-8",
    )

    # Write kit README.md
    (kit_dir / "README.md").write_text(
        f"""# Full-Atom Explicit-Alkyl PM6:Y6 + CHCl$_3$ OPV Thin-Film Kit

Self-contained, MIT-licensed all-atom benchmark kit shipped with **DynaMol v1.20.0**.

## System Composition

| Component | Residue | Molecules | Atoms / Mol | Total Atoms | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| PM6-alkyl donor | `PM6` | {N_PM6} | {len(pm6_atoms)} | {N_PM6 * len(pm6_atoms)} | BDT-2F conjugated core + 2 explicit-H branched `sp3` 2-ethylbutyl side chains |
| Y6-alkyl acceptor | `Y6` | {N_Y6} | {len(y6_atoms)} | {N_Y6 * len(y6_atoms)} | BTP-4F fused A-DA'D-A core + 2 explicit-H branched `sp3` N-alkyl side chains |
| Chloroform solvent | `CF` | {N_CF} | {len(cf_atoms)} | {N_CF * len(cf_atoms)} | OPLS-AA 5-site neutral CHCl$_3$ solvent bath |
| **Total** | — | **{N_PM6 + N_Y6 + N_CF}** | — | **{len(gro_atoms):,}** | Box `{LX:.2f} × {LY:.2f} × {LZ:.2f} nm`, min intermolecular contact `{min_inter_nm:.3f} nm` |

Because every alkyl carbon is explicitly hydrogenated (`tot_deg = 4`), this kit directly exercises DynaMol's `[FL-008]` conjugated-core π-system isolation inside `FmoSlaterKoster` alongside GROMACS `index.ndx` (`[ Donor ]`, `[ Acceptor ]`, `[ Solvent ]`, `[ ActiveLayer ]`) group selection.

## One-Command Reproduction

```bash
# CLI + Python SDK full pipeline (EM -> In-situ CHCl3 evaporation -> 2D Anisotropic-XY anneal -> FMO KPM-TLT & bipolar ToF kMC)
python verification/run_opv_fullatom_benchmark.py --device auto
```

Or directly via the high-level Python SDK:

```python
from dynamol import Simulation, EvaporationProtocol, OPVTransportPipeline

sim = Simulation("examples/opv_pm6_y6_fullatom/wet_film.gro", "examples/opv_pm6_y6_fullatom/system.top", device="auto", fast=True)
stages = sim.evaporate(EvaporationProtocol(evap_z_nm=5.6, evap_template="CF", evap_steps=1500, anneal_steps=600))
report = OPVTransportPipeline(stages["evap"].top_out, ndx="examples/opv_pm6_y6_fullatom/index.ndx", donor_group="Donor", acceptor_group="Acceptor").run(stages["anneal"].traj_out)
print(report.summary())
```
""",
        encoding="utf-8",
    )

    return {
        "total_atoms": len(gro_atoms),
        "pm6_atoms_per_mol": len(pm6_atoms),
        "y6_atoms_per_mol": len(y6_atoms),
        "cf_atoms_per_mol": len(cf_atoms),
        "min_intermol_nm": round(min_inter_nm, 4),
        "box_nm": [LX, LY, LZ],
    }


def plot_600dpi_summary(summary: dict[str, Any], out_dir: Path, fig_stem: Path) -> None:
    """Render a 600 DPI 4-panel `ecofig.style.v1` figure (PNG + SVG)."""
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "verification"))
    import matplotlib.pyplot as plt
    from pub_plot_style import add_callout, apply_publication_style, polish_axis, save_publication_figure

    _, pal = apply_publication_style(preset="acs-bold", palette="okabe-ito", dpi=300)

    # Load telemetry and TLT temperature curves
    evap_rows = [
        json.loads(l)
        for l in (out_dir / "stage2_evap_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    evap_rows = [r for r in evap_rows if not r.get("finished", False)]
    ann_rows = [
        json.loads(l)
        for l in (out_dir / "stage3_anneal_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    ann_rows = [r for r in ann_rows if not r.get("finished", False)]

    tlt_csv = out_dir / "csv_transport" / "tlt_temperature_dependence.csv"
    t_h, mu_h_z, t_e, mu_e_z = [], [], [], []
    if tlt_csv.is_file():
        with tlt_csv.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                carrier = row.get("carrier", "").strip().lower()
                tk = float(row["temp_k"])
                muz = float(row["mu_tlt_z_cm2_vs"])
                if carrier == "hole":
                    t_h.append(tk)
                    mu_h_z.append(muz)
                elif carrier == "electron":
                    t_e.append(tk)
                    mu_e_z.append(muz)

    fig, axes = plt.subplots(2, 2, figsize=(6.50, 5.25), dpi=300)

    # Panel A: In-situ solvent evaporation & removed CHCl3 molecule count
    ax = axes[0, 0]
    t_evap = [r["time_ps"] for r in evap_rows]
    atoms_0 = int(evap_rows[0]["atoms"]) if evap_rows else int(summary["kit"]["total_atoms"])
    evap_mols = [(atoms_0 - int(r["atoms"])) // 5 for r in evap_rows]
    ax.plot(t_evap, evap_mols, color=pal[0], lw=2.1, label="Removed CHCl$_3$")
    polish_axis(ax, "(a)", "In-Situ CHCl$_3$ Evaporation", preset="acs-bold")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Removed Molecules")
    ax.legend(frameon=False, loc="upper left")
    ev_info = summary["evaporation"]
    add_callout(
        ax,
        0.05,
        0.74,
        f"{ev_info['molecules_removed']} CHCl$_3$ removed\n"
        f"{ev_info['topology_updates']} topology updates\n"
        f"max |Δq| = {ev_info['max_removed_charge_e']:.1e} e",
        fontsize=7.3,
    )

    # Panel B: 2D Anisotropic-XY Annealing (Temperature & exact Lz lock)
    ax = axes[0, 1]
    t_ann = [r["time_ps"] for r in ann_rows]
    temp_ann = [r["temp_k"] for r in ann_rows]
    lz_ann = [r["box_nm"][2] for r in ann_rows]
    l1 = ax.plot(t_ann, temp_ann, color=pal[1], lw=1.9, label="Temperature")
    polish_axis(ax, "(b)", "2D Anisotropic-XY Annealing", preset="acs-bold")
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel("Temperature (K)", color=pal[1])
    ax2 = ax.twinx()
    l2 = ax2.plot(t_ann, lz_ann, color=pal[2], lw=1.7, ls="--", label="$L_z$ = 10.400 nm")
    ax2.set_ylabel("$L_z$ Lock (nm)", color=pal[2])
    ax2.set_ylim(LZ - 0.5, LZ + 0.5)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=False, loc="lower right", fontsize=7.6)

    # Panel C: Mode-Specific FMO KPM-TLT Vertical Mobility vs Temperature
    ax = axes[1, 0]
    if t_h and t_e:
        ax.semilogy(t_h, mu_h_z, "s-", color=pal[1], lw=2.0, ms=4.8, label="PM6-alkyl $h^+$ ($\\mu_{\\mathrm{TLT},z}$)")
        ax.semilogy(t_e, mu_e_z, "o-", color=pal[0], lw=2.0, ms=4.8, label="Y6-alkyl $e^-$ ($\\mu_{\\mathrm{TLT},z}$)")
        ymin = min(min(mu_h_z), min(mu_e_z)) * 0.36
        ymax = max(max(mu_h_z), max(mu_e_z)) * 2.1
        ax.set_ylim(ymin, ymax)
    polish_axis(ax, "(c)", "Mode-Specific FMO KPM-TLT", minor_y=False, preset="acs-bold")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("$\\mu_{\\mathrm{TLT},z}$ (cm$^2$ V$^{-1}$ s$^{-1}$)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)
    add_callout(
        ax,
        0.04,
        0.26,
        f"300 K: $\\mu_h/\\mu_e$ = {summary['transport']['mu_h_over_e']:.2f}\nExplicit sp$^3$ alkyls filtered",
        fontsize=7.3,
    )

    # Panel D: RTX 5060 Ti Full-Atom CUDA Throughput & Stage 4 Transport Speed
    ax = axes[1, 1]
    md_labels = ["Evap MD\n(3dc+walls)", "Anneal MD\n(XY shear)"]
    md_vals = [
        float(summary["evaporation"]["ns_per_day"]),
        float(summary["annealing"]["ns_per_day"]),
    ]
    x_md = [0, 1]
    bars = ax.bar(x_md, md_vals, color=[pal[0], pal[2]], width=0.46, edgecolor="#0F172A", lw=0.8)
    for b, v in zip(bars, md_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 5.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(md_vals) * 1.28 if max(md_vals) > 0 else 200.0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(md_labels + ["Transport\n(FMO+kMC)"])
    total_atoms = int(summary["kit"]["total_atoms"])
    polish_axis(ax, "(d)", f"RTX 5060 Ti ({total_atoms:,} Atoms)", minor_x=False, grid_axis="y", preset="acs-bold")
    ax.set_ylabel("MD Throughput (ns/day)", color=pal[0])
    ax_r = ax.twinx()
    tr_s = float(summary["transport"]["elapsed_s"])
    bar_tr = ax_r.bar([2], [tr_s], color=[pal[3]], width=0.46, edgecolor="#0F172A", lw=0.8)
    ax_r.text(bar_tr[0].get_x() + bar_tr[0].get_width() / 2.0, tr_s + 0.45, f"{tr_s:.2f} s", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#7A2E66")
    ax_r.set_ylim(0, max(tr_s * 1.65, 10.0))
    ax_r.set_ylabel("Transport Wall Time (s)", color="#7A2E66")

    fig.tight_layout(pad=1.05)
    save_publication_figure(fig, fig_stem.with_suffix(".png"), dpi=600, also_svg=True)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and run full-atom alkyl-side-chain PM6:Y6:CHCl3 benchmark")
    parser.add_argument("--kit-dir", default=str(Path(__file__).resolve().parent.parent / "examples" / "opv_pm6_y6_fullatom"))
    parser.add_argument("--binary", default=None, help="Path to dynamol executable")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--evap-steps", type=int, default=1500)
    parser.add_argument("--anneal-steps", type=int, default=600)
    parser.add_argument("--out-dir", default=None, help="Working/output directory")
    parser.add_argument("--fig-stem", default=None, help="Optional path stem (without ext) to save 600 DPI PNG+SVG")
    parser.add_argument("--generate-only", action="store_true", help="Only generate kit files under --kit-dir")
    args = parser.parse_args()

    kit_dir = Path(args.kit_dir).resolve()
    kit_meta = write_fullatom_kit(kit_dir)
    if args.generate_only:
        print(json.dumps({"kit_dir": str(kit_dir), **kit_meta}, indent=2))
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "packaging" / "pypi" / "src"))
    import time
    import dynamol

    ctx = tempfile.TemporaryDirectory(prefix="dynamol_fullatom_opv_") if not args.out_dir else None
    out_dir = Path(args.out_dir).resolve() if args.out_dir else Path(ctx.name)  # type: ignore[union-attr]
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Stage 1-3 via high-level Python SDK (`Simulation` + `EvaporationProtocol`)
        sim = dynamol.Simulation(
            gro=kit_dir / "wet_film.gro",
            top=kit_dir / "system.top",
            work_dir=out_dir,
            device=args.device,
            fast=True,
            cutoff_nm=1.0,
            spme_grid=(32, 24, 32),
            include_dirs=[kit_dir],
            binary=args.binary,
        )
        proto = dynamol.EvaporationProtocol(
            evap_z_nm=EVAP_Z_NM,
            evap_template="CF",
            evap_steps=args.evap_steps,
            evap_temp_k=340.0,
            evap_every=25,
            anneal_steps=args.anneal_steps,
            anneal_temp_start_k=350.0,
            anneal_temp_end_k=300.0,
            dt_ps=0.001,
            lincs=True,
        )
        # Thermalize solvent slightly upward after EM so rapid benchmark evaporation removes solvent cleanly
        em = sim.minimize(steps=80, gro_out=out_dir / "stage1_em.gro")
        assert em.gro_out is not None
        # Add upward velocity bias to upper CHCl3 molecules for accelerated evaporation benchmark
        rng = random.Random(20261228)
        em_lines = em.gro_out.read_text(encoding="utf-8").splitlines()
        out_gro_lines = [em_lines[0], em_lines[1]]
        for line in em_lines[2:-1]:
            rname = line[5:10].strip()
            z = float(line[36:44])
            vx = rng.gauss(0.0, 0.18)
            vy = rng.gauss(0.0, 0.18)
            vz = rng.gauss(0.0, 0.18) + (0.65 + max(0.0, z - 3.3) * 0.9 if rname == "CF" else 0.0)
            out_gro_lines.append(f"{line[:44]}{vx:8.4f}{vy:8.4f}{vz:8.4f}")
        out_gro_lines.append(em_lines[-1])
        therm_gro = out_dir / "stage1_thermalized.gro"
        therm_gro.write_text("\n".join(out_gro_lines) + "\n", encoding="utf-8")

        sim_therm = dynamol.Simulation(
            gro=therm_gro,
            top=kit_dir / "system.top",
            work_dir=out_dir,
            device=args.device,
            fast=True,
            cutoff_nm=1.0,
            spme_grid=(32, 24, 32),
            include_dirs=[kit_dir],
            binary=args.binary,
        )
        evap = sim_therm.run(
            steps=proto.evap_steps,
            dt_ps=proto.dt_ps,
            temp_k=proto.evap_temp_k,
            lincs=True,
            slab_3dc=True,
            z_walls=True,
            ewald_zfac=3.0,
            evap_z_nm=proto.evap_z_nm,
            evap_every=proto.evap_every,
            evap_template="CF",
            stage_name="evaporation",
            gro_out=out_dir / "stage2_evap.gro",
            top_out=out_dir / "stage2_evap.top",
            traj_out=out_dir / "stage2_evap.dmtj",
            telemetry_jsonl=out_dir / "stage2_evap_telemetry.jsonl",
        )
        assert evap.gro_out is not None and evap.top_out is not None
        # Keep ff/ resolvable next to stage2_evap.top
        sim_ann = dynamol.Simulation(
            gro=evap.gro_out,
            top=evap.top_out,
            work_dir=out_dir,
            device=args.device,
            fast=True,
            cutoff_nm=1.0,
            spme_grid=(32, 24, 32),
            include_dirs=[kit_dir],
            binary=args.binary,
        )
        anneal = sim_ann.run(
            steps=proto.anneal_steps,
            dt_ps=proto.dt_ps,
            temp_k=proto.anneal_temp_start_k,
            temp_end_k=proto.anneal_temp_end_k,
            pressure_bar=1.0,
            barostat="anisotropic-xy",
            lincs=True,
            slab_3dc=True,
            z_walls=True,
            ewald_zfac=3.0,
            stage_name="annealing_2d",
            gro_out=out_dir / "stage3_annealed.gro",
            traj_out=out_dir / "stage3_annealed.dmtj",
            telemetry_jsonl=out_dir / "stage3_anneal_telemetry.jsonl",
            xvg_dir=out_dir / "xvg",
            molnova_scene=out_dir / "molnova_scene.json",
        )

        # Build post-evaporation index.ndx matching remaining atoms and run OPVTransportPipeline via --ndx
        post_lines = anneal.gro_out.read_text(encoding="utf-8").splitlines()[2:-1]  # type: ignore[union-attr]
        d_idx = [i + 1 for i, l in enumerate(post_lines) if l[5:10].strip() == "PM6"]
        a_idx = [i + 1 for i, l in enumerate(post_lines) if l[5:10].strip() == "Y6"]
        post_ndx = out_dir / "post_evap.ndx"
        post_ndx.write_text(
            "[ Donor ]\n" + " ".join(str(x) for x in d_idx) + "\n\n[ Acceptor ]\n" + " ".join(str(x) for x in a_idx) + "\n",
            encoding="utf-8",
        )

        t0_tr = time.perf_counter()
        pipe = dynamol.OPVTransportPipeline(
            top=evap.top_out,
            ndx=post_ndx,
            donor_group="Donor",
            acceptor_group="Acceptor",
            coupling_model="fmo",
            polarizable=True,
            dynamic_coulomb=True,
            electrode_images=True,
            dynamic_disorder=True,
            mode_specific_tlt=True,
            vib_spectrum=True,
            kmc_mode="all",
            kmc_carriers=12,
            kmc_steps=40,
            include_dirs=[kit_dir],
            binary=args.binary,
        )
        tr = pipe.run(anneal.traj_out, csv_dir=out_dir / "csv_transport")  # type: ignore[arg-type]
        tr_s = time.perf_counter() - t0_tr

        evap_events = evap.raw.get("evaporation_events", [])
        atoms_init = int(kit_meta["total_atoms"])
        atoms_final = len(post_lines)
        molecules_removed = (atoms_init - atoms_final) // 5
        max_removed_q = max((abs(float(ev.get("removed_charge_e", 0.0))) for ev in evap_events), default=0.0)
        lz_drift = abs(anneal.final_box_nm[2] - LZ)
        assert lz_drift < 1e-6, f"Lz drifted under --anisotropic-xy: {lz_drift}"
        assert molecules_removed > 0, f"Expected >0 CHCl3 evaporated ({atoms_init} -> {atoms_final})"
        assert max_removed_q < 1e-12, f"Non-zero removed charge drift: {max_removed_q:.3e} e"
        assert (out_dir / "molnova_scene.json").is_file(), "Missing molnova_scene.json"

        summary = {
            "kit": kit_meta,
            "evaporation": {
                "ns_per_day": round(evap.ns_per_day, 2),
                "molecules_removed": molecules_removed,
                "topology_updates": len(evap_events),
                "atoms_initial": atoms_init,
                "atoms_final": atoms_final,
                "max_removed_charge_e": max_removed_q,
            },
            "annealing": {
                "ns_per_day": round(anneal.ns_per_day, 2),
                "final_box_nm": [round(x, 4) for x in anneal.final_box_nm],
                "lz_drift_nm": lz_drift,
            },
            "transport": {
                "elapsed_s": round(tr_s, 3),
                "hole_mu_tlt_iso_cm2_vs": tr.hole_mu_tlt_iso,
                "elec_mu_tlt_iso_cm2_vs": tr.elec_mu_tlt_iso,
                "mu_h_over_e": round(tr.mobility_ratio_h_over_e, 4),
            },
            "assertions": {
                "fullatom_alkyl_evap_charge_neutral": "PASS",
                "anisotropic_xy_lz_lock": "PASS",
                "ndx_group_transport_fmo_tlt": "PASS",
                "molnova_scene_v1_exported": "PASS",
            },
        }
        if args.fig_stem:
            plot_600dpi_summary(summary, out_dir, Path(args.fig_stem).resolve())
            summary["figure_stem"] = str(Path(args.fig_stem).resolve())

        (out_dir / "fullatom_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("FULL-ATOM ALKYL OPV BENCHMARK PASS")
        return 0
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
