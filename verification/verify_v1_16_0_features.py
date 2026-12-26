#!/usr/bin/env python3
"""Comprehensive end-to-end verification and 300-DPI benchmark suite for DynaMol v1.16.0.

Covers:
  0. P0 CI dynamic version check & Python package export completeness.
  1. PME-ML/MM zero-double-counting charge guardrail (--mlmm-zero-subset-charges,
     --mlmm-strict-charges) & bidirectional polarizable moving-system NVE 2nd-order
     convergence + exact momentum conservation (|dP| < 1e-10 amu*nm/ps).
  2. GPU Polystate REST2/HREX (--fast --exchange-every 20) CUDA Graph residency
     (bounded captures, zero swap re-capture overhead) & In-Process ONNX C-ABI vs
     Python SHM v3 speedup on a 4,002-atom water box ML/MM + graceful SHM fallback.
  3. OPV KPM-TLT optical/AC conductivity sigma(omega), multi-temperature mu_TLT(T),
     and Onsager-Braun closed-loop device trend validation on M_c >= 2500 blends.

Generates 300-DPI 4-panel summary figure:
  docs/images/v1_16_0_pme_guard_polystate_opv.png
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYPI_SRC = ROOT / "packaging" / "pypi" / "src"
if str(PYPI_SRC) not in sys.path:
    sys.path.insert(0, str(PYPI_SRC))

import dynamol  # noqa: E402
from dynamol.mlmm import (  # noqa: E402
    EXTERNAL_FORCE_SHM_ABI_V3,
    MLMMForceServer,
    OnnxMLIPAdapter,
    PmeElectrostaticWrapper,
    detect_ort_capi_library,
    resolve_onnx_mlmm_backend,
    shm_layout_offsets_v3,
)
from dynamol.sdk import DynaMolEngine, ExternalForceSpec  # noqa: E402


def find_dynamol_bin() -> Path:
    candidates = []
    if env_dir := os.environ.get("CARGO_TARGET_DIR"):
        t = Path(env_dir)
        candidates.extend([t / "release" / "dynamol.exe", t / "release" / "dynamol"])
    candidates.extend(
        [
            ROOT / ".cache" / "cargo_target" / "release" / "dynamol.exe",
            ROOT / ".cache" / "cargo_target" / "release" / "dynamol",
            ROOT / "target" / "release" / "dynamol.exe",
            ROOT / "target" / "release" / "dynamol",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError("dynamol release binary not found; build with cargo build --release --features cuda")


# ---------------------------------------------------------------------------
# Zero-dependency minimal ONNX Protobuf builder (opset 11 flexible 3-site water)
# ---------------------------------------------------------------------------

def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_bytes(fn: int, data: bytes) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data


def _pb_str(fn: int, s: str) -> bytes:
    return _pb_bytes(fn, s.encode("utf-8"))


def _pb_int(fn: int, v: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(v & 0xFFFF_FFFF_FFFF_FFFF)


def _pb_tensor(name: str, arr: np.ndarray) -> bytes:
    b = bytearray()
    for d in arr.shape:
        b += _pb_int(1, int(d))
    if arr.dtype == np.float32:
        dt = 1
    elif arr.dtype == np.float64:
        dt = 11
    elif arr.dtype == np.int64:
        dt = 7
    else:
        raise ValueError(f"unsupported dtype {arr.dtype}")
    b += _pb_int(2, dt)
    b += _pb_str(8, name)
    b += _pb_bytes(9, arr.tobytes())
    return bytes(b)


def _pb_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    shape_b = bytearray()
    for d in dims:
        dim_b = _pb_int(1, d) if isinstance(d, int) else _pb_str(2, str(d))
        shape_b += _pb_bytes(1, dim_b)
    tt = _pb_int(1, elem_type) + _pb_bytes(2, bytes(shape_b))
    return _pb_str(1, name) + _pb_bytes(2, _pb_bytes(1, tt))


def _pb_node(op_type: str, inputs: list[str], outputs: list[str], attrs: list[bytes] = ()) -> bytes:
    b = bytearray()
    for inp in inputs:
        b += _pb_str(1, inp)
    for out in outputs:
        b += _pb_str(2, out)
    b += _pb_str(4, op_type)
    for a in attrs:
        b += _pb_bytes(5, a)
    return bytes(b)


def _pb_attr_int(name: str, val: int) -> bytes:
    return _pb_str(1, name) + _pb_int(20, 2) + _pb_int(3, val)


def _pb_attr_ints(name: str, vals: list[int]) -> bytes:
    b = _pb_str(1, name) + _pb_int(20, 7)
    for v in vals:
        b += _pb_int(8, v)
    return bytes(b)


def write_flexible_water_onnx(path: Path, k_bond: float = 25000.0) -> None:
    """Write a translationally & rotationally invariant flexible-water ONNX MLIP (pos -> energy, forces)."""
    # Pairs: (0->1), (0->2), (1->2) -> r0 = [0.10, 0.10, 0.163298] nm (SPC/E equilibrium)
    idx_hi = np.array([1, 2, 2], dtype=np.int64)
    idx_lo = np.array([0, 0, 1], dtype=np.int64)
    r0_arr = np.array([0.10, 0.10, 0.16329808], dtype=np.float32)
    k_arr = np.array([k_bond], dtype=np.float32)
    half_k = np.array([0.5 * k_bond], dtype=np.float32)
    # F_atom[0] = +f01 + f02, F_atom[1] = -f01 + f12, F_atom[2] = -f02 - f12
    # where f_ab = k * (r - r0) * (r_b - r_a) / r
    m_inc = np.array([[1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, -1.0]], dtype=np.float32)

    nodes = [
        _pb_node("Gather", ["pos", "c_hi"], ["p_hi"], [_pb_attr_int("axis", 0)]),
        _pb_node("Gather", ["pos", "c_lo"], ["p_lo"], [_pb_attr_int("axis", 0)]),
        _pb_node("Sub", ["p_hi", "p_lo"], ["dvec"]),  # [3, 3]
        _pb_node("Mul", ["dvec", "dvec"], ["dvec2"]),
        _pb_node("ReduceSum", ["dvec2"], ["r2"], [_pb_attr_ints("axes", [1]), _pb_attr_int("keepdims", 0)]),
        _pb_node("Sqrt", ["r2"], ["r"]),
        _pb_node("Sub", ["r", "c_r0"], ["dr"]),
        _pb_node("Mul", ["dr", "dr"], ["dr2"]),
        _pb_node("ReduceSum", ["dr2"], ["dr2_sum"], [_pb_attr_int("keepdims", 0)]),
        _pb_node("Mul", ["dr2_sum", "c_half_k"], ["energy"]),
        _pb_node("Div", ["dr", "r"], ["dr_over_r"]),
        _pb_node("Mul", ["dr_over_r", "c_k"], ["fmag_vec"]),
        _pb_node("Unsqueeze", ["fmag_vec"], ["fmag_col"], [_pb_attr_ints("axes", [1])]),
        _pb_node("Mul", ["fmag_col", "dvec"], ["f_pairs"]),  # [3, 3]
        _pb_node("MatMul", ["c_inc", "f_pairs"], ["forces"]),  # [3, 3]
    ]
    inits = [
        _pb_tensor("c_hi", idx_hi),
        _pb_tensor("c_lo", idx_lo),
        _pb_tensor("c_r0", r0_arr),
        _pb_tensor("c_k", k_arr),
        _pb_tensor("c_half_k", half_k),
        _pb_tensor("c_inc", m_inc),
    ]
    graph = bytearray()
    for nd in nodes:
        graph += _pb_bytes(1, nd)
    graph += _pb_str(2, "dynamol_flex_water_mlip")
    for ini in inits:
        graph += _pb_bytes(5, ini)
    graph += _pb_bytes(11, _pb_value_info("pos", 1, [3, 3]))
    graph += _pb_bytes(12, _pb_value_info("energy", 1, [1]))
    graph += _pb_bytes(12, _pb_value_info("forces", 1, [3, 3]))
    opset = _pb_str(1, "") + _pb_int(2, 11)
    model = _pb_int(1, 7) + _pb_bytes(8, opset) + _pb_bytes(7, bytes(graph))
    path.write_bytes(bytes(model))


# ---------------------------------------------------------------------------
# Topology & coordinate generators
# ---------------------------------------------------------------------------

def write_water_box_gro_top(
    work_dir: Path,
    n_waters: int,
    *,
    flexible_first_mol: bool = True,
    box_nm: float | None = None,
    seed: int = 2026,
) -> tuple[Path, Path]:
    """Create a realistic SPC/E water box `.gro` + `.top` with zero overlapping pairs."""
    rng = np.random.default_rng(seed)
    n_side = math.ceil(n_waters ** (1.0 / 3.0))
    spacing = 0.32
    L = float(box_nm) if box_nm is not None else max(2.0, n_side * spacing + 0.15)
    dx = L / n_side

    atoms = []
    idx = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                if len(atoms) // 3 >= n_waters:
                    break
                mol_id = len(atoms) // 3 + 1
                ox = (ix + 0.5) * dx + float(rng.uniform(-0.015, 0.015))
                oy = (iy + 0.5) * dx + float(rng.uniform(-0.015, 0.015))
                oz = (iz + 0.5) * dx + float(rng.uniform(-0.015, 0.015))
                h1 = (ox + 0.10, oy, oz)
                ang = math.radians(109.47)
                h2 = (ox + 0.10 * math.cos(ang), oy + 0.10 * math.sin(ang), oz)
                # Give slightly perturbed geometry to first molecule so ONNX/ML forces are active
                if mol_id == 1:
                    h1 = (ox + 0.103, oy + 0.002, oz)
                v_o = rng.normal(0.0, 0.12, size=3)
                v_h = rng.normal(0.0, 0.35, size=3)
                atoms.append((mol_id, "SOL", "OW", idx + 1, (ox, oy, oz), v_o))
                atoms.append((mol_id, "SOL", "HW1", idx + 2, h1, v_h))
                atoms.append((mol_id, "SOL", "HW2", idx + 3, h2, v_h))
                idx += 3

    # Enforce zero net linear momentum on initial velocities
    masses = np.array([15.9994 if a[2] == "OW" else 1.008 for a in atoms])
    vels = np.array([a[5] for a in atoms])
    p_tot = (masses[:, None] * vels).sum(axis=0)
    vels -= p_tot / masses.sum()

    gro_path = work_dir / f"water_{n_waters}.gro"
    lines = [f"SPC/E water box N={n_waters}", f"{len(atoms):5d}"]
    for k, (resnr, resname, aname, aidx, pos, _) in enumerate(atoms):
        vx, vy, vz = vels[k]
        lines.append(
            f"{resnr % 100000:5d}{resname:<5s}{aname:>5s}{aidx % 100000:5d}"
            f"{pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}{vx:8.4f}{vy:8.4f}{vz:8.4f}"
        )
    lines.append(f"{L:10.5f}{L:10.5f}{L:10.5f}")
    gro_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Separate ML subset first molecule (SOL_QM) from bulk SOL so MM classical bonded/LJ
    # terms can remain distinct while holding nonzero classical charges for guardrail tests!
    top_path = work_dir / f"water_{n_waters}.top"
    sol_qm_bonds = """[ bonds ]
; No classical bonds on QM/ML water when driven by ONNX, or light bond
1 2 1 0.1000 345000.0
1 3 1 0.1000 345000.0
[ angles ]
2 1 3 1 109.47 383.0
""" if flexible_first_mol else ""

    qm_mols = 1 if flexible_first_mol else 0
    mm_mols = n_waters - qm_mols
    top_txt = f"""[ defaults ]
1 2 yes 1.0 1.0

[ atomtypes ]
OW   15.9994  0.0000  A  0.316557  0.650194
HW    1.0080  0.0000  A  0.000000  0.000000

[ moleculetype ]
SOL_QM 2

[ atoms ]
1 OW 1 SOL OW 1 -0.8476 15.9994
2 HW 1 SOL HW1 2  0.4238  1.0080
3 HW 1 SOL HW2 3  0.4238  1.0080
{sol_qm_bonds}

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW 1 -0.8476 15.9994
2 HW 1 SOL HW1 2  0.4238  1.0080
3 HW 1 SOL HW2 3  0.4238  1.0080

[ bonds ]
1 2 1 0.1000 345000.0
1 3 1 0.1000 345000.0

[ angles ]
2 1 3 1 109.47 383.0

[ system ]
SPC/E Water Box

[ molecules ]
"""
    if qm_mols > 0:
        top_txt += f"SOL_QM {qm_mols}\n"
    top_txt += f"SOL {mm_mols}\n"
    top_path.write_text(top_txt, encoding="utf-8")
    return gro_path, top_path


def write_large_opv_blend(
    work_dir: Path,
    name: str,
    *,
    ordered: bool,
    n_donor: int = 2600,
    n_acceptor: int = 2600,
) -> tuple[Path, Path, float]:
    """Generate a M_c >= 2500 periodic OPV BHJ blend film (each molecule represented by a
    pi-conjugated trimer ring so COM, pi-plane normal, and long axis are well defined)."""
    rng = np.random.default_rng(101 if ordered else 202)
    n_tot = n_donor + n_acceptor
    lx, ly, lz = 14.0, 8.4, 12.0

    atoms = []
    res_nr = 0
    a_nr = 0

    def add_mol(resname: str, cx: float, cy: float, cz: float, nx_v, ny_v, nz_v, ax_v, ay_v, az_v):
        nonlocal res_nr, a_nr
        res_nr += 1
        # Cross product b = n x a
        bx_v = ny_v * az_v - nz_v * ay_v
        by_v = nz_v * ax_v - nx_v * az_v
        bz_v = nx_v * ay_v - ny_v * ax_v
        # Center the identical 0.2800 / 0.2608 / 0.2608 trimer on (cx, cy, cz)
        # so max radius from COM is ~0.158 nm instead of 0.28 nm.
        pts = [
            (cx - 0.14 * ax_v - (0.22 / 3.0) * bx_v,
             cy - 0.14 * ay_v - (0.22 / 3.0) * by_v,
             cz - 0.14 * az_v - (0.22 / 3.0) * bz_v),
            (cx + 0.14 * ax_v - (0.22 / 3.0) * bx_v,
             cy + 0.14 * ay_v - (0.22 / 3.0) * by_v,
             cz + 0.14 * az_v - (0.22 / 3.0) * bz_v),
            (cx + (0.44 / 3.0) * bx_v,
             cy + (0.44 / 3.0) * by_v,
             cz + (0.44 / 3.0) * bz_v),
        ]
        anames = ["C1", "C2", "C3"]
        for k, (px, py, pz) in enumerate(pts):
            a_nr += 1
            atoms.append((res_nr, resname, anames[k], a_nr, px % lx, py % ly, pz % lz))

    if ordered:
        # Clean lamellar phases: two pure 3D pi-stacked sub-domains with M_c = 2662 >= 2500
        n_x, n_y, n_z = 11, 11, 22  # 2662 molecules per component
        for species, x_base in (("PM6_D", 0.5), ("Y6_A", 7.25)):
            for ix in range(n_x):
                x0 = x_base + ix * 0.62
                for iy in range(n_y):
                    y0 = 1.0 + iy * 0.62
                    for iz in range(n_z):
                        z0 = 0.25 + iz * (lz / n_z)
                        tilt = rng.normal(0.0, 0.06, size=3)
                        nvec = np.array([tilt[0], tilt[1], 1.0])
                        nvec /= np.linalg.norm(nvec)
                        avec = np.array([1.0, 0.0, -tilt[0]])
                        avec /= np.linalg.norm(avec)
                        add_mol(
                            species,
                            x0 + float(rng.uniform(-0.02, 0.02)),
                            y0 + float(rng.uniform(-0.02, 0.02)),
                            z0 + float(rng.uniform(-0.015, 0.015)),
                            *nvec,
                            *avec,
                        )
        n_actual_d = n_x * n_y * n_z
        n_actual_a = n_x * n_y * n_z
    else:
        # Disordered intermixed BHJ on a shuffled 3D coarse grid (>= 0.60 nm COM spacing -> zero atomic overlaps)
        # with random orientations, lower domain purity (~0.50) & fragmented percolation.
        lx, ly, lz = 14.96, 9.52, 13.6
        gx, gy, gz = 22, 14, 20  # 6160 cells (dx=dy=dz=0.68 nm; min atom dist >= 0.32 nm)
        cells = [(ix, iy, iz) for ix in range(gx) for iy in range(gy) for iz in range(gz)]
        perm = rng.permutation(len(cells))
        dx, dy, dz = lx / gx, ly / gy, lz / gz
        for idx, sp in enumerate(["PM6_D"] * n_donor + ["Y6_A"] * n_acceptor):
            ix, iy, iz = cells[int(perm[idx])]
            cx = (ix + 0.5) * dx + float(rng.uniform(-0.02, 0.02))
            cy = (iy + 0.5) * dy + float(rng.uniform(-0.02, 0.02))
            cz = (iz + 0.5) * dz + float(rng.uniform(-0.02, 0.02))
            v1 = rng.normal(size=3)
            v1 /= np.linalg.norm(v1)
            v2 = rng.normal(size=3)
            v2 -= np.dot(v2, v1) * v1
            v2 /= np.linalg.norm(v2)
            add_mol(sp, cx, cy, cz, *v1, *v2)
        n_actual_d = n_donor
        n_actual_a = n_acceptor

    gro_path = work_dir / f"opv_{name}.gro"
    n_atoms_frame = len(atoms)
    all_lines = [f"OPV {name} t=0.0", f"{n_atoms_frame:5d}"]
    for k, (rn, rname, aname, aid, px, py, pz) in enumerate(atoms):
        all_lines.append(
            f"{rn % 100000:5d}{rname:<5s}{aname:>5s}{aid % 100000:5d}{px % lx:8.3f}{py % ly:8.3f}{pz % lz:8.3f}"
        )
    all_lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")
    gro_path.write_text("\n".join(all_lines) + "\n", encoding="utf-8")

    top_path = work_dir / f"opv_{name}.top"
    q_mag = 0.12 if ordered else 0.35
    top_txt = f"""[ defaults ]
1 2 yes 1.0 1.0

[ atomtypes ]
CA 12.011 0.0 A 0.355 0.29288

[ moleculetype ]
PM6_D 2
[ atoms ]
1 CA 1 PM6_D C1 1  {q_mag:.4f} 12.011
2 CA 1 PM6_D C2 2 -{q_mag:.4f} 12.011
3 CA 1 PM6_D C3 3  0.0000 12.011
[ bonds ]
1 2 1 0.2800 50000.0
1 3 1 0.2608 50000.0
2 3 1 0.2608 50000.0

[ moleculetype ]
Y6_A 2
[ atoms ]
1 CA 1 Y6_A C1 1 -{q_mag:.4f} 12.011
2 CA 1 Y6_A C2 2  {q_mag:.4f} 12.011
3 CA 1 Y6_A C3 3  0.0000 12.011
[ bonds ]
1 2 1 0.2800 50000.0
1 3 1 0.2608 50000.0
2 3 1 0.2608 50000.0

[ system ]
OPV BHJ {name}

[ molecules ]
PM6_D {n_actual_d}
Y6_A {n_actual_a}
"""
    top_path.write_text(top_txt, encoding="utf-8")
    eps_r = 4.2 if ordered else 3.3
    return gro_path, top_path, eps_r


# ---------------------------------------------------------------------------
# Verification Parts
# ---------------------------------------------------------------------------

def test_p0_ci_exports(bin_path: Path) -> dict:
    print("\n=== Part 0: P0 CI Dynamic Version & Python Export Checks ===")
    cargo_txt = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    m_cargo = re.search(r'(?m)^version\s*=\s*"([^"]+)"', cargo_txt)
    assert m_cargo, "Cargo.toml workspace version missing"
    v_cargo = m_cargo.group(1)

    pyproj_txt = (ROOT / "packaging" / "pypi" / "pyproject.toml").read_text(encoding="utf-8")
    m_py = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproj_txt)
    assert m_py, "pyproject.toml version missing"
    v_py = m_py.group(1)

    npm_pkg = json.loads((ROOT / "npm" / "package.json").read_text(encoding="utf-8"))
    v_npm = npm_pkg["version"]

    cli_ver = subprocess.check_output([str(bin_path), "--version"], text=True).strip()
    assert v_cargo == v_py == v_npm == dynamol.__version__, (
        f"Manifest mismatch: Cargo={v_cargo}, PyPI={v_py}, npm={v_npm}, init={dynamol.__version__}"
    )
    assert v_cargo in cli_ver, f"dynamol --version '{cli_ver}' does not contain {v_cargo}"

    ci_txt = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "1.14.0" not in ci_txt, "Stale hardcoded 1.14.0 still found in ci.yml!"
    for sym in ("EXTERNAL_FORCE_SHM_ABI_V3", "PmeElectrostaticWrapper", "shm_layout_offsets_v3"):
        assert sym in ci_txt, f"ci.yml missing import check for {sym}"
        assert hasattr(dynamol, sym), f"dynamol missing exported symbol {sym}"
    assert EXTERNAL_FORCE_SHM_ABI_V3 == 3
    offs_v3 = shm_layout_offsets_v3(8, 128)
    assert len(offs_v3) == 11 and offs_v3[-1] > offs_v3[-2] > offs_v3[-3]
    print(f"  OK: version={v_cargo}, cli='{cli_ver}', all ABI v3 + CI checks verified.")
    return {"version": v_cargo, "cli_version": cli_ver}


def test_pme_guard_and_moving_nve(bin_path: Path, run_root: Path) -> dict:
    print("\n=== Part 1: PME-ML/MM Zero-Double-Counting Guard & Bidirectional Moving NVE ===")
    wdir = run_root / "part1_pme"
    wdir.mkdir(parents=True, exist_ok=True)
    # 125 water box (375 atoms): atoms 1..3 are ML water with nonzero charges in .top!
    gro, top = write_water_box_gro_top(wdir, n_waters=125, flexible_first_mol=True, box_nm=1.90, seed=1601)
    q_sub = [-0.8476, 0.4238, 0.4238]

    def base_cb(sub_idx, pos_nm, cell6, env_idx=None, env_pos=None, env_q=None):
        # Soft internal harmonic bonds so atoms 0,1,2 form a non-overlapping polarizable flexible unit
        r1 = pos_nm[1]
        r0 = pos_nm[0]
        r2 = pos_nm[2]
        pairs = [(0, 1, 0.10), (0, 2, 0.10), (1, 2, 0.16329808)]
        k = 8000.0
        e = 0.0
        f = [[0.0, 0.0, 0.0] for _ in range(3)]
        for a, b, req in pairs:
            dx = pos_nm[b][0] - pos_nm[a][0]
            dy = pos_nm[b][1] - pos_nm[a][1]
            dz = pos_nm[b][2] - pos_nm[a][2]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            dr = r - req
            e += 0.5 * k * dr * dr
            fac = k * dr / max(r, 1e-12)
            fx, fy, fz = fac * dx, fac * dy, fac * dz
            f[a][0] += fx; f[a][1] += fy; f[a][2] += fz
            f[b][0] -= fx; f[b][1] -= fy; f[b][2] -= fz
        n_env = len(env_idx) if env_idx is not None else 0
        return e, f, [0.0] * 9, [[0.0, 0.0, 0.0] for _ in range(n_env)]

    wrapper = PmeElectrostaticWrapper(
        q_sub,
        base_callback=base_cb,
        bidirectional=True,
        polarizable_pairs=[(0, 1, 2.5e-4), (0, 2, 2.5e-4)],
    )
    shm_path = wdir / "pme_guard.shm"
    eng = DynaMolEngine(bin_path)

    # 1A. Guardrail WITHOUT --mlmm-zero-subset-charges: warns cleanly & reports nonzero atoms
    with MLMMForceServer(shm_path, n_subset=3, callback=wrapper, max_env=512, enable_pme=True):
        proc_warn = subprocess.run(
            [
                str(bin_path), "run", "--device", "cpu", "--gro", str(gro), "--top", str(top),
                "--steps", "2", "--dt", "0.001", "--cutoff", "0.85", "--spme-grid", "24,24,24",
                "--external-force-shm", str(shm_path), "--external-force-atoms", "1,2,3",
                "--external-force-pme",
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc_warn.returncode == 0, f"guard warning run failed: {proc_warn.stderr}"
        assert "non-zero classical charges" in proc_warn.stderr, (
            f"Expected double-counting WARNING in stderr, got: {proc_warn.stderr}"
        )
        j_warn = json.loads(proc_warn.stdout)
        assert j_warn["mlmm_nonzero_classical_charges_count"] == 3
        assert j_warn["mlmm_subset_charges_zeroed"] is False

    # 1B. Controllable strict error WITH --mlmm-strict-charges
    with MLMMForceServer(shm_path, n_subset=3, callback=wrapper, max_env=512, enable_pme=True):
        proc_strict = subprocess.run(
            [
                str(bin_path), "run", "--device", "cpu", "--gro", str(gro), "--top", str(top),
                "--steps", "2", "--dt", "0.001", "--cutoff", "0.85", "--spme-grid", "24,24,24",
                "--external-force-shm", str(shm_path), "--external-force-atoms", "1,2,3",
                "--external-force-pme", "--mlmm-strict-charges",
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc_strict.returncode != 0, "Expected --mlmm-strict-charges to reject nonzero charges!"
        assert "--mlmm-zero-subset-charges" in (proc_strict.stderr + proc_strict.stdout)
    print("  OK: PME-ML/MM double-counting WARNING & --mlmm-strict-charges rejection verified.")

    # 1C. Safe moving-system NVE convergence (ML + MM all free) with --mlmm-zero-subset-charges --spme-zero-net-force
    # Equilibrate briefly at 300 K so unconstrained flexible water starts in thermal equilibrium
    eq_gro = wdir / "eq_water.gro"
    with MLMMForceServer(shm_path, n_subset=3, callback=wrapper, max_env=512, enable_pme=True):
        eng.run(
            gro, top,
            device="cpu",
            steps=100,
            dt=0.0005,
            cutoff=0.85,
            spme_grid=(32, 32, 32),
            temp=300.0,
            gro_out=eq_gro,
            external_force=ExternalForceSpec(
                kind=None,
                atoms=[1, 2, 3],
                shm_path=shm_path,
                pme=True,
                mlmm_zero_subset_charges=True,
                spme_zero_net_force=True,
            ),
            extra_args=["--minimize-steps", "40", "--lj-modifier", "force-switch", "--lj-rswitch", "0.70"],
        )

    dts = [0.0008, 0.0004, 0.0002]
    drifts = []
    p_drifts = []
    traj_curves = {}
    t_tot_ps = 0.032  # 40, 80, 160 steps (fixed physical time!)
    for dt_val in dts:
        steps = int(round(t_tot_ps / dt_val))
        spec = ExternalForceSpec(
            kind=None,
            atoms=[1, 2, 3],
            shm_path=shm_path,
            pme=True,
            mlmm_zero_subset_charges=True,
            spme_zero_net_force=True,
        )
        with MLMMForceServer(shm_path, n_subset=3, callback=wrapper, max_env=512, enable_pme=True):
            res = eng.run(
                eq_gro, top,
                device="cpu",
                steps=steps,
                dt=dt_val,
                cutoff=0.85,
                spme_grid=(32, 32, 32),
                external_force=spec,
                extra_args=["--stride", "1", "--lj-modifier", "force-switch", "--lj-rswitch", "0.70"],
            )
        assert res["mlmm_subset_charges_zeroed"] is True
        assert res["mlmm_zeroed_charge_count"] == 3
        dp = float(res["momentum_drift_norm"])
        assert dp < 1e-10, f"Moving PME-ML/MM CPU momentum drift {dp:.3e} >= 1e-10!"
        # CPU leapfrog logs U(t_s) and K(t_{s-1}) per record; pair U(t_k) with K(t_k)
        tr = res["trajectory"]
        e_hist = [tr[k]["potential_kj"] + tr[k + 1]["kinetic_kj"] for k in range(len(tr) - 1)]
        t_hist = [tr[k]["time_ps"] for k in range(len(tr) - 1)]
        e0 = e_hist[0]
        drift = max(abs(x - e0) for x in e_hist)
        drifts.append(drift)
        p_drifts.append(dp)
        traj_curves[dt_val] = (t_hist, [x - e0 for x in e_hist])

    conv_ratio_1 = drifts[0] / max(drifts[1], 1e-15)
    conv_ratio_2 = drifts[1] / max(drifts[2], 1e-15)
    assert conv_ratio_1 > 3.0 and conv_ratio_2 > 3.0, (
        f"Expected 2nd-order (~4x) NVE dt convergence, got ratios {conv_ratio_1:.2f}, {conv_ratio_2:.2f} (drifts={drifts})"
    )

    # Also verify CUDA NVE (deterministic f64 + fast mixed) with --mlmm-zero-subset-charges --spme-zero-net-force
    spec_cu = ExternalForceSpec(
        kind=None,
        atoms=[1, 2, 3],
        shm_path=shm_path,
        pme=True,
        mlmm_zero_subset_charges=True,
        spme_zero_net_force=True,
    )
    with MLMMForceServer(shm_path, n_subset=3, callback=wrapper, max_env=512, enable_pme=True):
        res_cu = eng.run(
            eq_gro, top,
            device="cuda",
            fast=False,
            steps=40,
            dt=0.0005,
            cutoff=0.85,
            spme_grid=(32, 32, 32),
            external_force=spec_cu,
            extra_args=["--stride", "10", "--lj-modifier", "force-switch", "--lj-rswitch", "0.70"],
        )
    assert res_cu["mlmm_subset_charges_zeroed"] is True
    dp_cu = float(res_cu["momentum_drift_norm"])
    assert dp_cu < 1e-10, f"Moving PME-ML/MM CUDA f64 momentum drift {dp_cu:.3e} >= 1e-10!"
    with MLMMForceServer(shm_path, n_subset=3, callback=wrapper, max_env=512, enable_pme=True):
        res_cu_fast = eng.run(
            eq_gro, top,
            device="cuda",
            fast=True,
            steps=40,
            dt=0.0005,
            cutoff=0.85,
            spme_grid=(32, 32, 32),
            external_force=spec_cu,
            extra_args=["--stride", "10", "--lj-modifier", "force-switch", "--lj-rswitch", "0.70"],
        )
    dp_cu_fast = float(res_cu_fast["momentum_drift_norm"])
    assert dp_cu_fast < 1e-5, f"Moving PME-ML/MM CUDA fast momentum drift {dp_cu_fast:.3e} >= 1e-5!"
    print(
        f"  OK: Moving-system NVE drifts ({dts[0]}/{dts[1]}/{dts[2]} ps) = "
        f"{drifts[0]:.4e} / {drifts[1]:.4e} / {drifts[2]:.4e} kJ/mol "
        f"(ratios {conv_ratio_1:.2f}x, {conv_ratio_2:.2f}x), "
        f"|dP|_CPU={max(p_drifts):.2e}, |dP|_CUDA_f64={dp_cu:.2e}, |dP|_CUDA_fast={dp_cu_fast:.2e} amu*nm/ps."
    )

    return {
        "dts": dts,
        "drifts": drifts,
        "conv_ratios": [conv_ratio_1, conv_ratio_2],
        "max_dp_cpu": max(p_drifts),
        "dp_cuda": dp_cu,
        "traj_curves": traj_curves,
    }


def test_polystate_remd_and_onnx_speedup(bin_path: Path, run_root: Path) -> dict:
    print("\n=== Part 2: GPU Polystate REST2/HREX & 4k-Water ONNX C-ABI vs SHM v3 ===")
    wdir = run_root / "part2_perf"
    wdir.mkdir(parents=True, exist_ok=True)

    # 2A. GPU Polystate REST2 & HREX (--fast --exchange-every 20)
    gro_r, top_r = write_water_box_gro_top(wdir, n_waters=125, flexible_first_mol=False, box_nm=1.80, seed=1602)
    rest2_cached_json = wdir / "rest2_cached.json"
    rest2_uncached_json = wdir / "rest2_uncached.json"
    hrex_json = wdir / "hrex_cached.json"

    def run_remd(cmd_args, extra_env=None):
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd_args, capture_output=True, text=True, env=env, check=False)
        wall = time.perf_counter() - t0
        assert proc.returncode == 0, f"REMD failed: {' '.join(cmd_args)}\n{proc.stderr}"
        return wall

    base_rest2_cmd = [
        str(bin_path), "remd", "--mode", "rest2", "--device", "cuda", "--fast", "--threads", "4",
        "--gro", str(gro_r), "--top", str(top_r), "--temps", "300,320,340,360",
        "--solute-group", "1-3", "--dt", "0.001", "--cutoff", "0.75",
        "--exchange-every", "20", "--nstcouple", "10", "--steps", "2000", "--seed", "77",
    ]
    run_remd(base_rest2_cmd + ["--json-out", str(rest2_cached_json)])
    run_remd(base_rest2_cmd + ["--json-out", str(rest2_uncached_json)], extra_env={"DYNAMOL_CUDA_GRAPH": "0"})

    rest2_cached = json.loads(rest2_cached_json.read_text(encoding="utf-8"))
    rest2_uncached = json.loads(rest2_uncached_json.read_text(encoding="utf-8"))
    cap_r2 = int(rest2_cached["cuda_graph_captures"])
    lau_r2 = int(rest2_cached["cuda_graph_launches"])
    tps_r2_cached = float(rest2_cached["throughput_steps_per_sec"])
    tps_r2_uncached = float(rest2_uncached["throughput_steps_per_sec"])
    assert cap_r2 > 0 and cap_r2 <= 64, f"Expected bounded polystate captures (<=64), got {cap_r2}"
    assert lau_r2 > cap_r2 * 5, f"Expected graph reuse launches >> captures, got {lau_r2} vs {cap_r2}"

    # HREX fast polystate check with MBAR
    hrex_unk = wdir / "hrex_unk.json"
    run_remd([
        str(bin_path), "remd", "--mode", "hrex", "--device", "cuda", "--fast", "--threads", "4",
        "--gro", str(gro_r), "--top", str(top_r), "--temp", "300",
        "--lambdas", "0.0,0.0,0.5,1.0", "--coul-lambdas", "0.0,0.5,1.0,1.0",
        "--alchemical-atoms", "1-3", "--dt", "0.001", "--cutoff", "0.75",
        "--exchange-every", "20", "--nstcouple", "10", "--steps", "1000", "--seed", "88",
        "--json-out", str(hrex_json), "--unk-out", str(hrex_unk),
    ])
    hrex_data = json.loads(hrex_json.read_text(encoding="utf-8"))
    cap_hx = int(hrex_data["cuda_graph_captures"])
    lau_hx = int(hrex_data["cuda_graph_launches"])
    tps_hx = float(hrex_data["throughput_steps_per_sec"])
    assert cap_hx > 0 and cap_hx <= 64, f"HREX captures exceeded bound: {cap_hx}"
    assert lau_hx > cap_hx * 2
    print(
        f"  OK: Polystate REST2 (--exchange-every 20, 100 rounds) captures={cap_r2}, launches={lau_r2}, "
        f"{tps_r2_cached:.0f} vs {tps_r2_uncached:.0f} step/s ({tps_r2_cached / max(tps_r2_uncached, 1.0):.2f}x); "
        f"HREX captures={cap_hx}, launches={lau_hx}, {tps_hx:.0f} step/s."
    )

    # 2B. 4,002-atom water box ML/MM: Python SHM v3 vs In-Process Native ONNX C-ABI + Graceful Fallback
    gro_4k, top_4k = write_water_box_gro_top(wdir, n_waters=1334, flexible_first_mol=True, box_nm=3.50, seed=1603)
    onnx_model = wdir / "flex_water.onnx"
    write_flexible_water_onnx(onnx_model, k_bond=12000.0)
    n_steps_4k = 800

    # Check graceful SHM fallback detection when native C-ABI is disabled/unavailable
    fb_res = resolve_onnx_mlmm_backend(
        onnx_model,
        atoms=[1, 2, 3],
        atomic_numbers=[8, 1, 1],
        pme=True,
        subset_charges=[-0.8476, 0.4238, 0.4238],
        prefer_native=False,
    )
    assert fb_res["backend"] == "shm_fallback" and fb_res["callback"] is not None

    ort_lib = detect_ort_capi_library()
    assert ort_lib is not None, "Expected onnxruntime shared library to be discoverable for benchmark!"
    native_res = resolve_onnx_mlmm_backend(
        onnx_model,
        atoms=[1, 2, 3],
        atomic_numbers=[8, 1, 1],
        pme=False,
        mlmm_zero_subset_charges=True,
        spme_zero_net_force=True,
        prefer_native=True,
    )
    assert native_res["backend"] == "onnx_cabi"

    # Benchmark 1: Python SHM v2/v3 OnnxMLIPAdapter
    shm_4k = wdir / "water4k_onnx.shm"
    py_onnx_cb = OnnxMLIPAdapter(
        onnx_model,
        atomic_numbers=[8, 1, 1],
        model_length_unit="nm",
        model_energy_unit="kj_mol",
    )
    srv_4k = MLMMForceServer(
        shm_4k, n_subset=3, callback=py_onnx_cb,
    )
    eng = DynaMolEngine(bin_path)
    srv_4k.start()
    try:
        t0 = time.perf_counter()
        res_shm = eng.run(
            gro_4k, top_4k,
            device="cuda", fast=True, steps=n_steps_4k, dt=0.001, cutoff=0.9, spme_grid=(32, 32, 32),
            external_force=ExternalForceSpec(
                kind=None, atoms=[1, 2, 3], shm_path=shm_4k,
                mlmm_zero_subset_charges=True, spme_zero_net_force=True,
            ),
            extra_args=["--stride", "40"],
        )
        t_shm = time.perf_counter() - t0
    finally:
        srv_4k.stop()

    # Benchmark 2: Native In-Process ONNX C-ABI
    spec_onnx = ExternalForceSpec(**native_res["spec_kwargs"])
    t0 = time.perf_counter()
    res_onnx = eng.run(
        gro_4k, top_4k,
        device="cuda", fast=True, steps=n_steps_4k, dt=0.001, cutoff=0.9, spme_grid=(32, 32, 32),
        external_force=spec_onnx,
        extra_args=["--stride", "40"],
    )
    t_onnx = time.perf_counter() - t0

    sps_shm = n_steps_4k / t_shm
    sps_onnx = n_steps_4k / t_onnx
    eng_sps_shm = 1000.0 / max(float(res_shm["ms_per_step"]), 1e-6)
    eng_sps_onnx = 1000.0 / max(float(res_onnx["ms_per_step"]), 1e-6)
    speedup_onnx = eng_sps_onnx / max(eng_sps_shm, 1e-9)
    # Energy agreement on step 0: Python OnnxMLIPAdapter vs Native OnnxCAbiExternalForce
    e_ext_shm = float(res_shm["initial_energies_kj_mol"]["external"])
    e_ext_cabi = float(res_onnx["initial_energies_kj_mol"]["external"])
    assert abs(e_ext_shm - e_ext_cabi) < 1e-3, f"ONNX step0 energy mismatch: {e_ext_shm} vs {e_ext_cabi}"
    assert sps_onnx > sps_shm * 1.15 and speedup_onnx > 1.25, (
        f"Expected clear in-process ONNX C-ABI speedup over SHM IPC, got wall {sps_onnx/sps_shm:.2f}x, engine {speedup_onnx:.2f}x"
    )
    print(
        f"  OK: 4,002-atom CUDA Water Box ML/MM ({n_steps_4k} steps): SHM v3={eng_sps_shm:.1f} step/s ({sps_shm:.1f} wall) vs "
        f"In-Process ONNX C-ABI={eng_sps_onnx:.1f} step/s ({sps_onnx:.1f} wall, {speedup_onnx:.2f}x MD speedup); E0={e_ext_cabi:.4f} kJ/mol."
    )
    return {
        "rest2_captures": cap_r2,
        "rest2_launches": lau_r2,
        "rest2_sps_cached": tps_r2_cached,
        "rest2_sps_uncached": tps_r2_uncached,
        "hrex_captures": cap_hx,
        "hrex_launches": lau_hx,
        "hrex_sps": tps_hx,
        "water4k_shm_sps": eng_sps_shm,
        "water4k_onnx_sps": eng_sps_onnx,
        "water4k_speedup": speedup_onnx,
    }


def test_opv_kpm_onsager_braun_blends(bin_path: Path, run_root: Path) -> dict:
    print("\n=== Part 3: Large-Scale OPV (M_c >= 2500) KPM-TLT sigma(w), mu(T) & Onsager-Braun ===")
    wdir = run_root / "part3_opv"
    wdir.mkdir(parents=True, exist_ok=True)
    eng = DynaMolEngine(bin_path)

    results = {}
    for label, ordered in [("ordered_nfa", True), ("disordered_bhj", False)]:
        gro_p, top_p, eps_r = write_large_opv_blend(wdir, label, ordered=ordered)
        traj_p = wdir / f"opv_{label}.dmtj"
        eng.run(
            gro_p, top_p,
            device="cuda", fast=True, steps=6, dt=0.0005, cutoff=0.75, temp=300.0,
            traj_out=traj_p,
            extra_args=["--no-spme", "--stride", "2"],
        )
        csv_dir = wdir / f"csv_{label}"
        out = eng.transport(
            traj_p, top_p,
            eq_skip=0.0,
            lambda_hole=0.16 if ordered else 0.28,
            lambda_elec=0.18 if ordered else 0.30,
            v0=0.065 if ordered else 0.035,
            beta=5.0,
            kmc_mode="all",
            eps_r=eps_r,
            e_field_v_cm=2.5e5,
            use_disorder=True,
            polarizable=True,
            dynamic_disorder=True,
            tlt_kpm_threshold=800,
            tlt_kpm_order=192,
            tlt_kpm_vectors=16,
            tlt_temps=[150, 200, 250, 300, 350, 400],
            ct_sep_nm=1.3 if ordered else 1.1,
            csv_dir=csv_dir,
            extra_args=[
                "--donor-templates", "PM6_D",
                "--acceptor-templates", "Y6_A",
                "--voxel-nm", "1.0",
            ],
        )
        m_sum = out["morphology_adv"]
        dd = m_sum["dynamic_disorder_tlt"]
        opv = m_sum["opv_device_efficiency"]
        assert (csv_dir / "peierls_conductivity.csv").is_file()
        assert (csv_dir / "tlt_temperature_dependence.csv").is_file()
        assert (csv_dir / "opv_device_report.csv").is_file()

        with (csv_dir / "peierls_conductivity.csv").open(encoding="utf-8") as fh:
            cond_rows = list(csv.DictReader(fh))
        with (csv_dir / "tlt_temperature_dependence.csv").open(encoding="utf-8") as fh:
            temp_rows = list(csv.DictReader(fh))

        if ordered:
            max_mc = max(dd["hole"]["kpm_max_component_size"], dd["electron"]["kpm_max_component_size"])
            assert dd["hole"]["kpm_used_frames"] >= 1 and max_mc >= 2500, (
                f"Expected M_c >= 2500 KPM trigger on ordered blend, got max_mc={max_mc}"
            )
            hole_temps = [float(r["mu_tlt_iso_cm2_vs"]) for r in temp_rows if r["carrier"] == "hole"]
            assert hole_temps[1] > hole_temps[-1], (
                f"Expected band-like TLT dmu/dT < 0 on ordered crystal, got {hole_temps}"
            )

        results[label] = {
            "summary": m_sum,
            "opv": opv,
            "dd": dd,
            "cond_rows": cond_rows,
            "temp_rows": temp_rows,
        }
        print(
            f"  {label}: max_Mc={max(dd['hole']['kpm_max_component_size'], dd['electron']['kpm_max_component_size'])}, "
            f"purity={opv['mean_domain_purity']:.3f}, S/V={opv['interface_sv_nm_inv']:.3f}, "
            f"mu_h={opv['mu_h_cm2_vs']:.3f}, mu_e={opv['mu_e_cm2_vs']:.3f}, "
            f"eta_CT={opv['eta_ct']:.3f}, eta_OB={opv['onsager_braun_eta_diss']:.3f}, "
            f"eta_coll={opv['eta_coll']:.3f}, IQE={opv['estimated_iqe']:.4f}"
        )

    ord_iqe = results["ordered_nfa"]["opv"]["estimated_iqe"]
    dis_iqe = results["disordered_bhj"]["opv"]["estimated_iqe"]
    ord_ob = results["ordered_nfa"]["opv"]["onsager_braun_eta_diss"]
    dis_ob = results["disordered_bhj"]["opv"]["onsager_braun_eta_diss"]
    assert ord_iqe > dis_iqe and ord_ob > dis_ob, (
        f"Expected Ordered NFA-BHJ IQE ({ord_iqe:.4f}) & OB ({ord_ob:.3f}) > "
        f"Disordered ({dis_iqe:.4f}, {dis_ob:.3f})"
    )
    print(f"  OK: OPV trend verified cleanly (Ordered IQE={ord_iqe:.4f} > Disordered IQE={dis_iqe:.4f}).")
    return results


def generate_summary_figure(part1: dict, part2: dict, part3: dict) -> Path:
    import matplotlib.pyplot as plt
    from pub_plot_style import (
        add_callout,
        apply_publication_style,
        polish_axis,
        save_publication_figure,
    )

    _, C = apply_publication_style(preset="acs-bold", palette="okabe-ito", dpi=300)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    # Panel (a): Moving PME-ML/MM NVE dt-convergence + momentum conservation
    ax = axes[0, 0]
    line_colors = [C[1], C[0], C[2]]
    for idx, dt_val in enumerate(part1["dts"]):
        t_h, de_h = part1["traj_curves"][dt_val]
        ax.plot(
            t_h,
            de_h,
            color=line_colors[idx],
            lw=2.1,
            label=f"$\\Delta t$ = {dt_val:.4f} ps (max $|\\Delta E|$ = {part1['drifts'][idx]:.2e})",
        )
    ax.axhline(0.0, color="#64748B", lw=0.9, ls="--", zorder=1)
    ax.set_ylim(-0.62, 1.98)
    ax.set_xlabel("Time (ps)")
    ax.set_ylabel(r"$\Delta E_{\mathrm{tot}}$ (kJ/mol)")
    polish_axis(ax, "(a)", "Bidirectional Moving PME-ML/MM NVE Convergence")
    ax.legend(loc="upper right", frameon=False, fontsize=7.8)
    add_callout(
        ax,
        0.03,
        0.05,
        f"2nd-order ratios: {part1['conv_ratios'][0]:.2f}$\\times$, {part1['conv_ratios'][1]:.2f}$\\times$\n"
        f"$|\\Delta\\mathbf{{P}}|$ CPU = {part1['max_dp_cpu']:.1e}, CUDA = {part1['dp_cuda']:.1e}",
        ha="left",
        va="bottom",
    )

    # Panel (b): Polystate REST2/HREX & 4k Water ONNX C-ABI vs Python SHM v3 Throughput
    ax = axes[0, 1]
    cats = ["REST2\nUncached", "REST2\nPolystate", "4k Water\nSHM v3", "4k Water\nONNX C-ABI"]
    vals = [
        part2["rest2_sps_uncached"],
        part2["rest2_sps_cached"],
        part2["water4k_shm_sps"],
        part2["water4k_onnx_sps"],
    ]
    bar_cols = ["#94A3B8", C[0], C[1], C[2]]
    bars = ax.bar(cats, vals, color=bar_cols, width=0.54, edgecolor="#0F172A", linewidth=1.0, zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel(r"Throughput ($\mathrm{steps\;s^{-1}}$, log)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylim(min(vals) * 0.5, max(vals) * 3.4)
    polish_axis(ax, "(b)", "Polystate CUDA Graph & ONNX C-ABI", minor_x=False, minor_y=False, grid_axis="y")
    add_callout(
        ax,
        0.96,
        0.94,
        f"REST2: {part2['rest2_captures']} captures / {part2['rest2_launches']} launches\n"
        f"4k ML/MM ONNX speedup: {part2['water4k_speedup']:.2f}$\\times$",
        ha="right",
        va="top",
    )

    # Panel (c): KPM-TLT Optical Conductivity sigma1(omega) & Multi-T mu_TLT(T)
    ax = axes[1, 0]
    ord_cond = [r for r in part3["ordered_nfa"]["cond_rows"] if r["carrier"] == "hole"]
    dis_cond = [r for r in part3["disordered_bhj"]["cond_rows"] if r["carrier"] == "hole"]
    hw_o = [float(r["hbar_omega_ev"]) for r in ord_cond]
    sig_o = [float(r["sigma1_iso_s_cm"]) for r in ord_cond]
    hw_d = [float(r["hbar_omega_ev"]) for r in dis_cond]
    sig_d = [float(r["sigma1_iso_s_cm"]) for r in dis_cond]
    ax.plot(hw_o, sig_o, "-o", ms=4.0, lw=2.1, color=C[0], markeredgecolor="#FFFFFF", markeredgewidth=0.5, label=r"Ordered NFA-BHJ ($M_c \geq 2500$ KPM)")
    ax.plot(hw_d, sig_d, "-s", ms=4.0, lw=1.9, color=C[1], markeredgecolor="#FFFFFF", markeredgewidth=0.5, label="Disordered / Mixed BHJ")
    ax.set_xlabel(r"Photon Energy $\hbar\omega$ (eV)")
    ax.set_ylabel(r"AC Conductivity $\sigma_1$ ($\mathrm{S\;cm^{-1}}$)")
    polish_axis(ax, "(c)", r"KPM-TLT $\sigma_1(\hbar\omega)$ & $\mu_{\mathrm{TLT}}(T)$")
    ax.legend(loc="upper right", frameon=False, fontsize=8.0)

    # Inset for mu_TLT(T)
    ax_in = ax.inset_axes([0.42, 0.34, 0.53, 0.43])
    ord_t = [r for r in part3["ordered_nfa"]["temp_rows"] if r["carrier"] == "hole"]
    dis_t = [r for r in part3["disordered_bhj"]["temp_rows"] if r["carrier"] == "hole"]
    ax_in.plot([float(r["temp_k"]) for r in ord_t], [float(r["mu_tlt_iso_cm2_vs"]) for r in ord_t], "-o", ms=3.5, color=C[0], lw=1.6)
    ax_in.plot([float(r["temp_k"]) for r in dis_t], [float(r["mu_tlt_iso_cm2_vs"]) for r in dis_t], "-s", ms=3.5, color=C[1], lw=1.6)
    ax_in.set_xlabel(r"$T$ (K)", fontsize=7.6, labelpad=2.0)
    ax_in.set_ylabel(r"$\mu_{\mathrm{TLT}}$", fontsize=7.6, labelpad=2.0)
    ax_in.tick_params(labelsize=7.0, direction="in", top=True, right=True)
    ax_in.set_title(r"$\mu_{\mathrm{TLT}}(T)\;(\mathrm{cm^2\;V^{-1}\;s^{-1}})$", fontsize=7.6, fontweight="bold", pad=3.0)
    for sp in ax_in.spines.values():
        sp.set_linewidth(0.9)

    # Panel (d): OPV Device Efficiency Breakdown & Onsager-Braun Closed Loop
    ax = axes[1, 1]
    metrics = [
        "Domain\nPurity",
        "$\\eta_{\\mathrm{CT}}$\n(Exciton)",
        "$\\eta_{\\mathrm{diss}}$\n(Onsager)",
        "$\\eta_{\\mathrm{coll}}$\n(Transport)",
        "Est.\nIQE",
    ]
    opv_o = part3["ordered_nfa"]["opv"]
    opv_d = part3["disordered_bhj"]["opv"]
    y_o = [opv_o["mean_domain_purity"], opv_o["eta_ct"], opv_o["onsager_braun_eta_diss"], opv_o["eta_coll"], opv_o["estimated_iqe"]]
    y_d = [opv_d["mean_domain_purity"], opv_d["eta_ct"], opv_d["onsager_braun_eta_diss"], opv_d["eta_coll"], opv_d["estimated_iqe"]]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax.bar(x - w / 2, y_o, w, color=C[2], edgecolor="#0F172A", linewidth=0.95, zorder=3, label=f"Ordered NFA (IQE = {opv_o['estimated_iqe']:.3f})")
    b2 = ax.bar(x + w / 2, y_d, w, color=C[1], edgecolor="#0F172A", linewidth=0.95, zorder=3, label=f"Mixed BHJ (IQE = {opv_d['estimated_iqe']:.3f})")
    ax.set_xticks(x, metrics)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel("Efficiency / Purity Metric")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.022, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    polish_axis(ax, "(d)", "Closed-Loop OPV Device Prediction", minor_x=False, grid_axis="y")
    ax.legend(loc="upper right", frameon=False, fontsize=8.0)

    out_png = ROOT / "docs" / "images" / "v1_16_0_pme_guard_polystate_opv.png"
    save_publication_figure(fig, out_png, dpi=300)
    plt.close(fig)
    print(f"\nSaved publication 300-DPI summary figure: {out_png}")
    return out_png


def main() -> int:
    bin_path = find_dynamol_bin()
    print(f"Using DynaMol binary: {bin_path}")
    run_root = ROOT / ".cache" / "runs" / "verify_v1_16_0"
    if run_root.exists():
        shutil.rmtree(run_root, ignore_errors=True)
    run_root.mkdir(parents=True, exist_ok=True)

    p0 = test_p0_ci_exports(bin_path)
    p1 = test_pme_guard_and_moving_nve(bin_path, run_root)
    p2 = test_polystate_remd_and_onnx_speedup(bin_path, run_root)
    p3 = test_opv_kpm_onsager_braun_blends(bin_path, run_root)
    fig_path = generate_summary_figure(p1, p2, p3)
    assert fig_path.is_file() and fig_path.stat().st_size > 20_000
    print("\nALL v1.16.0 VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
