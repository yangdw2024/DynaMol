"""Zero-copy shared-memory ML/MM inference server for DynaMol GPU-Hybrid ML/MM.

Bridges PyTorch / ONNX / MACE / ANI or any custom Python energy/force callable to
`dynamol run --device cuda --external-force-shm <shm_path> --external-force-atoms <subset>`.
"""

from __future__ import annotations

import ctypes
import mmap
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import math
import re

NM_TO_ANGSTROM = 10.0
ANGSTROM_TO_NM = 0.1
# Exact CODATA 2018: e * N_A / 1000 = 1.602176634e-19 * 6.02214076e23 / 1000
EV_TO_KJ_MOL = 96.48533212331002
KJ_MOL_TO_EV = 1.0 / EV_TO_KJ_MOL
EV_PER_ANGSTROM_TO_KJ_MOL_NM = EV_TO_KJ_MOL * NM_TO_ANGSTROM
KJ_MOL_NM_TO_EV_PER_ANGSTROM = 1.0 / EV_PER_ANGSTROM_TO_KJ_MOL_NM
# Coulomb constant f = e^2 / (4 pi eps_0) in kJ*nm / (mol * e^2)
COULOMB_KJ_NM_MOL_E2 = 138.93545764438198

SHM_MLMM_MAGIC = 0x44594E414D4C4D4D  # "DYNAMLMM"
EXTERNAL_FORCE_ABI_VERSION = 1

SHM_STATE_IDLE = 0
SHM_STATE_REQ_READY = 1
SHM_STATE_RESP_READY = 2
SHM_STATE_ERROR = 3
SHM_STATE_SHUTDOWN = 4

# Callable signature:
#   fn(subset_indices: list[int], positions_nm: list[tuple[float, float, float]], cell6_nm: tuple[float, ...])
#     -> tuple[float, Sequence[Sequence[float]], Sequence[float] | None]
#   returns (energy_kj_mol, forces_kj_mol_nm [N x 3], optional virial9_kj_mol [9])
MLMMCallback = Callable[
    [list[int], list[tuple[float, float, float]], tuple[float, ...]],
    tuple[float, Sequence[Sequence[float]], Sequence[float] | None],
]


_FENCE_LOCK = threading.Lock()
_WIN_INTERLOCKED_EXCHANGE = None
if sys.platform == "win32":
    try:
        _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _ie = getattr(_k32, "InterlockedExchange", None)
        if _ie is not None:
            _ie.argtypes = [ctypes.POINTER(ctypes.c_long), ctypes.c_long]
            _ie.restype = ctypes.c_long
            _WIN_INTERLOCKED_EXCHANGE = _ie
    except Exception:
        _WIN_INTERLOCKED_EXCHANGE = None


def memory_fence() -> None:
    """Portable full memory barrier for cross-process shared-memory synchronization.

    Acquiring and releasing a native OS lock executes a full hardware memory barrier
    (LOCK XCHG / MFENCE on x86-64, DMB ISH on ARM64) across Windows, Linux, and macOS.
    """
    with _FENCE_LOCK:
        pass


def atomic_load_u32(mm: mmap.mmap, offset: int) -> int:
    """Acquire-semantics 32-bit unsigned load from shared memory."""
    slot = ctypes.c_uint32.from_buffer(mm, offset)
    val = int(slot.value)
    memory_fence()
    return val


def atomic_store_u32(mm: mmap.mmap, offset: int, value: int) -> None:
    """Release-semantics 32-bit unsigned store/exchange into shared memory."""
    u32_val = int(value) & 0xFFFF_FFFF
    if _WIN_INTERLOCKED_EXCHANGE is not None:
        slot = ctypes.c_long.from_buffer(mm, offset)
        signed = u32_val if u32_val < 0x8000_0000 else u32_val - 0x1_0000_0000
        _WIN_INTERLOCKED_EXCHANGE(ctypes.byref(slot), signed)
        return
    memory_fence()
    slot_u = ctypes.c_uint32.from_buffer(mm, offset)
    slot_u.value = u32_val
    memory_fence()


def shm_layout_offsets(n_subset: int) -> tuple[int, int, int]:
    """Return `(pos_off, frc_off, total_bytes)` matching `ShmExternalForce::layout_offsets`."""
    idx_off = 152
    idx_bytes = (n_subset * 4 + 7) & ~7
    pos_off = idx_off + idx_bytes
    frc_off = pos_off + 24 * n_subset
    total = frc_off + 24 * n_subset
    return pos_off, frc_off, total


class MLMMForceServer:
    """Background shared-memory inference server for DynaMol `--external-force-shm`.

    Example:
        with MLMMForceServer(shm_path, n_subset=6, callback=my_mlip_fn) as srv:
            res = eng.run(..., device="cuda", external_force=ExternalForceSpec(shm_path=shm_path, atoms=[1,2,3,4,5,6]))
    """

    def __init__(
        self,
        shm_path: str | Path,
        n_subset: int,
        callback: MLMMCallback,
        *,
        poll_sleep_s: float = 0.0,
    ) -> None:
        if n_subset <= 0:
            raise ValueError("n_subset must be > 0")
        self.shm_path = Path(shm_path).resolve()
        self.n_subset = int(n_subset)
        self.callback = callback
        self.poll_sleep_s = float(poll_sleep_s)
        self.pos_off, self.frc_off, self.total_bytes = shm_layout_offsets(self.n_subset)
        self.eval_count = 0
        self.last_req_seq = 0
        self.last_error: Exception | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._file = None
        self._mm: mmap.mmap | None = None

    def start(self) -> "MLMMForceServer":
        self.shm_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.shm_path, "wb") as f:
            f.write(b"\x00" * self.total_bytes)
        self._file = open(self.shm_path, "r+b")
        self._mm = mmap.mmap(self._file.fileno(), self.total_bytes)
        # Write header: magic (u64), abi_version (u32), n_subset (u32), state (u32), reserved (u32)
        struct.pack_into(
            "<QIIII",
            self._mm,
            0,
            SHM_MLMM_MAGIC,
            EXTERNAL_FORCE_ABI_VERSION,
            self.n_subset,
            SHM_STATE_IDLE,
            0,
        )
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()
        return self

    def _serve_loop(self) -> None:
        assert self._mm is not None
        mm = self._mm
        n = self.n_subset
        idx_fmt = f"<{n}I"
        pos_fmt = f"<{3 * n}d"
        frc_fmt = f"<{3 * n}d"
        cell_fmt = "<6d"
        vir_fmt = "<9d"

        while not self._stop_event.is_set():
            state = atomic_load_u32(mm, 16)
            if state == SHM_STATE_SHUTDOWN:
                break
            if state != SHM_STATE_REQ_READY:
                if self.poll_sleep_s > 0.0:
                    time.sleep(self.poll_sleep_s)
                else:
                    time.sleep(0.00005)
                continue
            try:
                req_seq = atomic_load_u32(mm, 20)
                indices = list(struct.unpack_from(idx_fmt, mm, 152))
                cell6 = struct.unpack_from(cell_fmt, mm, 24)
                flat_pos = struct.unpack_from(pos_fmt, mm, self.pos_off)
                pos_list = [
                    (flat_pos[3 * i], flat_pos[3 * i + 1], flat_pos[3 * i + 2])
                    for i in range(n)
                ]
                energy, forces, vir9 = self.callback(indices, pos_list, cell6)
                flat_f: list[float] = []
                for fvec in forces:
                    flat_f.extend((float(fvec[0]), float(fvec[1]), float(fvec[2])))
                if len(flat_f) != 3 * n:
                    raise ValueError(f"callback returned {len(flat_f)} force components, expected {3 * n}")
                v9 = tuple(float(x) for x in vir9) if vir9 is not None else (0.0,) * 9
                if len(v9) != 9:
                    raise ValueError(f"callback returned {len(v9)} virial components, expected 9")

                struct.pack_into("<d", mm, 72, float(energy))
                struct.pack_into(vir_fmt, mm, 80, *v9)
                struct.pack_into(frc_fmt, mm, self.frc_off, *flat_f)
                # Echo req_seq (offset 20) and publish RESP_READY with release fence
                atomic_store_u32(mm, 20, req_seq)
                self.last_req_seq = req_seq
                self.eval_count += 1
                atomic_store_u32(mm, 16, SHM_STATE_RESP_READY)
            except Exception as exc:  # pragma: no cover - surfaced to caller
                self.last_error = exc
                atomic_store_u32(mm, 16, SHM_STATE_ERROR)

    def stop(self) -> None:
        self._stop_event.set()
        if self._mm is not None:
            try:
                atomic_store_u32(self._mm, 16, SHM_STATE_SHUTDOWN)
            except ValueError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "MLMMForceServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


# ============================================================================
# Production MLIP / NNP-MM Adapters (Topology Mapping + PyTorch / ONNX)
# ============================================================================

_ELEMENT_SYMBOLS: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18,
    "K": 19, "Ca": 20, "Ti": 22, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28,
    "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36,
    "Pd": 46, "Ag": 47, "Cd": 48, "Sn": 50, "Te": 52, "I": 53, "Xe": 54, "Cs": 55,
    "Pt": 78, "Au": 79, "Hg": 80, "Pb": 82, "Bi": 83,
}
_Z_TO_SYMBOL: dict[int, str] = {z: sym for sym, z in _ELEMENT_SYMBOLS.items()}
_MASS_TO_Z: list[tuple[float, int]] = [
    (1.008, 1), (4.003, 2), (6.94, 3), (9.012, 4), (10.81, 5), (12.011, 6),
    (14.007, 7), (15.999, 8), (18.998, 9), (20.18, 10), (22.99, 11), (24.305, 12),
    (26.982, 13), (28.085, 14), (30.974, 15), (32.06, 16), (35.45, 17), (39.948, 18),
    (39.098, 19), (40.078, 20), (55.845, 26), (63.546, 29), (65.38, 30),
    (78.971, 34), (79.904, 35), (126.904, 53),
]


def _infer_atomic_number(atom_name: str, mass: float | None = None) -> int:
    """Infer atomic number Z from mass (if available and > 0) or GROMACS atom name."""
    if mass is not None and mass > 0.1:
        best_z, best_diff = 6, float("inf")
        for ref_m, z in _MASS_TO_Z:
            diff = abs(mass - ref_m)
            if diff < best_diff:
                best_diff = diff
                best_z = z
        if best_diff <= 1.2:
            return best_z
    clean = re.sub(r"[^A-Za-z]", "", atom_name.strip())
    # Restrict 2-letter fallback without mass to unambiguous inorganic/halogen tokens
    # so standard biomolecular atom names (HE1, HG1, NE2, CD1, CA, etc.) map to H/N/C.
    if len(clean) >= 2:
        cand2 = clean[0].upper() + clean[1].lower()
        if cand2 in ("Cl", "Br", "Na", "Mg", "Si", "Al", "Zn", "Fe", "Se", "Cu", "Li", "Ar", "Ti", "Ni", "Pd", "Ag", "Pt", "Au", "Pb"):
            return _ELEMENT_SYMBOLS[cand2]
    if clean:
        cand1 = clean[0].upper()
        if cand1 in _ELEMENT_SYMBOLS:
            return _ELEMENT_SYMBOLS[cand1]
    return 6


class TopologyElementMapper:
    """Parses GROMACS `.gro`/`.top` files to map global atom indices to elements, Z, masses,
    and partial charges, and provides lossless DynaMol <-> MLIP unit conversions.
    """

    def __init__(
        self,
        atomic_numbers: Sequence[int],
        symbols: Sequence[str] | None = None,
        masses: Sequence[float] | None = None,
        charges: Sequence[float] | None = None,
    ) -> None:
        self.atomic_numbers = [int(z) for z in atomic_numbers]
        n = len(self.atomic_numbers)
        self.symbols = (
            list(symbols)
            if symbols is not None
            else [_Z_TO_SYMBOL.get(z, "X") for z in self.atomic_numbers]
        )
        self.masses = [float(m) for m in masses] if masses is not None else [0.0] * n
        self.charges = [float(q) for q in charges] if charges is not None else [0.0] * n

    @classmethod
    def from_gro_top(
        cls,
        gro_path: str | Path,
        top_path: str | Path | None = None,
    ) -> "TopologyElementMapper":
        """Parse atom names from `.gro` and (optionally) masses & charges from `.top`."""
        gro_lines = Path(gro_path).read_text(encoding="utf-8", errors="replace").splitlines()
        if len(gro_lines) < 3:
            raise ValueError(f"Invalid .gro file: {gro_path}")
        n_atoms = int(gro_lines[1].strip())
        atom_names: list[str] = []
        for idx in range(n_atoms):
            line = gro_lines[2 + idx]
            atom_names.append(line[10:15].strip() if len(line) >= 15 else line.split()[1])

        masses = [0.0] * n_atoms
        charges = [0.0] * n_atoms
        if top_path is not None:
            top_masses, top_charges = cls._parse_top_masses_charges(Path(top_path))
            if len(top_masses) == n_atoms:
                masses = top_masses
                charges = top_charges

        zs = [_infer_atomic_number(nm, m if m > 0.0 else None) for nm, m in zip(atom_names, masses)]
        syms = [_Z_TO_SYMBOL.get(z, "X") for z in zs]
        return cls(zs, syms, masses, charges)

    @staticmethod
    def _read_top_with_includes(top_path: Path, _seen: set[Path] | None = None) -> list[str]:
        seen = _seen if _seen is not None else set()
        resolved = top_path.resolve()
        if resolved in seen:
            return []
        seen.add(resolved)
        out: list[str] = []
        for raw in resolved.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw.split(";", 1)[0].strip()
            if stripped.startswith("#include"):
                m = re.search(r'"([^"]+)"', stripped)
                if m:
                    inc = (resolved.parent / m.group(1)).resolve()
                    if inc.exists():
                        out.extend(TopologyElementMapper._read_top_with_includes(inc, seen))
                continue
            if stripped:
                out.append(stripped)
        return out

    @classmethod
    def _parse_top_masses_charges(cls, top_path: Path) -> tuple[list[float], list[float]]:
        lines = cls._read_top_with_includes(top_path)
        section = ""
        cur_mol = ""
        atomtype_mass: dict[str, float] = {}
        mol_atoms: dict[str, list[tuple[float, float]]] = {}
        molecules: list[tuple[str, int]] = []
        for line in lines:
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip().lower()
                continue
            if line.startswith("#"):
                continue
            toks = line.split()
            if not toks:
                continue
            if section == "atomtypes" and len(toks) >= 4:
                # Formats:
                # 6-col: name mass charge ptype sigma eps
                # 7-col: name atnum mass charge ptype sigma eps
                # 8-col (OPLS/AMBER): name bond_type atnum mass charge ptype sigma eps
                try:
                    if len(toks) >= 7 and toks[5] in ("A", "D", "V", "S"):
                        atomtype_mass[toks[0]] = float(toks[3])
                    elif len(toks) >= 6 and toks[4] in ("A", "D", "V", "S"):
                        atomtype_mass[toks[0]] = float(toks[2])
                    else:
                        atomtype_mass[toks[0]] = float(toks[1])
                except ValueError:
                    pass
            elif section == "moleculetype":
                cur_mol = toks[0]
                mol_atoms.setdefault(cur_mol, [])
            elif section == "atoms" and cur_mol and len(toks) >= 7:
                try:
                    atype = toks[1]
                    q = float(toks[6])
                    m = float(toks[7]) if len(toks) >= 8 else atomtype_mass.get(atype, 0.0)
                    mol_atoms[cur_mol].append((m, q))
                except ValueError:
                    pass
            elif section == "molecules" and len(toks) >= 2:
                try:
                    molecules.append((toks[0], int(toks[1])))
                except ValueError:
                    pass
        all_m: list[float] = []
        all_q: list[float] = []
        for mname, count in molecules:
            atoms = mol_atoms.get(mname, [])
            for _ in range(count):
                for m, q in atoms:
                    all_m.append(m)
                    all_q.append(q)
        return all_m, all_q

    def subset_atomic_numbers(self, indices: Sequence[int]) -> list[int]:
        return [self.atomic_numbers[i] for i in indices]

    def subset_symbols(self, indices: Sequence[int]) -> list[str]:
        return [self.symbols[i] for i in indices]

    def subset_charges(self, indices: Sequence[int]) -> list[float]:
        return [self.charges[i] for i in indices]

    @staticmethod
    def positions_nm_to_angstrom(positions_nm: Sequence[Sequence[float]]) -> list[list[float]]:
        return [[p[0] * NM_TO_ANGSTROM, p[1] * NM_TO_ANGSTROM, p[2] * NM_TO_ANGSTROM] for p in positions_nm]

    @staticmethod
    def cell6_nm_to_matrix3_angstrom(cell6_nm: Sequence[float]) -> list[list[float]]:
        ax, by, cz, bx, cx, cy = [float(v) * NM_TO_ANGSTROM for v in cell6_nm]
        return [[ax, 0.0, 0.0], [bx, by, 0.0], [cx, cy, cz]]

    @staticmethod
    def energy_ev_to_kj_mol(energy_ev: float) -> float:
        return float(energy_ev) * EV_TO_KJ_MOL

    @staticmethod
    def forces_ev_ang_to_kj_mol_nm(forces_ev_ang: Sequence[Sequence[float]]) -> list[list[float]]:
        return [
            [
                float(f[0]) * EV_PER_ANGSTROM_TO_KJ_MOL_NM,
                float(f[1]) * EV_PER_ANGSTROM_TO_KJ_MOL_NM,
                float(f[2]) * EV_PER_ANGSTROM_TO_KJ_MOL_NM,
            ]
            for f in forces_ev_ang
        ]

    @staticmethod
    def virial_ev_to_kj_mol(virial9_ev: Sequence[float]) -> tuple[float, ...]:
        return tuple(float(v) * EV_TO_KJ_MOL for v in virial9_ev)


def _mic_triclinic(dx: float, dy: float, dz: float, cell6_nm: Sequence[float]) -> tuple[float, float, float]:
    """Exact minimum-image convention for orthogonal and upper-triangular triclinic cells."""
    ax, by, cz = float(cell6_nm[0]), float(cell6_nm[1]), float(cell6_nm[2])
    bx = float(cell6_nm[3]) if len(cell6_nm) > 3 else 0.0
    cx = float(cell6_nm[4]) if len(cell6_nm) > 4 else 0.0
    cy = float(cell6_nm[5]) if len(cell6_nm) > 5 else 0.0
    if ax <= 0.0 or by <= 0.0 or cz <= 0.0:
        return dx, dy, dz
    # Fractional coordinates for upper-triangular H = [[ax, bx, cx], [0, by, cy], [0, 0, cz]]
    sz = dz / cz
    sy = (dy - cy * sz) / by
    sx = (dx - bx * sy - cx * sz) / ax
    sx -= round(sx)
    sy -= round(sy)
    sz -= round(sz)
    rx = ax * sx + bx * sy + cx * sz
    ry = by * sy + cy * sz
    rz = cz * sz
    if abs(bx) > 1e-12 or abs(cx) > 1e-12 or abs(cy) > 1e-12:
        best_r2 = rx * rx + ry * ry + rz * rz
        bx0, by0, bz0 = rx, ry, rz
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                for iz in (-1, 0, 1):
                    if ix == 0 and iy == 0 and iz == 0:
                        continue
                    tx = bx0 - (ax * ix + bx * iy + cx * iz)
                    ty = by0 - (by * iy + cy * iz)
                    tz = bz0 - (cz * iz)
                    r2 = tx * tx + ty * ty + tz * tz
                    if r2 < best_r2:
                        best_r2 = r2
                        rx, ry, rz = tx, ty, tz
    return rx, ry, rz


def _electrostatic_embedding_correction(
    positions_nm: Sequence[Sequence[float]],
    subset_charges: Sequence[float],
    env_positions_nm: Sequence[Sequence[float]],
    env_charges: Sequence[float],
    cell6_nm: Sequence[float],
) -> tuple[float, list[list[float]], list[float]]:
    """Compute exact minimum-image Coulomb electrostatic embedding energy, forces, and virial
    acting on the ML subset due to fixed external point charges (orthogonal or triclinic PBC).

    Note: Intended for static/rigid external point-charge fields; to avoid double-counting
    with classical MM electrostatics, zero the ML subset charges in `.top` and pass
    `subset_charges` explicitly to `TorchMLIPAdapter` / `OnnxMLIPAdapter`.
    """
    n_sub = len(positions_nm)
    forces = [[0.0, 0.0, 0.0] for _ in range(n_sub)]
    vir = [0.0] * 9
    energy = 0.0
    for i in range(n_sub):
        qi = float(subset_charges[i])
        if qi == 0.0:
            continue
        xi, yi, zi = float(positions_nm[i][0]), float(positions_nm[i][1]), float(positions_nm[i][2])
        for j, qj in enumerate(env_charges):
            qj_f = float(qj)
            if qj_f == 0.0:
                continue
            dx, dy, dz = _mic_triclinic(
                xi - float(env_positions_nm[j][0]),
                yi - float(env_positions_nm[j][1]),
                zi - float(env_positions_nm[j][2]),
                cell6_nm,
            )
            r2 = dx * dx + dy * dy + dz * dz
            if r2 <= 1e-18:
                continue
            r = math.sqrt(r2)
            pref = COULOMB_KJ_NM_MOL_E2 * qi * qj_f
            energy += pref / r
            f_over_r = pref / (r2 * r)
            fx, fy, fz = f_over_r * dx, f_over_r * dy, f_over_r * dz
            forces[i][0] += fx
            forces[i][1] += fy
            forces[i][2] += fz
            # Affine strain virial W_ab = -0.5 * r_a * F_b
            dvec = (dx, dy, dz)
            fvec = (fx, fy, fz)
            for a in range(3):
                for b in range(3):
                    vir[3 * a + b] -= 0.5 * dvec[a] * fvec[b]
    return energy, forces, vir


class TorchMLIPAdapter:
    """Production PyTorch / TorchScript MLIP adapter for `MLMMForceServer`.

    Accepts a `torch.nn.Module`, a loaded `torch.jit.ScriptModule`, or a path to a `.pt`
    TorchScript archive whose forward signature is:
      `energy_scalar = model(positions [N, 3], atomic_numbers [N], cell [3, 3])`
    Computes exact forces `-dE/dr` and exact affine-strain virial `0.5 * dE/d_eps` via
    `torch.autograd.grad`, with automatic unit conversion (`nm`/`kJ/mol` <-> `Å`/`eV`).
    """

    def __init__(
        self,
        model: Any,
        mapper: TopologyElementMapper | None = None,
        *,
        atomic_numbers: Sequence[int] | None = None,
        model_length_unit: str = "angstrom",
        model_energy_unit: str = "ev",
        device: str = "cpu",
        dtype: str = "float64",
        embedding: str = "mechanical",
        subset_charges: Sequence[float] | None = None,
        env_positions_nm: Sequence[Sequence[float]] | None = None,
        env_charges: Sequence[float] | None = None,
    ) -> None:
        import torch

        self._torch = torch
        self.device = torch.device(device)
        self.dtype = torch.float64 if dtype == "float64" else torch.float32
        if isinstance(model, (str, Path)):
            self.model = torch.jit.load(str(model), map_location=self.device)
        else:
            self.model = model.to(device=self.device)
        self.model.eval()
        self.mapper = mapper
        self._explicit_z = [int(z) for z in atomic_numbers] if atomic_numbers is not None else None
        if model_length_unit not in ("angstrom", "nm"):
            raise ValueError(f"Unsupported model_length_unit: {model_length_unit}")
        if model_energy_unit not in ("ev", "kj_mol"):
            raise ValueError(f"Unsupported model_energy_unit: {model_energy_unit}")
        if embedding not in ("mechanical", "electrostatic"):
            raise ValueError(f"Unsupported embedding mode: {embedding}")
        self.length_scale = NM_TO_ANGSTROM if model_length_unit == "angstrom" else 1.0
        self.energy_scale = EV_TO_KJ_MOL if model_energy_unit == "ev" else 1.0
        self.force_scale = self.energy_scale * self.length_scale
        self.embedding = embedding
        self._explicit_subset_charges = (
            [float(q) for q in subset_charges] if subset_charges is not None else None
        )
        self.env_positions_nm = list(env_positions_nm) if env_positions_nm is not None else []
        self.env_charges = list(env_charges) if env_charges is not None else []

    def __call__(
        self,
        subset_indices: list[int],
        positions_nm: list[tuple[float, float, float]],
        cell6_nm: tuple[float, ...],
    ) -> tuple[float, list[list[float]], tuple[float, ...]]:
        torch = self._torch
        if self._explicit_z is not None:
            z_list = self._explicit_z
        elif self.mapper is not None:
            z_list = self.mapper.subset_atomic_numbers(subset_indices)
        else:
            z_list = [6] * len(subset_indices)

        pos_raw = torch.tensor(
            positions_nm, dtype=self.dtype, device=self.device, requires_grad=True
        )
        pos_in = pos_raw * self.length_scale
        ax, by, cz, bx, cx, cy = [float(v) * self.length_scale for v in cell6_nm]
        cell_in = torch.tensor(
            [[ax, 0.0, 0.0], [bx, by, 0.0], [cx, cy, cz]],
            dtype=self.dtype,
            device=self.device,
        )
        z_tensor = torch.tensor(z_list, dtype=torch.long, device=self.device)

        # Symmetric affine strain tensor for exact autograd virial W_ab = 0.5 * dE/deps_ab
        strain = torch.zeros((3, 3), dtype=self.dtype, device=self.device, requires_grad=True)
        eye = torch.eye(3, dtype=self.dtype, device=self.device)
        def_grad = eye + 0.5 * (strain + strain.transpose(0, 1))
        pos_strained = pos_in @ def_grad.transpose(0, 1)
        cell_strained = cell_in @ def_grad.transpose(0, 1)

        energy_t = self.model(pos_strained, z_tensor, cell_strained)
        if energy_t.ndim > 0:
            energy_t = energy_t.sum()

        grad_pos_raw, grad_strain = torch.autograd.grad(
            energy_t, (pos_raw, strain), create_graph=False, allow_unused=True
        )
        energy_kj = float(energy_t.detach().cpu().item()) * self.energy_scale
        if grad_pos_raw is None:
            forces_kj = [[0.0, 0.0, 0.0] for _ in subset_indices]
        else:
            # pos_raw is already in nm, so -dE_model/d(pos_raw) * energy_scale is in kJ/(mol*nm)
            f_arr = (-grad_pos_raw.detach().cpu() * self.energy_scale).tolist()
            forces_kj = [[float(r[0]), float(r[1]), float(r[2])] for r in f_arr]

        if grad_strain is None:
            vir_kj = [0.0] * 9
        else:
            v_arr = (0.5 * grad_strain.detach().cpu() * self.energy_scale).reshape(9).tolist()
            vir_kj = [float(x) for x in v_arr]

        if self.embedding == "electrostatic" and self.env_positions_nm and self.env_charges:
            sub_q = (
                self._explicit_subset_charges
                if self._explicit_subset_charges is not None
                else (
                    self.mapper.subset_charges(subset_indices)
                    if self.mapper is not None
                    else [0.0] * len(subset_indices)
                )
            )
            e_el, f_el, v_el = _electrostatic_embedding_correction(
                positions_nm, sub_q, self.env_positions_nm, self.env_charges, cell6_nm
            )
            energy_kj += e_el
            for i in range(len(forces_kj)):
                forces_kj[i][0] += f_el[i][0]
                forces_kj[i][1] += f_el[i][1]
                forces_kj[i][2] += f_el[i][2]
            for k in range(9):
                vir_kj[k] += v_el[k]

        return energy_kj, forces_kj, tuple(vir_kj)


class OnnxMLIPAdapter:
    """Production ONNX Runtime MLIP adapter for `MLMMForceServer`.

    Loads an `.onnx` model that outputs `(energy, forces[, virial])` given
    `positions` (and optionally `atomic_numbers` / `cell`), with automatic unit
    conversion (`nm`/`kJ/mol` <-> `Å`/`eV`) and optional electrostatic embedding.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        mapper: TopologyElementMapper | None = None,
        *,
        atomic_numbers: Sequence[int] | None = None,
        model_length_unit: str = "angstrom",
        model_energy_unit: str = "ev",
        providers: Sequence[str] | None = None,
        embedding: str = "mechanical",
        subset_charges: Sequence[float] | None = None,
        env_positions_nm: Sequence[Sequence[float]] | None = None,
        env_charges: Sequence[float] | None = None,
    ) -> None:
        import numpy as np
        import onnxruntime as ort

        self._np = np
        prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=prov)
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.input_types = {inp.name: inp.type for inp in self.session.get_inputs()}
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.mapper = mapper
        self._explicit_z = [int(z) for z in atomic_numbers] if atomic_numbers is not None else None
        if model_length_unit not in ("angstrom", "nm"):
            raise ValueError(f"Unsupported model_length_unit: {model_length_unit}")
        if model_energy_unit not in ("ev", "kj_mol"):
            raise ValueError(f"Unsupported model_energy_unit: {model_energy_unit}")
        if embedding not in ("mechanical", "electrostatic"):
            raise ValueError(f"Unsupported embedding mode: {embedding}")
        self.length_scale = NM_TO_ANGSTROM if model_length_unit == "angstrom" else 1.0
        self.energy_scale = EV_TO_KJ_MOL if model_energy_unit == "ev" else 1.0
        self.force_scale = self.energy_scale * self.length_scale
        self.embedding = embedding
        self._explicit_subset_charges = (
            [float(q) for q in subset_charges] if subset_charges is not None else None
        )
        self.env_positions_nm = list(env_positions_nm) if env_positions_nm is not None else []
        self.env_charges = list(env_charges) if env_charges is not None else []

    def __call__(
        self,
        subset_indices: list[int],
        positions_nm: list[tuple[float, float, float]],
        cell6_nm: tuple[float, ...],
    ) -> tuple[float, list[list[float]], tuple[float, ...]]:
        np = self._np
        if self._explicit_z is not None:
            z_list = self._explicit_z
        elif self.mapper is not None:
            z_list = self.mapper.subset_atomic_numbers(subset_indices)
        else:
            z_list = [6] * len(subset_indices)

        pos_dtype = np.float64 if "double" in self.input_types.get(self.input_names[0], "") else np.float32
        pos_in = np.asarray(positions_nm, dtype=pos_dtype) * self.length_scale
        ax, by, cz, bx, cx, cy = [float(v) * self.length_scale for v in cell6_nm]
        cell_in = np.asarray([[ax, 0.0, 0.0], [bx, by, 0.0], [cx, cy, cz]], dtype=pos_dtype)
        z_in = np.asarray(z_list, dtype=np.int64)

        feed: dict[str, Any] = {}
        for name in self.input_names:
            low = name.lower()
            if "pos" in low or "coord" in low:
                feed[name] = pos_in
            elif "atom" in low or "z" == low or "num" in low or "species" in low:
                feed[name] = z_in
            elif "cell" in low or "box" in low:
                feed[name] = cell_in
        if not feed and self.input_names:
            feed[self.input_names[0]] = pos_in

        outputs = self.session.run(None, feed)
        energy_kj = float(np.asarray(outputs[0]).reshape(-1)[0]) * self.energy_scale
        if len(outputs) >= 2:
            f_arr = np.asarray(outputs[1], dtype=np.float64).reshape(len(subset_indices), 3) * self.force_scale
            forces_kj = f_arr.tolist()
        else:
            forces_kj = [[0.0, 0.0, 0.0] for _ in subset_indices]
        if len(outputs) >= 3:
            vir_kj = (np.asarray(outputs[2], dtype=np.float64).reshape(9) * self.energy_scale).tolist()
        else:
            vir_kj = [0.0] * 9

        if self.embedding == "electrostatic" and self.env_positions_nm and self.env_charges:
            sub_q = (
                self._explicit_subset_charges
                if self._explicit_subset_charges is not None
                else (
                    self.mapper.subset_charges(subset_indices)
                    if self.mapper is not None
                    else [0.0] * len(subset_indices)
                )
            )
            e_el, f_el, v_el = _electrostatic_embedding_correction(
                positions_nm, sub_q, self.env_positions_nm, self.env_charges, cell6_nm
            )
            energy_kj += e_el
            for i in range(len(forces_kj)):
                forces_kj[i][0] += f_el[i][0]
                forces_kj[i][1] += f_el[i][1]
                forces_kj[i][2] += f_el[i][2]
            for k in range(9):
                vir_kj[k] += v_el[k]

        return energy_kj, forces_kj, tuple(vir_kj)
