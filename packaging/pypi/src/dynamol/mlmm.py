"""Zero-copy shared-memory ML/MM inference server for DynaMol GPU-Hybrid ML/MM.

Bridges PyTorch / ONNX / MACE / ANI or any custom Python energy/force callable to
`dynamol run --device cuda --external-force-shm <shm_path> --external-force-atoms <subset>`.
"""

from __future__ import annotations

import ctypes
import inspect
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
EXTERNAL_FORCE_SHM_ABI_V2 = 2
EXTERNAL_FORCE_SHM_ABI_V3 = 3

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


def shm_layout_offsets_v2(
    n_subset: int,
    max_env: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Return `(pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, total_v2)`
    matching `ShmExternalForce::layout_offsets_v2` byte-for-byte.
    """
    pos_off, frc_off, v2_off = shm_layout_offsets(n_subset)
    env_idx_off = v2_off + 16
    env_idx_bytes = (max_env * 4 + 7) & ~7
    env_pos_off = env_idx_off + env_idx_bytes
    env_q_off = env_pos_off + 24 * max_env
    env_frc_off = env_q_off + 8 * max_env
    total_v2 = env_frc_off + 24 * max_env
    return pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, total_v2


def shm_layout_offsets_v3(
    n_subset: int,
    max_env: int,
) -> tuple[int, int, int, int, int, int, int, int, int, int, int]:
    """Return `(pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off,
    v3_off, pme_phi_off, pme_efield_off, total_v3)` matching `ShmExternalForce::layout_offsets_v3`.
    """
    pos_off, frc_off, v2_off, env_idx_off, env_pos_off, env_q_off, env_frc_off, total_v2 = (
        shm_layout_offsets_v2(n_subset, max_env)
    )
    v3_off = total_v2
    pme_phi_off = v3_off + 8
    pme_efield_off = pme_phi_off + 8 * n_subset
    total_v3 = pme_efield_off + 24 * n_subset
    return (
        pos_off,
        frc_off,
        v2_off,
        env_idx_off,
        env_pos_off,
        env_q_off,
        env_frc_off,
        v3_off,
        pme_phi_off,
        pme_efield_off,
        total_v3,
    )


class MLMMForceServer:
    """Background shared-memory inference server for DynaMol `--external-force-shm`.

    Supports both SHM ABI v1 (mechanical embedding) and SHM ABI v2 (dynamic electrostatic
    embedding with per-step MM environment coordinates/charges and reaction force writeback).

    Example (v1):
        with MLMMForceServer(shm_path, n_subset=6, callback=my_mlip_fn) as srv:
            res = eng.run(..., device="cuda", external_force=ExternalForceSpec(shm_path=shm_path, atoms=[1,2,3,4,5,6]))

    Example (v2 dynamic electrostatic embedding):
        with MLMMForceServer(shm_path, n_subset=6, callback=adapter, max_env=1024, env_cutoff_nm=1.2) as srv:
            ...
    """

    def __init__(
        self,
        shm_path: str | Path,
        n_subset: int,
        callback: Any,
        *,
        poll_sleep_s: float = 0.0,
        max_env: int = 0,
        env_cutoff_nm: float | None = None,
        enable_pme: bool = False,
    ) -> None:
        if n_subset <= 0:
            raise ValueError("n_subset must be > 0")
        self.shm_path = Path(shm_path).resolve()
        self.n_subset = int(n_subset)
        self.callback = callback
        self.poll_sleep_s = float(poll_sleep_s)
        self.enable_pme = bool(enable_pme)
        if env_cutoff_nm is not None and max_env <= 0:
            max_env = 4096
        if self.enable_pme:
            self.abi_version = EXTERNAL_FORCE_SHM_ABI_V3
            self.max_env = max(int(max_env), 0)
            self.env_cutoff_nm = float(env_cutoff_nm) if env_cutoff_nm is not None else 0.0
            if (
                self.env_cutoff_nm > 0.0
                and hasattr(callback, "env_cutoff_nm")
                and getattr(callback, "env_cutoff_nm", None) is None
            ):
                callback.env_cutoff_nm = self.env_cutoff_nm
            (
                self.pos_off,
                self.frc_off,
                self.v2_off,
                self.env_idx_off,
                self.env_pos_off,
                self.env_q_off,
                self.env_frc_off,
                self.v3_off,
                self.pme_phi_off,
                self.pme_efield_off,
                total_v3,
            ) = shm_layout_offsets_v3(self.n_subset, self.max_env)
            self.ml_q_off = total_v3
            self.total_bytes = total_v3 + 8 * self.n_subset
        elif max_env > 0:
            self.abi_version = EXTERNAL_FORCE_SHM_ABI_V2
            self.max_env = int(max_env)
            self.env_cutoff_nm = float(env_cutoff_nm) if env_cutoff_nm is not None else 0.0
            if self.env_cutoff_nm > 0.0 and hasattr(callback, "env_cutoff_nm") and getattr(callback, "env_cutoff_nm", None) is None:
                callback.env_cutoff_nm = self.env_cutoff_nm
            (
                self.pos_off,
                self.frc_off,
                self.v2_off,
                self.env_idx_off,
                self.env_pos_off,
                self.env_q_off,
                self.env_frc_off,
                self.total_bytes,
            ) = shm_layout_offsets_v2(self.n_subset, self.max_env)
            self.v3_off = self.total_bytes
            self.pme_phi_off = 0
            self.pme_efield_off = 0
            self.ml_q_off = 0
        else:
            self.abi_version = EXTERNAL_FORCE_ABI_VERSION
            self.max_env = 0
            self.env_cutoff_nm = 0.0
            self.pos_off, self.frc_off, self.total_bytes = shm_layout_offsets(self.n_subset)
            self.v2_off = self.total_bytes
            self.env_idx_off = 0
            self.env_pos_off = 0
            self.env_q_off = 0
            self.env_frc_off = 0
            self.v3_off = self.total_bytes
            self.pme_phi_off = 0
            self.pme_efield_off = 0
            self.ml_q_off = 0
        self._accepts_pme_args = False
        if self.enable_pme:
            try:
                sig = inspect.signature(callback)
                params = list(sig.parameters.values())
                self._accepts_pme_args = len(params) >= 8 or any(
                    p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    for p in params
                )
            except (TypeError, ValueError):
                self._accepts_pme_args = True
        self.eval_count = 0
        self.last_req_seq = 0
        self.last_n_env = 0
        self.last_pme_active = False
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
            self.abi_version,
            self.n_subset,
            SHM_STATE_IDLE,
            0,
        )
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2:
            struct.pack_into(
                "<IId",
                self._mm,
                self.v2_off,
                self.max_env,
                0,
                self.env_cutoff_nm,
            )
        if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3:
            struct.pack_into("<II", self._mm, self.v3_off, 0, 0)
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
                env_forces_out = None
                n_env = 0
                if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2:
                    n_env = struct.unpack_from("<I", mm, self.v2_off + 4)[0]
                    if n_env > self.max_env:
                        raise ValueError(f"n_env ({n_env}) > max_env ({self.max_env})")
                    self.last_n_env = n_env
                    if n_env > 0:
                        env_indices = list(struct.unpack_from(f"<{n_env}I", mm, self.env_idx_off))
                        flat_ep = struct.unpack_from(f"<{3 * n_env}d", mm, self.env_pos_off)
                        env_pos_list = [
                            (flat_ep[3 * j], flat_ep[3 * j + 1], flat_ep[3 * j + 2])
                            for j in range(n_env)
                        ]
                        env_charges = list(struct.unpack_from(f"<{n_env}d", mm, self.env_q_off))
                    else:
                        env_indices = []
                        env_pos_list = []
                        env_charges = []
                    pme_phi = None
                    pme_efield = None
                    if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3:
                        has_pme = struct.unpack_from("<I", mm, self.v3_off)[0]
                        self.last_pme_active = bool(has_pme)
                        if has_pme:
                            pme_phi = list(struct.unpack_from(f"<{n}d", mm, self.pme_phi_off))
                            flat_pe = struct.unpack_from(f"<{3 * n}d", mm, self.pme_efield_off)
                            pme_efield = [
                                (flat_pe[3 * i], flat_pe[3 * i + 1], flat_pe[3 * i + 2])
                                for i in range(n)
                            ]
                    if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3 and self._accepts_pme_args:
                        res = self.callback(
                            indices,
                            pos_list,
                            cell6,
                            env_indices,
                            env_pos_list,
                            env_charges,
                            pme_phi,
                            pme_efield,
                        )
                    else:
                        res = self.callback(
                            indices, pos_list, cell6, env_indices, env_pos_list, env_charges
                        )
                    ml_charges_out = None
                    if len(res) == 5:
                        energy, forces, vir9, env_forces_out, ml_charges_out = res
                    elif len(res) == 4:
                        energy, forces, vir9, env_forces_out = res
                    else:
                        energy, forces, vir9 = res
                        env_forces_out = [[0.0, 0.0, 0.0] for _ in range(n_env)]
                    if (
                        ml_charges_out is None
                        and self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3
                        and getattr(self.callback, "bidirectional", False)
                    ):
                        ml_charges_out = getattr(self.callback, "last_ml_charges", None)
                else:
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
                if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V2 and n_env > 0:
                    flat_ef: list[float] = []
                    if env_forces_out is None:
                        flat_ef = [0.0] * (3 * n_env)
                    else:
                        for fvec in env_forces_out:
                            flat_ef.extend((float(fvec[0]), float(fvec[1]), float(fvec[2])))
                    if len(flat_ef) != 3 * n_env:
                        raise ValueError(
                            f"callback returned {len(flat_ef)} env force components, expected {3 * n_env}"
                        )
                    struct.pack_into(f"<{3 * n_env}d", mm, self.env_frc_off, *flat_ef)
                if self.abi_version >= EXTERNAL_FORCE_SHM_ABI_V3 and self.ml_q_off > 0:
                    if ml_charges_out is not None:
                        q_list = [float(x) for x in ml_charges_out]
                        if len(q_list) != n:
                            raise ValueError(
                                f"callback returned {len(q_list)} ml_charges, expected {n}"
                            )
                        struct.pack_into(f"<{n}d", mm, self.ml_q_off, *q_list)
                        struct.pack_into("<I", mm, self.v3_off + 4, 1)
                    else:
                        struct.pack_into("<I", mm, self.v3_off + 4, 0)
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
        return [self.atomic_numbers[i] if i >= 0 else abs(int(i)) for i in indices]

    def subset_symbols(self, indices: Sequence[int]) -> list[str]:
        return [
            self.symbols[i] if i >= 0 else _Z_TO_SYMBOL.get(abs(int(i)), "H")
            for i in indices
        ]

    def subset_charges(self, indices: Sequence[int]) -> list[float]:
        return [self.charges[i] if i >= 0 else 0.0 for i in indices]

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


def _validate_electrostatic_params(
    embedding: str,
    cutoff_nm: float | None,
    coulomb_scheme: str,
    eps_rf: float,
) -> tuple[float | None, str, float]:
    """Validate electrostatic embedding, cutoff, Reaction-Field scheme, and dielectric constant."""
    if embedding not in ("mechanical", "electrostatic"):
        raise ValueError(f"Unsupported embedding mode: {embedding}")
    scheme = str(coulomb_scheme)
    if scheme not in ("shifted_force", "reaction_field"):
        raise ValueError(
            f"Unsupported coulomb_scheme '{scheme}' (expected 'shifted_force' or 'reaction_field')"
        )
    eps_rf_f = float(eps_rf)
    if not (math.isinf(eps_rf_f) and eps_rf_f > 0.0) and (
        not math.isfinite(eps_rf_f) or eps_rf_f < 1.0
    ):
        raise ValueError(f"eps_rf must be >= 1.0 or +inf, got {eps_rf}")
    rc = float(cutoff_nm) if cutoff_nm is not None else None
    if rc is not None and (not math.isfinite(rc) or rc <= 0.0):
        raise ValueError(f"env_cutoff_nm must be finite and > 0, got {cutoff_nm}")
    if embedding == "electrostatic" and scheme == "reaction_field" and rc is None:
        raise ValueError("coulomb_scheme='reaction_field' requires positive env_cutoff_nm")
    return rc, scheme, eps_rf_f


def _normalize_excluded_pairs(
    excluded_pairs: Sequence[tuple[int, int]] | None,
) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    if excluded_pairs:
        for a, b in excluded_pairs:
            ia, ib = int(a), int(b)
            out.add((ia, ib))
            out.add((ib, ia))
    return out


def _electrostatic_embedding_with_reaction(
    positions_nm: Sequence[Sequence[float]],
    subset_charges: Sequence[float],
    env_positions_nm: Sequence[Sequence[float]],
    env_charges: Sequence[float],
    cell6_nm: Sequence[float],
    *,
    cutoff_nm: float | None = None,
    coulomb_scheme: str = "shifted_force",
    eps_rf: float = 78.5,
    subset_indices: Sequence[int] | None = None,
    env_indices: Sequence[int] | None = None,
    excluded_pairs: set[tuple[int, int]] | Sequence[tuple[int, int]] | None = None,
    include_rf_self_energy: bool = False,
) -> tuple[float, list[list[float]], list[list[float]], list[float]]:
    """Compute exact minimum-image Coulomb electrostatic embedding energy, subset forces,
    MM environment reaction forces (strict Newton's 3rd law: F_env = -F_sub, sum F = 0),
    and affine-strain virial (orthogonal or triclinic PBC).

    Note: In additive ML/MM runs with `DynaMolEngine`, zero the classical charges on QM
    subset atoms in the `.top` topology to avoid double-counting subset-MM Coulomb forces.
    Optional `excluded_pairs` skips covalent boundary pairs `(sub_global_idx, env_global_idx)`.

    Supported `coulomb_scheme` modes when `cutoff_nm` is positive:
      - `"shifted_force"` (default): C^1-smooth shifted-force Coulomb:
          `V(r) = f * q_i * q_j * (1/r - 1/rc + (r - rc) / rc^2)` for `r < rc`, `0` for `r >= rc`.
      - `"reaction_field"`: C^1-smooth force-shifted Onsager Reaction-Field with dielectric `eps_rf`:
          `k_rf = (eps_rf - 1) / ((2 * eps_rf + 1) * rc^3)` (or `1 / (2 * rc^3)` for `eps_rf = inf`),
          `g(r) = 1/r + k_rf * r^2`, `V(r) = f * q_i * q_j * (g(r) - g(rc) - g'(rc) * (r - rc))`,
          preserving exact C^1 continuity (`V(rc) = 0, F(rc) = 0`) and Newton's 3rd law.
    """
    cutoff_nm, coulomb_scheme, eps_rf_f = _validate_electrostatic_params(
        "electrostatic", cutoff_nm, coulomb_scheme, eps_rf
    )
    excl_set = (
        excluded_pairs
        if isinstance(excluded_pairs, set)
        else _normalize_excluded_pairs(excluded_pairs)
    )

    n_sub = len(positions_nm)
    n_env = len(env_positions_nm)
    forces = [[0.0, 0.0, 0.0] for _ in range(n_sub)]
    env_forces = [[0.0, 0.0, 0.0] for _ in range(n_env)]
    vir = [0.0] * 9
    energy = 0.0
    use_cut = cutoff_nm is not None and cutoff_nm > 0.0
    if coulomb_scheme == "reaction_field" and not use_cut:
        raise ValueError("coulomb_scheme='reaction_field' requires positive cutoff_nm")
    rc = float(cutoff_nm) if use_cut else 0.0
    rc2 = rc * rc
    inv_rc = (1.0 / rc) if use_cut else 0.0
    inv_rc2 = (1.0 / rc2) if use_cut else 0.0
    if coulomb_scheme == "reaction_field":
        inv_rc3 = inv_rc2 * inv_rc
        k_rf = (
            0.5 * inv_rc3
            if math.isinf(eps_rf_f)
            else ((eps_rf_f - 1.0) / (2.0 * eps_rf_f + 1.0)) * inv_rc3
        )
        g_rc = inv_rc + k_rf * rc2
        gp_rc = -inv_rc2 + 2.0 * k_rf * rc
    else:
        k_rf = 0.0
        g_rc = 0.0
        gp_rc = 0.0

    for i in range(n_sub):
        qi = float(subset_charges[i])
        if qi == 0.0:
            continue
        gi = int(subset_indices[i]) if subset_indices is not None else i
        xi, yi, zi = float(positions_nm[i][0]), float(positions_nm[i][1]), float(positions_nm[i][2])
        for j in range(n_env):
            if excl_set:
                gj = int(env_indices[j]) if env_indices is not None else j
                if (gi, gj) in excl_set:
                    continue
            qj_f = float(env_charges[j])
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
            if use_cut and r2 >= rc2:
                continue
            r = math.sqrt(r2)
            pref = COULOMB_KJ_NM_MOL_E2 * qi * qj_f
            if coulomb_scheme == "reaction_field":
                energy += pref * ((1.0 / r + k_rf * r2) - g_rc - gp_rc * (r - rc))
                f_over_r = pref * ((1.0 / r2 - inv_rc2) / r - 2.0 * k_rf * (1.0 - rc / r))
            elif use_cut:
                energy += pref * (1.0 / r - inv_rc + (r - rc) * inv_rc2)
                f_over_r = pref * (1.0 / r2 - inv_rc2) / r
            else:
                energy += pref / r
                f_over_r = pref / (r2 * r)
            fx, fy, fz = f_over_r * dx, f_over_r * dy, f_over_r * dz
            forces[i][0] += fx
            forces[i][1] += fy
            forces[i][2] += fz
            # Exact Newton's 3rd law reaction force on MM environment atom j
            env_forces[j][0] -= fx
            env_forces[j][1] -= fy
            env_forces[j][2] -= fz
            # Affine strain virial W_ab = -0.5 * r_a * F_b
            dvec = (dx, dy, dz)
            fvec = (fx, fy, fz)
            for a in range(3):
                for b in range(3):
                    vir[3 * a + b] -= 0.5 * dvec[a] * fvec[b]
    if include_rf_self_energy and coulomb_scheme == "reaction_field" and use_cut:
        q_net = sum(float(q) for q in subset_charges)
        q2_sum = sum(float(q) * float(q) for q in subset_charges)
        inv_eps = 0.0 if math.isinf(eps_rf_f) else (1.0 / eps_rf_f)
        born_self = 0.5 * COULOMB_KJ_NM_MOL_E2 * (1.0 - inv_eps) * (q_net * q_net) * inv_rc
        onsager_self = 0.5 * COULOMB_KJ_NM_MOL_E2 * k_rf * rc2 * q2_sum
        energy -= born_self + onsager_self
    return energy, forces, env_forces, vir


def _electrostatic_embedding_correction(
    positions_nm: Sequence[Sequence[float]],
    subset_charges: Sequence[float],
    env_positions_nm: Sequence[Sequence[float]],
    env_charges: Sequence[float],
    cell6_nm: Sequence[float],
    *,
    cutoff_nm: float | None = None,
    coulomb_scheme: str = "shifted_force",
    eps_rf: float = 78.5,
    include_rf_self_energy: bool = False,
) -> tuple[float, list[list[float]], list[float]]:
    """Backward-compatible helper returning `(energy, subset_forces, virial9)`."""
    e, f, _ef, v = _electrostatic_embedding_with_reaction(
        positions_nm,
        subset_charges,
        env_positions_nm,
        env_charges,
        cell6_nm,
        cutoff_nm=cutoff_nm,
        coulomb_scheme=coulomb_scheme,
        eps_rf=eps_rf,
        include_rf_self_energy=include_rf_self_energy,
    )
    return e, f, v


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
        env_cutoff_nm: float | None = None,
        coulomb_scheme: str = "shifted_force",
        eps_rf: float = 78.5,
        excluded_pairs: Sequence[tuple[int, int]] | None = None,
        include_rf_self_energy: bool = False,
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
        self.env_cutoff_nm, self.coulomb_scheme, self.eps_rf = _validate_electrostatic_params(
            embedding, env_cutoff_nm, coulomb_scheme, eps_rf
        )
        self.include_rf_self_energy = bool(include_rf_self_energy)
        self.excluded_pairs = _normalize_excluded_pairs(excluded_pairs)

    def __call__(
        self,
        subset_indices: list[int],
        positions_nm: list[tuple[float, float, float]],
        cell6_nm: tuple[float, ...],
        env_indices: list[int] | None = None,
        env_positions_nm: list[tuple[float, float, float]] | None = None,
        env_charges: list[float] | None = None,
    ) -> Any:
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

        dyn_env = env_positions_nm is not None and env_charges is not None
        active_env_pos = env_positions_nm if dyn_env else self.env_positions_nm
        active_env_q = env_charges if dyn_env else self.env_charges
        env_forces_kj = [[0.0, 0.0, 0.0] for _ in range(len(active_env_pos))] if dyn_env else None

        if self.embedding == "electrostatic" and active_env_pos and active_env_q:
            sub_q = (
                self._explicit_subset_charges
                if self._explicit_subset_charges is not None
                else (
                    self.mapper.subset_charges(subset_indices)
                    if self.mapper is not None
                    else [0.0] * len(subset_indices)
                )
            )
            e_el, f_el, ef_el, v_el = _electrostatic_embedding_with_reaction(
                positions_nm,
                sub_q,
                active_env_pos,
                active_env_q,
                cell6_nm,
                cutoff_nm=self.env_cutoff_nm,
                coulomb_scheme=self.coulomb_scheme,
                eps_rf=self.eps_rf,
                subset_indices=subset_indices,
                env_indices=env_indices,
                excluded_pairs=self.excluded_pairs,
                include_rf_self_energy=self.include_rf_self_energy,
            )
            energy_kj += e_el
            for i in range(len(forces_kj)):
                forces_kj[i][0] += f_el[i][0]
                forces_kj[i][1] += f_el[i][1]
                forces_kj[i][2] += f_el[i][2]
            for k in range(9):
                vir_kj[k] += v_el[k]
            if dyn_env:
                env_forces_kj = ef_el

        if dyn_env:
            return energy_kj, forces_kj, tuple(vir_kj), env_forces_kj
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
        env_cutoff_nm: float | None = None,
        coulomb_scheme: str = "shifted_force",
        eps_rf: float = 78.5,
        include_rf_self_energy: bool = False,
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
        self.env_cutoff_nm, self.coulomb_scheme, self.eps_rf = _validate_electrostatic_params(
            embedding, env_cutoff_nm, coulomb_scheme, eps_rf
        )
        self.include_rf_self_energy = bool(include_rf_self_energy)

    def __call__(
        self,
        subset_indices: list[int],
        positions_nm: list[tuple[float, float, float]],
        cell6_nm: tuple[float, ...],
        env_indices: list[int] | None = None,
        env_positions_nm: list[tuple[float, float, float]] | None = None,
        env_charges: list[float] | None = None,
    ) -> Any:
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

        dyn_env = env_positions_nm is not None and env_charges is not None
        active_env_pos = env_positions_nm if dyn_env else self.env_positions_nm
        active_env_q = env_charges if dyn_env else self.env_charges
        env_forces_kj = [[0.0, 0.0, 0.0] for _ in range(len(active_env_pos))] if dyn_env else None

        if self.embedding == "electrostatic" and active_env_pos and active_env_q:
            sub_q = (
                self._explicit_subset_charges
                if self._explicit_subset_charges is not None
                else (
                    self.mapper.subset_charges(subset_indices)
                    if self.mapper is not None
                    else [0.0] * len(subset_indices)
                )
            )
            e_el, f_el, ef_el, v_el = _electrostatic_embedding_with_reaction(
                positions_nm,
                sub_q,
                active_env_pos,
                active_env_q,
                cell6_nm,
                cutoff_nm=self.env_cutoff_nm,
                coulomb_scheme=self.coulomb_scheme,
                eps_rf=self.eps_rf,
                include_rf_self_energy=self.include_rf_self_energy,
            )
            energy_kj += e_el
            for i in range(len(forces_kj)):
                forces_kj[i][0] += f_el[i][0]
                forces_kj[i][1] += f_el[i][1]
                forces_kj[i][2] += f_el[i][2]
            for k in range(9):
                vir_kj[k] += v_el[k]
            if dyn_env:
                env_forces_kj = ef_el

        if dyn_env:
            return energy_kj, forces_kj, tuple(vir_kj), env_forces_kj
        return energy_kj, forces_kj, tuple(vir_kj)


# ============================================================================
# Link-Atom Scheme, Subtractive ONIOM & ASE Calculator Bridge (v1.13.0)
# ============================================================================


class LinkAtomScheme:
    """Standard hydrogen-capped covalent bond cleavage projection & chain-rule force distribution.

    Each bond in `cut_bonds` is a tuple `(qm_local_idx, mm_global_idx, g_factor)` (or 4-tuple
    with `cap_z`, default `1` for Hydrogen).
    - Fixed-ratio mode (default):
        `r_L = r_Q + g * MIC(r_M - r_Q)`
        Chain-rule force projection (exact total force & total torque conservation):
          `F_Q += (1 - g) * F_L`,  `F_M += g * F_L`
    - Fixed-distance mode (`fixed_distance_nm` set):
        `r_L = r_Q + d0 * u_hat`, where `u_hat = MIC(r_M - r_Q) / r`
        Chain-rule Jacobian projection:
          `F_M += (d0 / r) * (F_L - (u_hat . F_L) * u_hat)`
          `F_Q += F_L - F_M_contrib`
        (Also strictly conserves total force `F_Q + F_M = F_L` and total torque!)
    """

    def __init__(
        self,
        cut_bonds: Sequence[tuple[int, int, float] | tuple[int, int, float, int]],
        *,
        fixed_distance_nm: float | None = None,
    ) -> None:
        self.cut_bonds: list[tuple[int, int, float, int]] = []
        for b in cut_bonds:
            if len(b) == 3:
                self.cut_bonds.append((int(b[0]), int(b[1]), float(b[2]), 1))
            elif len(b) == 4:
                self.cut_bonds.append((int(b[0]), int(b[1]), float(b[2]), int(b[3])))
            else:
                raise ValueError(f"cut_bond must be 3- or 4-tuple, got {b}")
        self.fixed_distance_nm = float(fixed_distance_nm) if fixed_distance_nm is not None else None

    @property
    def link_atomic_numbers(self) -> list[int]:
        return [b[3] for b in self.cut_bonds]

    def build_capped_positions(
        self,
        qm_positions_nm: Sequence[Sequence[float]],
        env_indices: Sequence[int],
        env_positions_nm: Sequence[Sequence[float]],
        cell6_nm: Sequence[float],
    ) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, float, tuple[float, float, float], float]]]:
        """Return `(capped_positions_nm, metadata)` where `capped_positions_nm` appends one
        link atom per cut bond after `qm_positions_nm`.
        """
        env_map = {int(gidx): j for j, gidx in enumerate(env_indices)}
        capped = [(float(p[0]), float(p[1]), float(p[2])) for p in qm_positions_nm]
        meta: list[tuple[int, int, float, tuple[float, float, float], float]] = []
        for q_loc, mm_gidx, g_fac, _cap_z in self.cut_bonds:
            if mm_gidx not in env_map:
                raise KeyError(
                    f"LinkAtomScheme boundary MM atom global index {mm_gidx} not found in env_indices"
                )
            m_loc = env_map[mm_gidx]
            rq = capped[q_loc]
            rm = env_positions_nm[m_loc]
            dx, dy, dz = _mic_triclinic(
                float(rm[0]) - rq[0],
                float(rm[1]) - rq[1],
                float(rm[2]) - rq[2],
                cell6_nm,
            )
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            if r <= 1e-12:
                raise ValueError(f"Zero Q-M bond length for cut bond ({q_loc}, {mm_gidx})")
            if self.fixed_distance_nm is not None:
                scale = self.fixed_distance_nm / r
            else:
                scale = g_fac
            rl = (rq[0] + scale * dx, rq[1] + scale * dy, rq[2] + scale * dz)
            capped.append(rl)
            meta.append((q_loc, m_loc, g_fac, (dx / r, dy / r, dz / r), r))
        return capped, meta

    def distribute_forces(
        self,
        capped_forces: Sequence[Sequence[float]],
        n_qm: int,
        n_env: int,
        meta: Sequence[tuple[int, int, float, tuple[float, float, float], float]],
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Project link-atom forces back onto QM host atoms and MM boundary atoms via exact chain rule."""
        qm_f = [[float(capped_forces[i][0]), float(capped_forces[i][1]), float(capped_forces[i][2])] for i in range(n_qm)]
        env_f = [[0.0, 0.0, 0.0] for _ in range(n_env)]
        for la_idx, (q_loc, m_loc, g_fac, u_hat, r) in enumerate(meta):
            fl = capped_forces[n_qm + la_idx]
            flx, fly, flz = float(fl[0]), float(fl[1]), float(fl[2])
            if self.fixed_distance_nm is not None:
                c = self.fixed_distance_nm / r
                dot = u_hat[0] * flx + u_hat[1] * fly + u_hat[2] * flz
                fmx = c * (flx - dot * u_hat[0])
                fmy = c * (fly - dot * u_hat[1])
                fmz = c * (flz - dot * u_hat[2])
                fqx = flx - fmx
                fqy = fly - fmy
                fqz = flz - fmz
            else:
                fmx = g_fac * flx
                fmy = g_fac * fly
                fmz = g_fac * flz
                fqx = (1.0 - g_fac) * flx
                fqy = (1.0 - g_fac) * fly
                fqz = (1.0 - g_fac) * flz
            qm_f[q_loc][0] += fqx
            qm_f[q_loc][1] += fqy
            qm_f[q_loc][2] += fqz
            env_f[m_loc][0] += fmx
            env_f[m_loc][1] += fmy
            env_f[m_loc][2] += fmz
        return qm_f, env_f


class SubtractiveONIOMAdapter:
    """Production Subtractive ONIOM ML/MM Adapter:
        `E_total = E_MM(full) + E_ML(sub + LA) - E_MM(sub + LA)`.

    When attached to DynaMol's `MLMMForceServer` (where DynaMol already evaluates `E_MM(full)`
    on CPU/GPU), `__call__` returns the exact ONIOM correction:
        `Delta E = E_ML(sub + LA) - E_MM(sub + LA)`
    with exact `LinkAtomScheme` chain-rule force projection onto QM host & MM boundary atoms
    and optional dynamic electrostatic embedding reaction forces.
    """

    def __init__(
        self,
        ml_sub_fn: Any,
        mm_sub_fn: Any,
        *,
        link_scheme: LinkAtomScheme | None = None,
        embedding: str = "mechanical",
        subset_charges: Sequence[float] | None = None,
        env_cutoff_nm: float | None = None,
        coulomb_scheme: str = "shifted_force",
        eps_rf: float = 78.5,
        include_rf_self_energy: bool = False,
    ) -> None:
        self.ml_sub_fn = ml_sub_fn
        self.mm_sub_fn = mm_sub_fn
        self.link_scheme = link_scheme
        self.embedding = embedding
        self.subset_charges = [float(q) for q in subset_charges] if subset_charges is not None else None
        self.env_cutoff_nm, self.coulomb_scheme, self.eps_rf = _validate_electrostatic_params(
            embedding, env_cutoff_nm, coulomb_scheme, eps_rf
        )
        self.include_rf_self_energy = bool(include_rf_self_energy)

    def __call__(
        self,
        subset_indices: list[int],
        positions_nm: list[tuple[float, float, float]],
        cell6_nm: tuple[float, ...],
        env_indices: list[int] | None = None,
        env_positions_nm: list[tuple[float, float, float]] | None = None,
        env_charges: list[float] | None = None,
    ) -> Any:
        n_qm = len(positions_nm)
        dyn_env = env_indices is not None and env_positions_nm is not None and env_charges is not None
        n_env = len(env_positions_nm) if dyn_env else 0

        if self.link_scheme is not None and self.link_scheme.cut_bonds:
            if not dyn_env:
                raise ValueError("SubtractiveONIOMAdapter with LinkAtomScheme requires SHM v2 dynamic env")
            capped_pos, meta = self.link_scheme.build_capped_positions(
                positions_nm, env_indices, env_positions_nm, cell6_nm
            )
            capped_indices = list(subset_indices) + [
                -int(b[3]) for b in self.link_scheme.cut_bonds
            ]
        else:
            capped_pos = positions_nm
            meta = []
            capped_indices = subset_indices

        e_ml, f_ml, v_ml = self.ml_sub_fn(capped_indices, capped_pos, cell6_nm)
        e_mm, f_mm, v_mm = self.mm_sub_fn(capped_indices, capped_pos, cell6_nm)

        de = float(e_ml) - float(e_mm)
        df_capped = [
            [
                float(f_ml[i][0]) - float(f_mm[i][0]),
                float(f_ml[i][1]) - float(f_mm[i][1]),
                float(f_ml[i][2]) - float(f_mm[i][2]),
            ]
            for i in range(len(capped_pos))
        ]
        v_ml_9 = tuple(float(x) for x in v_ml) if v_ml is not None else (0.0,) * 9
        v_mm_9 = tuple(float(x) for x in v_mm) if v_mm is not None else (0.0,) * 9
        dv = [v_ml_9[k] - v_mm_9[k] for k in range(9)]

        if self.link_scheme is not None and meta:
            qm_f, env_f = self.link_scheme.distribute_forces(df_capped, n_qm, n_env, meta)
        else:
            qm_f = df_capped
            env_f = [[0.0, 0.0, 0.0] for _ in range(n_env)]

        if self.embedding == "electrostatic" and dyn_env and env_positions_nm and env_charges and self.subset_charges:
            cut_excl: set[tuple[int, int]] = set()
            if self.link_scheme is not None:
                for q_local, mm_global, _g, _z in self.link_scheme.cut_bonds:
                    q_global = int(subset_indices[q_local]) if q_local < len(subset_indices) else q_local
                    cut_excl.add((q_global, int(mm_global)))
                    cut_excl.add((int(mm_global), q_global))
            e_el, f_el, ef_el, v_el = _electrostatic_embedding_with_reaction(
                positions_nm,
                self.subset_charges,
                env_positions_nm,
                env_charges,
                cell6_nm,
                cutoff_nm=self.env_cutoff_nm,
                coulomb_scheme=self.coulomb_scheme,
                eps_rf=self.eps_rf,
                subset_indices=subset_indices,
                env_indices=env_indices,
                excluded_pairs=cut_excl,
                include_rf_self_energy=self.include_rf_self_energy,
            )
            de += e_el
            for i in range(n_qm):
                qm_f[i][0] += f_el[i][0]
                qm_f[i][1] += f_el[i][1]
                qm_f[i][2] += f_el[i][2]
            for j in range(n_env):
                env_f[j][0] += ef_el[j][0]
                env_f[j][1] += ef_el[j][1]
                env_f[j][2] += ef_el[j][2]
            for k in range(9):
                dv[k] += v_el[k]

        if dyn_env:
            return de, qm_f, tuple(dv), env_f
        return de, qm_f, tuple(dv)


class AseCalculatorAdapter:
    """Universal ASE Calculator bridge (MACE / Orb / ANI / EMT / any `ase.calculators.calculator.Calculator`)
    for `MLMMForceServer` (SHM v1 & v2).

    Handles exact unit conversion (`nm`/`kJ/mol` <-> `Å`/`eV`), triclinic cell construction,
    optional Voigt stress -> affine virial conversion, and optional dynamic electrostatic embedding.
    """

    def __init__(
        self,
        calculator: Any,
        mapper: TopologyElementMapper | None = None,
        *,
        atomic_numbers: Sequence[int] | None = None,
        pbc: bool | tuple[bool, bool, bool] = True,
        compute_stress: bool = False,
        embedding: str = "mechanical",
        subset_charges: Sequence[float] | None = None,
        env_cutoff_nm: float | None = None,
        coulomb_scheme: str = "shifted_force",
        eps_rf: float = 78.5,
        include_rf_self_energy: bool = False,
    ) -> None:
        self.calculator = calculator
        self.mapper = mapper
        self._explicit_z = [int(z) for z in atomic_numbers] if atomic_numbers is not None else None
        self.pbc = pbc
        self.compute_stress = bool(compute_stress)
        if embedding not in ("mechanical", "electrostatic"):
            raise ValueError(f"Unsupported embedding mode: {embedding}")
        self.embedding = embedding
        self._explicit_subset_charges = (
            [float(q) for q in subset_charges] if subset_charges is not None else None
        )
        self.env_cutoff_nm, self.coulomb_scheme, self.eps_rf = _validate_electrostatic_params(
            embedding, env_cutoff_nm, coulomb_scheme, eps_rf
        )
        self.include_rf_self_energy = bool(include_rf_self_energy)

    def __call__(
        self,
        subset_indices: list[int],
        positions_nm: list[tuple[float, float, float]],
        cell6_nm: tuple[float, ...],
        env_indices: list[int] | None = None,
        env_positions_nm: list[tuple[float, float, float]] | None = None,
        env_charges: list[float] | None = None,
    ) -> Any:
        from ase import Atoms

        if self._explicit_z is not None:
            z_list = list(self._explicit_z)
        elif self.mapper is not None:
            z_list = self.mapper.subset_atomic_numbers(subset_indices)
        else:
            z_list = [6 if i >= 0 else abs(int(i)) for i in subset_indices]

        pos_ang = TopologyElementMapper.positions_nm_to_angstrom(positions_nm)
        cell_ang = TopologyElementMapper.cell6_nm_to_matrix3_angstrom(cell6_nm)
        atoms = Atoms(numbers=z_list, positions=pos_ang, cell=cell_ang, pbc=self.pbc)
        atoms.calc = self.calculator

        energy_kj = float(atoms.get_potential_energy()) * EV_TO_KJ_MOL
        forces_ev_ang = atoms.get_forces()
        forces_kj = TopologyElementMapper.forces_ev_ang_to_kj_mol_nm(forces_ev_ang)
        vir_kj = [0.0] * 9
        if self.compute_stress:
            try:
                stress_voigt = atoms.get_stress(voigt=True)
                vol_ang3 = float(atoms.get_volume())
                # Voigt [xx, yy, zz, yz, xz, xy] in eV/A^3 -> W_ab = 0.5 * V * sigma_ab
                s = [float(x) * 0.5 * vol_ang3 * EV_TO_KJ_MOL for x in stress_voigt]
                vir_kj = [s[0], s[5], s[4], s[5], s[1], s[3], s[4], s[3], s[2]]
            except Exception:
                vir_kj = [0.0] * 9

        dyn_env = env_positions_nm is not None and env_charges is not None
        env_forces_kj = [[0.0, 0.0, 0.0] for _ in range(len(env_positions_nm))] if dyn_env else None
        if self.embedding == "electrostatic" and dyn_env and env_positions_nm and env_charges:
            sub_q = (
                self._explicit_subset_charges
                if self._explicit_subset_charges is not None
                else (
                    self.mapper.subset_charges(subset_indices)
                    if self.mapper is not None
                    else [0.0] * len(subset_indices)
                )
            )
            e_el, f_el, ef_el, v_el = _electrostatic_embedding_with_reaction(
                positions_nm,
                sub_q,
                env_positions_nm,
                env_charges,
                cell6_nm,
                cutoff_nm=self.env_cutoff_nm,
                coulomb_scheme=self.coulomb_scheme,
                eps_rf=self.eps_rf,
                subset_indices=subset_indices,
                env_indices=env_indices,
                include_rf_self_energy=self.include_rf_self_energy,
            )
            energy_kj += e_el
            for i in range(len(forces_kj)):
                forces_kj[i][0] += f_el[i][0]
                forces_kj[i][1] += f_el[i][1]
                forces_kj[i][2] += f_el[i][2]
            for k in range(9):
                vir_kj[k] += v_el[k]
            env_forces_kj = ef_el

        if dyn_env:
            return energy_kj, forces_kj, tuple(vir_kj), env_forces_kj
        return energy_kj, forces_kj, tuple(vir_kj)


class PmeElectrostaticWrapper:
    """SHM ABI v3 callback wrapper coupling an ML/MM potential to long-range SPME
    reciprocal electrostatic potential ``phi_MM(r_i)`` (kJ/(mol*e)) and electric field
    ``E_MM(r_i)`` (kJ/(mol*nm*e)) sampled at each ML subset atom.

    For fixed subset charges ``q_i``, adds:
      - ``U_PME_ML = sum_i q_i * phi_MM(r_i)``
      - ``F_PME_ML[i] = +q_i * E_MM(r_i)``  (since ``E_MM = -grad phi_MM``)

    Can wrap an existing v1/v2 ``base_callback`` (e.g. ``TorchMLIPAdapter`` or
    ``AseCalculatorAdapter``) or run standalone with ``base_callback=None``.
    """

    def __init__(
        self,
        subset_charges: Sequence[float],
        base_callback: Any | None = None,
        *,
        env_cutoff_nm: float | None = None,
        scale: float = 1.0,
        bidirectional: bool = False,
        polarizable_pairs: Sequence[tuple[int, int, float]] | None = None,
    ) -> None:
        self.subset_charges = [float(q) for q in subset_charges]
        self.base_callback = base_callback
        self.env_cutoff_nm = env_cutoff_nm
        self.scale = float(scale)
        self.bidirectional = bool(bidirectional)
        self.polarizable_pairs: list[tuple[int, int, float]] = []
        if polarizable_pairs is not None:
            for i_loc, j_loc, kappa in polarizable_pairs:
                k_val = float(kappa)
                if k_val <= 0.0:
                    raise ValueError(f"polarizable_pairs kappa must be > 0, got {k_val}")
                self.polarizable_pairs.append((int(i_loc), int(j_loc), k_val))
        self.last_pme_phi: list[float] | None = None
        self.last_pme_efield: list[tuple[float, float, float]] | None = None
        self.last_ml_charges: list[float] | None = None

    def __call__(
        self,
        subset_indices: list[int],
        positions_nm: list[tuple[float, float, float]],
        cell6_nm: tuple[float, ...],
        env_indices: list[int] | None = None,
        env_positions_nm: list[tuple[float, float, float]] | None = None,
        env_charges: list[float] | None = None,
        pme_phi: list[float] | None = None,
        pme_efield: list[tuple[float, float, float]] | None = None,
    ) -> Any:
        n_qm = len(positions_nm)
        if len(self.subset_charges) != n_qm:
            raise ValueError(
                f"subset_charges length ({len(self.subset_charges)}) != n_subset ({n_qm})"
            )
        dyn_env = env_indices is not None and env_positions_nm is not None and env_charges is not None
        n_env = len(env_positions_nm) if dyn_env else 0

        if self.base_callback is not None:
            if dyn_env:
                res = self.base_callback(
                    subset_indices, positions_nm, cell6_nm, env_indices, env_positions_nm, env_charges
                )
            else:
                res = self.base_callback(subset_indices, positions_nm, cell6_nm)
            if len(res) == 4:
                e_base, f_base, v_base, ef_base = res
                env_forces = [[float(x[0]), float(x[1]), float(x[2])] for x in ef_base]
            else:
                e_base, f_base, v_base = res
                env_forces = [[0.0, 0.0, 0.0] for _ in range(n_env)]
            energy = float(e_base)
            forces = [[float(x[0]), float(x[1]), float(x[2])] for x in f_base]
            vir9 = [float(x) for x in v_base] if v_base is not None else [0.0] * 9
        else:
            energy = 0.0
            forces = [[0.0, 0.0, 0.0] for _ in range(n_qm)]
            vir9 = [0.0] * 9
            env_forces = [[0.0, 0.0, 0.0] for _ in range(n_env)]

        active_q = [self.scale * q for q in self.subset_charges]
        if pme_phi is not None and pme_efield is not None:
            self.last_pme_phi = list(pme_phi)
            self.last_pme_efield = list(pme_efield)
            for i_loc, j_loc, kappa in self.polarizable_pairs:
                if not (0 <= i_loc < n_qm and 0 <= j_loc < n_qm):
                    raise IndexError(
                        f"polarizable_pairs index ({i_loc}, {j_loc}) out of range 0..{n_qm}"
                    )
                dphi = float(pme_phi[j_loc]) - float(pme_phi[i_loc])
                q_ind = -kappa * dphi
                active_q[j_loc] += q_ind
                active_q[i_loc] -= q_ind
                # Variational polarization internal spring energy: +0.5 * q_ind^2 / kappa
                energy += 0.5 * (q_ind * q_ind) / kappa
            for i in range(n_qm):
                qi = active_q[i]
                energy += qi * float(pme_phi[i])
                forces[i][0] += qi * float(pme_efield[i][0])
                forces[i][1] += qi * float(pme_efield[i][1])
                forces[i][2] += qi * float(pme_efield[i][2])
        self.last_ml_charges = active_q

        if self.bidirectional:
            return energy, forces, tuple(vir9), env_forces, active_q
        if dyn_env:
            return energy, forces, tuple(vir9), env_forces
        return energy, forces, tuple(vir9)


def detect_ort_capi_library(explicit_path: str | Path | None = None) -> Path | None:
    """Locate the native ONNX Runtime shared library without hardcoded machine paths.

    Checks ``explicit_path``, ``DYNAMOL_ONNXRUNTIME_LIB``, ``ORT_DYLIB_PATH``,
    an installed ``onnxruntime`` Python package ``capi/`` directory, ``CONDA_PREFIX``,
    ``VIRTUAL_ENV``, and ``PATH`` / ``LD_LIBRARY_PATH``. Returns ``None`` if unavailable.
    """
    import os

    if sys.platform.startswith("win"):
        lib_names = ("onnxruntime.dll",)
    elif sys.platform == "darwin":
        lib_names = ("libonnxruntime.dylib",)
    else:
        lib_names = ("libonnxruntime.so",)

    candidates: list[Path] = []
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.is_file():
            return p.resolve()
        if p.is_dir():
            for ln in lib_names:
                candidates.append(p / ln)

    for env_key in ("DYNAMOL_ONNXRUNTIME_LIB", "ORT_DYLIB_PATH"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val)
            if p.is_file():
                return p.resolve()
            if p.is_dir():
                for ln in lib_names:
                    candidates.append(p / ln)

    try:
        import onnxruntime as _ort  # type: ignore[import-not-found]

        capi_dir = Path(_ort.__file__).resolve().parent / "capi"
        for ln in lib_names:
            candidates.append(capi_dir / ln)
        if not sys.platform.startswith("win") and capi_dir.is_dir():
            candidates.extend(sorted(capi_dir.glob("libonnxruntime.so*")))
    except Exception:
        pass

    for prefix_env in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        pref = os.environ.get(prefix_env)
        if pref:
            bp = Path(pref)
            for ln in lib_names:
                candidates.append(bp / "Lib" / "site-packages" / "onnxruntime" / "capi" / ln)
                candidates.append(bp / "Library" / "bin" / ln)
                candidates.append(bp / "lib" / ln)

    for path_env in ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        raw_p = os.environ.get(path_env)
        if raw_p:
            for item in raw_p.split(os.pathsep):
                if item:
                    ip = Path(item)
                    for ln in lib_names:
                        candidates.append(ip / ln)

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def resolve_onnx_mlmm_backend(
    model_path: str | Path,
    atoms: Sequence[int],
    *,
    atomic_numbers: Sequence[int] | None = None,
    length_unit: str = "nm",
    energy_unit: str = "kj_mol",
    env_cutoff_nm: float | None = None,
    pme: bool = False,
    subset_charges: Sequence[float] | None = None,
    mlmm_zero_subset_charges: bool = False,
    mlmm_strict_charges: bool = False,
    spme_zero_net_force: bool = False,
    ort_lib_path: str | Path | None = None,
    shm_fallback_path: str | Path | None = None,
    intra_op_threads: int = 1,
    prefer_native: bool = True,
) -> dict[str, Any]:
    """Select in-process ONNX C-ABI execution when available, with graceful SHM fallback.

    Returns a dictionary containing:
      - ``backend``: ``"onnx_cabi"`` or ``"shm_fallback"``
      - ``spec_kwargs``: keyword arguments for ``ExternalForceSpec(...)``
      - ``ort_lib``: resolved ORT shared library path (if ``onnx_cabi``)
      - ``callback``: Python SHM callback (when falling back to SHM v2/v3)
      - ``reason``: human-readable diagnostic explaining backend choice
    """
    import json as _json

    detected = detect_ort_capi_library(ort_lib_path) if prefer_native else None
    cfg_payload: dict[str, Any] = {
        "length_unit": length_unit,
        "energy_unit": energy_unit,
        "pme_enabled": bool(pme),
        "intra_op_threads": int(intra_op_threads),
    }
    if atomic_numbers is not None:
        cfg_payload["atomic_numbers"] = [int(z) for z in atomic_numbers]
    if env_cutoff_nm is not None:
        cfg_payload["env_cutoff_nm"] = float(env_cutoff_nm)
    if detected is not None:
        cfg_payload["ort_lib"] = str(detected)
        return {
            "backend": "onnx_cabi",
            "ort_lib": str(detected),
            "callback": None,
            "reason": f"Using native in-process ORT C-ABI library: {detected}",
            "spec_kwargs": {
                "kind": None,
                "atoms": list(atoms),
                "onnx_path": str(model_path),
                "lib_path": str(detected),
                "config": _json.dumps(cfg_payload),
                "pme": bool(pme),
                "mlmm_zero_subset_charges": bool(mlmm_zero_subset_charges),
                "mlmm_strict_charges": bool(mlmm_strict_charges),
                "spme_zero_net_force": bool(spme_zero_net_force),
            },
        }

    if pme and subset_charges is None:
        raise ValueError(
            "SHM fallback with pme=True requires explicit subset_charges for PmeElectrostaticWrapper (SHM ABI v3)."
        )

    # Graceful fallback to SHM v2/v3 via OnnxMLIPAdapter
    adapter: Any = OnnxMLIPAdapter(
        model_path,
        atomic_numbers=[int(z) for z in (atomic_numbers or [1] * len(atoms))],
        model_length_unit=length_unit,
        model_energy_unit=energy_unit,
        subset_charges=subset_charges,
        env_cutoff_nm=env_cutoff_nm if env_cutoff_nm is not None else 1.2,
    )
    if pme:
        adapter = PmeElectrostaticWrapper(
            subset_charges=subset_charges,
            base_callback=adapter,
            env_cutoff_nm=env_cutoff_nm,
            bidirectional=True,
        )
        abi_ver = EXTERNAL_FORCE_SHM_ABI_V3
    elif env_cutoff_nm is not None:
        abi_ver = EXTERNAL_FORCE_SHM_ABI_V2
    else:
        abi_ver = EXTERNAL_FORCE_ABI_VERSION
    return {
        "backend": "shm_fallback",
        "ort_lib": None,
        "callback": adapter,
        "reason": "Native ORT C-ABI library unavailable or disabled; degrading gracefully to SHM bridge",
        "spec_kwargs": {
            "kind": None,
            "atoms": list(atoms),
            "shm_path": str(shm_fallback_path or "mlmm_onnx_fallback.shm"),
            "abi_version": abi_ver,
            "pme": bool(pme),
            "mlmm_zero_subset_charges": bool(mlmm_zero_subset_charges),
            "mlmm_strict_charges": bool(mlmm_strict_charges),
            "spme_zero_net_force": bool(spme_zero_net_force),
        },
    }
