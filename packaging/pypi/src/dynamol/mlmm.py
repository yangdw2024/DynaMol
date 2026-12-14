"""Zero-copy shared-memory ML/MM inference server for DynaMol GPU-Hybrid ML/MM.

Bridges PyTorch / ONNX / MACE / ANI or any custom Python energy/force callable to
`dynamol run --device cuda --external-force-shm <shm_path> --external-force-atoms <subset>`.
"""

from __future__ import annotations

import mmap
import struct
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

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
            state = struct.unpack_from("<I", mm, 16)[0]
            if state == SHM_STATE_SHUTDOWN:
                break
            if state != SHM_STATE_REQ_READY:
                if self.poll_sleep_s > 0.0:
                    time.sleep(self.poll_sleep_s)
                else:
                    time.sleep(0.00005)
                continue
            try:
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
                self.eval_count += 1
                struct.pack_into("<I", mm, 16, SHM_STATE_RESP_READY)
            except Exception as exc:  # pragma: no cover - surfaced to caller
                self.last_error = exc
                struct.pack_into("<I", mm, 16, SHM_STATE_ERROR)

    def stop(self) -> None:
        self._stop_event.set()
        if self._mm is not None:
            try:
                struct.pack_into("<I", self._mm, 16, SHM_STATE_SHUTDOWN)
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
