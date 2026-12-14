"""Typed Python SDK wrapper around the native Rust/CUDA DynaMol engine."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from dynamol.cli import ensure_binary


class DynaMolEngine:
    """Programmatic Python interface to `dynamol` MD, analysis, and transport workflows."""

    def __init__(self, binary: str | Path | None = None) -> None:
        self.binary: Path = Path(binary).resolve() if binary else ensure_binary()

    def _exec_json(self, args: list[str]) -> dict[str, Any]:
        proc = subprocess.run(
            [str(self.binary), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"dynamol exited with code {proc.returncode}:\n{proc.stderr or proc.stdout}"
            )
        return json.loads(proc.stdout)

    def run(
        self,
        gro: str | Path,
        top: str | Path,
        *,
        device: str = "cpu",
        fast: bool = False,
        steps: int = 0,
        dt: float = 0.001,
        cutoff: float = 1.0,
        spme_grid: tuple[int, int, int] = (32, 32, 32),
        constraints: str | None = None,
        hmr: float | None = None,
        temp: float | None = None,
        pressure: float | None = None,
        traj_out: str | Path | None = None,
        gro_out: str | Path | None = None,
        pull_z: float | None = None,
        pull_k: float | None = None,
        pull_group: str | None = None,
        pull_ref: str | None = None,
        pmf_out: str | Path | None = None,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        args = [
            "run",
            "--device",
            device,
            "--gro",
            str(gro),
            "--top",
            str(top),
            "--steps",
            str(steps),
            "--dt",
            str(dt),
            "--cutoff",
            str(cutoff),
            "--spme-grid",
            f"{spme_grid[0]},{spme_grid[1]},{spme_grid[2]}",
        ]
        if fast:
            args.append("--fast")
        if constraints:
            args.extend(["--constraints", constraints])
        if hmr is not None:
            args.extend(["--hmr", str(hmr)])
        if temp is not None:
            args.extend(["--temp", str(temp)])
        if pressure is not None:
            args.extend(["--pressure", str(pressure)])
        if traj_out is not None:
            args.extend(["--traj-out", str(traj_out)])
        if gro_out is not None:
            args.extend(["--gro-out", str(gro_out)])
        if pull_z is not None:
            args.extend(["--pull-z", str(pull_z)])
        if pull_k is not None:
            args.extend(["--pull-k", str(pull_k)])
        if pull_group:
            args.extend(["--pull-group", pull_group])
        if pull_ref:
            args.extend(["--pull-ref", pull_ref])
        if pmf_out is not None:
            args.extend(["--pmf-out", str(pmf_out)])
        if extra_args:
            args.extend(extra_args)
        return self._exec_json(args)

    def analyze(
        self,
        traj: str | Path,
        top: str | Path | None = None,
        *,
        eq_skip: float = 0.0,
        csv_dir: str | Path | None = None,
        morphology_adv: bool = False,
        transport: bool = False,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        args = ["analyze", str(traj), "--eq-skip", str(eq_skip)]
        if top is not None:
            args.extend(["--top", str(top)])
        if csv_dir is not None:
            args.extend(["--csv-dir", str(csv_dir)])
        if morphology_adv:
            args.append("--morphology-adv")
        if transport:
            args.append("--transport")
        if extra_args:
            args.extend(extra_args)
        return self._exec_json(args)

    def transport(
        self,
        traj: str | Path,
        top: str | Path,
        *,
        eq_skip: float = 0.2,
        lambda_hole: float = 0.20,
        lambda_elec: float = 0.25,
        v0: float = 0.05,
        beta: float = 5.0,
        coupling_json: str | Path | None = None,
        csv_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        extra = [
            "--lambda-hole",
            str(lambda_hole),
            "--lambda-elec",
            str(lambda_elec),
            "--v0",
            str(v0),
            "--beta",
            str(beta),
        ]
        if coupling_json is not None:
            extra.extend(["--coupling-json", str(coupling_json)])
        return self.analyze(
            traj,
            top,
            eq_skip=eq_skip,
            csv_dir=csv_dir,
            morphology_adv=True,
            transport=True,
            extra_args=extra,
        )

    def rerun(
        self,
        traj: str | Path,
        gro: str | Path,
        top: str | Path,
        *,
        device: str = "cpu",
        fast: bool = False,
        csv_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        args = [
            "rerun",
            str(traj),
            "--gro",
            str(gro),
            "--top",
            str(top),
            "--device",
            device,
        ]
        if fast:
            args.append("--fast")
        if csv_dir is not None:
            args.extend(["--csv-dir", str(csv_dir)])
        return self._exec_json(args)

    def inspect(self, gro: str | Path, top: str | Path) -> dict[str, Any]:
        return self._exec_json(["inspect", "--gro", str(gro), "--top", str(top)])
