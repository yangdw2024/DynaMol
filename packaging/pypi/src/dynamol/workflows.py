"""High-level object-oriented Python workflows for DynaMol (`Simulation`,
`EvaporationProtocol`, `OPVTransportPipeline`) with zero-copy optional interop
for ASE Atoms and pandas DataFrames.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from dynamol.cli import ensure_binary
from dynamol.sdk import _parse_gro


def read_telemetry_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Parse `dynamol.telemetry.v1` JSONL stream into a list of typed dictionaries."""
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def telemetry_to_dataframe(path: str | Path) -> Any:
    """Load `dynamol.telemetry.v1` JSONL into a `pandas.DataFrame` (lazy pandas import)."""
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("pandas is required for telemetry_to_dataframe(); install with `pip install pandas`") from exc
    return pd.DataFrame(read_telemetry_jsonl(path))


@dataclass
class SimulationResult:
    """Structured output of a DynaMol MD stage."""

    raw: dict[str, Any]
    gro_out: Path | None = None
    top_out: Path | None = None
    traj_out: Path | None = None
    telemetry_jsonl: Path | None = None
    xvg_dir: Path | None = None
    molnova_scene: Path | None = None

    @property
    def ns_per_day(self) -> float:
        return float(self.raw.get("ns_per_day", 0.0))

    @property
    def final_step(self) -> int:
        return int(self.raw.get("final_step", 0))

    @property
    def final_box_nm(self) -> list[float]:
        return [float(x) for x in self.raw.get("final_box_diag_nm", [])]

    def telemetry_rows(self) -> list[dict[str, Any]]:
        if self.telemetry_jsonl is None or not self.telemetry_jsonl.is_file():
            return []
        return read_telemetry_jsonl(self.telemetry_jsonl)


@dataclass
class Simulation:
    """High-level object-oriented wrapper around `dynamol run`."""

    gro: Path
    top: Path
    work_dir: Path
    device: str = "auto"
    fast: bool = True
    cutoff_nm: float = 1.0
    spme_grid: tuple[int, int, int] | None = None
    dispcorr: str = "enerpres"
    include_dirs: Sequence[Path | str] = field(default_factory=tuple)
    defines: Mapping[str, str] = field(default_factory=dict)
    binary: Path | str | None = None

    def __post_init__(self) -> None:
        self.gro = Path(self.gro).resolve()
        self.top = Path(self.top).resolve()
        self.work_dir = Path(self.work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def _exe(self) -> str:
        return str(Path(self.binary).resolve()) if self.binary else str(ensure_binary())

    def _resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        from dynamol.cli import _has_local_nvidia_gpu

        return "cuda" if _has_local_nvidia_gpu() else "cpu"

    def _base_args(self, device: str) -> list[str]:
        args = [
            self._exe(),
            "run",
            "--device",
            device,
            "--gro",
            str(self.gro),
            "--top",
            str(self.top),
            "--cutoff",
            str(self.cutoff_nm),
            "--dispcorr",
            self.dispcorr,
        ]
        if self.spme_grid is not None:
            args.extend(["--spme-grid", ",".join(str(g) for g in self.spme_grid)])
        for inc in self.include_dirs:
            args.extend(["--include-dir", str(Path(inc).resolve())])
        for k, v in self.defines.items():
            args.extend(["--define", f"{k}={v}" if v else k])
        if device == "cuda" and self.fast:
            args.append("--fast")
        return args

    def minimize(self, steps: int = 80, step_nm: float = 0.005, gro_out: Path | str | None = None) -> SimulationResult:
        out_gro = Path(gro_out).resolve() if gro_out else self.work_dir / "minimized.gro"
        cmd = [
            *self._base_args(self._resolved_device()),
            "--minimize-steps",
            str(steps),
            "--minimize-step-nm",
            str(step_nm),
            "--steps",
            "0",
            "--gro-out",
            str(out_gro),
        ]
        proc = subprocess.run(cmd, cwd=str(self.work_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"DynaMol minimize failed: {proc.stderr or proc.stdout}")
        return SimulationResult(raw=json.loads(proc.stdout), gro_out=out_gro, top_out=self.top)

    def run(
        self,
        *,
        steps: int,
        dt_ps: float = 0.002,
        stride: int = 25,
        temp_k: float | None = 300.0,
        temp_end_k: float | None = None,
        tau_t_ps: float = 0.2,
        pressure_bar: float | None = None,
        tau_p_ps: float = 1.0,
        barostat: str = "isotropic",
        lincs: bool = False,
        hmr: float | None = None,
        slab_3dc: bool = False,
        z_walls: bool = False,
        ewald_zfac: float | None = None,
        evap_z_nm: float | None = None,
        evap_every: int = 25,
        evap_template: str | None = None,
        seed: int = 42,
        stage_name: str = "md",
        gro_out: Path | str | None = None,
        top_out: Path | str | None = None,
        traj_out: Path | str | None = None,
        telemetry_jsonl: Path | str | None = None,
        xvg_dir: Path | str | None = None,
        molnova_scene: Path | str | None = None,
    ) -> SimulationResult:
        cmd = [
            *self._base_args(self._resolved_device()),
            "--steps",
            str(steps),
            "--dt",
            str(dt_ps),
            "--stride",
            str(stride),
            "--seed",
            str(seed),
            "--telemetry-stage",
            stage_name,
        ]
        if temp_k is not None:
            cmd.extend(["--temp", str(temp_k), "--tau-t", str(tau_t_ps)])
        if temp_end_k is not None:
            cmd.extend(["--temp-end", str(temp_end_k)])
        if pressure_bar is not None:
            cmd.extend(["--pressure", str(pressure_bar), "--tau-p", str(tau_p_ps)])
            if barostat == "anisotropic-xy":
                cmd.append("--anisotropic-xy")
            elif barostat == "semiisotropic":
                cmd.append("--semiisotropic")
            elif barostat == "anisotropic":
                cmd.append("--anisotropic")
        if lincs:
            cmd.append("--lincs")
        if hmr is not None:
            cmd.extend(["--hmr", str(hmr)])
        if slab_3dc:
            cmd.append("--3dc")
        if z_walls:
            cmd.append("--z-walls")
        if ewald_zfac is not None:
            cmd.extend(["--ewald-zfac", str(ewald_zfac)])
        if evap_z_nm is not None:
            cmd.extend(["--evap-z", str(evap_z_nm), "--evap-every", str(evap_every)])
            if evap_template:
                cmd.extend(["--evap-template", evap_template])

        gro_p = Path(gro_out).resolve() if gro_out else None
        top_p = Path(top_out).resolve() if top_out else None
        traj_p = Path(traj_out).resolve() if traj_out else None
        telem_p = Path(telemetry_jsonl).resolve() if telemetry_jsonl else None
        xvg_p = Path(xvg_dir).resolve() if xvg_dir else None
        scene_p = Path(molnova_scene).resolve() if molnova_scene else None

        if gro_p:
            cmd.extend(["--gro-out", str(gro_p)])
        if top_p:
            cmd.extend(["--top-out", str(top_p)])
        if traj_p:
            cmd.extend(["--traj-out", str(traj_p)])
        if telem_p:
            cmd.extend(["--telemetry-jsonl", str(telem_p)])
        if xvg_p:
            cmd.extend(["--xvg-out", str(xvg_p)])
        if scene_p:
            cmd.extend(["--molnova-scene", str(scene_p)])

        proc = subprocess.run(cmd, cwd=str(self.work_dir), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"DynaMol run ({stage_name}) failed: {proc.stderr or proc.stdout}")
        return SimulationResult(
            raw=json.loads(proc.stdout),
            gro_out=gro_p,
            top_out=top_p,
            traj_out=traj_p,
            telemetry_jsonl=telem_p,
            xvg_dir=xvg_p,
            molnova_scene=scene_p,
        )

    def to_ase_atoms(self) -> Any:
        """Convert the current `.gro` frame to an `ase.Atoms` object (lazy ASE import)."""
        try:
            from ase import Atoms  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("ase is required for to_ase_atoms(); install with `pip install ase`") from exc
        atoms_list, box_nm = _parse_gro(self.gro)
        symbols = [a["element"] for a in atoms_list]
        positions_ang = [[c * 10.0 for c in a["pos_nm"]] for a in atoms_list]
        cell_ang = [b * 10.0 for b in box_nm]
        return Atoms(symbols=symbols, positions=positions_ang, cell=cell_ang, pbc=True)


@dataclass
class EvaporationProtocol:
    """Declarative OPV thin-film processing pipeline: EM -> In-Situ Evaporation -> 2D Annealing."""

    evap_z_nm: float
    evap_template: str = "CF"
    evap_steps: int = 1000
    evap_temp_k: float = 330.0
    evap_every: int = 25
    anneal_steps: int = 500
    anneal_temp_start_k: float = 350.0
    anneal_temp_end_k: float = 300.0
    dt_ps: float = 0.001
    ewald_zfac: float = 3.0
    lincs: bool = True

    def execute(self, sim: Simulation) -> dict[str, SimulationResult]:
        em = sim.minimize(steps=60, gro_out=sim.work_dir / "stage1_em.gro")
        assert em.gro_out is not None
        sim_evap = Simulation(
            gro=em.gro_out,
            top=sim.top,
            work_dir=sim.work_dir,
            device=sim.device,
            fast=sim.fast,
            cutoff_nm=sim.cutoff_nm,
            spme_grid=sim.spme_grid,
            dispcorr=sim.dispcorr,
            include_dirs=sim.include_dirs,
            defines=sim.defines,
            binary=sim.binary,
        )
        evap = sim_evap.run(
            steps=self.evap_steps,
            dt_ps=self.dt_ps,
            temp_k=self.evap_temp_k,
            lincs=self.lincs,
            slab_3dc=True,
            z_walls=True,
            ewald_zfac=self.ewald_zfac,
            evap_z_nm=self.evap_z_nm,
            evap_every=self.evap_every,
            evap_template=self.evap_template,
            stage_name="evaporation",
            gro_out=sim.work_dir / "stage2_evap.gro",
            top_out=sim.work_dir / "stage2_evap.top",
            traj_out=sim.work_dir / "stage2_evap.dmtj",
            telemetry_jsonl=sim.work_dir / "stage2_evap_telemetry.jsonl",
        )
        assert evap.gro_out is not None and evap.top_out is not None
        sim_ann = Simulation(
            gro=evap.gro_out,
            top=evap.top_out,
            work_dir=sim.work_dir,
            device=sim.device,
            fast=sim.fast,
            cutoff_nm=sim.cutoff_nm,
            spme_grid=sim.spme_grid,
            dispcorr=sim.dispcorr,
            include_dirs=sim.include_dirs,
            defines=sim.defines,
            binary=sim.binary,
        )
        anneal = sim_ann.run(
            steps=self.anneal_steps,
            dt_ps=self.dt_ps,
            temp_k=self.anneal_temp_start_k,
            temp_end_k=self.anneal_temp_end_k,
            pressure_bar=1.0,
            barostat="anisotropic-xy",
            lincs=self.lincs,
            slab_3dc=True,
            z_walls=True,
            ewald_zfac=self.ewald_zfac,
            stage_name="annealing_2d",
            gro_out=sim.work_dir / "stage3_annealed.gro",
            traj_out=sim.work_dir / "stage3_annealed.dmtj",
            telemetry_jsonl=sim.work_dir / "stage3_anneal_telemetry.jsonl",
            xvg_dir=sim.work_dir / "xvg",
            molnova_scene=sim.work_dir / "molnova_scene.json",
        )
        return {"minimize": em, "evaporation": evap, "annealing": anneal}


@dataclass
class TransportReport:
    """Structured multiscale OPV morphology and quantum charge-transport result."""

    raw: dict[str, Any]
    csv_dir: Path | None = None

    @property
    def morphology_adv(self) -> dict[str, Any]:
        return dict(self.raw.get("morphology_adv", {}))

    @property
    def tlt(self) -> dict[str, Any]:
        return dict(self.morphology_adv.get("dynamic_disorder_tlt", {}))

    @property
    def hole_mu_tlt_iso(self) -> float:
        return float(self.tlt.get("hole_mu_tlt_iso_cm2_vs", 0.0))

    @property
    def elec_mu_tlt_iso(self) -> float:
        return float(self.tlt.get("elec_mu_tlt_iso_cm2_vs", 0.0))

    @property
    def mobility_ratio_h_over_e(self) -> float:
        e = self.elec_mu_tlt_iso
        return self.hole_mu_tlt_iso / e if e > 0.0 else 0.0


@dataclass
class OPVTransportPipeline:
    """High-level wrapper around `dynamol transport` supporting `.ndx` groups and CalChem couplings."""

    top: Path
    donor_templates: Sequence[str] = field(default_factory=tuple)
    acceptor_templates: Sequence[str] = field(default_factory=tuple)
    ndx: Path | None = None
    donor_group: str | None = None
    acceptor_group: str | None = None
    coupling_model: str = "fmo"
    coupling_json: Path | None = None
    polarizable: bool = True
    dynamic_coulomb: bool = True
    electrode_images: bool = True
    dynamic_disorder: bool = True
    mode_specific_tlt: bool = True
    vib_spectrum: bool = True
    kmc_mode: str = "all"
    kmc_carriers: int = 16
    kmc_steps: int = 60
    e_field_v_cm: float = 5.0e5
    include_dirs: Sequence[Path | str] = field(default_factory=tuple)
    binary: Path | str | None = None

    def run(self, traj: Path | str, csv_dir: Path | str | None = None) -> TransportReport:
        exe = str(Path(self.binary).resolve()) if self.binary else str(ensure_binary())
        cmd = [
            exe,
            "transport",
            str(Path(traj).resolve()),
            "--top",
            str(Path(self.top).resolve()),
            "--coupling-model",
            self.coupling_model,
            "--kmc-mode",
            self.kmc_mode,
            "--kmc-carriers",
            str(self.kmc_carriers),
            "--kmc-steps",
            str(self.kmc_steps),
            "--e-field",
            str(self.e_field_v_cm),
        ]
        if self.donor_templates:
            cmd.extend(["--donor-templates", ",".join(self.donor_templates)])
        if self.acceptor_templates:
            cmd.extend(["--acceptor-templates", ",".join(self.acceptor_templates)])
        if self.ndx is not None:
            cmd.extend(["--ndx", str(Path(self.ndx).resolve())])
        if self.donor_group:
            cmd.extend(["--donor-group", self.donor_group])
        if self.acceptor_group:
            cmd.extend(["--acceptor-group", self.acceptor_group])
        if self.coupling_json is not None:
            cmd.extend(["--coupling-json", str(Path(self.coupling_json).resolve())])
        if self.polarizable:
            cmd.append("--polarizable")
        if self.dynamic_coulomb:
            cmd.append("--dynamic-coulomb")
        cmd.append("--electrode-images" if self.electrode_images else "--no-electrode-images")
        if self.dynamic_disorder:
            cmd.append("--dynamic-disorder")
        cmd.append("--mode-specific-tlt" if self.mode_specific_tlt else "--no-mode-specific-tlt")
        if self.vib_spectrum:
            cmd.append("--vib-spectrum")
        for inc in self.include_dirs:
            cmd.extend(["--include-dir", str(Path(inc).resolve())])
        csv_p = Path(csv_dir).resolve() if csv_dir else None
        if csv_p:
            csv_p.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--csv-dir", str(csv_p)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"DynaMol transport failed: {proc.stderr or proc.stdout}")
        return TransportReport(raw=json.loads(proc.stdout), csv_dir=csv_p)
