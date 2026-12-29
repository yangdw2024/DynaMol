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


class StageResults(dict[str, SimulationResult]):
    """Dictionary of multi-stage MD results supporting both canonical keys
    (`minimize`, `evaporation`, `annealing`) and concise aliases (`em`, `evap`, `anneal`).
    """

    _ALIASES = {
        "em": "minimize",
        "min": "minimize",
        "evap": "evaporation",
        "anneal": "annealing",
    }

    def _canon(self, key: str) -> str:
        return self._ALIASES.get(key, key)

    def __getitem__(self, key: str) -> SimulationResult:
        return super().__getitem__(self._canon(key))

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return super().__contains__(self._canon(key))
        return super().__contains__(key)

    def get(self, key: str, default: Any = None) -> Any:
        return super().get(self._canon(key), default)


@dataclass
class Simulation:
    """High-level object-oriented wrapper around `dynamol run`."""

    gro: Path | str
    top: Path | str
    work_dir: Path | str = Path("dynamol_run")
    device: str = "auto"
    fast: bool = True
    cutoff_nm: float = 1.0
    spme_grid: tuple[int, int, int] | None = None
    dispcorr: str = "enerpres"
    include_dirs: Sequence[Path | str] = field(default_factory=tuple)
    defines: Mapping[str, str] = field(default_factory=dict)
    binary: Path | str | None = None

    def __post_init__(self) -> None:
        import re
        import shutil

        self.gro = Path(self.gro).resolve()
        self.top = Path(self.top).resolve()
        self.work_dir = Path(self.work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        # Mirror relative `.itp` includes and sibling `ff/` into `work_dir` so generated
        # post-evaporation `.top` files inside `work_dir` remain 100% self-contained.
        src_dir = self.top.parent
        if src_dir != self.work_dir:
            for itp in src_dir.glob("*.itp"):
                dst = self.work_dir / itp.name
                if not dst.exists():
                    shutil.copy2(itp, dst)
            ff_src = src_dir / "ff"
            ff_dst = self.work_dir / "ff"
            if ff_src.is_dir():
                shutil.copytree(ff_src, ff_dst, dirs_exist_ok=True)
            try:
                top_txt = self.top.read_text(encoding="utf-8", errors="replace")
                for rel_inc in re.findall(r'^\s*#include\s+"([^"]+)"', top_txt, flags=re.MULTILINE):
                    inc_p = Path(rel_inc)
                    if not inc_p.is_absolute() and ".." not in inc_p.parts:
                        cand = src_dir / inc_p
                        dst_inc = self.work_dir / inc_p
                        if cand.is_file() and not dst_inc.exists():
                            dst_inc.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(cand, dst_inc)
            except OSError:
                pass
        # Automatically include sibling `ff/` force-field directory if present next to `top`
        auto_incs: list[Path | str] = list(self.include_dirs)
        ff_sibling = self.top.parent / "ff"
        if ff_sibling.is_dir() and all(Path(p).resolve() != ff_sibling for p in auto_incs):
            auto_incs.append(ff_sibling)
        if all(Path(p).resolve() != self.top.parent for p in auto_incs):
            auto_incs.append(self.top.parent)
        self.include_dirs = tuple(auto_incs)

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
        out_gro = Path(gro_out).resolve() if gro_out else Path(self.work_dir) / "minimized.gro"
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
        proc = subprocess.run(
            cmd,
            cwd=str(self.work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"DynaMol minimize failed: {proc.stderr or proc.stdout}")
        return SimulationResult(raw=json.loads(proc.stdout), gro_out=out_gro, top_out=Path(self.top))

    def evaporate(self, protocol: EvaporationProtocol) -> StageResults:
        """Execute a multi-stage `EvaporationProtocol` (EM -> In-Situ Evaporation -> 2D Annealing)."""
        return protocol.execute(self)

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
        else:
            cmd.append("--no-barostat")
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

        proc = subprocess.run(
            cmd,
            cwd=str(self.work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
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
        atoms_list, box_nm = _parse_gro(Path(self.gro))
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

    def execute(self, sim: Simulation) -> StageResults:
        wdir = Path(sim.work_dir)
        em = sim.minimize(steps=60, gro_out=wdir / "stage1_em.gro")
        assert em.gro_out is not None
        sim_evap = Simulation(
            gro=em.gro_out,
            top=sim.top,
            work_dir=wdir,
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
            gro_out=wdir / "stage2_evap.gro",
            top_out=wdir / "stage2_evap.top",
            traj_out=wdir / "stage2_evap.dmtj",
            telemetry_jsonl=wdir / "stage2_evap_telemetry.jsonl",
        )
        assert evap.gro_out is not None and evap.top_out is not None
        sim_ann = Simulation(
            gro=evap.gro_out,
            top=evap.top_out,
            work_dir=wdir,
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
            gro_out=wdir / "stage3_annealed.gro",
            traj_out=wdir / "stage3_annealed.dmtj",
            telemetry_jsonl=wdir / "stage3_anneal_telemetry.jsonl",
            xvg_dir=wdir / "xvg",
            molnova_scene=wdir / "molnova_scene.json",
        )
        return StageResults({"minimize": em, "evaporation": evap, "annealing": anneal})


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

    def summary(self) -> str:
        """Return a human-readable scientific summary of morphology and transport observables."""
        dp = self.morphology_adv.get("domain_purity", {})
        ed = self.morphology_adv.get("energetic_disorder", {})
        ex = self.morphology_adv.get("exciton_dynamics", {})
        bp = self.morphology_adv.get("bipolar_device_proxy", {})
        tlt = self.tlt
        lines = [
            "=== DynaMol OPV Morphology & Quantum Transport Summary ===",
            f"  Domain Purity / Interface : purity={dp.get('mean_domain_purity', 0.0):.4f}, "
            f"D/A area={dp.get('da_interface_area_nm2', 0.0):.3f} nm^2",
            f"  Polarizable Disorder (eV) : donor_sigma={ed.get('donor_sigma_e_pol_ev', ed.get('donor_sigma_e_ev', 0.0)):.4f}, "
            f"acceptor_sigma={ed.get('acceptor_sigma_e_pol_ev', ed.get('acceptor_sigma_e_ev', 0.0)):.4f}",
            f"  300 K KPM-TLT mu_iso      : hole={self.hole_mu_tlt_iso:.3e} cm^2/Vs, "
            f"electron={self.elec_mu_tlt_iso:.3e} cm^2/Vs (mu_h/mu_e={self.mobility_ratio_h_over_e:.3f})",
            f"  300 K KPM-TLT mu_z        : hole={float(tlt.get('hole_mu_tlt_z_cm2_vs', 0.0)):.3e} cm^2/Vs, "
            f"electron={float(tlt.get('elec_mu_tlt_z_cm2_vs', 0.0)):.3e} cm^2/Vs",
        ]
        if ex:
            lines.append(
                f"  Exciton Diffusion         : L_D={float(ex.get('exciton_diffusion_length_nm', 0.0)):.3f} nm, "
                f"eta_CT={float(ex.get('ct_dissociation_yield', ex.get('eta_ct', 0.0))):.4f}"
            )
        if bp:
            lines.append(
                f"  3D Bipolar ToF kMC        : t_transit={float(bp.get('mean_transit_time_ns', bp.get('t_transit_ns', 0.0))):.3f} ns, "
                f"recombined_frac={float(bp.get('recombined_fraction', bp.get('recombined_frac', 0.0))):.4f}"
            )
        if self.csv_dir:
            lines.append(f"  Origin CSV Directory      : {self.csv_dir}")
        return "\n".join(lines)


@dataclass
class OPVTransportPipeline:
    """High-level wrapper around `dynamol transport` supporting `.ndx` groups, DFT FMO scaling,
    Marcus-Levich-Jortner interfacial recombination, and CalChem couplings.
    """

    top: Path | str
    donor_templates: Sequence[str] = field(default_factory=tuple)
    acceptor_templates: Sequence[str] = field(default_factory=tuple)
    ndx: Path | str | None = None
    donor_group: str | None = None
    acceptor_group: str | None = None
    coupling_model: str = "fmo"
    fmo_scale_hole: float = 1.0
    fmo_scale_elec: float = 1.0
    coupling_json: Path | str | None = None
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
    bipolar_k_rec0: float | None = None
    bipolar_rec_lambda_ev: float = 0.30
    bipolar_rec_dg_ev: float = -1.35
    bipolar_rec_j_ev: float = 0.005
    include_dirs: Sequence[Path | str] = field(default_factory=tuple)
    binary: Path | str | None = None

    def run(self, traj: Path | str, csv_dir: Path | str | None = None) -> TransportReport:
        exe = str(Path(self.binary).resolve()) if self.binary else str(ensure_binary())
        top_resolved = Path(self.top).resolve()
        cmd = [
            exe,
            "transport",
            str(Path(traj).resolve()),
            "--top",
            str(top_resolved),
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
        if self.fmo_scale_hole != 1.0:
            cmd.extend(["--fmo-scale-hole", str(self.fmo_scale_hole)])
        if self.fmo_scale_elec != 1.0:
            cmd.extend(["--fmo-scale-elec", str(self.fmo_scale_elec)])
        if self.bipolar_k_rec0 is not None:
            cmd.extend(["--bipolar-k-rec0", str(self.bipolar_k_rec0)])
        else:
            cmd.extend(
                [
                    "--bipolar-rec-lambda",
                    str(self.bipolar_rec_lambda_ev),
                    "--bipolar-rec-dg",
                    str(self.bipolar_rec_dg_ev),
                    "--bipolar-rec-j",
                    str(self.bipolar_rec_j_ev),
                ]
            )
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
        incs = list(self.include_dirs)
        if (top_resolved.parent / "ff").is_dir():
            incs.append(top_resolved.parent / "ff")
        for inc in incs:
            cmd.extend(["--include-dir", str(Path(inc).resolve())])
        csv_p = Path(csv_dir).resolve() if csv_dir else None
        if csv_p:
            csv_p.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--csv-dir", str(csv_p)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"DynaMol transport failed: {proc.stderr or proc.stdout}")
        return TransportReport(raw=json.loads(proc.stdout), csv_dir=csv_p)


def _resolve_binary(binary: str | Path | None = None) -> str:
    return str(Path(binary).resolve()) if binary is not None else str(ensure_binary())


def doctor(binary: str | Path | None = None) -> str:
    """Run DynaMol's offline 3-stage CPU/CUDA environment & physics self-test (`dynamol doctor`)."""
    bin_path = _resolve_binary(binary)
    proc = subprocess.run(
        [bin_path, "doctor"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"DynaMol doctor failed: {proc.stderr or proc.stdout}")
    return proc.stdout


def convert_structure(
    src: str | Path,
    dst: str | Path,
    *,
    binary: str | Path | None = None,
) -> dict[str, Any]:
    """Convert single-frame molecular structures between `.gro`, `.pdb` (with `CRYST1`), and `.xyz`."""
    bin_path = _resolve_binary(binary)
    proc = subprocess.run(
        [bin_path, "convert", str(Path(src).resolve()), str(Path(dst).resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"DynaMol convert failed: {proc.stderr or proc.stdout}")
    return dict(json.loads(proc.stdout))


def make_ndx(
    structure: str | Path,
    out: str | Path,
    *,
    groups: dict[str, list[str]] | None = None,
    binary: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a GROMACS `.ndx` atom-group file from a `.gro` or `.pdb` structure."""
    bin_path = _resolve_binary(binary)
    cmd = [
        bin_path,
        "make-ndx",
        "--gro",
        str(Path(structure).resolve()),
        "--out",
        str(Path(out).resolve()),
    ]
    for name, residues in (groups or {}).items():
        cmd.extend(["--group", f"{name}={','.join(residues)}"])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"DynaMol make-ndx failed: {proc.stderr or proc.stdout}")
    return dict(json.loads(proc.stdout))


@dataclass
class FreeEnergyReport:
    """Structured output of `ReplicaExchangeWorkflow` (`T-REMD`, `REST2`, `HREX`, `REUS` -> `MBAR`/`WHAM`)."""

    mode: str
    remd_raw: dict[str, Any]
    out_dir: Path
    mbar_raw: dict[str, Any] | None = None

    @property
    def mean_acceptance_rate(self) -> float:
        adj = self.remd_raw.get("adjacent_acceptance_rates")
        if isinstance(adj, list) and adj:
            return sum(float(x) for x in adj) / len(adj)
        return float(self.remd_raw.get("mean_acceptance_rate", 0.0))

    @property
    def total_dg_kj_mol(self) -> float | None:
        """Free-energy change from state 0 (``lambda=0``, coupled) to state K-1 (``lambda=1``, decoupled).

        For alchemical hydration where ``lambda=0`` is the solvated solute and ``lambda=1`` is the
        decoupled gas-phase state, ``Delta G_hyd = -total_dg_kj_mol``.
        """
        if not self.mbar_raw:
            return None
        val = self.mbar_raw.get("total_dg_kj_mol", self.mbar_raw.get("total_delta_g_kj_mol"))
        return float(val) if val is not None else None

    @property
    def total_dg_err_kj_mol(self) -> float | None:
        if not self.mbar_raw:
            return None
        val = self.mbar_raw.get("total_dg_err_kj_mol", self.mbar_raw.get("total_delta_g_err_kj_mol"))
        return float(val) if val is not None else None


@dataclass
class ReplicaExchangeWorkflow:
    """High-level Python workflow for native multi-replica enhanced sampling
    (`tremd`, `rest2`, `hrex`, `reus`) with automated `MBAR` free-energy analysis.
    """

    gro: str | Path
    top: str | Path
    mode: str = "hrex"
    work_dir: str | Path = "dynamol_remd"
    device: str = "auto"
    fast: bool = False
    cutoff_nm: float = 0.9
    dt_ps: float = 0.002
    steps: int = 2000
    exchange_every: int = 50
    temp_k: float = 300.0
    temps_k: Sequence[float] = ()
    lambdas: Sequence[float] = ()
    coul_lambdas: Sequence[float] = ()
    vdw_only: bool = False
    alchemical_resname: str | None = None
    alchemical_atoms: str | None = None
    solute_group: str | None = None
    umbrella_centers: Sequence[float] = ()
    umbrella_k: float | None = None
    constraints: str = "none"
    seed: int = 20261228
    binary: str | Path | None = None

    def run(self, *, run_mbar: bool = True, mbar_discard_frac: float = 0.2) -> FreeEnergyReport:
        bin_path = _resolve_binary(self.binary)
        out_dir = Path(self.work_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_device = "cuda" if self.device == "auto" else self.device
        if self.device == "auto":
            import shutil

            if shutil.which("nvidia-smi") is None:
                resolved_device = "cpu"
        cmd = [
            bin_path,
            "remd",
            "--mode",
            self.mode,
            "--device",
            resolved_device,
            "--gro",
            str(Path(self.gro).resolve()),
            "--top",
            str(Path(self.top).resolve()),
            "--cutoff",
            str(self.cutoff_nm),
            "--dt",
            str(self.dt_ps),
            "--steps",
            str(self.steps),
            "--exchange-every",
            str(self.exchange_every),
            "--temp",
            str(self.temp_k),
            "--constraints",
            self.constraints,
            "--seed",
            str(self.seed),
            "--out-dir",
            str(out_dir),
        ]
        if self.fast and resolved_device != "cpu":
            cmd.append("--fast")
        if self.vdw_only:
            cmd.append("--vdw-only")
        if self.temps_k:
            cmd.extend(["--temps", ",".join(str(t) for t in self.temps_k)])
        if self.lambdas:
            cmd.extend(["--lambdas", ",".join(str(x) for x in self.lambdas)])
        if self.coul_lambdas:
            cmd.extend(["--coul-lambdas", ",".join(str(x) for x in self.coul_lambdas)])
        if self.alchemical_resname:
            cmd.extend(["--alchemical-resname", self.alchemical_resname])
        if self.alchemical_atoms:
            cmd.extend(["--alchemical-atoms", self.alchemical_atoms])
        if self.solute_group:
            cmd.extend(["--solute-group", self.solute_group])
        if self.umbrella_centers:
            cmd.extend(["--umbrella-centers", ",".join(str(z) for z in self.umbrella_centers)])
        if self.umbrella_k is not None:
            cmd.extend(["--umbrella-k", str(self.umbrella_k)])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"DynaMol remd failed: {proc.stderr or proc.stdout}")
        summary_path = out_dir / "remd_summary.json"
        remd_raw = (
            dict(json.loads(summary_path.read_text(encoding="utf-8")))
            if summary_path.is_file()
            else {"stdout": proc.stdout.strip()}
        )

        mbar_raw: dict[str, Any] | None = None
        u_nk_path = out_dir / "u_nk.json"
        if run_mbar and self.mode == "hrex" and u_nk_path.is_file():
            mproc = subprocess.run(
                [
                    bin_path,
                    "mbar",
                    "--inputs",
                    str(u_nk_path),
                    "--method",
                    "mbar",
                    "--temp",
                    str(self.temp_k),
                    "--discard-frac",
                    str(mbar_discard_frac),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if mproc.returncode != 0:
                raise RuntimeError(f"DynaMol mbar failed: {mproc.stderr or mproc.stdout}")
            mbar_raw = dict(json.loads(mproc.stdout))

        return FreeEnergyReport(mode=self.mode, remd_raw=remd_raw, out_dir=out_dir, mbar_raw=mbar_raw)
