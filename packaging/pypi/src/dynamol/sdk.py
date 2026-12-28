"""Typed Python SDK wrapper around the native Rust/CUDA DynaMol engine."""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from dynamol.cli import ensure_binary

EXTERNAL_FORCE_ABI_VERSION = 1

# C-ABI callback signature matching `dynamol_core::external_force::ExternalForceCallback`
ExternalForceCallbackType = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
)


@dataclass
class ExternalForceSpec:
    """Configuration for a Custom External Force / ML-MM plugin hook."""

    kind: str | None = "morse3body"
    atoms: Sequence[int] | None = None  # 1-based global atom indices
    lib_path: str | Path | None = None  # C-ABI .dll/.so/.dylib plugin (or ORT dylib override with onnx_path)
    shm_path: str | Path | None = None  # Shared-memory path for MLMMForceServer
    onnx_path: str | Path | None = None  # In-process native ONNX Runtime MLIP model path
    config: str | None = None
    abi_version: int = EXTERNAL_FORCE_ABI_VERSION
    pme: bool = False
    mlmm_zero_subset_charges: bool = False
    mlmm_strict_charges: bool = False
    spme_zero_net_force: bool = False

    def to_cli_args(self) -> list[str]:
        args: list[str] = []
        if self.onnx_path is not None:
            args.extend(["--external-force-onnx", str(self.onnx_path)])
            if self.lib_path is not None:
                args.extend(["--external-force-lib", str(self.lib_path)])
        elif self.lib_path is not None:
            args.extend(["--external-force-lib", str(self.lib_path)])
        elif self.shm_path is not None:
            args.extend(["--external-force-shm", str(self.shm_path)])
        elif self.kind:
            args.extend(["--external-force", self.kind])
        if self.config is not None:
            args.extend(["--external-force-config", self.config])
        if self.atoms:
            args.extend(["--external-force-atoms", ",".join(str(a) for a in self.atoms)])
        if self.pme:
            args.append("--external-force-pme")
        if self.mlmm_zero_subset_charges:
            args.append("--mlmm-zero-subset-charges")
        if self.mlmm_strict_charges:
            args.append("--mlmm-strict-charges")
        if self.spme_zero_net_force:
            args.append("--spme-zero-net-force")
        return args


def _infer_element_from_atom_name(atom_name: str) -> str:
    s = "".join(ch for ch in atom_name.strip() if ch.isalpha())
    if not s:
        return "C"
    up = s.upper()
    for two in ("CL", "BR", "SI", "ZN", "FE", "CU", "MG", "NA", "CA", "AL", "SE"):
        if up.startswith(two):
            return two[0] + two[1].lower()
    return up[0]


def _parse_gro(gro_path: Path) -> tuple[list[dict[str, Any]], tuple[float, float, float]]:
    lines = gro_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"malformed .gro file: {gro_path}")
    n_atoms = int(lines[1].strip())
    atoms: list[dict[str, Any]] = []
    for line in lines[2 : 2 + n_atoms]:
        resnr = int(line[0:5].strip())
        resname = line[5:10].strip()
        atomname = line[10:15].strip()
        x = float(line[20:28].strip())
        y = float(line[28:36].strip())
        z = float(line[36:44].strip())
        atoms.append(
            {
                "resnr": resnr,
                "resname": resname,
                "atomname": atomname,
                "element": _infer_element_from_atom_name(atomname),
                "pos_nm": (x, y, z),
            }
        )
    box_parts = lines[2 + n_atoms].split()
    box = (float(box_parts[0]), float(box_parts[1]), float(box_parts[2]))
    return atoms, box


def _mic(dx: float, dy: float, dz: float, box: tuple[float, float, float]) -> tuple[float, float, float]:
    lx, ly, lz = box
    if lx > 0:
        dx -= lx * round(dx / lx)
    if ly > 0:
        dy -= ly * round(dy / ly)
    if lz > 0:
        dz -= lz * round(dz / lz)
    return dx, dy, dz


def _classify_resname(resname: str) -> str:
    up = resname.strip().upper()
    if up in {"CF", "DIO", "CN", "TOL", "CB", "DCB", "SOL", "TIP3P", "H2O", "WAT", "HOH"}:
        return "O"
    if any(k in up for k in ("DON", "PM6", "PBDB", "D18", "PTB7", "P3HT", "J71")):
        return "D"
    if any(k in up for k in ("ACC", "BT", "Y6", "BTP", "ITIC", "PCBM", "L8BO")):
        return "A"
    return "O"


class DynaMolEngine:
    """Programmatic Python interface to `dynamol` MD, analysis, WHAM, FEP/TI, and transport workflows."""

    def __init__(self, binary: str | Path | None = None) -> None:
        self.binary: Path = Path(binary).resolve() if binary else ensure_binary()

    def _exec_json(self, args: list[str]) -> dict[str, Any]:
        proc = subprocess.run(
            [str(self.binary), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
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
        metad: bool = False,
        cv: str = "dist",
        cv_atoms: Sequence[int] | None = None,
        hill_height: float = 1.2,
        hill_width: float = 0.1,
        biasfactor: float = 10.0,
        pace: int = 100,
        metad_hills: str | Path | None = None,
        metad_fes: str | Path | None = None,
        lambda_vdw: float | None = None,
        lambda_coul: float | None = None,
        sc_alpha: float = 0.5,
        sc_power: int = 1,
        couple_moltype: str | None = None,
        dhdl_out: str | Path | None = None,
        external_force: ExternalForceSpec | None = None,
        mlmm_zero_subset_charges: bool = False,
        mlmm_strict_charges: bool = False,
        spme_zero_net_force: bool = False,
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
        if metad:
            args.extend(
                [
                    "--metad",
                    "--cv",
                    cv,
                    "--hill-height",
                    str(hill_height),
                    "--hill-width",
                    str(hill_width),
                    "--biasfactor",
                    str(biasfactor),
                    "--pace",
                    str(pace),
                ]
            )
            if cv_atoms:
                args.extend(["--cv-atoms", ",".join(str(a) for a in cv_atoms)])
            if metad_hills is not None:
                args.extend(["--metad-hills", str(metad_hills)])
            if metad_fes is not None:
                args.extend(["--metad-fes", str(metad_fes)])
        if lambda_vdw is not None:
            args.extend(["--lambda-vdw", str(lambda_vdw)])
        if lambda_coul is not None:
            args.extend(["--lambda-coul", str(lambda_coul)])
        if lambda_vdw is not None or lambda_coul is not None or dhdl_out is not None:
            args.extend(["--sc-alpha", str(sc_alpha), "--sc-power", str(sc_power)])
        if couple_moltype:
            args.extend(["--couple-moltype", couple_moltype])
        if dhdl_out is not None:
            args.extend(["--dhdl-out", str(dhdl_out)])
        if external_force is not None:
            args.extend(external_force.to_cli_args())
        if mlmm_zero_subset_charges and "--mlmm-zero-subset-charges" not in args:
            args.append("--mlmm-zero-subset-charges")
        if mlmm_strict_charges and "--mlmm-strict-charges" not in args:
            args.append("--mlmm-strict-charges")
        if spme_zero_net_force and "--spme-zero-net-force" not in args:
            args.append("--spme-zero-net-force")
        if extra_args:
            args.extend(extra_args)
        return self._exec_json(args)

    def wham(
        self,
        inputs: str | Path | Sequence[str | Path],
        *,
        temp: float = 300.0,
        bins: int = 60,
        boot: int = 50,
        periodic: float | None = None,
        out_csv: str | Path | None = None,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        args = ["wham", "--temp", str(temp), "--bins", str(bins), "--boot", str(boot)]
        if isinstance(inputs, (str, Path)):
            args.extend(["--inputs", str(inputs)])
        else:
            for item in inputs:
                args.extend(["--inputs", str(item)])
        if periodic is not None:
            args.extend(["--periodic", str(periodic)])
        if out_csv is not None:
            args.extend(["--out", str(out_csv)])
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
        kmc_mode: str = "all",
        eps_r: float = 3.0,
        e_field_v_cm: float | None = None,
        use_disorder: bool = True,
        polarizable: bool = False,
        dynamic_coulomb: bool = False,
        dynamic_disorder: bool = False,
        vib_spectrum: bool = False,
        tlt_kpm_threshold: int | None = None,
        tlt_kpm_order: int | None = None,
        tlt_kpm_vectors: int | None = None,
        tlt_temps: Sequence[float] | None = None,
        ct_sep_nm: float | None = None,
        coupling_json: str | Path | None = None,
        csv_dir: str | Path | None = None,
        extra_args: Sequence[str] | None = None,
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
            "--kmc-mode",
            kmc_mode,
            "--eps-r",
            str(eps_r),
        ]
        if e_field_v_cm is not None:
            extra.extend(["--efield", str(e_field_v_cm)])
        if not use_disorder:
            extra.append("--no-disorder")
        if polarizable:
            extra.append("--polarizable")
        if dynamic_coulomb:
            extra.append("--dynamic-coulomb")
        if dynamic_disorder:
            extra.append("--dynamic-disorder")
        if vib_spectrum:
            extra.append("--vib-spectrum")
        if tlt_kpm_threshold is not None:
            extra.extend(["--tlt-kpm-threshold", str(int(tlt_kpm_threshold))])
        if tlt_kpm_order is not None:
            extra.extend(["--tlt-kpm-order", str(int(tlt_kpm_order))])
        if tlt_kpm_vectors is not None:
            extra.extend(["--tlt-kpm-vectors", str(int(tlt_kpm_vectors))])
        if tlt_temps is not None:
            extra.extend(["--tlt-temps", ",".join(str(float(t)) for t in tlt_temps)])
        if ct_sep_nm is not None:
            extra.extend(["--ct-sep-nm", str(float(ct_sep_nm))])
        if coupling_json is not None:
            extra.extend(["--coupling-json", str(coupling_json)])
        if extra_args:
            extra.extend(extra_args)
        return self.analyze(
            traj,
            top,
            eq_skip=eq_skip,
            csv_dir=csv_dir,
            morphology_adv=True,
            transport=True,
            extra_args=extra,
        )

    def export_kmc_pairs(
        self,
        gro: str | Path,
        out_dir: str | Path,
        *,
        cutoff_nm: float = 0.55,
        max_pairs: int = 24,
        pair_types: Sequence[str] = ("DA", "AA", "DD"),
        v0_default_ev: float = 0.05,
        beta_nm_inv: float = 5.0,
    ) -> dict[str, Any]:
        """Extract nearest-neighbor D-A / A-A / D-D dimers as MIC-unwrapped `.xyz` files
        for CalChem / Gaussian electronic coupling (`V_ij`) and reorganization energy (`lambda`)
        calculations, along with a ready-to-fill `coupling_template.json`."""
        gro_p = Path(gro)
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        atoms, box = _parse_gro(gro_p)

        # Group atoms into molecules by contiguous (resnr, resname)
        mols: list[dict[str, Any]] = []
        for atom in atoms:
            key = (atom["resnr"], atom["resname"])
            if not mols or mols[-1]["key"] != key:
                mols.append(
                    {
                        "mol_id": len(mols),
                        "key": key,
                        "resname": atom["resname"],
                        "role": _classify_resname(atom["resname"]),
                        "atoms": [],
                    }
                )
            mols[-1]["atoms"].append(atom)

        # Unwrap each molecule around its first atom & compute COM and bounding radius
        active_mols = [m for m in mols if m["role"] in {"D", "A"}]
        for m in active_mols:
            r0 = m["atoms"][0]["pos_nm"]
            unwrapped = []
            sx = sy = sz = 0.0
            for a in m["atoms"]:
                dx, dy, dz = _mic(
                    a["pos_nm"][0] - r0[0],
                    a["pos_nm"][1] - r0[1],
                    a["pos_nm"][2] - r0[2],
                    box,
                )
                ux, uy, uz = r0[0] + dx, r0[1] + dy, r0[2] + dz
                unwrapped.append((a["element"], ux, uy, uz))
                sx += ux
                sy += uy
                sz += uz
            n_a = len(unwrapped)
            cx, cy, cz = sx / n_a, sy / n_a, sz / n_a
            rb = max(
                math.sqrt((u[1] - cx) ** 2 + (u[2] - cy) ** 2 + (u[3] - cz) ** 2)
                for u in unwrapped
            )
            m["unwrapped"] = unwrapped
            m["heavy_xyz"] = [(x, y, z) for el, x, y, z in unwrapped if el != "H"] or [
                (x, y, z) for _, x, y, z in unwrapped
            ]
            m["com"] = (cx, cy, cz)
            m["r_bound"] = rb

        try:
            import numpy as _np
        except ImportError:
            _np = None
        if _np is not None:
            for m in active_mols:
                m["heavy_np"] = _np.asarray(m["heavy_xyz"], dtype=_np.float64)

        allowed = {pt.upper() for pt in pair_types}
        candidates: list[tuple[float, str, dict[str, Any], dict[str, Any], tuple[float, float, float]]] = []
        rc2 = cutoff_nm * cutoff_nm
        for i in range(len(active_mols)):
            mi = active_mols[i]
            for j in range(i + 1, len(active_mols)):
                mj = active_mols[j]
                pt = "".join(sorted([mi["role"], mj["role"]]))
                # Normalize "AD" -> "DA"
                if pt == "AD":
                    pt = "DA"
                if pt not in allowed:
                    continue
                dc = _mic(
                    mj["com"][0] - mi["com"][0],
                    mj["com"][1] - mi["com"][1],
                    mj["com"][2] - mi["com"][2],
                    box,
                )
                r_com = math.sqrt(dc[0] ** 2 + dc[1] ** 2 + dc[2] ** 2)
                if r_com > mi["r_bound"] + mj["r_bound"] + cutoff_nm:
                    continue
                shift = (
                    (mi["com"][0] + dc[0]) - mj["com"][0],
                    (mi["com"][1] + dc[1]) - mj["com"][1],
                    (mi["com"][2] + dc[2]) - mj["com"][2],
                )
                if _np is not None:
                    a_arr = mi["heavy_np"]
                    b_arr = mj["heavy_np"] + _np.asarray(shift, dtype=_np.float64)
                    diff = a_arr[:, None, :] - b_arr[None, :, :]
                    min_d2 = float(_np.min(_np.sum(diff * diff, axis=-1)))
                else:
                    min_d2 = float("inf")
                    sx_s, sy_s, sz_s = shift
                    for xi, yi, zi in mi["heavy_xyz"]:
                        for xj, yj, zj in mj["heavy_xyz"]:
                            d2 = (xj + sx_s - xi) ** 2 + (yj + sy_s - yi) ** 2 + (zj + sz_s - zi) ** 2
                            if d2 < min_d2:
                                min_d2 = d2
                                if min_d2 <= 0.09:
                                    break
                        if min_d2 <= 0.09:
                            break
                if min_d2 <= rc2:
                    candidates.append((math.sqrt(min_d2), pt, mi, mj, shift))

        candidates.sort(key=lambda item: item[0])
        exported = []
        coupling_template: dict[str, Any] = {
            "pair_couplings_ev": {},
            "template_v0_ev": {},
            "site_energies_ev": {},
            "lambda_hole_ev": 0.20,
            "lambda_elec_ev": 0.25,
        }
        for rank, (d_min, pt, mi, mj, shift) in enumerate(candidates[:max_pairs]):
            pair_key = f"{mi['mol_id']}-{mj['mol_id']}"
            xyz_name = f"pair_{rank:03d}_{pt}_{pair_key}.xyz"
            xyz_path = out_p / xyz_name
            tot_atoms = len(mi["unwrapped"]) + len(mj["unwrapped"])
            lines = [
                str(tot_atoms),
                f"{pt} dimer {pair_key} ({mi['resname']}-{mj['resname']}) min_dist_nm={d_min:.4f}",
            ]
            # Write Angstroms (standard XYZ for CalChem / Gaussian / ORCA)
            for el, x, y, z in mi["unwrapped"]:
                lines.append(f"{el:2s} {x * 10.0:12.6f} {y * 10.0:12.6f} {z * 10.0:12.6f}")
            for el, x, y, z in mj["unwrapped"]:
                lines.append(
                    f"{el:2s} {(x + shift[0]) * 10.0:12.6f} {(y + shift[1]) * 10.0:12.6f} {(z + shift[2]) * 10.0:12.6f}"
                )
            xyz_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            v_est = v0_default_ev * math.exp(-beta_nm_inv * d_min)
            coupling_template["pair_couplings_ev"][pair_key] = round(v_est, 6)
            exported.append(
                {
                    "rank": rank,
                    "pair_key": pair_key,
                    "pair_type": pt,
                    "res_i": mi["resname"],
                    "res_j": mj["resname"],
                    "min_dist_nm": round(d_min, 5),
                    "xyz_file": xyz_name,
                    "estimated_v_ev": round(v_est, 6),
                }
            )

        template_path = out_p / "coupling_template.json"
        template_path.write_text(json.dumps(coupling_template, indent=2), encoding="utf-8")
        manifest = {
            "source_gro": str(gro_p),
            "cutoff_nm": cutoff_nm,
            "num_exported_pairs": len(exported),
            "coupling_template": str(template_path),
            "pairs": exported,
        }
        (out_p / "pairs_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def import_qc_couplings(
        self,
        qc_dir: str | Path,
        *,
        pairs_manifest: str | Path | None = None,
        out_json: str | Path | None = None,
        default_lambda_hole_ev: float = 0.20,
        default_lambda_elec_ev: float = 0.25,
    ) -> dict[str, Any]:
        """Parse CalChem (.json/.log) and Gaussian 16 (.log/.out) dimer outputs to build `coupling.json`.

        Extracts:
        - Explicit electronic coupling `V_ij` (eV) from CalChem JSON/log or dimer coupling keywords
        - Energy-splitting-in-dimer (ESID) `V_ij = 0.5 * |E_HOMO - E_HOMO-1|` (DD) or
          `0.5 * |E_LUMO+1 - E_LUMO|` (AA) from Gaussian `Alpha occ./virt. eigenvalues`
        - Reorganization energies `lambda_hole_ev` / `lambda_elec_ev` when present
        """
        import re

        ha_to_ev = 27.211386245988
        qc_p = Path(qc_dir).resolve()
        manifest_pairs: dict[str, dict[str, Any]] = {}
        manifest_path = Path(pairs_manifest).resolve() if pairs_manifest else (qc_p / "pairs_manifest.json")
        if manifest_path.exists():
            mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in mdata.get("pairs", []):
                manifest_pairs[str(item["pair_key"])] = item

        pair_couplings_ev: dict[str, float] = {}
        site_energies_ev: dict[str, float] = {}
        lambda_hole_ev = default_lambda_hole_ev
        lambda_elec_ev = default_lambda_elec_ev
        parsed_files: list[str] = []

        pair_key_re = re.compile(r"pair_\d+_(DD|AA|DA)_(\d+-\d+)", re.IGNORECASE)
        v_ev_re = re.compile(
            r"(?:V_ij|H_ab|J_eff|electronic_coupling_ev|transfer_integral_ev)\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
            re.IGNORECASE,
        )
        lam_h_re = re.compile(
            r"lambda_hole(?:_ev)?\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
            re.IGNORECASE,
        )
        lam_e_re = re.compile(
            r"lambda_elec(?:_ev)?\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
            re.IGNORECASE,
        )

        for fpath in sorted(qc_p.iterdir()):
            if not fpath.is_file():
                continue
            ext = fpath.suffix.lower()
            if ext not in {".json", ".log", ".out"}:
                continue
            if fpath.name in {"pairs_manifest.json", "coupling_template.json", "coupling.json"}:
                continue
            text = fpath.read_text(encoding="utf-8", errors="replace")
            m_pk = pair_key_re.search(fpath.name)
            pair_type = m_pk.group(1).upper() if m_pk else "DD"
            pair_key = m_pk.group(2) if m_pk else None

            if ext == ".json":
                try:
                    jdata = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(jdata, dict):
                    continue
                parsed_files.append(fpath.name)
                if "lambda_hole_ev" in jdata:
                    lambda_hole_ev = float(jdata["lambda_hole_ev"])
                if "lambda_elec_ev" in jdata:
                    lambda_elec_ev = float(jdata["lambda_elec_ev"])
                if "site_energies_ev" in jdata and isinstance(jdata["site_energies_ev"], dict):
                    for k, v in jdata["site_energies_ev"].items():
                        site_energies_ev[str(k)] = float(v)
                if "pair_couplings_ev" in jdata and isinstance(jdata["pair_couplings_ev"], dict):
                    for k, v in jdata["pair_couplings_ev"].items():
                        pair_couplings_ev[str(k)] = abs(float(v))
                pk = str(jdata.get("pair_key") or pair_key or "")
                j_pt = str(jdata.get("pair_type") or pair_type).upper()
                if pk:
                    if "v_ij_ev" in jdata:
                        pair_couplings_ev[pk] = abs(float(jdata["v_ij_ev"]))
                    elif "electronic_coupling_ev" in jdata:
                        pair_couplings_ev[pk] = abs(float(jdata["electronic_coupling_ev"]))
                    elif "homo_ev" in jdata and "homo_minus_1_ev" in jdata and j_pt == "DD":
                        pair_couplings_ev[pk] = 0.5 * abs(
                            float(jdata["homo_ev"]) - float(jdata["homo_minus_1_ev"])
                        )
                    elif "lumo_ev" in jdata and "lumo_plus_1_ev" in jdata and (j_pt == "AA" or "pair_type" not in jdata):
                        pair_couplings_ev[pk] = 0.5 * abs(
                            float(jdata["lumo_plus_1_ev"]) - float(jdata["lumo_ev"])
                        )
                    elif isinstance(jdata.get("orbitals"), list) and jdata["orbitals"]:
                        occ_e = [
                            float(o["energy_hartree"])
                            for o in jdata["orbitals"]
                            if float(o.get("occupation", 0.0)) > 0.5 and "energy_hartree" in o
                        ]
                        virt_e = [
                            float(o["energy_hartree"])
                            for o in jdata["orbitals"]
                            if float(o.get("occupation", 0.0)) <= 0.5 and "energy_hartree" in o
                        ]
                        if j_pt == "AA" and len(virt_e) >= 2:
                            pair_couplings_ev[pk] = 0.5 * abs(virt_e[1] - virt_e[0]) * ha_to_ev
                        elif len(occ_e) >= 2:
                            pair_couplings_ev[pk] = 0.5 * abs(occ_e[-1] - occ_e[-2]) * ha_to_ev
                continue

            # Parse Gaussian 16 / CalChem text .log/.out
            parsed_files.append(fpath.name)
            mlh = lam_h_re.search(text)
            if mlh:
                lambda_hole_ev = float(mlh.group(1))
            mle = lam_e_re.search(text)
            if mle:
                lambda_elec_ev = float(mle.group(1))
            if not pair_key:
                continue
            mv = v_ev_re.search(text)
            if mv:
                pair_couplings_ev[pair_key] = abs(float(mv.group(1)))
                continue

            # Gaussian orbital eigenvalues (ESID) from the FINAL population analysis block only
            num_re = re.compile(r"[-+]?\d+\.\d+")
            occ_vals: list[float] = []
            virt_vals: list[float] = []
            in_pop_block = False
            for line in text.splitlines():
                if "Population analysis using the SCF density" in line or "Orbital symmetries:" in line:
                    occ_vals = []
                    virt_vals = []
                    in_pop_block = True
                    continue
                if "Alpha  occ. eigenvalues --" in line:
                    if not in_pop_block and virt_vals:
                        occ_vals = []
                        virt_vals = []
                    in_pop_block = True
                    part = line.split("--", 1)[1]
                    occ_vals.extend(float(x) for x in num_re.findall(part))
                elif "Alpha virt. eigenvalues --" in line:
                    part = line.split("--", 1)[1]
                    virt_vals.extend(float(x) for x in num_re.findall(part))
            if pair_type == "DD" and len(occ_vals) >= 2:
                pair_couplings_ev[pair_key] = round(0.5 * abs(occ_vals[-1] - occ_vals[-2]) * ha_to_ev, 6)
            elif pair_type == "AA" and len(virt_vals) >= 2:
                pair_couplings_ev[pair_key] = round(0.5 * abs(virt_vals[1] - virt_vals[0]) * ha_to_ev, 6)

        result = {
            "pair_couplings_ev": pair_couplings_ev,
            "template_v0_ev": {},
            "site_energies_ev": site_energies_ev,
            "lambda_hole_ev": round(lambda_hole_ev, 6),
            "lambda_elec_ev": round(lambda_elec_ev, 6),
            "source_qc_files": parsed_files,
            "matched_manifest_pairs": sum(1 for k in pair_couplings_ev if k in manifest_pairs),
        }
        out_path = Path(out_json).resolve() if out_json else (qc_p / "coupling.json")
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    def mbar(
        self,
        inputs: Sequence[str | Path],
        *,
        method: str = "mbar",
        temp: float = 300.0,
        boot: int = 50,
        discard_frac: float = 0.0,
        out_csv: str | Path | None = None,
        out_json: str | Path | None = None,
    ) -> dict[str, Any]:
        args = [
            "mbar",
            "--inputs",
            ",".join(str(p) for p in inputs),
            "--method",
            method,
            "--temp",
            str(temp),
            "--boot",
            str(boot),
            "--discard-frac",
            str(discard_frac),
        ]
        if out_csv is not None:
            args.extend(["--out-csv", str(out_csv)])
        if out_json is not None:
            args.extend(["--out-json", str(out_json)])
        return self._exec_json(args)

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

    def remd(
        self,
        gro: str | Path,
        top: str | Path,
        *,
        mode: str = "tremd",
        temps: Sequence[float] | None = None,
        lambdas: Sequence[float] | None = None,
        coul_lambdas: Sequence[float] | None = None,
        alchemical_atoms: str | Sequence[int] | None = None,
        alchemical_resname: str | None = None,
        vdw_only: bool = False,
        steps: int = 1000,
        exchange_every: int = 50,
        dt: float = 0.002,
        temp: float = 300.0,
        tau_t: float = 0.5,
        cutoff: float = 1.2,
        no_spme: bool = False,
        constraints: str = "none",
        device: str = "cpu",
        fast: bool = False,
        nstcouple: int | None = None,
        umbrella_centers: Sequence[float] | None = None,
        umbrella_k: float | None = None,
        umbrella_group: str | None = None,
        umbrella_ref: str | None = None,
        solute_group: str | None = None,
        seed: int = 42,
        out_dir: str | Path | None = None,
        unk_out: str | Path | None = None,
        csv_out: str | Path | None = None,
        json_out: str | Path | None = None,
        threads: int | None = None,
        checkpoint_in: str | Path | None = None,
        checkpoint_out: str | Path | None = None,
        demux_out: str | Path | None = None,
        demux_format: str = "both",
        extra_args: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Run native Replica Exchange MD (`dynamol remd`: T-REMD or alchemical lambda-HREX)."""
        import tempfile

        tmp_ctx = None
        if json_out is None:
            if out_dir is not None:
                json_p = Path(out_dir).resolve() / "remd_summary.json"
            else:
                tmp_ctx = tempfile.TemporaryDirectory()
                json_p = Path(tmp_ctx.name) / "remd_summary.json"
        else:
            json_p = Path(json_out).resolve()

        args: list[str] = [
            "remd",
            "--gro",
            str(Path(gro).resolve()),
            "--top",
            str(Path(top).resolve()),
            "--mode",
            mode,
            "--steps",
            str(steps),
            "--exchange-every",
            str(exchange_every),
            "--dt",
            str(dt),
            "--temp",
            str(temp),
            "--tau-t",
            str(tau_t),
            "--cutoff",
            str(cutoff),
            "--constraints",
            constraints,
            "--device",
            device,
            "--seed",
            str(seed),
            "--json-out",
            str(json_p),
        ]
        if temps is not None:
            args += ["--temps", ",".join(str(t) for t in temps)]
        if lambdas is not None:
            args += ["--lambdas", ",".join(str(l) for l in lambdas)]
        if coul_lambdas is not None:
            args += ["--coul-lambdas", ",".join(str(l) for l in coul_lambdas)]
        if alchemical_atoms is not None:
            if isinstance(alchemical_atoms, str):
                args += ["--alchemical-atoms", alchemical_atoms]
            else:
                args += ["--alchemical-atoms", ",".join(str(int(a)) for a in alchemical_atoms)]
        if alchemical_resname is not None:
            args += ["--alchemical-resname", alchemical_resname]
        if vdw_only:
            args.append("--vdw-only")
        if no_spme:
            args.append("--no-spme")
        if fast:
            args.append("--fast")
        if nstcouple is not None:
            args += ["--nstcouple", str(int(nstcouple))]
        if umbrella_centers is not None:
            args += ["--umbrella-centers", ",".join(str(z) for z in umbrella_centers)]
        if umbrella_k is not None:
            args += ["--umbrella-k", str(umbrella_k)]
        if umbrella_group is not None:
            args += ["--umbrella-group", umbrella_group]
        if umbrella_ref is not None:
            args += ["--umbrella-ref", umbrella_ref]
        if solute_group is not None:
            args += ["--solute-group", solute_group]
        if out_dir is not None:
            args += ["--out-dir", str(Path(out_dir).resolve())]
        if unk_out is not None:
            args += ["--unk-out", str(Path(unk_out).resolve())]
        if csv_out is not None:
            args += ["--csv-out", str(Path(csv_out).resolve())]
        if threads is not None:
            args += ["--threads", str(int(threads))]
        if checkpoint_in is not None:
            args += ["--checkpoint-in", str(Path(checkpoint_in).resolve())]
        if checkpoint_out is not None:
            args += ["--checkpoint-out", str(Path(checkpoint_out).resolve())]
        if demux_out is not None:
            args += ["--demux-out", str(Path(demux_out).resolve()), "--demux-format", demux_format]
        if extra_args:
            args.extend(extra_args)

        try:
            proc = subprocess.run(
                [str(self.binary), *args],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"dynamol remd exited with code {proc.returncode}:\n{proc.stderr or proc.stdout}"
                )
            return json.loads(json_p.read_text(encoding="utf-8"))
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
