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

    kind: str = "morse3body"
    atoms: Sequence[int] | None = None  # 1-based global atom indices
    abi_version: int = EXTERNAL_FORCE_ABI_VERSION

    def to_cli_args(self) -> list[str]:
        args = ["--external-force", self.kind]
        if self.atoms:
            args.extend(["--external-force-atoms", ",".join(str(a) for a in self.atoms)])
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
    if any(k in up for k in ("ACC", "BT", "Y6", "BTP", "ITIC", "PCBM", "CLFFCL", "L8BO")):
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
        use_disorder: bool = True,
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
            "--kmc-mode",
            kmc_mode,
            "--eps-r",
            str(eps_r),
        ]
        if not use_disorder:
            extra.append("--no-disorder")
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
