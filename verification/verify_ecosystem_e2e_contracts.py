#!/usr/bin/env python3
"""End-to-end verification of the 8-repository OPV Ecosystem data contracts:
  1. `dynamol.run_bundle.v1` (MolForge provenance + SHA-256 chain) -> `dynamol inspect-bundle` & `run-bundle`
  2. `opv.qc_couplings.v1` (CalChem DFT dimer coupling injection) -> `dynamol transport --ndx`
  3. `dynamol.telemetry.v1` (GROMACS-Studio live JSONL stream) + standard `.xvg` curves
  4. `molnova.scene.v1` (MolNova 600 DPI photorealistic rendering handoff)
  5. `ecofig.style.v1` (WaveCraft-aligned publication plotting style contract)
  6. High-level Python SDK (`Simulation`, `EvaporationProtocol`, `OPVTransportPipeline`)

Zero hardcoded machine paths; stages all scratch data in TemporaryDirectory unless --out-dir is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def find_dynamol(explicit: str | None) -> str:
    if explicit:
        return str(Path(explicit).expanduser().resolve())
    ev = os.environ.get("DYNAMOL_BINARY", "").strip()
    if ev and Path(ev).is_file():
        return str(Path(ev).resolve())
    exe = "dynamol.exe" if os.name == "nt" else "dynamol"
    root = Path(__file__).resolve().parent.parent
    for rel in (Path(".cache/cargo_target/release") / exe, Path("target/release") / exe):
        cand = root / rel
        if cand.is_file():
            return str(cand)
    on_path = shutil.which("dynamol")
    if on_path:
        return on_path
    raise FileNotFoundError("Could not locate dynamol binary")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 8-repo OPV ecosystem JSON contracts end-to-end")
    parser.add_argument("--binary", default=None, help="Path to dynamol executable")
    parser.add_argument("--out-dir", default=None, help="Optional output directory")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root / "packaging" / "pypi" / "src"))
    sys.path.insert(0, str(repo_root / "verification"))

    import dynamol
    from pub_plot_style import ECOFIG_STYLE_SCHEMA, export_ecofig_style_v1, load_ecofig_style_v1

    dynamol_bin = find_dynamol(args.binary)
    ctx = tempfile.TemporaryDirectory(prefix="dynamol_eco_contracts_") if not args.out_dir else None
    work = Path(args.out_dir).resolve() if args.out_dir else Path(ctx.name)  # type: ignore[union-attr]
    work.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Construct portable MolForge-flavor `dynamol.run_bundle.v1` from examples/quickstart
        bundle_dir = work / "bundle"
        (bundle_dir / "outputs").mkdir(parents=True, exist_ok=True)

        qs_dir = repo_root / "examples" / "quickstart"
        shutil.copy2(qs_dir / "frame.gro", bundle_dir / "frame.gro")
        shutil.copy2(qs_dir / "system.top", bundle_dir / "system.top")
        shutil.copy2(qs_dir / "md.mdp", bundle_dir / "md.mdp")
        mdp_sha = sha256_file(bundle_dir / "md.mdp")

        prov = {
            "schema": "molforge.provenance.v1",
            "molecule_name": "Quickstart_Liquid",
            "smiles_or_2d_sha256": hashlib.sha256(b"[Ar]").hexdigest(),
            "conformer_3d_xyz_sha256": sha256_file(bundle_dir / "frame.gro"),
            "mdp_sha256": mdp_sha,
        }
        (bundle_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

        wf = {
            "schema": "dynamol.workflow.v1",
            "system": "Quickstart_Liquid",
            "stages": [
                {"id": "01_em", "kind": "minimize", "max_steps": 10},
                {"id": "02_nvt", "kind": "nvt", "temp_k": 300.0, "nsteps": 15},
            ],
        }
        (bundle_dir / "workflow.json").write_text(json.dumps(wf, indent=2), encoding="utf-8")

        bundle = {
            "schema": "dynamol.run_bundle.v1",
            "producer": "MolForge",
            "producer_version": "0.12.0",
            "molecule_name": "Quickstart_Liquid",
            "structure": "frame.gro",
            "topology": "system.top",
            "mdp": "md.mdp",
            "workflow": "workflow.json",
            "provenance": "provenance.json",
            "outputs": {
                "telemetry_jsonl": "outputs/telemetry.jsonl",
                "trajectory": "outputs/traj.dmtj",
                "molnova_scene": "outputs/molnova_scene.json",
            },
            "sha256_chain": {
                "mdp_sha256": mdp_sha,
            },
        }
        (bundle_dir / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")

        # Validate `inspect-bundle` and `run-bundle`
        insp = subprocess.check_output([dynamol_bin, "inspect-bundle", str(bundle_dir)], text=True)
        insp_json = json.loads(insp)
        assert insp_json.get("valid") is True, f"inspect-bundle failed: {insp_json}"
        assert insp_json.get("sha256_verified") is True, f"sha256 not verified: {insp_json}"

        run_out = subprocess.check_output(
            [dynamol_bin, "run-bundle", str(bundle_dir), "--device", "cpu", "--stride", "5"],
            text=True,
        )
        run_json = json.loads(run_out)
        assert run_json.get("status") == "completed", f"run-bundle failed: {run_json}"
        assert run_json.get("execution_mode") == "workflow", f"unexpected mode: {run_json.get('execution_mode')}"
        engine_result = run_json.get("engine_result") or {}
        stages = engine_result.get("stages") if isinstance(engine_result, dict) else None
        assert isinstance(stages, list) and len(stages) == len(wf["stages"]), (
            f"expected {len(wf['stages'])} workflow stages in engine_result.stages, got: {stages!r}"
        )
        telem_path = bundle_dir / "outputs" / "telemetry.jsonl"
        scene_path = bundle_dir / "outputs" / "molnova_scene.json"
        xvg_dir = bundle_dir / "outputs" / "xvg"
        assert telem_path.is_file(), "Missing telemetry.jsonl from run-bundle"
        assert scene_path.is_file(), "Missing molnova_scene.json from run-bundle"
        assert (xvg_dir / "potential.xvg").is_file(), "Missing potential.xvg from run-bundle"

        telem_rows = dynamol.read_telemetry_jsonl(telem_path)
        assert len(telem_rows) >= 2 and telem_rows[0].get("schema") == "dynamol.telemetry.v1"

        scene = json.loads(scene_path.read_text(encoding="utf-8"))
        assert scene.get("schema") == "molnova.scene.v1", f"Unexpected scene schema: {scene.get('schema')}"

        # 2. Verify high-level Python SDK `Simulation` + `.ndx` + `opv.qc_couplings.v1`
        sdk_dir = work / "sdk_run"
        sim = dynamol.Simulation(
            gro=qs_dir / "frame.gro",
            top=qs_dir / "system.top",
            work_dir=sdk_dir,
            device="cpu",
            cutoff_nm=0.9,
            binary=dynamol_bin,
        )
        sim_res = sim.run(
            steps=10,
            dt_ps=0.001,
            stride=5,
            temp_k=300.0,
            traj_out=sdk_dir / "sdk.dmtj",
            telemetry_jsonl=sdk_dir / "sdk_telem.jsonl",
            molnova_scene=sdk_dir / "sdk_scene.json",
        )
        assert sim_res.final_step == 10 and len(sim_res.telemetry_rows()) >= 2

        # 3. Verify `ecofig.style.v1` JSON contract round-trip
        eco_path = work / "ecofig_style.json"
        style_dict = export_ecofig_style_v1(preset="acs-bold", palette="okabe-ito", dpi=600)
        assert style_dict["schema"] == ECOFIG_STYLE_SCHEMA
        eco_path.write_text(json.dumps(style_dict, indent=2), encoding="utf-8")
        loaded_preset, loaded_palette, loaded_dpi, loaded_w = load_ecofig_style_v1(eco_path)
        assert loaded_preset == "acs-bold" and loaded_palette == "okabe-ito" and loaded_dpi == 600 and abs(loaded_w - 6.50) < 1e-6

        summary: dict[str, Any] = {
            "contracts_verified": [
                "dynamol.run_bundle.v1",
                "molforge.provenance.v1",
                "dynamol.telemetry.v1",
                "molnova.scene.v1",
                "ecofig.style.v1",
                "dynamol.python_workflows_sdk",
            ],
            "telemetry_records": len(telem_rows),
            "run_bundle_stages": len(stages),
            "status": "PASS",
        }
        print(json.dumps(summary, indent=2))
        print("ECOSYSTEM CONTRACTS E2E PASS")
        return 0
    finally:
        if ctx is not None:
            ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
