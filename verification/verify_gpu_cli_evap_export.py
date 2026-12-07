"""End-to-end verification of DynaMol v1.1 GPU CLI (`--device cuda`),
live GPU M4 solvent evaporation + hot-rebuild, `dynamol export` (GRO/PDB),
`dynamol analyze` (per-template rho(z), interface contacts, pi-pi peak),
and GPU deterministic checkpoint resume on the 239-atom real OPV NFA thin film.
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys


def run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    return json.loads(proc.stdout)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    exe = root / ".cache" / "cargo_target" / "release" / ("dynamol.exe" if sys.platform == "win32" else "dynamol")
    if not exe.exists():
        raise FileNotFoundError(f"Missing built CLI binary: {exe}")

    fixture_dir = root / ".cache" / "runs" / "round1-opv-239"
    gro = fixture_dir / "frame.gro"
    top = fixture_dir / "system.top"
    if not gro.exists() or not top.exists():
        raise FileNotFoundError(f"Missing isolated 239-atom OPV fixture in {fixture_dir}")

    out_dir = root / ".cache" / "runs" / "v1_1-verify"
    out_dir.mkdir(parents=True, exist_ok=True)

    common = [
        "--gro", str(gro),
        "--top", str(top),
        "--cutoff", "1.2",
        "--spme-grid", "32,32,64",
        "--ewald-zfac", "3.0",
        "--3dc",
        "--z-walls",
        "--wall-type", "c3",
        "--wall-density", "10.0",
        "--wall-r-linpot", "0.2",
    ]

    # 1. CPU f64 vs GPU deterministic f64 single-point
    r_cpu = run_json([str(exe), "run", "--device", "cpu", "--steps", "0", "--print-forces"] + common)
    r_gpu = run_json([str(exe), "run", "--device", "cuda", "--deterministic", "--steps", "0", "--print-forces"] + common)
    u_cpu = r_cpu["initial_energies_kj_mol"]["total_potential"]
    u_gpu = r_gpu["initial_energies_kj_mol"]["total_potential"]
    du = abs(u_cpu - u_gpu)
    fc = r_cpu["initial_forces_kj_mol_nm"]
    fg = r_gpu["initial_forces_kj_mol_nm"]
    rmsd = math.sqrt(
        sum((fc[i][a] - fg[i][a]) ** 2 for i in range(len(fc)) for a in range(3))
        / (3 * len(fc))
    )
    print(f"[1] 239-atom CPU vs GPU-det: dU={du:.3e} kJ/mol, Force RMSD={rmsd:.3e} kJ/(mol*nm)")
    assert du < 1e-6, f"CPU vs GPU dU too large: {du}"
    assert rmsd < 1e-6, f"CPU vs GPU Force RMSD too large: {rmsd}"

    # 2. Live GPU M4 evaporation + hot-rebuild + continuation
    traj = out_dir / "evap239_gpu.dmtj"
    cpt = out_dir / "evap239_gpu.cpt"
    r_evap = run_json(
        [
            str(exe), "run", "--device", "cuda", "--fast",
            "--steps", "15", "--stride", "5",
            "--lincs", "--temp", "300", "--pressure", "1.0", "--semiisotropic",
            "--evap-z", "5.0", "--evap-every", "5", "--evap-template", "CF",
            "--traj-out", str(traj), "--checkpoint-out", str(cpt),
        ]
        + common
    )
    print(
        f"[2] GPU Evap: atoms {r_evap['atoms_initial']} -> {r_evap['atoms_final']}, "
        f"topo_v={r_evap['final_topology_version']}, events={len(r_evap['evaporation_events'])}, "
        f"segs={r_evap['final_segment_counts']}, vram={r_evap['peak_vram_mib']:.1f} MiB"
    )
    assert r_evap["atoms_final"] < r_evap["atoms_initial"], "Expected CF evaporation on GPU"
    assert len(r_evap["evaporation_events"]) >= 1
    assert cpt.exists() and traj.exists()

    # 3. Export multi-version trajectory to GRO & PDB + analyze
    exp_gro = run_json([str(exe), "export", str(traj), "--out", str(out_dir / "evap239"), "--format", "gro", "--gro", str(gro), "--top", str(top)])
    exp_pdb = run_json([str(exe), "export", str(traj), "--out", str(out_dir / "evap239"), "--format", "pdb", "--gro", str(gro), "--top", str(top)])
    ana = run_json([str(exe), "analyze", str(traj), "--top", str(top), "--z-bins", "12"])
    print(
        f"[3] Export GRO={len(exp_gro['exported_files'])} files, PDB={len(exp_pdb['exported_files'])} files; "
        f"Analyze frames={ana['frames']}, pi_pi={ana['pi_pi_stacking_peak']}, "
        f"templates={list(ana['z_density_by_template'].keys())}, "
        f"inter_contacts={ana['inter_template_contacts_lt_0_4nm']}"
    )
    assert len(exp_gro["exported_files"]) >= 2
    assert len(exp_pdb["exported_files"]) >= 2
    for item in exp_gro["exported_files"] + exp_pdb["exported_files"]:
        assert pathlib.Path(item["path"]).exists()
    assert len(ana["z_density_by_template"]) >= 2

    # 4. GPU deterministic checkpoint resume (20 uninterrupted vs 10 + 10)
    cpt10 = out_dir / "gpu_det_10.cpt"
    r20 = run_json([str(exe), "run", "--device", "cuda", "--deterministic", "--steps", "20", "--stride", "10", "--lincs", "--temp", "300", "--seed", "123"] + common)
    _r10a = run_json([str(exe), "run", "--device", "cuda", "--deterministic", "--steps", "10", "--stride", "10", "--lincs", "--temp", "300", "--seed", "123", "--checkpoint-out", str(cpt10)] + common)
    r10b = run_json([str(exe), "resume", "--device", "cuda", "--deterministic", "--steps", "10", "--stride", "10", "--lincs", "--temp", "300", "--seed", "123", "--checkpoint-in", str(cpt10)] + common)
    u20 = r20["trajectory"][-1]["potential_kj"]
    u10b = r10b["trajectory"][-1]["potential_kj"]
    k20 = r20["trajectory"][-1]["kinetic_kj"]
    k10b = r10b["trajectory"][-1]["kinetic_kj"]
    print(f"[4] GPU Resume 20 vs 10+10: dPE={abs(u20 - u10b):.3e} kJ/mol, dKE={abs(k20 - k10b):.3e} kJ/mol")
    assert abs(u20 - u10b) < 1e-8, f"GPU resume dPE too large: {abs(u20 - u10b)}"
    assert abs(k20 - k10b) < 1e-8, f"GPU resume dKE too large: {abs(k20 - k10b)}"

    print("ALL 239-ATOM GPU CLI VERIFICATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
