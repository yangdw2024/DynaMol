"""Generate and replay double-precision GROMACS references for molecular NVE."""

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

from compare_gromacs import call
from generate_molecular_reference import MDP, sha


DT_PS = 0.001
STEPS = 32
CASES = ("explicit-force-switch", "generated-skew")
REPLAY_FILES = ("frame.gro", "system.top", "a.itp", "b.itp", "nve.mdp",
                "positions.xvg", "velocities.xvg", "energies.xvg")
ENERGIES = {
    "Potential": "potential_kj_mol",
    "Kinetic En.": "kinetic_kj_mol",
    "Total Energy": "total_kj_mol",
}
# Absolute diagnostic bounds for short double-precision trajectories, including
# the decimal export precision of gmx traj -fp / gmx energy -dp.
BOUNDS = {
    "positions_nm": 5e-11,
    "velocities_nm_ps": 5e-11,
    **{key: 1e-9 for key in ENERGIES.values()},
}


def write_frame(source, destination):
    lines = source.read_text().splitlines()
    for i in range(int(lines[1])):
        # Nonzero center-of-mass motion deliberately moves a site across a face.
        velocity = (-1.4 + 0.017 * i, 0.023 * (i % 5 - 2), -0.019 * (i % 3 - 1))
        lines[i + 2] += "".join(f"{v:10.6f}" for v in velocity)
    destination.write_text("\n".join(lines) + "\n", encoding="ascii")


def generate(gmx, output, fixtures):
    output.mkdir(parents=True, exist_ok=False)
    version = call(str(gmx), output, "version", ["--version"])
    if not (re.search(r"GROMACS version:\s+2026\.3\b", version)
            and re.search(r"Precision:\s+double\b", version)):
        raise ValueError("expected GROMACS 2026.3 double")
    manifest = {"engine": "GROMACS 2026.3 double", "binary_sha256": sha(gmx), "cases": {}}
    for case in CASES:
        folder = output / case
        folder.mkdir()
        write_frame(fixtures / case / "frame.gro", folder / "frame.gro")
        for name in ("system.top", "a.itp", "b.itp"):
            shutil.copyfile(fixtures / case / name, folder / name)
        mdp = MDP.format(modifier="Force-switch").splitlines()
        updates = {"dt": DT_PS, "nsteps": STEPS, "nstvout": 1, "nstfout": 0}
        mdp = [line for line in mdp if line.split("=")[0].strip() not in updates]
        mdp.extend(f"{key} = {value}" for key, value in updates.items())
        (folder / "nve.mdp").write_text("\n".join(mdp) + "\n", encoding="ascii")

        def invoke(tool, args, stdin=None):
            return call(str(gmx), folder, tool, [tool, *args], stdin)

        # The selected ensemble preserves the nonzero input momentum at every step.
        log = invoke("grompp", ["-f", "nve.mdp", "-c", "frame.gro", "-p", "system.top",
                                "-pp", "resolved.top", "-o", "ref.tpr", "-maxwarn", "1"])
        warnings = re.findall(r"^WARNING \d+ \[.*?\]:\s*([^\n]+)", log, re.MULTILINE)
        if warnings != ["You are not using center of mass motion removal (mdp option comm-mode),"]:
            raise ValueError(f"unexpected GROMACS preprocessing warnings: {warnings}")
        invoke("mdrun", ["-s", "ref.tpr", "-deffnm", "ref", "-ntmpi", "1",
                         "-ntomp", "1", "-nb", "cpu"])
        invoke("traj", ["-s", "ref.tpr", "-f", "ref.trr", "-ox", "positions.xvg",
                        "-ov", "velocities.xvg", "-fp", "-xvg", "none"], "0\n")
        invoke("energy", ["-f", "ref.edr", "-o", "energies.xvg", "-dp"],
               "Potential\nKinetic-En.\nTotal-Energy\n0\n")
        # Check completeness before accepting the reference files.
        reference_rows(folder)
        manifest["cases"][case] = {f.name: sha(f) for f in sorted(folder.iterdir())}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def read_xvg(path, width):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith(("#", "@")):
            continue
        time, *values = map(float, line.split())
        expected_time = len(rows) * DT_PS
        if (not math.isfinite(time) or abs(expected_time - time) > 1e-12
                or len(values) != width or not all(map(math.isfinite, values))):
            raise ValueError(f"incomplete/nonfinite data or invalid time at {path} {time}")
        rows.append(values)
    if len(rows) != STEPS + 1:
        raise ValueError(f"incomplete trajectory in {path}")
    return rows


def reference_rows(folder):
    atoms = int((folder / "frame.gro").read_text().splitlines()[1])
    path = folder / "energies.xvg"
    labels = re.findall(r'^@\s+s\d+\s+legend\s+"([^"]+)"', path.read_text(), re.MULTILINE)
    if sorted(labels) != sorted(ENERGIES):
        raise ValueError(f"unexpected energy legends: {labels}")
    return (read_xvg(folder / "positions.xvg", atoms * 3),
            read_xvg(folder / "velocities.xvg", atoms * 3),
            [dict(zip((ENERGIES[k] for k in labels), values, strict=True))
             for values in read_xvg(path, len(labels))])


def box_vectors(path):
    box = list(map(float, path.read_text().splitlines()[-1].split()))
    if len(box) == 3:
        box.extend([0.] * 6)
    ax, by, cz, ay, az, bx, bz, cx, cy = box
    if ay or az or bz:
        raise ValueError(f"unsupported orientation: {box}")
    return ax, by, cz, bx, cx, cy


def image_difference(delta, box):
    # Test lattice equivalence via triangular back substitution. For agreeing
    # positions each coefficient is within numeric noise of an integer.
    ax, by, cz, bx, cx, cy = box
    dx, dy, dz = delta
    nz = round(dz / cz)
    ny = round((dy - nz * cy) / by)
    nx = round((dx - nz * cx - ny * bx) / ax)
    return (dx - nx * ax - ny * bx - nz * cx, dy - ny * by - nz * cy, dz - nz * cz)


def compare(binary, reference, compact):
    manifest = json.loads((reference / "manifest.json").read_text())
    if manifest["engine"] != "GROMACS 2026.3 double" or set(manifest["cases"]) != set(CASES):
        raise ValueError("unexpected molecular NVE reference manifest")
    results = []
    for case in CASES:
        folder = reference / case
        hashes = manifest["cases"][case]
        if not set((*REPLAY_FILES, "ref.tpr", "ref.trr", "ref.edr")).issubset(hashes):
            raise ValueError(f"reference manifest lacks required hashes for {case}")
        for name in REPLAY_FILES if compact else hashes:
            if sha(folder / name) != hashes[name]:
                raise ValueError(f"reference changed: {folder / name}")
        positions, velocities, energies = reference_rows(folder)
        box = box_vectors(folder / "frame.gro")
        for backend in ("cpu", "oracle"):
            command = [binary, "molecular-nve", backend, "--gro", folder / "frame.gro",
                       "--top", folder / "system.top", "--cutoff", "1", "--modifier",
                       "force-switch", "--switch", "0.8", "--dt", str(DT_PS),
                       "--steps", str(STEPS), "--stride", "1"]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode:
                raise ValueError(f"{case} {backend}: {result.stderr}")
            frames = list(map(json.loads, result.stdout.splitlines()))
            worst = dict.fromkeys(BOUNDS, 0.)
            for step, (sample, pos, vel, energy) in enumerate(
                    zip(frames, positions, velocities, energies, strict=True)):
                if sample["step"] != step or not math.isclose(sample["time_ps"], step * DT_PS,
                                                             abs_tol=1e-13, rel_tol=0):
                    raise ValueError(f"{case} {backend}: unexpected frame time at {step}")
                errors = {key: abs(value - sample[key]) for key, value in energy.items()}
                for key, flat in (("positions_nm", pos), ("velocities_nm_ps", vel)):
                    atoms = sample[key]
                    if len(atoms) * 3 != len(flat):
                        raise ValueError(f"incomplete {key} at {step}")
                    diffs = []
                    for i, triple in enumerate(atoms):
                        delta = [a - b for a, b in zip(triple, flat[3*i:3*i+3], strict=True)]
                        if not all(map(math.isfinite, delta)):
                            raise ValueError(f"nonfinite {key} at {step}")
                        diffs.extend(image_difference(delta, box) if key == "positions_nm" else delta)
                    errors[key] = max(map(abs, diffs))
                for key, error in errors.items():
                    if not math.isfinite(error) or error > BOUNDS[key]:
                        raise ValueError(f"{case} {backend} step {step}: {key} error {error}")
                    worst[key] = max(worst[key], error)
            results.append({"case": case, "backend": backend, "frames": len(frames),
                            "max_abs_errors": worst})
    return {"engine": manifest["engine"], "gromacs_sha256": manifest["binary_sha256"],
            "reference_manifest_sha256": sha(reference / "manifest.json"),
            "binary_sha256": sha(binary), "dt_ps": DT_PS, "steps": STEPS,
            "reference_mode": "compact-text" if compact else "raw-artifacts",
            "diagnostic_abs_bounds": BOUNDS, "results": results, "passed": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--gmx", type=Path, required=True)
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--fixtures", type=Path, default=Path(__file__).parent / "fixtures/molecular")
    check = commands.add_parser("compare")
    check.add_argument("--binary", type=Path, required=True)
    check.add_argument("--reference", type=Path, required=True)
    check.add_argument("--compact", action="store_true",
                       help="verify and replay the compact text subset of the raw manifest")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.gmx.resolve(), args.output.resolve(), args.fixtures.resolve())
    else:
        print(json.dumps(compare(args.binary.resolve(), args.reference.resolve(), args.compact),
                         indent=2, allow_nan=False))
