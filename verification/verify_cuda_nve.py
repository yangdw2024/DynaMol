"""Check resident Verlet output against CPU and repeat fixed-seed GPU trajectories."""
import argparse
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from random import Random
import shutil
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

from fixtures import RUNS, System, executable, write_point
from run_suite import source_manifest
from verify_tiled import CASES, LJ, SWITCH, frame, successful_point


HEADER = struct.Struct("<8sQQ10d")
ATOM = struct.Struct("<3d3q3d")
COORDINATES = ("x_nm", "y_nm", "z_nm")
IMAGES = ("nx", "ny", "nz")
VELOCITIES = ("vx", "vy", "vz")
ENERGIES = ("U", "K", "E")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(folder, system, velocities, mass, lj=(0.34, 0.997, 1), mode="switch 0.8"):
    write_point(folder / "initial.lj", system, mode, lj)
    with (folder / "initial.vel").open("w", encoding="ascii") as out:
        for m, v in zip(mass, velocities, strict=True):
            out.write(" ".join(f"{x:.17g}" for x in (m, *v)) + "\n")


def invoke(folder, tag, flags, dt, steps, stride, expect_failure=False):
    command = [str(executable()), "nve", *flags, "--frames-every", str(stride),
               "initial.lj", "initial.vel", str(dt), str(steps), tag]
    (folder / f"{tag}.command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    start = perf_counter()
    done = subprocess.run(command, cwd=folder, capture_output=True, timeout=3600)
    elapsed = perf_counter() - start
    (folder / f"{tag}.stdout").write_bytes(done.stdout)
    (folder / f"{tag}.stderr").write_bytes(done.stderr)
    if not expect_failure and done.returncode:
        raise ValueError(f"{tag} exited {done.returncode}: {done.stderr.decode(errors='replace')}")
    return elapsed, done


def read_thermo(folder, steps, dt):
    with (folder / "thermo.tsv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != steps + 1:
        raise ValueError("missing complete thermodynamic records")
    for step, row in enumerate(rows):
        if int(row["step"]) != step or float(row["time_ps"]) != step * dt:
            raise ValueError("thermodynamic step identity does not match the request")
        u, k, e, *p = [float(row[key]) for key in (*ENERGIES, "Px", "Py", "Pz")]
        if not all(map(math.isfinite, (u, k, e, *p))) or e != u + k:
            raise ValueError("invalid thermodynamic output")
    return rows


def frame_rows(folder, steps, dt, stride, atoms):
    with (folder / "frames.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for step in sorted(set(range(0, steps + 1, stride)) | {steps}):
            for atom in range(atoms):
                row = next(reader)
                if (int(row["step"]), int(row["atom"]), float(row["time_ps"])) != (step, atom, step * dt):
                    raise ValueError("missing or unordered frame data")
                values = (tuple(float(row[k]) for k in COORDINATES)
                          + tuple(int(row[k]) for k in IMAGES)
                          + tuple(float(row[k]) for k in VELOCITIES))
                if not all(map(math.isfinite, values)):
                    raise ValueError("nonfinite frame data")
                yield step, atom, values
        if next(reader, None) is not None:
            raise ValueError("unexpected extra frame data")


def last_state(folder, atoms, steps, dt, stride):
    if not (folder / "complete.txt").is_file():
        raise ValueError("missing completion marker")
    data = (folder / "final-state.bin").read_bytes()
    if len(data) != HEADER.size + ATOM.size * atoms:
        raise ValueError("incorrect snapshot length")
    magic, count, step, step_size, *box_and_values = HEADER.unpack_from(data)
    if (magic, count, step, step_size) != (b"DYNANVE1", atoms, steps, dt):
        raise ValueError("incorrect snapshot identity")
    records = read_thermo(folder, steps, dt)
    if box_and_values[6:] != [float(records[-1][k]) for k in ENERGIES]:
        raise ValueError("snapshot does not contain final-step energy")
    for step, atom, values in frame_rows(folder, steps, dt, stride, atoms):
        if step == steps:
            first = HEADER.size + atom * ATOM.size
            if data[first:first + ATOM.size] != ATOM.pack(*values):
                raise ValueError(f"snapshot differs from the final output frame at atom {atom}")
    return hashlib.sha256(data).hexdigest(), tuple(box_and_values[:6]), records


def residency(folder):
    raw = dict(line.split("=", 1) for line in (folder / "gpu-residency.txt").read_text().splitlines())
    return {key: float(value) if key == "list_radius_nm" else int(value) for key, value in raw.items()}


def unwrapped(row, box):
    x, y, z, nx, ny, nz, *_ = row
    ax, by, cz, bx, cx, cy = box
    return x + ax * nx + bx * ny + cx * nz, y + by * ny + cy * nz, z + cz * nz


def compare_frames(cpu, cuda, atoms, steps, dt, box):
    max_x = max_v = 0.0
    max_energy = {key: 0.0 for key in ENERGIES}
    crossings = 0
    refs = frame_rows(cpu, steps, dt, 1, atoms)
    rows = frame_rows(cuda, steps, dt, 1, atoms)
    initial_images = []
    for reference, sample in zip(refs, rows, strict=True):
        step, atom, values = sample
        relative = reference[2]
        if values[3:6] != relative[3:6]:
            raise ValueError(f"mismatched periodic image at step {step}, atom {atom}")
        if step == 0:
            initial_images.append(values[3:6])
        elif values[3:6] != initial_images[atom]:
            crossings += 1
        max_x = max(max_x, *(abs(a-b) for a, b in zip(unwrapped(relative, box), unwrapped(values, box))))
        max_v = max(max_v, *(abs(a-b) for a, b in zip(relative[6:], values[6:])))
    for a, b in zip(read_thermo(cpu, steps, dt), read_thermo(cuda, steps, dt), strict=True):
        for key in ENERGIES:
            value, ref = float(b[key]), float(a[key])
            max_energy[key] = max(max_energy[key], abs(value - ref) / max(1.0, abs(ref)))
    return {"max_abs_position_nm": max_x, "max_abs_velocity_nm_ps": max_v,
            "max_energy_error_scaled": max_energy, "atom_frames_with_changed_images": crossings}


def short_comparison(folder, atoms, dt, steps):
    invoke(folder, "cpu", [], dt, steps, 1)
    invoke(folder, "cuda-f64", ["--cuda-f64"], dt, steps, 1)
    invoke(folder, "mixed", ["--deterministic"], dt, steps, 1)
    invoke(folder, "mixed-batched", ["--deterministic"], dt, steps, steps)
    comparisons = {}
    hashes = {}
    for name in ("cuda-f64", "mixed", "mixed-batched"):
        cuda = folder / name
        hashes[name], box, _ = last_state(cuda, atoms, steps, dt, steps if name.endswith("batched") else 1)
        if name.endswith("batched"):
            continue
        values = compare_frames(folder / "cpu", cuda, atoms, steps, dt, box)
        x_limit, v_limit, e_limit = ((1e-10, 1e-9, 1e-10) if name == "cuda-f64" else (1e-7, 5e-7, 1e-6))
        values["passed"] = (values["max_abs_position_nm"] < x_limit and values["max_abs_velocity_nm_ps"] < v_limit
                            and max(values["max_energy_error_scaled"].values()) < e_limit)
        comparisons[name] = values
    history = read_thermo(folder / "cpu", steps, dt)
    stats = residency(folder / "mixed-batched")
    return {"cases": comparisons, "same_final_state_across_sampling_schedules": hashes["mixed"] == hashes["mixed-batched"],
            "mixed_batched_residency": stats, "initial_u": float(history[0]["U"]), "final_u": float(history[-1]["U"]),
            "passed": all(row["passed"] for row in comparisons.values()) and hashes["mixed"] == hashes["mixed-batched"]}


def short(run, initial):
    eq = run / "512-thermalized"
    eq.mkdir()
    for name in ("initial.lj", "initial.vel"):
        shutil.copyfile(initial / name, eq / name)
    thermal = short_comparison(eq, 512, 0.001, 8)

    pbc = run / "periodic-pair-enters-cutoff"
    pbc.mkdir()
    xyz = [(1.41, 0.8, 1.0)] + [(0.6 + 1.8*i, 6.0 + 2*j, 5.0 + 3*k)
                                for i, j, k in product(range(6), range(5), range(5))] + [(11.90, 0.8, 1.0)]
    speeds = [(-0.15, 0.0, 0.0)] + [(0.0, 0.0, 0.0)] * 150 + [(0.20, 0.0, 0.0)]
    inputs(pbc, System((12, 20, 25, 2.3, -1.1, 3.2), xyz), speeds, [39.948] * len(xyz))
    periodic = short_comparison(pbc, len(xyz), 0.05, 40)
    periodic["passed"] &= (periodic["initial_u"] == 0.0 and periodic["final_u"] < 0.0
                           and periodic["cases"]["mixed"]["atom_frames_with_changed_images"] > 0
                           and 1 < periodic["mixed_batched_residency"]["coordinate_readbacks"] < 40
                           and periodic["mixed_batched_residency"]["frame_readbacks"] == 2)

    fault = run / "fault-during-rebuild"
    fault.mkdir()
    inputs(fault, System((4, 4, 4, 0, 0, 0), [(0, 0, 0), (1.4, 0, 0)]),
           [(0, 0, 0), (-1.36, 0, 0)], [39.948, 39.948])
    _, process = invoke(fault, "mixed", ["--deterministic"], 1.0, 10, 10, expect_failure=True)
    stderr = process.stderr.decode("utf-8").strip()
    stopped = {"stderr": stderr, "exit_code": process.returncode,
               "passed": process.returncode != 0 and "step 1: ERR_FORCE_OVERFLOW" in stderr and "atoms=0,1" in stderr
               and not any((fault / "mixed" / path).exists() for path in ("final-state.bin", "complete.txt"))}
    return {"thermalized": thermal, "periodic_rebuild": periodic, "invalid_step": stopped}


def deterministic_trial(run, atoms, steps, trials):
    _, dimensions, tilts, seed = CASES[1] if atoms == 100_000 else CASES[0]
    system = frame(dimensions, tilts, seed)
    mass, temperature = 39.948, 100.0
    velocity_seed = seed + 10
    rng = Random(velocity_seed)
    raw = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(atoms)]
    mean = [math.fsum(row[k] for row in raw) / atoms for k in range(3)]
    speeds = [[x - m for x, m in zip(row, mean)] for row in raw]
    scale = math.sqrt((3 * atoms - 3) * 0.00831446261815324 * temperature
                      / (mass * math.fsum(x*x for row in speeds for x in row)))
    inputs(run, system, [[scale*x for x in row] for row in speeds], [mass]*atoms, LJ, f"switch {SWITCH}")
    dt = 0.002
    results = []
    for i in range(1, trials + 1):
        tag = f"trial-{i}"
        print(f"RUN {atoms} atoms {steps} steps {tag}", file=sys.stderr, flush=True)
        seconds, _ = invoke(run, tag, ["--deterministic"], dt, steps, steps)
        folder = run / tag
        signature, box, thermo = last_state(folder, atoms, steps, dt, steps)
        stats = residency(folder)
        results.append({"elapsed_s": seconds, "sha256_final_state": signature,
                        "sha256_thermo": sha(folder / "thermo.tsv"), "residency": stats,
                        "initial_energy": float(thermo[0]["E"]), "final_energy": float(thermo[-1]["E"])})
        (run / "progress.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"DONE {tag} in {seconds:.2f} s SHA-256 {signature}", file=sys.stderr, flush=True)
    verify = run / "last-frame-cpu-point"
    verify.mkdir()
    final = (folder / "final-state.bin").read_bytes()[HEADER.size:]
    coords = [row[:3] for row in ATOM.iter_unpack(final)]
    write_point(verify / "input.lj", System(box, coords), f"switch {SWITCH}", LJ)
    (energy, _, _), _ = successful_point(executable(), verify, "cpu", "cpu", atoms)
    relative = abs(energy - float(thermo[-1]["U"])) / max(abs(energy), 1e-12)
    same_final = len({row["sha256_final_state"] for row in results}) == 1
    same_thermo = len({row["sha256_thermo"] for row in results}) == 1
    return {"atoms": atoms, "steps_each": steps, "dt_ps": dt, "positions_seed": seed,
            "velocity_seed": velocity_seed, "initial_temperature_K": temperature,
            "input_sha256": {name: sha(run / name) for name in ("initial.lj", "initial.vel")},
            "trials": results, "repeat_comparison_performed": trials > 1,
            "same_final_state_bytes": same_final if trials > 1 else None,
            "same_thermo_bytes": same_thermo if trials > 1 else None,
            "last_frame_cpu_point_u_relative_error": relative,
            "passed": same_final and same_thermo and relative < 1e-5
                      and all(row["residency"]["frame_readbacks"] == 2 for row in results),
            "three_5000_step_trials": steps == 5000 and trials == 3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--short", type=Path, metavar="THERMALIZED_DIRECTORY")
    mode.add_argument("--atoms", type=int, choices=(10_000, 100_000))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    if min(args.steps, args.trials) <= 0:
        parser.error("positive step and trial counts required")
    RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="m1-resident-", dir=RUNS))
    print(f"Artifacts: {run}", file=sys.stderr, flush=True)
    sources = source_manifest()
    result = {"run": str(run), "source_sha256": sources, "executable_sha256": sha(executable()), "m1_accepted": False}
    if args.short:
        result["short"] = short(run, args.short)
        okay = all(row["passed"] for row in result["short"].values())
    else:
        result["deterministic"] = deterministic_trial(run, args.atoms, args.steps, args.trials)
        okay = result["deterministic"]["passed"]
    result["source_stable"] = sources == source_manifest()
    result["passed"] = okay and result["source_stable"]
    raw = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (run / "report.json").write_text(raw, encoding="utf-8")
    print(raw, end="")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
