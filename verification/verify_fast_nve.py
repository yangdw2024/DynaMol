"""Check the fast tile variants, sampled batches, and displacement safety."""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import shutil

from fixtures import System
from prepare_s5_g4 import compare_control
from verify_cuda_nve import compare_frames, inputs, invoke, last_state, residency, sha


SHAPES = ("4x4", "8x4", "8x8")


def fast(shape):
    return ["--fast", "--clusters", shape]


def small_check(folder, count, dt, steps):
    invoke(folder, "cpu", [], dt, steps, 1)
    rows = []
    for shape in SHAPES:
        invoke(folder, shape, fast(shape), dt, steps, 1)
        digest, box, _ = last_state(folder / shape, count, steps, dt, 1)
        error = compare_frames(folder / "cpu", folder / shape, count, steps, dt, box)
        stats = residency(folder / shape)
        rows.append({"shape": shape, "final_state_sha256": digest, **error,
                     "adaptive_rebuilds": stats["coordinate_readbacks"] - 1,
                     "passed": (error["max_abs_position_nm"] < 1e-7
                                and error["max_abs_velocity_nm_ps"] < 5e-7
                                and max(error["max_energy_error_scaled"].values()) < 1e-6)})
    return rows


def endpoint_samples(folder, steps, dt):
    with (folder / "thermo.tsv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [int(row["step"]) for row in rows] != [0, steps]:
        raise ValueError("unexpected sparse sample indices")
    for row in rows:
        if float(row["time_ps"]) != int(row["step"])*dt:
            raise ValueError("unexpected sparse sample time")
        if not all(math.isfinite(float(value)) for value in row.values()):
            raise ValueError("nonfinite observed value")
    return [[float(row[key]) for key in ("U", "K", "E")] for row in rows]


def main(args):
    folder = args.output
    folder.mkdir()
    thermal = folder / "thermalized"
    thermal.mkdir()
    for name in ("initial.lj", "initial.vel"):
        shutil.copyfile(args.fixture / name, thermal / name)
    short = small_check(thermal, 512, 0.001, 8)

    crossings = folder / "periodic"
    crossings.mkdir()
    xyz = [(1.41, 0.8, 1.0)] + [(0.6+1.8*i, 6.0+2*j, 5.0+3*k)
                                for i, j, k in product(range(6), range(5), range(5))]
    xyz.append((11.90, 0.8, 1.0))
    speeds = [(-0.15, 0., 0.)] + [(0., 0., 0.)]*150 + [(0.20, 0., 0.)]
    inputs(crossings, System((12, 20, 25, 2.3, -1.1, 3.2), xyz), speeds, [39.948]*len(xyz))
    periodic = small_check(crossings, len(xyz), 0.05, 40)
    for row in periodic:
        row["passed"] &= row["atom_frames_with_changed_images"] > 0 and row["adaptive_rebuilds"] > 0

    fault = folder / "guard"
    fault.mkdir()
    inputs(fault, System((4, 4, 4, 0, 0, 0), [(0, 0, 0), (1.4, 0, 0)]),
           [(0, 0, 0), (-1.36, 0, 0)], [39.948, 39.948])
    guard = []
    for shape in SHAPES:
        _, process = invoke(fault, shape, fast(shape) + ["--thermo-every", "10"],
                            1.0, 10, 10, expect_failure=True)
        error = process.stderr.decode("utf-8").strip()
        guard.append({"shape": shape, "error": error,
                      "passed": process.returncode != 0 and "step 1: ERR_FORCE_OVERFLOW" in error
                      and "atoms=0,1" in error and not (fault / shape / "complete.txt").exists()})

    s5 = folder / "s5"
    s5.mkdir()
    for name in ("initial.lj", "initial.vel"):
        shutil.copyfile(args.s5 / name, s5 / name)
    initial = {name: sha(s5 / name) for name in ("initial.lj", "initial.vel")}
    control = json.loads(args.control.read_text())
    matched = []
    for shape in SHAPES:
        schedule = fast(shape) + ["--rebuild-every", "20"]
        invoke(s5, shape, schedule + ["--thermo-every", "20"], 0.002, 20, 20)
        invoke(s5, shape + "-dense", schedule, 0.002, 20, 20)
        first, last = endpoint_samples(s5 / shape, 20, 0.002)
        sparse_hash = sha(s5 / shape / "final-state.bin")
        dense_hash, _, _ = last_state(s5 / (shape + "-dense"), 100000, 20, 0.002, 20)
        checks = compare_control({"steps": 20, "first_UKE": first, "last_UKE": last}, control, initial)
        stats = residency(s5 / shape)
        passed = checks["passed"] and sparse_hash == dense_hash and stats["scheduled_rebuilds"] == 1
        matched.append({"shape": shape, "control": checks, "same_sampled_state": sparse_hash == dense_hash,
                        "residency": stats, "passed": passed})

    cases = {"short": short, "periodic": periodic, "guard": guard, "s5": matched}
    report = {"passed": all(row["passed"] for batch in cases.values() for row in batch), **cases}
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (folder / "report.json").write_text(text, encoding="ascii")
    print(text, end="")
    return int(not report["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "s5", "control", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    raise SystemExit(main(parser.parse_args()))
