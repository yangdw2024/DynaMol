"""Run large synthetic single points against CPU f64 and GROMACS 2026 double."""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter

from compare_gromacs import call, inputs, reference_point
from fixtures import RUNS, System, executable, parse_point, write_point
from run_suite import source_manifest
from verify_cuda import metrics


CASES = (
    ("10K_skew", (20, 25, 20), (0.43, -0.34, 0.43), 2026112604),
    ("100K_ortho", (40, 50, 50), (0.0, 0.0, 0.0), 2026112605),
)
SPACING = 0.41
JITTER = 0.10
LJ = (0.34, 0.997, 1.2)
SWITCH = 0.96
LIMITS = {"energy_rel": 1e-5, "force_rmsd": 1e-4,
          "force_max_abs": 1e-3, "virial_diagonal_max_rel": 1e-4}


def frame(dimensions, tilt, seed):
    a, b, c = [round(count * SPACING, 8) for count in dimensions]
    bx, cx, cy = [round(fraction * span, 8) for fraction, span in zip(tilt, (a, a, b))]
    rng = Random(seed)
    xyz = []
    for sites in product(*(range(n) for n in dimensions)):
        x, y, z = [(i + 0.5 + rng.uniform(-JITTER, JITTER)) / dim
                   for i, dim in zip(sites, dimensions)]
        xyz.append(tuple(round(value, 5)
                         for value in (a * x + bx * y + cx * z, b * y + cy * z, c * z)))
    return System((a, b, c, bx, cx, cy), xyz)


def run_point(exe, folder, backend, label):
    start = perf_counter()
    result = subprocess.run([exe, "point", backend, "input.lj"], cwd=folder,
                            capture_output=True, timeout=180)
    elapsed = perf_counter() - start
    (folder / f"{label}.stdout").write_bytes(result.stdout)
    (folder / f"{label}.stderr").write_bytes(result.stderr)
    return result, elapsed


def successful_point(exe, folder, backend, label, count):
    process, seconds = run_point(exe, folder, backend, label)
    if process.returncode:
        raise ValueError(f"{label}: exit {process.returncode}; see {folder}")
    output = parse_point(process.stdout.decode("ascii"), count)
    return output, {"elapsed_s": seconds, "stdout_sha256": hashlib.sha256(process.stdout).hexdigest()}


def in_limits(row):
    return all(math.isfinite(row[key]) and row[key] < limit for key, limit in LIMITS.items())


def active_pair_guard(run, exe, system):
    folder = run / "10K_injected_guard"
    folder.mkdir()
    i, j = 1976, 1981
    x, y, z = system.xyz[i]
    xyz = system.xyz.copy()
    xyz[j] = (x + 0.04, y, z)
    path = folder / "input.lj"
    write_point(path, System(system.box, xyz), f"switch {SWITCH}", LJ)
    process, seconds = run_point(exe, folder, "cuda-tiled-mixed", "pair_guard")
    stderr = process.stderr.decode("utf-8").strip()
    passed = (process.returncode != 0 and not process.stdout and "ERR_FORCE_OVERFLOW pair guard" in stderr
              and f"atoms={i},{j}" in stderr)
    return {"construct": "moved one particle to 0.04 nm from the other", "atoms": [i, j],
            "exit_code": process.returncode, "stderr": stderr, "elapsed_s": seconds,
            "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "passed": passed}


def compare(run, exe, gmx, name, dimensions, tilt, seed):
    print(f"RUN {name}", file=sys.stderr, flush=True)
    system = frame(dimensions, tilt, seed)
    count = len(system.xyz)
    folder = run / name
    folder.mkdir()
    write_point(folder / "input.lj", system, f"switch {SWITCH}", LJ)
    inputs(folder, system, "Force-switch", cutoff=LJ[2], switch_start=SWITCH)
    cpu, cpu_run = successful_point(exe, folder, "cpu", "cpu", count)
    double, double_run = successful_point(exe, folder, "cuda-tiled-f64", "cuda-tiled-f64", count)
    mixed, first = successful_point(exe, folder, "cuda-tiled-mixed", "cuda-tiled-mixed-1", count)
    repeats = [first]
    for i in (2, 3):
        _, record = successful_point(exe, folder, "cuda-tiled-mixed", f"cuda-tiled-mixed-{i}", count)
        repeats.append(record)
    values, forces = reference_point(gmx, folder, count)
    ref_virial = [[values[f"Vir-{i}{j}"] for j in "XYZ"] for i in "XYZ"]
    reference = (values["Potential"], [forces[i:i + 3] for i in range(0, len(forces), 3)], ref_virial)
    comparisons = {"mixed_cpu": metrics(mixed, cpu), "mixed_gromacs_double": metrics(mixed, reference),
                   "tiled_f64_cpu": metrics(double, cpu), "tiled_f64_gromacs_double": metrics(double, reference)}
    stable = len({row["stdout_sha256"] for row in repeats}) == 1
    net_force = [math.fsum(row[k] for row in mixed[1]) for k in range(3)]
    passed = stable and all(in_limits(row) for row in comparisons.values())
    report = {"fixture": name, "atoms": count, "dimensions": dimensions, "seed": seed, "box": system.box,
              "number_density_nm3": count / math.prod(system.box[:3]), "comparisons": comparisons,
              "mixed_net_force": net_force, "three_static_stdout_equal": stable,
              "runs": {"cpu": cpu_run, "tiled_f64": double_run, "tiled_mixed": repeats},
              "input_sha256": {part: hashlib.sha256((folder / part).read_bytes()).hexdigest()
                               for part in ("input.lj", "frame.gro", "system.top", "point.mdp")}, "passed": passed}
    if name == "10K_skew":
        report["guard"] = active_pair_guard(run, exe, system)
        report["passed"] &= report["guard"]["passed"]
    print(f"{('PASS' if report['passed'] else 'FAIL')} {name}", file=sys.stderr, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", required=True)
    args = parser.parse_args()
    tool = shutil.which(args.gmx)
    if tool is None:
        parser.error(f"cannot execute {args.gmx}")
    gmx = Path(tool).resolve(strict=True)
    exe = executable()
    RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="m1-tiled-", dir=RUNS))
    print(f"Artifacts: {run}", file=sys.stderr, flush=True)
    version = call(str(gmx), run, "version", ["--version"])
    if not any(line.startswith("GROMACS version:") and "2026." in line for line in version.splitlines()):
        raise ValueError("GROMACS 2026 required")
    if not any(line.startswith("Precision:") and line.split()[-1] == "double" for line in version.splitlines()):
        raise ValueError("GROMACS double precision required")
    report = {"scope": "static development frames generated from jittered sites", "run": str(run),
              "m1_accepted": False, "spacing_nm": SPACING, "fractional_site_jitter": JITTER,
              "lj": {"sigma_nm": LJ[0], "epsilon_kj_per_mol": LJ[1], "cutoff_nm": LJ[2],
                     "force_switch_start_nm": SWITCH}, "static_limits": LIMITS,
              "dynamol": {"path": str(exe), "sha256": hashlib.sha256(exe.read_bytes()).hexdigest()},
              "gromacs": {"path": str(gmx), "sha256": hashlib.sha256(gmx.read_bytes()).hexdigest()},
              "source_sha256": source_manifest(), "cases": []}

    def retain():
        raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
        (run / "report.json").write_text(raw, encoding="utf-8")
        return raw

    retain()
    for name, dimensions, tilts, seed in CASES:
        report["cases"].append(compare(run, exe, str(gmx), name, dimensions, tilts, seed))
        retain()
    report["source_stable"] = source_manifest() == report["source_sha256"]
    report["passed"] = report["source_stable"] and all(row["passed"] for row in report["cases"])
    print(retain(), end="")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
