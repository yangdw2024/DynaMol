"""Small-system analytical diagnostics for the f64 CUDA single-point paths."""
import argparse
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from check_lj_reference import reference
from fixtures import RUNS, executable, fixture, point
from run_suite import source_manifest
from verify_l1 import decimal_stencils


def flatten(rows):
    return [value for row in rows for value in row]


def metrics(value, reference_value):
    energy, forces, virial = value
    ref_energy, ref_forces, ref_virial = reference_value
    differences = [x - y for x, y in zip(flatten(forces), flatten(ref_forces))]
    relative = lambda x, y: abs(x - y) / max(abs(y), 1e-12)
    return {
        "energy_rel": relative(energy, ref_energy),
        "force_rmsd": math.sqrt(math.fsum(x * x for x in differences) / len(differences)),
        "force_max_abs": max(map(abs, differences)),
        "virial_diagonal_max_rel": max(relative(virial[k][k], ref_virial[k][k]) for k in range(3)),
        "virial_tensor_max_abs": max(abs(x - y) for x, y in zip(flatten(virial), flatten(ref_virial))),
    }


def case(run, name, mode, backend):
    system = fixture(name)
    folder = run / f"{name}_{mode}"
    folder.mkdir()
    modifier = "switch 0.8" if mode == "switch" else mode
    gpu = point(folder, system, modifier, backend)
    first = (folder / f"{backend}.txt").read_text(encoding="ascii").encode("ascii")
    output_hashes = [hashlib.sha256(first).hexdigest()]
    for repeat in (2, 3):
        output = subprocess.check_output([executable(), "point", backend, "input.lj"],
                                         cwd=folder)
        (folder / f"{backend}-repeat-{repeat}.txt").write_bytes(output)
        # point() normalizes native newlines before retaining its first output.
        normalized = output.decode("ascii").replace("\r\n", "\n").encode("ascii")
        output_hashes.append(hashlib.sha256(normalized).hexdigest())
    comparisons = {backend: metrics(gpu, point(folder, system, modifier, backend))
                   for backend in ("cpu", "oracle")}
    exact = reference(system, 0.34, 0.997, 1.0, mode, 0.8)
    analytical_rel = max(float(abs(Decimal.from_float(value) - expected)
                               / max(abs(expected), Decimal("1e-12")))
                         for value, expected in zip(flatten(gpu[1]), flatten(exact)))
    virial_fd_rel = None
    if mode == "switch":
        _, fd = decimal_stencils(system)
        virial_fd_rel = max(abs(gpu[2][i][j] - float(fd[i][j]))
                            / max(abs(float(fd[i][j])), 1e-12)
                            for i in range(3) for j in range(i, 3))
    limits = {"energy_rel": 1e-5, "force_rmsd": 1e-4,
              "force_max_abs": 1e-3, "virial_diagonal_max_rel": 1e-4}
    passed = (all(math.isfinite(values[key]) and values[key] < bound
                  for values in comparisons.values() for key, bound in limits.items())
              and analytical_rel < 1e-8 and len(set(output_hashes)) == 1
              and (virial_fd_rel is None or virial_fd_rel < 1e-7))
    return {"fixture": name, "atoms": len(system.xyz), "mode": mode,
            "comparisons": comparisons, "analytical_force_max_rel": analytical_rel,
            "switch_virial_fd_max_rel": virial_fd_rel,
            "three_static_output_sha256": output_hashes, "passed": passed}


def failures(run, backend):
    rows = []
    for name, radius, expected in (("overlap", 0.0, "ERR_OVERLAP"),
                                   ("near_pair", 0.04, "ERR_FORCE_OVERFLOW")):
        folder = run / name
        folder.mkdir()
        path = folder / "input.lj"
        path.write_text(f"3 3 3 0 0 0\n0.34 0.997 1\nplain\n0 0 0\n{radius} 0 0\n",
                        encoding="ascii")
        process = subprocess.run([executable(), "point", backend, path.name],
                                 cwd=folder, capture_output=True, text=True)
        (folder / "stdout.txt").write_text(process.stdout, encoding="ascii")
        (folder / "stderr.txt").write_text(process.stderr, encoding="ascii")
        passed = (process.returncode != 0 and expected in process.stderr
                  and "atoms=0,1" in process.stderr and not process.stdout.strip())
        rows.append({"case": name, "expected": expected, "exit_code": process.returncode,
                     "stderr": process.stderr.strip(), "passed": passed})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda-f64", "cuda-tiled-f64"), default="cuda-f64")
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=args.backend + "-", dir=RUNS))
    with localcontext() as context:
        context.prec = 65
        cases = [case(run, name, mode, args.backend)
                 for name in ("S0_DIMER", "S1_ORTHO_64", "S2_TRICLINIC_256", "S3_TRICLINIC_512")
                 for mode in ("plain", "shift", "switch")]
    safety = failures(run, args.backend)
    report = {"scope": "isolated small-system f64 CUDA prototype", "run": str(run), "backend": args.backend,
              "executable_sha256": hashlib.sha256(executable().read_bytes()).hexdigest(),
              "source_sha256": source_manifest(),
              "cases": cases, "safety": safety,
              "m0_acceptance": "unaccepted; original G1 and OPEN ledger remain authoritative",
              "m1_acceptance": "not assessed by this small-system report",
              "passed": all(row["passed"] for row in cases + safety)}
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (run / "report.json").write_text(output, encoding="utf-8")
    print(output)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
