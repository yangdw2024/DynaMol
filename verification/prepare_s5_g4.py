"""Prepare an isolated S5 GROMACS CUDA timing input and verify it through a CPU smoke run."""
import argparse
import json
import math
import os
from pathlib import Path
import re

from compare_gromacs import call
from prepare_s5 import N, numeric_rows, sha
from run_suite import source_manifest
from verify_s5 import DT_PS, prepare_inputs, reference_input, retain


def processed_mdp(path):
    fields = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.split(";", 1)[0].partition("=")
        if sep:
            fields[key.strip()] = value.strip()
    return fields


def timing_parameters(folder, steps):
    values = processed_mdp(folder / "nve-processed.mdp")
    expected = {"dt": DT_PS, "nsteps": steps, "nstlist": 20, "rlist": 1.5,
                "rvdw": 1.2, "rvdw-switch": 0.96, "rcoulomb": 1.2,
                "verlet-buffer-tolerance": -1, "nstxout": steps, "nstvout": 0,
                "nstfout": 0, "nstenergy": steps, "nstcalcenergy": steps}
    if any(float(values[key]) != value for key, value in expected.items()):
        raise ValueError("processed GROMACS timing input changed a numeric condition")
    choices = {"integrator": "md-vv", "vdw-modifier": "force-switch",
               "coulombtype": "cut-off", "cutoff-scheme": "verlet", "comm-mode": "none",
               "tcoupl": "no", "pcoupl": "no", "DispCorr": "no"}
    if any(values[key].lower() != value for key, value in choices.items()):
        raise ValueError("processed GROMACS timing input changed a force or integration setting")
    return {key: values[key] for key in (*expected, *choices)}


def smoke(gmx, folder, steps, threads):
    call(gmx, folder, "nve-mdrun", ["mdrun", "-deffnm", "nve", "-ntmpi", "1",
                                     "-ntomp", str(threads), "-nb", "cpu", "-update", "cpu"])
    call(gmx, folder, "energy", ["energy", "-f", "nve.edr", "-o", "thermo.xvg", "-xvg", "none", "-dp"],
         "Potential\nKinetic-En.\nTotal-Energy\n0\n")
    rows = numeric_rows(folder / "thermo.xvg", 4)
    if [row[0] for row in rows] != [0.0, steps*DT_PS]:
        raise ValueError("native GROMACS smoke run did not reach its requested end")
    if not all(math.isclose(u+k,e,rel_tol=2e-7) and k > 0 for _,u,k,e in rows):
        raise ValueError("native GROMACS mixed-precision energy file is inconsistent")
    return {"steps": steps, "atoms": N, "first_UKE": rows[0][1:],
            "last_UKE": rows[-1][1:], "edr_sha256": sha(folder / "nve.edr")}


def compare_control(tested, control, initial_sha256):
    if control["input_sha256"] != initial_sha256 or control["reference_steps"] != tested["steps"]:
        raise ValueError("double-precision control used different inputs or step count")
    start, end = control["samples"]
    if start[0] != 0.0 or end[0] != tested["steps"]*DT_PS:
        raise ValueError("double-precision control has different sample times")
    measured = tested["first_UKE"], tested["last_UKE"]
    truth = start[1:], end[1:]
    errors = [dict(zip(("U", "K", "E"), (abs(a-b)/abs(b) for a,b in zip(row, ref, strict=True)),
                       strict=True)) for row, ref in zip(measured, truth, strict=True)]
    maximum = max(abs(x) for row in errors for x in row.values())
    return {"start_relative_error": errors[0], "end_relative_error": errors[1],
            "relative_error_screen": 1e-5, "gromacs_double_sha256": control["gromacs_sha256"],
            "passed": maximum < 1e-5}


def main(executable, preparation, control_report, output, steps, threads):
    output.mkdir()
    gmx = str(executable.resolve(strict=True))
    sources = source_manifest()
    # This command only prepares the timed input and runs an explicit CPU probe.
    os.environ["GMX_DISABLE_GPU_DETECTION"] = "1"
    version = call(gmx, output, "version", ["--version"])
    if not (re.search(r"^GROMACS version:\s+2026\.", version, re.M)
            and re.search(r"^Precision:\s+mixed\b", version, re.M)
            and re.search(r"^GPU support:\s+CUDA\b", version, re.M)):
        raise ValueError("a mixed-precision GROMACS 2026 CUDA build is required")
    prepared, system, lj, mode, velocities = prepare_inputs(preparation, output)
    timed = output / "timed"
    reference_input(gmx, timed, system, lj, mode, velocities, steps, steps)
    parameters = timing_parameters(timed, steps)
    trial = output / "cpu-smoke"
    reference_input(gmx, trial, system, lj, mode, velocities, 20, 20)
    tested = smoke(gmx, trial, 20, threads)
    truth = json.loads(control_report.read_text())
    comparison = compare_control(tested, truth, prepared["initial_sha256"])
    # With a fixed Verlet buffer, mdrun takes the neighbor interval from the TPR.
    reference_argv = [gmx, "mdrun", "-s", str(timed / "nve.tpr"), "-deffnm", "g4", "-ntmpi", "1",
                      "-ntomp", str(threads), "-nb", "gpu", "-update", "cpu", "-gpu_id", "0"]
    report = {"scope": "native CUDA reference input and CPU-only smoke", "atoms": N,
              "source_sha256": sources, "source_stable": sources == source_manifest(),
              "gromacs_executable_sha256": sha(executable), "initial_sha256": prepared["initial_sha256"],
              "processed_timing_parameters": parameters,
              "tpr_sha256": sha(timed / "nve.tpr"), "initial_gro_sha256": sha(timed / "frame.gro"),
              "cpu_smoke": tested, "double_control_report_sha256": sha(control_report),
              "comparison": comparison, "future_reference_argv": reference_argv if comparison["passed"] else None}
    retain(output / "report.json", report)
    print(json.dumps({k: v for k,v in report.items() if k != "source_sha256"}, indent=2))
    return int(not (comparison["passed"] and report["source_stable"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gmx", "preparation", "control", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 20 or args.threads <= 0:
        parser.error("positive counts required, with steps divisible by 20")
    raise SystemExit(main(args.gmx.resolve(strict=True), args.preparation.resolve(strict=True),
                          args.control.resolve(strict=True), args.output.resolve(), args.steps, args.threads))
