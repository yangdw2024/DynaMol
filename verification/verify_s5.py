"""Run paired S5 NVE trajectories, verify full-step energy and compare sampled RDFs."""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter

from compare_gromacs import call, inputs, reference_point
from fixtures import executable, write_point
from prepare_s5 import N, MASS, check_gromacs, numeric_rows, sha
from run_suite import source_manifest
from verify_cuda import metrics
from verify_cuda_nve import ATOM, HEADER, frame_rows, residency
from verify_nve import KB
from verify_softcore import g2_metrics, read_geometry
from verify_tiled import in_limits, successful_point


DT_PS = 0.002
PRODUCTION_STEPS = 1_000_000
DRIFT_LIMIT_PER_NS = 5e-5
RDF_LIMIT = 0.01
DOF = 3*N - 3


def retain(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii")
    temporary.replace(path)


def prepare_inputs(preparation, folder):
    prepared = json.loads((preparation / "preparation.json").read_text())
    for name in ("initial.lj", "initial.vel"):
        shutil.copyfile(preparation / name, folder / name)
        if sha(folder / name) != prepared["initial_sha256"][name]:
            raise ValueError(f"changed equilibrium input {name}")
    system, lj, mode = read_geometry(folder / "initial.lj")
    if (len(system.xyz) != N or system.box != tuple(prepared["box_nm"])
            or system.box[3:] != (0, 0, 0) or lj != (0.34, 0.997, 1.2)
            or mode != "switch 0.96"):
        raise ValueError("unexpected S5 geometry or potential")
    velocities = numeric_rows(folder / "initial.vel", 4)
    if len(velocities) != N or any(v[0] != MASS for v in velocities):
        raise ValueError("unexpected S5 masses or velocities")
    return prepared, system, lj, mode, velocities


def single_point(exe, gmx, folder, system, lj, mode):
    folder.mkdir()
    inputs(folder, system, "Force-switch", cutoff=lj[2], switch_start=float(mode.split()[1]),
           decimal_places=15)
    write_point(folder / "input.lj", system, mode, lj)
    cpu, _ = successful_point(exe, folder, "cpu", "cpu", N)
    mixed, _ = successful_point(exe, folder, "cuda-tiled-mixed", "mixed", N)
    f64, _ = successful_point(exe, folder, "cuda-tiled-f64", "f64", N)
    values, forces = reference_point(gmx, folder, N)
    mixed_cpu = metrics(mixed, cpu)
    f64_gmx = g2_metrics(f64, values, forces)
    return {"mixed_vs_cpu": mixed_cpu, "f64_vs_gromacs": f64_gmx,
            "passed": in_limits(mixed_cpu) and f64_gmx["passed"]}


def atom_line(atom1, position, velocity=()):
    display = atom1 % 100_000
    return (f"{display:5}ARGON{'AR':>5}{display:5}"
            + "".join(f"{x:20.15f}" for x in position)
            + "".join(f"{v:20.16f}" for v in velocity) + "\n")


def reference_input(gmx, folder, system, lj, mode, velocities, steps, stride):
    folder.mkdir()
    inputs(folder, system, "Force-switch", cutoff=lj[2], switch_start=float(mode.split()[1]),
           decimal_places=15)
    with (folder / "frame.gro").open("w", encoding="ascii") as gro:
        gro.write(f"S5 thermalized full-step state, t= 0\n{N}\n")
        for atom, (r, v) in enumerate(zip(system.xyz, velocities, strict=True), 1):
            gro.write(atom_line(atom, r, v[1:]))
        gro.write(" ".join(map(str, system.box[:3])) + "\n")
    settings = dict(line.split(" = ") for line in (folder / "point.mdp").read_text().splitlines())
    settings.update(dt=DT_PS, nsteps=steps, nstlist=20, rlist=1.50, nstxout=stride, nstvout=0,
                    nstfout=0, nstlog=max(100, stride), nstenergy=stride, nstcalcenergy=stride,
                    **{"gen-vel": "no"})
    (folder / "nve.mdp").write_text("".join(f"{k} = {v}\n" for k, v in settings.items()), encoding="ascii")
    # Both engines evolve the same COM-corrected initial state without any
    # periodic momentum projection. Reject every preflight warning except the
    # known rounding advisory for comm-mode=none.
    log = call(gmx, folder, "nve-grompp", ["grompp", "-f", "nve.mdp", "-c", "frame.gro",
               "-p", "system.top", "-o", "nve.tpr", "-po", "nve-processed.mdp", "-maxwarn", "1"])
    warnings = re.findall(r"(?m)^WARNING \d+ \[file [^\n]+:\n((?: {2}[^\n]+\n)+)", log)
    expected = ("You are not using center of mass motion removal (mdp option comm-mode), "
                "numerical rounding errors can lead to build up of kinetic energy of the center of mass")
    if [" ".join(message.split()).rstrip(".") for message in warnings] != [expected]:
        raise ValueError("GROMACS preflight warning differs from the expected COM rounding advisory")


def reference_nve(gmx, folder, steps, stride, threads):
    start = perf_counter()
    call(gmx, folder, "nve-mdrun", ["mdrun", "-deffnm", "nve", "-ntmpi", "1",
                                    "-ntomp", str(threads), "-nb", "cpu"])
    elapsed = perf_counter() - start
    call(gmx, folder, "thermo", ["energy", "-f", "nve.edr", "-o", "thermo.xvg", "-xvg", "none", "-dp"],
         "Potential\nKinetic-En.\nTotal-Energy\n0\n")
    rows = numeric_rows(folder / "thermo.xvg", 4)
    if len(rows) != 1 + steps//stride or any(
            not (math.isclose(row[0], i*stride*DT_PS, abs_tol=1e-6, rel_tol=0.0)
                 and math.isclose(row[1]+row[2], row[3], abs_tol=1e-8, rel_tol=0.0))
            for i, row in enumerate(rows)):
        raise ValueError("unexpected GROMACS thermodynamic sample times or energies")
    return {"elapsed_s": elapsed, "initial_UKE": rows[0][1:],
            "mean_sample_temperature_K": 2*math.fsum(row[2] for row in rows[1:]) / ((len(rows)-1)*DOF*KB),
            "thermo_samples": len(rows), "trajectory_sha256": sha(folder / "nve.trr")}


def cuda_nve(exe, folder, steps, stride):
    argv = [str(exe), "nve", "--deterministic", "--frames-every", str(stride), "initial.lj",
            "initial.vel", str(DT_PS), str(steps), "cuda"]
    retain(folder / "cuda-command.json", argv)
    start = perf_counter()
    with (folder / "cuda.stdout").open("wb") as out, (folder / "cuda.stderr").open("wb") as err:
        subprocess.run(argv, cwd=folder, stdout=out, stderr=err, check=True)
    return perf_counter() - start


def thermo(folder, steps, stride):
    # Store only the centered cross-products and sampled kinetic energies.
    # The regression includes all steps, with the independent variable in ns.
    terms = array("d")
    sampled_k = []
    max_momentum = 0.0
    with (folder / "thermo.tsv").open(newline="") as stream:
        for step, row in enumerate(csv.DictReader(stream, delimiter="\t")):
            u, k, e, *p = [float(row[key]) for key in ("U", "K", "E", "Px", "Py", "Pz")]
            if (not all(map(math.isfinite, [u, k, e, *p])) or u+k != e or int(row["step"]) != step
                    or float(row["time_ps"]) != step*DT_PS or k < 0):
                raise ValueError(f"invalid full-step thermodynamic sample {step}")
            if step == 0:
                initial = (u, k, e)
            elif step % stride == 0:
                sampled_k.append(k)
            max_momentum = max(max_momentum, math.hypot(*p))
            terms.append((step - steps/2) * (e - initial[2]))
    if len(terms) != steps+1:
        raise ValueError("unexpected number of CUDA temperature and energy samples")
    count = steps+1
    slope = math.fsum(terms) / (count*(count*count-1)/12 * DT_PS/1000)
    temperature = 2*math.fsum(sampled_k) / (len(sampled_k)*DOF*KB)
    return {"samples": count, "initial_UKE": initial, "final_UKE": (u, k, e),
            "energy_slope_kJ_mol_ns": slope, "mean_sample_temperature_K": temperature,
            "max_momentum_amu_nm_per_ps": max_momentum,
            "normalized_drift_per_ns": abs(slope)/(DOF*KB*temperature)}


def export_frames(folder, steps, stride, summary, gro):
    if not (folder / "complete.txt").is_file():
        raise ValueError("missing CUDA completion marker")
    state = (folder / "final-state.bin").read_bytes()
    if len(state) != HEADER.size + N*ATOM.size:
        raise ValueError("unexpected CUDA final state size")
    magic, atoms, count, dt, *box_and_energy = HEADER.unpack_from(state)
    if ((magic, atoms, count, dt) != (b"DYNANVE1", N, steps, DT_PS)
            or tuple(box_and_energy[6:]) != summary["final_UKE"]):
        raise ValueError("CUDA final-state identity or energy disagrees with full-step records")
    ax, by, cz, bx, cx, cy = box_and_energy[:6]
    if bx or cx or cy:
        raise ValueError("S5 trajectory must retain the orthogonal setup")
    box_line = f"{ax:.17g} {by:.17g} {cz:.17g}\n"
    with gro.open("w", encoding="ascii") as f:
        for step, atom, row in frame_rows(folder, steps, DT_PS, stride, N):
            if atom == 0:
                f.write(f"DynaMol S5 t= {step*DT_PS:.12g} step= {step}\n{N}\n")
            f.write(atom_line(atom+1, row[:3]))
            if atom+1 == N:
                f.write(box_line)
            if step == steps and ATOM.unpack_from(state, HEADER.size + atom*ATOM.size) != row:
                raise ValueError(f"last CUDA frame differs from final state at atom {atom}")
    return sha(folder / "final-state.bin")


def rdf(gmx, folder, name, trajectory, steps, stride):
    path = folder / f"{name}-rdf.xvg"
    log = call(gmx, folder, f"{name}-rdf", ["rdf", "-s", "gromacs/nve.tpr", "-f", str(trajectory),
               "-ref", "all", "-sel", "all", "-rmax", "1.205", "-bin", "0.005", "-norm", "rdf",
               "-b", str(stride*DT_PS), "-xvg", "none", "-o", path.name])
    matched = re.search(r"Analyzed (\d+) frames, last time ([0-9.]+)", log)
    if (not matched or int(matched[1]) != steps//stride
            or not math.isclose(float(matched[2]), steps*DT_PS, abs_tol=0.00051, rel_tol=0)):
        raise ValueError(f"unexpected GROMACS RDF time window for {name}")
    selected = [(r, g) for r, g in numeric_rows(path, 2) if 0.25 <= r <= 1.2]
    if [r for r, _ in selected] != [i/200 for i in range(50, 241)]:
        raise ValueError(f"wrong RDF grid in {path}")
    return selected


def verify(gmx, preparation, folder, steps, stride, threads):
    folder.mkdir()
    exe = executable()
    check_gromacs(gmx, folder)
    sources = source_manifest()
    prepared, system, lj, mode, velocities = prepare_inputs(preparation, folder)
    report_path = folder / "report.json"
    report = {"stage": "same_state_single_point", "atoms": N, "dt_ps": DT_PS, "steps": steps,
              "stride": stride, "m1_accepted": False, "reference_threads": threads,
              "initial_sha256": prepared["initial_sha256"], "source_sha256": sources,
              "cuda_executable_sha256": sha(exe), "gromacs_executable_sha256": sha(Path(gmx))}
    retain(report_path, report)
    report["single_point"] = single_point(exe, gmx, folder / "single-point", system, lj, mode)
    report["stage"] = "reference_preflight"
    report["initial_momentum_amu_nm_per_ps"] = math.hypot(
        *(MASS * math.fsum(row[k] for row in velocities) for k in (1, 2, 3)))
    retain(report_path, report)
    if not report["single_point"]["passed"]:
        raise ValueError("S5 static reference did not meet its limits")
    reference_input(gmx, folder / "gromacs", system, lj, mode, velocities, steps, stride)
    report["stage"] = "paired_nve"
    retain(report_path, report)
    with ThreadPoolExecutor(max_workers=2) as pool:
        gpu = pool.submit(cuda_nve, exe, folder, steps, stride)
        reference = pool.submit(reference_nve, gmx, folder / "gromacs", steps, stride, threads)
        elapsed = gpu.result()
        reference_result = reference.result()

    summary = thermo(folder / "cuda", steps, stride)
    summary["elapsed_s"] = elapsed
    summary["thermo_sha256"] = sha(folder / "cuda/thermo.tsv")
    summary["residency"] = residency(folder / "cuda")
    report.update(stage="frame_and_rdf_validation", cuda=summary, gromacs=reference_result)
    retain(report_path, report)
    gro = folder / "cuda-coordinates.gro"
    summary["final_state_sha256"] = export_frames(folder / "cuda", steps, stride, summary, gro)
    target = rdf(gmx, folder, "cuda", gro, steps, stride)
    truth = rdf(gmx, folder, "gromacs", folder / "gromacs/nve.trr", steps, stride)
    delta = [abs(a-b) for (_, a), (_, b) in zip(target, truth, strict=True)]
    l2 = math.sqrt(math.fsum(x*x for x in delta)/len(delta))
    report["rdf"] = {"frames_per_engine": steps//stride, "first_time_ps": stride*DT_PS,
                     "last_time_ps": steps*DT_PS, "grid_start_nm": 0.25, "grid_end_nm": 1.2,
                     "bin_width_nm": 0.005, "bins": len(delta), "l2": l2, "max_abs": max(delta),
                     "cuda_file_sha256": sha(folder / "cuda-rdf.xvg"),
                     "gromacs_file_sha256": sha(folder / "gromacs-rdf.xvg"),
                     "within_l2_limit": l2 < RDF_LIMIT}
    u, k, _ = summary["initial_UKE"]
    u_ref, k_ref, _ = reference_result["initial_UKE"]
    start_aligned = math.isclose(u, u_ref, rel_tol=1e-5) and math.isclose(k, k_ref, rel_tol=1e-10)
    report["initial_energy_alignment"] = {"potential_rel": abs(u-u_ref)/abs(u_ref),
                                          "kinetic_rel": abs(k-k_ref)/abs(k_ref), "passed": start_aligned}
    source_stable = (sources == source_manifest() and sha(exe) == report["cuda_executable_sha256"]
                     and sha(Path(gmx)) == report["gromacs_executable_sha256"])
    drift_within = summary["normalized_drift_per_ns"] < DRIFT_LIMIT_PER_NS
    report["million_step_drift_passed"] = drift_within if steps == PRODUCTION_STEPS else None
    passed = source_stable and start_aligned and l2 < RDF_LIMIT
    report.update(stage="completed", source_stable=source_stable, diagnostics_passed=passed,
                  m1_g3_pair_passed=steps == PRODUCTION_STEPS and drift_within and passed)
    retain(report_path, report)
    print(json.dumps({key: value for key, value in report.items() if key != "source_sha256"}, indent=2))
    return int(not passed or (steps == PRODUCTION_STEPS and not drift_within))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", type=Path, required=True)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0 or args.steps <= 0 or args.stride <= 0 or args.steps % args.stride:
        parser.error("positive counts required, with steps divisible by frame stride")
    raise SystemExit(verify(str(args.gmx.resolve(strict=True)), args.preparation.resolve(strict=True),
                            args.output.resolve(), args.steps, args.stride, args.threads))
