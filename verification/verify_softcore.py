"""Verify f64 soft-core physics, bounded minimization, and handoff to standard NVE."""
import argparse
import csv
from decimal import Decimal as D, localcontext
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from compare_gromacs import COMPONENTS, VIRIAL_NAMES, call, inputs, reference_point
from fixtures import RUNS, System, executable, parse_point, write_point
from run_suite import source_manifest
from verify_cuda_nve import last_state


PINNED = "67294b212160a3fc74df3ed3a5cdbc616924ab285329623246ac08bfece7481b"
TARGET = 1000.0
MOVE_CAP = 0.01
ALPHA, LAMBDA = 0.5, 0.95
BOX = (3, 3.4, 3.8, 1.4, -1.0, 1.1)
ORTHO = (3, 3, 3, 0, 0, 0)
G2_LIMITS = {"energy_rel": 1e-6, "force_rmsd": 1e-6, "force_max_abs": 1e-5, "virial_max_rel": 1e-5}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(folder, label, args, failure=None):
    argv = [executable(), *args]
    (folder / (label + ".command.json")).write_text(json.dumps(list(map(str, argv))), encoding="utf-8")
    done = subprocess.run(argv, cwd=folder, capture_output=True, timeout=600)
    (folder / (label + ".stdout")).write_bytes(done.stdout)
    (folder / (label + ".stderr")).write_bytes(done.stderr)
    error = done.stderr.decode("utf-8", errors="replace")
    if failure is None and done.returncode:
        raise ValueError(f"{label} exited {done.returncode}: {error.strip()}")
    if failure is not None and not (done.returncode != 0 and failure in error):
        raise ValueError(f"{label} did not report the expected failure: {error.strip()}")
    return done.stdout.decode("ascii"), error.strip()


def point(folder, label, name, count, backend="cuda-softcore", alpha=ALPHA, lam=LAMBDA):
    options = [str(alpha), str(lam)] if backend == "cuda-softcore" else []
    output, _ = command(folder, label, ["point", backend, name, *options])
    return parse_point(output, count)


def box_vectors(values):
    ax, by, cz, bx, cx, cy = values
    return ((ax, 0, 0), (bx, by, 0), (cx, cy, cz))


def closest_image(system, pair=(0, 1), convert=float):
    cell = [[convert(str(v)) for v in axis] for axis in box_vectors(system.box)]
    a, b = ([convert(str(x)) for x in system.xyz[i]] for i in pair)
    candidates = [tuple(a[k] - b[k] + sum(n * axis[k] for n, axis in zip(shift, cell))
                        for k in range(3)) for shift in product((-1, 0, 1), repeat=3)]
    return min(candidates, key=lambda d: sum(v*v for v in d))


def energy_reference(mode, alpha, lam):
    """Independent decimal energy. Obtain the cutoff derivatives numerically."""
    alpha, lam, sigma, epsilon, cutoff = map(lambda value: D(str(value)), (alpha, lam, 0.34, 0.997, 1))
    def bare(r):
        den = alpha * (1 - lam) + (r / sigma) ** 6
        return 4 * lam * epsilon * (den ** -2 - den ** -1)
    shift = D(0) if mode == "plain" else bare(cutoff)
    a, b, start = D(0), D(0), cutoff
    if mode.startswith("switch"):
        start = D(mode.split()[1])
        w = cutoff - start
        h = D("1e-17")
        center, plus, minus = bare(cutoff), bare(cutoff+h), bare(cutoff-h)
        force = (minus-plus) / (2*h)
        slope = (2*center-plus-minus) / h**2
        a, b = (w*slope-3*force)/w**2, (2*force-w*slope)/w**3
        shift -= a*w**3/3 + b*w**4/4

    def energy(d):
        r = sum(x*x for x in d).sqrt()
        if r >= cutoff:
            return D(0)
        x = max(D(0), r-start)
        return bare(r) - shift - a*x**3/3 - b*x**4/4
    return energy


def relative(value, reference):
    return abs(value - reference) / max(abs(reference), 1e-12)


def differences(d, energy, step):
    force = []
    virial = [[0.0] * 3 for _ in range(3)]
    for k in range(3):
        plus, minus = list(d), list(d)
        plus[k], minus[k] = d[k] + step, d[k] - step
        force.append(float((energy(minus) - energy(plus)) / (2*step)))
        for a in range(3):
            plus[k], minus[k] = d[k] + step*d[a], d[k] - step*d[a]
            virial[a][k] = float((energy(plus) - energy(minus)) / (4*step))
    return force, virial


def differential_checks(run):
    cases = [
        ("near", ORTHO, [(0.04, 0, 0), (0, 0, 0)], "plain", ALPHA, LAMBDA),
        ("soft_origin", ORTHO, [(0, 0, 0)] * 2, "plain", ALPHA, LAMBDA),
        ("cross_boundary", BOX, [(0.02, 0.44, 0.37), (2.98, 0.44, 0.37)], "switch 0.8", ALPHA, LAMBDA),
        ("off_axis", BOX, [(1.46, 1.34, 1.24), (1.40, 1.30, 1.25)], "shift", 0.36, 0.91),
        ("switching_region", BOX, [(1.89, 1.08, 1.11), (1.0, 1.0, 1.0)], "switch 0.8", 0.20, 0.70),
        ("unsoftened", ORTHO, [(0.36, 0.08, 0.10), (0, 0, 0)], "switch 0.8", 0.0, 0.75),
    ]
    report = []
    for name, box, xyz, mode, alpha, lam in cases:
        folder = run / name
        folder.mkdir()
        system = System(box, xyz)
        write_point(folder / "input.lj", system, mode)
        energy, forces, virial = point(folder, "soft", "input.lj", 2, alpha=alpha, lam=lam)
        with localcontext() as precision:
            precision.prec = 70
            d = closest_image(system, convert=D)
            ref_energy = energy_reference(mode, alpha, lam)
            expected_energy = float(ref_energy(d))
            step = D("1e-6")
            ref_force, ref_virial = differences(d, ref_energy, step)
            if alpha == 0:
                half_force, _ = differences(d, ref_energy, step/2)
                quarter_force, _ = differences(d, ref_energy, step/4)
        force_error = max(relative(actual, expected) for actual, expected in zip(forces[0], ref_force))
        net_force = math.hypot(*(a+b for a, b in zip(*forces)))
        virial_error = max(relative(virial[i][j], ref_virial[i][j]) for i, j in COMPONENTS)
        energy_error = relative(energy, expected_energy)
        row = {"case": name, "energy_rel": energy_error, "fd_force_rel": force_error,
               "fd_virial_rel": virial_error, "net_force": net_force}
        force_passed = force_error < 1e-8
        if alpha == 0:
            # Near the LJ minimum the centered stencil's O(h^2) term can
            # dominate the relative error. Keep that result and verify the
            # endpoint both against scaled LJ and an extrapolated derivative.
            write_point(folder / "scaled.lj", system, mode, (0.34, 0.997*lam, 1.0))
            scaled = point(folder, "scaled", "scaled.lj", 2, "cuda-tiled-f64")
            extrapolated = [(4*q-h)/3 for h, q in zip(half_force, quarter_force)]
            richardson_error = max(relative(a, b) for a, b in zip(forces[0], extrapolated))
            exact_endpoint = (energy, forces, virial) == scaled
            row.update(fd_fixed_step_passed=force_passed,
                       fd_half_step_force_rel=max(relative(a, b) for a, b in zip(forces[0], half_force)),
                       fd_quarter_step_force_rel=max(relative(a, b) for a, b in zip(forces[0], quarter_force)),
                       extrapolated_force_rel=richardson_error, exact_scaled_lj=exact_endpoint)
            force_passed = exact_endpoint and richardson_error < 1e-8
        row["passed"] = energy_error < 1e-12 and force_passed and virial_error < 1e-7 and net_force < 1e-11
        if name in ("near", "switching_region"):
            energies = []
            for sign, label in ((-1, "minus"), (1, "plus")):
                move = [(xyz[0][0] + sign*1e-6, *xyz[0][1:]), xyz[1]]
                write_point(folder / (label + ".lj"), System(box, move), mode)
                energies.append(point(folder, label, label + ".lj", 2, alpha=alpha, lam=lam)[0])
            row["native_energy_fd_rel"] = relative(forces[0][0], (energies[0] - energies[1]) / 2e-6)
            row["passed"] &= row["native_energy_fd_rel"] < 1e-8
        report.append(row)

    folder = run / "endpoints"
    folder.mkdir()
    write_point(folder / "input.lj", System(ORTHO, [(0.36, 0, 0), (0, 0, 0)]), "switch 0.8")
    full = point(folder, "hard", "input.lj", 2, "cuda-tiled-f64")
    end = point(folder, "lambda_1", "input.lj", 2, lam=1)
    zero = point(folder, "lambda_0", "input.lj", 2, lam=0)
    write_point(folder / "cutoff.lj", System(ORTHO, [(1, 0, 0), (0, 0, 0)]), "plain")
    cut = point(folder, "cutoff", "cutoff.lj", 2)
    zeros = (0.0, [[0.0]*3]*2, [[0.0]*3]*3)
    report.append({"case": "endpoints", "agrees_at_lambda_1": full == end, "zero_at_lambda_0": zero == zeros,
                   "strict_cutoff": cut == zeros, "passed": full == end and zero == cut == zeros})
    return report


def g2_metrics(native, values, reference):
    energy, forces, virial = native
    delta = [a-b for a, b in zip((x for row in forces for x in row), reference, strict=True)]
    metrics = {"energy_rel": relative(energy, values["Potential"]),
               "force_rmsd": math.sqrt(math.fsum(d*d for d in delta) / len(delta)),
               "force_max_abs": max(map(abs, delta)),
               "virial_max_rel": max(relative(virial[i][j], values[k]) for (i, j), k in zip(COMPONENTS, VIRIAL_NAMES))}
    return {**metrics, "passed": all(metrics[k] < limit for k, limit in G2_LIMITS.items())}


def gromacs_softcore(run, gmx):
    out = []
    for distance in (0.04, 0.30, 0.78):
        folder = run / f"reference_{distance:g}"
        folder.mkdir()
        system = System(ORTHO, [(distance, 0, 0), (0, 0, 0)])
        inputs(folder, system, "None")
        with (folder / "point.mdp").open("a", encoding="ascii") as f:
            f.write("free-energy = yes\ninit-lambda-state = 1\n"
                    f"vdw-lambdas = 0 {LAMBDA} 1\n"
                    "couple-moltype = AR\ncouple-lambda0 = none\ncouple-lambda1 = vdw\ncouple-intramol = yes\n"
                    f"sc-function = beutler\nsc-alpha = {ALPHA}\n"
                    "sc-power = 1\nsc-r-power = 6\nsc-sigma = 0.34\nsc-coul = no\n")
        write_point(folder / "input.lj", system, "plain")
        soft = point(folder, "dynamol", "input.lj", 2)
        values, forces = reference_point(gmx, folder, 2)
        out.append({"distance_nm": distance, "alpha": ALPHA, "lambda": LAMBDA,
                    **g2_metrics(soft, values, forces)})
    return out


def read_geometry(path):
    box, params, modifier, *xyz = path.read_text(encoding="ascii").splitlines()
    return System(tuple(map(float, box.split())), [tuple(map(float, row.split())) for row in xyz]), tuple(map(float, params.split())), modifier


def minimize_and_run(run, geometry, velocities, gmx):
    folder = run / "minimization"
    folder.mkdir()
    initial = folder / "initial.lj"
    shutil.copyfile(geometry, initial)
    if sha(initial) != PINNED:
        raise ValueError("pinned 0.04 nm fixture hash mismatch")
    initial_system, _, _ = read_geometry(initial)
    count = len(initial_system.xyz)
    if count != 10_000:
        raise ValueError("pinned fixture must contain 10000 particles")
    pair = (1976, 1981)
    original_distance = math.hypot(*closest_image(initial_system, pair))
    if not math.isclose(original_distance, 0.04, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("pinned overlap pair changed")
    stdout, guard = command(folder, "guard", ["point", "cuda-tiled-mixed", initial.name],
                            "ERR_FORCE_OVERFLOW pair guard flags=4 atoms=1976,1981")
    if stdout:
        raise ValueError("guard emitted a purported single-point result")

    command(folder, "budget_one", ["minimize", "--softcore", initial.name, "1", "budget-one"],
            "did not reach the standard-force target")
    if any((folder / "budget-one" / name).exists() for name in ("complete.txt", "minimized.lj")):
        raise ValueError("failed minimization published a usable state")

    text, _ = command(folder, "minimize", ["minimize", "--softcore", initial.name, "500", "result"])
    summary = dict(line.split("=") for line in text.splitlines())
    steps, accepted = int(summary["attempts"]), int(summary["accepted"])
    result_folder = folder / "result"
    if (result_folder / "complete.txt").read_text() != text.replace("\r\n", "\n"):
        raise ValueError("incomplete minimization marker")
    with (result_folder / "minimization.tsv").open(newline="") as trace:
        rows = list(csv.DictReader(trace, delimiter="\t"))
    if [int(row["attempt"]) for row in rows] != list(range(steps + 1)) or not 0 < accepted <= steps <= 500:
        raise ValueError("minimization attempt budget or trace identity")
    previous = float(rows[0]["soft_energy"])
    meaningful = [row for row in rows if row["status"] == "accepted"]
    max_move = max(float(row["max_displacement_nm"]) for row in meaningful)
    if len(meaningful) != accepted or not 0.0 < max_move <= MOVE_CAP:
        raise ValueError("unexpected accepted displacement")
    for row in rows[1:]:
        energy = float(row["soft_energy"])
        if not math.isfinite(energy) or (row["status"] == "accepted" and not energy < previous):
            raise ValueError("accepted update does not descend the softened potential")
        if row["status"] != "accepted" and energy != previous:
            raise ValueError("rejected update changed the current state")
        previous = energy

    minimized = result_folder / "minimized.lj"
    final_system, params, modifier = read_geometry(minimized)
    if initial_system.box != final_system.box or len(final_system.xyz) != count or not modifier.startswith("switch"):
        raise ValueError("minimization changed the problem dimensions or cutoff style")
    exact = {}
    for backend in ("cpu", "cuda-tiled-f64", "cuda-tiled-mixed"):
        _, forces, _ = point(result_folder, backend, minimized.name, count, backend)
        exact[backend] = max(math.hypot(*row) for row in forces)
    if not all(value < TARGET for value in exact.values()) or sha(initial) != PINNED:
        raise ValueError("standard-force gate or input preservation failed")

    reference = folder / "gromacs-standard"
    reference.mkdir()
    # Feed both reference engines the same decimal coordinates retained in GRO.
    common = System(final_system.box, [tuple(float(f"{v:.15f}") for v in row) for row in final_system.xyz])
    inputs(reference, common, "Force-switch", cutoff=params[2],
           switch_start=float(modifier.split()[1]), decimal_places=15)
    write_point(reference / "input.lj", common, modifier, params)
    measured = point(reference, "dynamol", "input.lj", count, "cuda-tiled-f64")
    values, forces = reference_point(gmx, reference, count)
    standard_g2 = g2_metrics(measured, values, forces)

    nve = folder / "nve"
    nve.mkdir()
    shutil.copyfile(minimized, nve / "initial.lj")
    shutil.copyfile(velocities, nve / "initial.vel")
    command(nve, "nve", ["nve", "--deterministic", "--frames-every", "1000",
                         "initial.lj", "initial.vel", "0.002", "1000", "result"])
    state, _, samples = last_state(nve / "result", count, 1000, 0.002, 1000)
    e0 = float(samples[0]["E"])
    excursion = max(relative(float(sample["E"]), e0) for sample in samples)
    return {"guard": guard, "atoms": count, "attempts": steps, "accepted": accepted,
            "max_accepted_displacement_nm": max_move, "soft_energy_initial": float(rows[0]["soft_energy"]),
            "soft_energy_final": previous, "initial_pair_nm": original_distance,
            "final_pair_nm": math.hypot(*closest_image(final_system, pair)), "input_sha256": sha(initial),
            "minimized_sha256": sha(minimized), "initial_standard_max_force": float(summary["initial_standard_max_force"]),
            "final_max_standard_force": exact, "standard_gromacs": standard_g2,
            "nve": {"steps": 1000, "dt_ps": 0.002, "total_energy_peak_relative_excursion": excursion,
                    "initial_vel_sha256": sha(nve / "initial.vel"), "final_state_sha256": state},
            "passed": standard_g2["passed"] and excursion < 1e-3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--velocities", type=Path, required=True)
    parser.add_argument("--gmx", type=Path, required=True)
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="m1-softcore-", dir=RUNS))
    print(f"Artifacts: {run}", file=sys.stderr, flush=True)
    version = call(str(args.gmx), run, "version", ["--version"])
    if not any(line.startswith("GROMACS version:") and "2026." in line for line in version.splitlines()):
        raise ValueError("GROMACS 2026 required")
    if not any(line.startswith("Precision:") and line.split()[-1] == "double" for line in version.splitlines()):
        raise ValueError("GROMACS double precision required")
    sources = source_manifest()
    report = {"run": str(run), "m1_accepted": False, "source_sha256": sources,
              "executable_sha256": sha(executable()), "gromacs_sha256": sha(args.gmx)}

    def retain():
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        (run / "report.json").write_text(output, encoding="utf-8")
        return output

    report["derivatives"] = differential_checks(run)
    retain()
    report["softcore_gromacs"] = gromacs_softcore(run, str(args.gmx))
    retain()
    report["handoff"] = minimize_and_run(run, args.input, args.velocities, str(args.gmx))
    report["source_stable"] = sources == source_manifest()
    report["passed"] = (report["source_stable"] and all(row["passed"] for row in report["derivatives"])
                        and all(row["passed"] for row in report["softcore_gromacs"])
                        and report["handoff"]["passed"])
    print(retain(), end="")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
