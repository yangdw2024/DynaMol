"""Measure velocity-Verlet convergence and conservation on the neutral A/B/A fixture."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import tempfile

KB = 0.00831446261815324
FIXTURE = Path(__file__).resolve().parent / "fixtures/molecular/explicit-force-switch"
# Masses of TPL_A, TPL_B, TPL_A in this fixture, in GRO file order.
MASSES = (12, 16, 12, 16, 16, 12, 12, 16, 12, 16)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(folder, repeats):
    lines = (FIXTURE / "frame.gro").read_text().splitlines()
    rows = lines[2:-1]
    size = float(lines[-1].split()[0])
    if int(lines[1]) != 10 or len(rows) != 10 or list(map(float, lines[-1].split())) != [size] * 3:
        raise ValueError("expected the orthorhombic ten-atom A/B/A fixture")
    positions = [list(map(float, row[20:].split())) for row in rows]
    # Make each molecule continuous before placing copies in the larger periodic box.
    for begin, end in [(0, 4), (4, 6), (6, 10)]:
        for i in range(begin + 1, end):
            for k in range(3):
                delta = positions[i][k] - positions[i - 1][k]
                positions[i][k] -= size * round(delta / size)

    copies = repeats**3
    seed = 18731
    rng = random.Random(seed)
    out = ["Neutral unconstrained A/B/A NVE", str(copies * len(rows))]
    for copy, offset in enumerate(itertools.product(range(repeats), repeat=3)):
        # Equal and opposite pair momenta for unequal masses. Every component is
        # exactly representable in both binary64 and this six-decimal GRO.
        light = [i for i, m in enumerate(MASSES) if m == 12]
        heavy = [i for i, m in enumerate(MASSES) if m == 16]
        rng.shuffle(heavy)
        velocities = [[0.] * 3 for _ in rows]
        for i, j in zip(light, heavy):
            mode = [rng.randrange(-5, 6) / 64 for _ in range(3)]
            velocities[i] = [4 * x for x in mode]
            velocities[j] = [-3 * x for x in mode]
        for i, row in enumerate(rows):
            xyz = [(x + shift * size) % (size * repeats) for x, shift in zip(positions[i], offset)]
            label = f"{int(row[:5]) + 3 * copy:5d}{row[5:15]}{10 * copy + i + 1:5d}"
            out.append(label + "".join(f"{x:10.5f}" for x in xyz)
                       + "".join(f"{v:10.6f}" for v in velocities[i]))
    out.append(" ".join([str(size * repeats)] * 3))
    (folder / "initial.gro").write_text("\n".join(out) + "\n", encoding="ascii")
    top = (FIXTURE / "system.top").read_text()
    prefix, molecules = top.split("[ molecules ]")
    (folder / "system.top").write_text(prefix + "[ molecules ]\n" + (molecules.strip() + "\n") * copies)
    for name in ("a.itp", "b.itp"):
        shutil.copyfile(FIXTURE / name, folder / name)
    return {"replicas_per_dimension": repeats, "atoms": copies * 10, "velocity_seed": seed,
            "input_sha256": {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}}


def trial(exe, folder, stage, dt, duration, spacing, masses):
    steps = round(duration / dt)
    stride = round(spacing / dt)
    name = f"{stage}-{dt:g}ps"
    command = [str(exe), "molecular-nve", "cpu", "--gro", str(folder / "initial.gro"),
               "--top", str(folder / "system.top"), "--cutoff", "1", "--modifier", "force-switch",
               "--switch", "0.8", "--dt", str(dt), "--steps", str(steps), "--stride", str(stride)]
    if steps % stride or not math.isclose(spacing, dt * stride):
        raise ValueError("sample times are not aligned")
    energies, times = [], []
    max_momentum = 0.
    with (folder / (name + ".stderr")).open("wb") as stderr, \
            (folder / (name + ".csv")).open("w", newline="") as thermo, \
            subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr) as proc:
        log = csv.writer(thermo)
        log.writerow(["step", "time_ps", "U_kj_mol", "K_kj_mol", "E_kj_mol", "Px", "Py", "Pz"])
        for index, line in enumerate(proc.stdout):
            frame = json.loads(line)
            step = index * stride
            time = frame["time_ps"]
            xyz = frame["positions_nm"]
            velocities = frame["velocities_nm_ps"]
            potential, kinetic, total = (frame[k + "_kj_mol"] for k in ("potential", "kinetic", "total"))
            momentum = frame["momentum_amu_nm_ps"]
            if (len(xyz) != len(masses) or len(velocities) != len(masses) or len(momentum) != 3
                    or any(len(v) != 3 or not all(map(math.isfinite, v)) for v in itertools.chain(xyz, velocities))
                    or frame["step"] != step or time != step * dt
                    or not all(map(math.isfinite, (potential, kinetic, total, *momentum)))
                    or total != potential + kinetic):
                raise ValueError(f"inconsistent frame at {name} step {step}")
            measured_k = math.fsum(m * math.fsum(x*x for x in v) / 2 for m, v in zip(masses, velocities))
            measured_p = [math.fsum(m * v[k] for m, v in zip(masses, velocities)) for k in range(3)]
            if not math.isclose(kinetic, measured_k, rel_tol=1e-13, abs_tol=1e-13) or math.dist(momentum, measured_p) > 1e-11:
                raise ValueError(f"kinetic energy or momentum disagrees with velocities at step {step}")
            if step == 0:
                if kinetic <= 0 or any(momentum):
                    raise ValueError("expected nonzero kinetic energy and exact initial zero momentum")
                initial_kinetic = kinetic
            p_norm = math.hypot(*momentum)
            max_momentum = max(max_momentum, p_norm)
            times.append(time)
            energies.append(total)
            log.writerow([step, time, potential, kinetic, total, *momentum])
            if step == steps:
                write_json(folder / (name + "-final.json"), frame)
        if proc.wait() or len(energies) != steps // stride + 1:
            raise ValueError(f"incomplete trajectory; inspect {name}.stderr")
    mean_t, mean_e = statistics.fmean(times), statistics.fmean(energies)
    slope = math.fsum((t-mean_t)*(e-mean_e) for t, e in zip(times, energies)) / math.fsum((t-mean_t)**2 for t in times)
    return dict(stage=stage, dt_ps=dt, steps=steps, duration_ps=duration, stride=stride,
                frames=len(energies), sigma_energy_kj_mol=statistics.pstdev(energies),
                initial_kinetic_kj_mol=initial_kinetic,
                initial_temperature_k=2*initial_kinetic/((3*len(masses)-3)*KB),
                slope_kj_mol_ps=slope, normalized_drift_per_ps=abs(slope)/(2*initial_kinetic),
                initial_momentum_norm=0., final_momentum_norm=p_norm, max_momentum_norm=max_momentum,
                thermo_sha256=sha256(folder / (name + ".csv")), command=command)


def order(runs):
    # Three equally spaced points in log(dt); the least-squares slope equals
    # the difference of the endpoint log sigmas divided by the endpoint span.
    sigma = [r["sigma_energy_kj_mol"] for r in runs]
    dt = [r["dt_ps"] for r in runs]
    return {"fitted": math.log(sigma[0]/sigma[-1])/math.log(dt[0]/dt[-1]),
            "local": [math.log(a/b, 2) for a, b in zip(sigma, sigma[1:])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicas", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    exe = args.binary.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"nve-{args.replicas**3*10}-", dir=args.output.resolve()))
    prep = prepare(folder, args.replicas)
    masses = MASSES * (args.replicas**3)
    report = dict(preparation=prep, executable_sha256=sha256(exe), run=str(folder),
                  classification="neutral molecular candidate diagnostics", dof=len(masses)*3-3,
                  statistics="Population std and unweighted OLS over all equally spaced frames, step zero included. "
                             "Normalized drift = abs(slope)/(dof*kB*T_initial) = abs(slope)/(2*K_initial).",
                  planned_dt_ps=[.0005, .00025, .000125], runs=[])
    for stage, duration, spacing, timesteps in [
        ("pilot", .1, .0005, report["planned_dt_ps"]),
        ("order", 10., .002, report["planned_dt_ps"]),
        ("coarse", 10., .002, [.002, .001]),
        ("long", 100., .01, [.001]),
    ]:
        for dt in timesteps:
            result = trial(exe, folder, stage, dt, duration, spacing, masses)
            report["runs"].append(result)
            write_json(folder / "report.json", report)
            print(f"{folder.name} {stage} {dt:g} ps: sigma={result['sigma_energy_kj_mol']:.8g}", flush=True)
    pilot, main_runs = report["runs"][:3], report["runs"][3:6]
    coarse = report["runs"][6:8] + main_runs[:1]
    long = report["runs"][-1]
    report.update(pilot_order=order(pilot), order=order(main_runs), coarse_diagnostic_order=order(coarse))
    report["checks"] = {"order": 1.90 <= report["order"]["fitted"] <= 2.10,
                        "normalized_drift": long["normalized_drift_per_ps"] < 1e-5,
                        "final_momentum": long["final_momentum_norm"] < 1e-10}
    report["passed"] = all(report["checks"].values())
    write_json(folder / "report.json", report)
    print(folder / "report.json", flush=True)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
