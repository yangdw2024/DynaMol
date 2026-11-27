"""Check both native backends against independent 65-digit analytical forces.

This is an additional analytical regression for FL-003. The frozen central
finite-difference gate remains in verify_l1.py.
"""
import json
import math
from decimal import Decimal as D, localcontext
from itertools import combinations
from pathlib import Path
from random import Random
import subprocess
import tempfile

from fixtures import RUNS, System, executable, fixture


def reference(system, sigma, epsilon, cutoff, mode, start):
    exact = lambda value: D.from_float(float(value))
    ax, by, cz, bx, cx, cy = map(exact, system.box)
    sigma, epsilon, cutoff, start = map(exact, (sigma, epsilon, cutoff, start))
    positions = [list(map(exact, row)) for row in system.xyz]
    forces = [[D(0) for _ in range(3)] for _ in positions]
    coefficients = []
    for n, sign in ((6, -1), (12, 1)):
        a = b = D(0)
        if mode == "switch":
            width = cutoff - start
            a = -n * ((n + 4) * cutoff - (n + 1) * start) / (
                cutoff ** (n + 2) * width ** 2)
            b = n * ((n + 3) * cutoff - (n + 1) * start) / (
                cutoff ** (n + 2) * width ** 3)
        coefficients.append((n, sign * 4 * epsilon * sigma ** n, a, b))
    for i, j in combinations(range(len(positions)), 2):
        dx, dy, dz = (x - y for x, y in zip(positions[i], positions[j]))
        nz = (dz / cz).to_integral_value()
        dx, dy, dz = dx - nz * cx, dy - nz * cy, dz - nz * cz
        ny = (dy / by).to_integral_value()
        dx, dy = dx - ny * bx, dy - ny * by
        dx -= ax * (dx / ax).to_integral_value()
        distance = (dx * dx + dy * dy + dz * dz).sqrt()
        if distance >= cutoff:
            continue
        if not distance:
            raise ValueError("overlap in independent reference")
        x = max(D(0), distance - start)
        # Evaluate the two signed inverse powers separately at high precision.
        radial = sum(scale * (n / distance ** (n + 1) + a * x ** 2 + b * x ** 3)
                     for n, scale, a, b in coefficients)
        for k, offset in enumerate((dx, dy, dz)):
            value = radial * offset / distance
            forces[i][k] += value
            forces[j][k] -= value
    return forces


def compare(folder, system, mode, sigma=0.34, epsilon=0.997, cutoff=1.0, start=0.8):
    folder.mkdir()
    modifier = f"switch {start}" if mode == "switch" else mode
    lines = [" ".join(map(str, system.box)), f"{sigma} {epsilon} {cutoff}", modifier]
    lines.extend(" ".join(map(str, row)) for row in system.xyz)
    (folder / "input.lj").write_text("\n".join(lines) + "\n", encoding="ascii")
    exact_forces = reference(system, sigma, epsilon, cutoff, mode, start)
    native = {}
    for backend in ("cpu", "oracle"):
        output = subprocess.check_output(
            [executable(), "point", backend, "input.lj"], cwd=folder, text=True)
        (folder / f"{backend}.txt").write_text(output, encoding="ascii")
        native[backend] = [list(map(float, line.split()[2:]))
                           for line in output.splitlines() if line.startswith("force ")]
        if len(native[backend]) != len(system.xyz):
            raise ValueError("incomplete native forces")
    metrics = {}
    for backend, forces in native.items():
        errors = [abs(D.from_float(value) - ref)
                  for row, refs in zip(forces, exact_forces) for value, ref in zip(row, refs)]
        relative = [error / max(abs(ref), D("1e-12"))
                    for error, ref in zip(errors, (x for row in exact_forces for x in row))]
        metrics[backend] = {"max_abs": float(max(errors)), "max_rel": float(max(relative))}
    disagreement = max(abs(x - y) for a, b in zip(native["cpu"], native["oracle"])
                       for x, y in zip(a, b))
    # The existing backend agreement limit is also checked on perturbed inputs.
    # Analytical relative error is an extra check at the G1 force-relative limit.
    passed = (math.isfinite(disagreement) and disagreement < 1e-12
              and all(math.isfinite(row["max_rel"]) and row["max_rel"] < 1e-8
                      for row in metrics.values()))
    return {"case": folder.name, "atoms": len(system.xyz), "mode": mode,
            "sigma": sigma, "epsilon": epsilon, "cutoff": cutoff, "start": start,
            "backend_max_abs": disagreement, "analytical_errors": metrics, "passed": passed}


def run():
    folder = Path(tempfile.mkdtemp(prefix="lj-reference-", dir=RUNS))
    systems = [(name, fixture(name)) for name in
               ("S0_DIMER", "S1_ORTHO_64", "S2_TRICLINIC_256")]
    for seed in (731, 20261125):
        rng = Random(seed)
        original = fixture("S2_TRICLINIC_256")
        perturbed = [tuple(x + rng.uniform(-1e-4, 1e-4) for x in row)
                     for row in original.xyz]
        systems.append((f"S2_perturbed_{seed}", System(original.box, perturbed)))
    cases = [compare(folder / f"{name}_{mode}", system, mode)
             for name, system in systems for mode in ("plain", "shift", "switch")]
    # Check a second parameter set on both sides of the switch and cutoff.
    for radius in (0.32, 0.719, 0.721, 0.899, 0.901):
        system = System((3, 3, 3, 1.35, -0.75, 1.2), [(radius, 0, 0), (0, 0, 0)])
        for mode in ("plain", "shift", "switch"):
            cases.append(compare(folder / f"dimer_{radius}_{mode}", system, mode,
                                 sigma=0.29, epsilon=0.53, cutoff=0.9, start=0.72))
    print(json.dumps({"precision": 65, "run": str(folder), "cases": cases,
                      "passed": all(case["passed"] for case in cases)},
                     indent=2, allow_nan=False))
    return int(not all(case["passed"] for case in cases))


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 65
        raise SystemExit(run())
