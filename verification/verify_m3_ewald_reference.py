"""Report a direct cubic Ewald sum against a frozen GROMACS diagnostic fixture."""
import hashlib
import json
import math
from pathlib import Path

try:
    from verification.m3_ewald_oracle import solve
except ImportError:
    from m3_ewald_oracle import solve


FIXTURE = Path(__file__).parent / "fixtures/m3-ewald/cubic-neutral"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def maximum_difference(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("reference array length mismatch")
    return max((abs(a - b) for a, b in zip(actual, expected, strict=True)), default=0.0)


def finite_difference_diagnostics(reference):
    positions = reference["positions_nm"]
    charges = reference["charges_e"]
    length = reference["box_nm"][0]
    cutoff = reference["cutoff_nm"]
    modes = reference["modes"]
    rtol = reference["ewald_rtol"]
    options = dict(cutoff=cutoff, modes=modes, rtol=rtol)
    point = solve(positions, charges, length, set(), {}, **options)
    h = 2e-5
    force_errors = []
    for atom in range(len(positions)):
        for axis in range(3):
            plus = [xyz[:] for xyz in positions]
            minus = [xyz[:] for xyz in positions]
            plus[atom][axis] += h
            minus[atom][axis] -= h
            d_u = (
                solve(plus, charges, length, set(), {}, **options)["potential"]
                - solve(minus, charges, length, set(), {}, **options)["potential"]
            ) / (2 * h)
            force_errors.append(abs(-d_u - point["forces"][3 * atom + axis]))

    plus_scale, minus_scale = 1 + h, 1 - h
    plus = [[x * plus_scale for x in xyz] for xyz in positions]
    minus = [[x * minus_scale for x in xyz] for xyz in positions]
    d_u = (
        solve(plus, charges, length * plus_scale, set(), {}, **options)["potential"]
        - solve(minus, charges, length * minus_scale, set(), {}, **options)["potential"]
    ) / (2 * h)
    virial_trace = sum(point["virial"][axis * 3 + axis] for axis in range(3))
    return {
        "max_force_coordinate_fd_abs": max(force_errors),
        "half_isotropic_box_fd": d_u / 2,
        "virial_trace": virial_trace,
        "isotropic_virial_trace_abs": abs(d_u / 2 - virial_trace),
    }


def verify(fixture=FIXTURE):
    reference = json.loads((fixture / "reference.json").read_text(encoding="utf-8"))
    input_hashes = {
        name: sha(fixture / name) for name in ("frame.gro", "system.top", "point.mdp")
    }
    if input_hashes != reference["inputs_sha256"]:
        raise ValueError("fixture input SHA-256 mismatch")
    output_hashes = {
        name: sha(fixture / name)
        for name in ("gromacs-energies.xvg", "gromacs-forces.xvg")
    }
    if output_hashes != reference["gromacs_output_sha256"]:
        raise ValueError("GROMACS reference output SHA-256 mismatch")
    gmx_energy = next(
        row for row in (fixture / "gromacs-energies.xvg").read_text().splitlines()
        if row.strip() and not row.startswith(("#", "@"))
    )
    energy_values = list(map(float, gmx_energy.split()))
    gmx_force = next(
        row for row in (fixture / "gromacs-forces.xvg").read_text().splitlines()
        if row.strip() and not row.startswith(("#", "@"))
    )
    force_values = list(map(float, gmx_force.split()))[1:]
    if (
        energy_values[1] != reference["potential_kj_mol"]
        or energy_values[2:] != reference["virial_kj_mol"]
        or force_values != reference["forces_kj_mol_nm"]
    ):
        raise ValueError("raw GROMACS output differs from the recorded reference values")
    oracle = solve(
        reference["positions_nm"],
        reference["charges_e"],
        reference["box_nm"][0],
        set(),
        {},
        cutoff=reference["cutoff_nm"],
        rtol=reference["ewald_rtol"],
        modes=reference["modes"],
    )
    finite = finite_difference_diagnostics(reference)
    errors = {
        "potential_kj_mol": abs(oracle["potential"] - energy_values[1]),
        "max_force_kj_mol_nm": maximum_difference(oracle["forces"], force_values),
        "max_virial_kj_mol": maximum_difference(oracle["virial"], energy_values[2:]),
    }
    if not all(math.isfinite(value) for value in errors.values()):
        raise ValueError("non-finite Ewald diagnostic")
    return {
        "scope": "independent direct Ewald sum; four-site neutral cubic fixture",
        "diagnostic_only": True,
        "gromacs": reference["engine"],
        "gromacs_sha256": reference["gromacs_sha256"],
        "input_sha256": input_hashes,
        "gromacs_output_sha256": output_hashes,
        "errors": errors,
        "finite_difference_diagnostics": finite,
        "fourier_spacing_sensitivity": reference["fourier_spacing_sensitivity"],
        "acceptance_threshold_changed": False,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
