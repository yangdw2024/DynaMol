"""Bound truncation of the proposed extrapolated stencil on frozen G1 inputs.

Diagnostic for the FL-002 approval package. This does not change verify_l1.py.
"""
import json
from decimal import Decimal as D, localcontext
from itertools import combinations

from check_lj_reference import reference
from fixtures import fixture


def fifth_bound(power, lower_radius):
    # The three terms of d^5(r^a)/dx^5 have x, x^3 and x^5 factors.
    # Bounding |x| by r gives this bound for every Cartesian direction.
    coefficient = abs(power * (power - 2) * (power - 4))
    coefficient *= 15 + 10 * abs(power - 6) + abs((power - 6) * (power - 8))
    return coefficient * lower_radius ** (power - 5)


def bound(name):
    system = fixture(name)
    exact = lambda value: D.from_float(float(value))
    ax, by, cz, bx, cx, cy = map(exact, system.box)
    positions = [list(map(exact, row)) for row in system.xyz]
    sigma, epsilon, start = map(exact, (0.34, 0.997, 0.8))
    cutoff, h = D(1), D("1e-6")
    if cutoff + h >= min(ax, by, cz) / 2:
        raise ValueError("stencil exceeds the unique-image cutoff bound")
    width = cutoff - start
    coefficients = []
    linear = cubic = D(0)
    for n, sign in ((6, -1), (12, 1)):
        scale = sign * 4 * epsilon * sigma ** n
        a = -n * ((n + 4) * cutoff - (n + 1) * start) / (
            cutoff ** (n + 2) * width ** 2)
        b = n * ((n + 3) * cutoff - (n + 1) * start) / (
            cutoff ** (n + 2) * width ** 3)
        coefficients.append((n, scale))
        linear += scale * (-a * start ** 2 + b * start ** 3)
        cubic += scale * (-a / 3 + b * start)
    atom_bounds = [D(0)] * len(positions)
    margin = D("Infinity")
    for i, j in combinations(range(len(positions)), 2):
        dx, dy, dz = (x - y for x, y in zip(positions[i], positions[j]))
        nz = (dz / cz).to_integral_value()
        dx, dy, dz = dx - nz * cx, dy - nz * cy, dz - nz * cz
        ny = (dy / by).to_integral_value()
        dx, dy = dx - ny * bx, dy - ny * by
        dx -= ax * (dx / ax).to_integral_value()
        radius = (dx * dx + dy * dy + dz * dz).sqrt()
        margin = min(margin, abs(radius - start), abs(radius - cutoff))
        if abs(radius - cutoff) <= h or abs(radius - start) <= h:
            raise ValueError(f"{name} pair {i},{j} crosses a polynomial boundary")
        if radius > cutoff:
            continue
        lower = radius - h
        if lower <= 0:
            raise ValueError("stencil includes zero radius")
        derivative = sum(abs(scale) * fifth_bound(-n, lower) for n, scale in coefficients)
        if radius > start:
            derivative += abs(linear) * fifth_bound(1, lower)
            derivative += abs(cubic) * fifth_bound(3, lower)
        # Taylor remainders give |R(h)-F| <= h^4 M5 / 288.
        error = h ** 4 * derivative / 288
        atom_bounds[i] += error
        atom_bounds[j] += error
    analytical = reference(system, 0.34, 0.997, 1.0, "switch", 0.8)
    relative = max(error / max(abs(force) - error, D("1e-12"))
                   for error, row in zip(atom_bounds, analytical) for force in row)
    return {"system": name, "h_nm": str(h), "minimum_radial_boundary_margin_nm": str(margin),
            "max_absolute_truncation_bound": str(max(atom_bounds)),
            "max_relative_truncation_bound": str(relative),
            "relative_limit": "1e-8", "within_relative_limit": relative < D("1e-8")}


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 85
        rows = [bound(name) for name in ("S0_DIMER", "S1_ORTHO_64", "S2_TRICLINIC_256")]
        print(json.dumps({"status": "proposal only", "precision": 85, "cases": rows}, indent=2))
        raise SystemExit(int(not all(row["within_relative_limit"] for row in rows)))
