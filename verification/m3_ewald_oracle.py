"""Finite direct reciprocal-lattice sum for the cubic, neutral M3 reference fixture.

Coordinates are nm, charges e. Return kJ/mol, kJ/(mol nm) and GROMACS internal
virial (one half the fixed-fractional-coordinate affine energy derivative).
The cube of Fourier modes is symmetric; each conjugate mode is included.
"""
from cmath import exp
from itertools import combinations, product
from math import erf, erfc, exp as real_exp, fsum, isfinite, pi, sqrt

COULOMB = 138.935457644382


def solve(positions, charges, length, excluded, scaled, *, cutoff=1., rtol=1e-8, modes=22, shift=False):
    if (
        not positions
        or len(positions) != len(charges)
        or not isfinite(length)
        or length <= 0
        or not all(isfinite(q) for q in charges)
        or fsum(charges) != 0.
        or not isfinite(cutoff)
        or cutoff <= 0
        or cutoff >= length / 2
        or not isfinite(rtol)
        or not 0 < rtol < 1
        or not isinstance(modes, int)
        or modes < 1
        or any(len(r) != 3 or not all(isfinite(x) for x in r) for r in positions)
    ):
        raise ValueError("requires a neutral cubic system and single-image real cutoff")
    if any(not (0 <= i < j < len(positions)) for i, j in excluded):
        raise ValueError("excluded pairs must use valid ordered atom indices")
    if any(pair not in excluded or not isfinite(scale) or scale < 0
           for pair, scale in scaled.items()):
        raise ValueError("scaled Coulomb pairs must be finite excluded-pair scales")
    lo, hi = 0., 12. / cutoff
    for _ in range(80):
        beta = (lo + hi) / 2
        if erfc(beta * cutoff) > rtol:
            lo = beta
        else:
            hi = beta
    beta = (lo + hi) / 2
    forces = [[0., 0., 0.] for _ in positions]
    virial = [[0., 0., 0.] for _ in range(3)]
    real_terms = []
    for i, j in combinations(range(len(positions)), 2):
        delta = [a-b for a, b in zip(positions[i], positions[j])]
        delta = [d - length * round(d / length) for d in delta]
        r = sqrt(fsum(d*d for d in delta))
        if r == 0:
            raise ValueError(f"overlapping Ewald sites {i} {j}")
        br = beta * r
        gaussian = 2*br*real_exp(-br*br)/sqrt(pi)
        if (i, j) in excluded:
            # Undo the entire primary-image reciprocal contribution and then add
            # the explicit topology-dependent Coulomb-14 interaction.
            u = scaled.get((i, j), 0.) - erf(br)
            f = u + gaussian
        elif r < cutoff:
            u = erfc(br)
            if shift:
                u -= erfc(beta * cutoff) * r / cutoff
            f = erfc(br) + gaussian
        else:
            continue
        qq = COULOMB * charges[i] * charges[j]
        real_terms.append(qq*u/r)
        for a in range(3):
            component = qq*f*delta[a]/r**3
            forces[i][a] += component
            forces[j][a] -= component
            for b in range(3):
                virial[a][b] -= 0.5*component*delta[b]

    twopi_over_l = 2*pi/length
    phases = [[[exp(1j*twopi_over_l*n*x) for n in range(-modes, modes+1)]
               for x in xyz] for xyz in positions]
    reciprocal_terms = []
    for n in product(range(-modes, modes+1), repeat=3):
        if n <= (0, 0, 0):
            continue
        k = [index*twopi_over_l for index in n]
        k2 = fsum(v*v for v in k)
        # Include both members of each +/- k pair.
        weight = 4*pi*COULOMB/length**3 * real_exp(-k2/(4*beta*beta))/k2
        ix, iy, iz = (modes+index for index in n)
        particles = [q*phase[0][ix]*phase[1][iy]*phase[2][iz] for q, phase in zip(charges, phases)]
        structure = complex(fsum(z.real for z in particles), fsum(z.imag for z in particles))
        energy = weight * abs(structure)**2
        reciprocal_terms.append(energy)
        for force, particle in zip(forces, particles):
            amplitude = 2*weight*(particle*structure.conjugate()).imag
            for a in range(3):
                force[a] += amplitude*k[a]
        for a, b in product(range(3), repeat=2):
            virial[a][b] += 0.5*energy*((2/k2 + 1/(2*beta*beta))*k[a]*k[b] - (a == b))
    self_energy = -COULOMB * beta/sqrt(pi) * fsum(q*q for q in charges)
    return {"potential": fsum(real_terms)+fsum(reciprocal_terms)+self_energy,
            "forces": [v for xyz in forces for v in xyz],
            "virial": [v for row in virial for v in row]}
