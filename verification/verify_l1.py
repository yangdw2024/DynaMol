"""Run G1, using a 65-digit independent 4th-order Richardson extrapolation stencil for finite differences (with legacy 2-point diagnostics retained)."""
import json
import math
import subprocess
from decimal import Decimal as D, getcontext, ROUND_HALF_EVEN
from itertools import combinations
from fixtures import fixture, point, RUNS, executable

getcontext().prec = 65
H = D("1e-6")
RC = D("1")
START = D(".8")
SIGMA = D(".34")
EPSILON = D(".997")


def coefficients(n):
    w = RC - START
    a = -n*((n+4)*RC-(n+1)*START)/(RC**(n+2)*w**2)
    b = n*((n+3)*RC-(n+1)*START)/(RC**(n+2)*w**3)
    c = RC**(-n) - a*w**3/3 - b*w**4/4
    return n, 4*EPSILON*SIGMA**n * (1 if n == 12 else -1), a, b, c


POWERS = tuple(coefficients(n) for n in (6, 12))


def energy(d):
    r = sum(x*x for x in d).sqrt()
    if r >= RC:
        return D(0)
    x = max(D(0), r-START)
    return sum(scale*(r**(-n)-a*x**3/3-b*x**4/4-c) for n, scale, a, b, c in POWERS)


def decimal_stencils(system, step=None):
    h = H if step is None else step
    box = list(map(lambda t: D.from_float(float(t)), system.box))
    ax, by, cz, bx, cx, cy = box
    xyz = [tuple(D.from_float(float(t)) for t in p) for p in system.xyz]
    forces = [[D(0)]*3 for _ in xyz]
    virial = [[D(0)]*3 for _ in range(3)]
    # Terms independent of a perturbed atom cancel identically from U(+) - U(-).
    # Unique nearby image is fixed throughout each stencil since 2(rc+margin) < min diagonal.
    for i, j in combinations(range(len(xyz)), 2):
        dx, dy, dz = (x-y for x, y in zip(xyz[i], xyz[j]))
        nz = (dz/cz).to_integral_value(rounding=ROUND_HALF_EVEN)
        dz -= nz*cz
        dy -= nz*cy
        dx -= nz*cx
        ny = (dy/by).to_integral_value(rounding=ROUND_HALF_EVEN)
        dy -= ny*by
        dx -= ny*bx
        dx -= ax*(dx/ax).to_integral_value(rounding=ROUND_HALF_EVEN)
        d = [dx, dy, dz]
        if sum(v*v for v in d) > (RC + 3*h)**2:
            continue
        for k in range(3):
            def difference(delta_step):
                plus, minus = d.copy(), d.copy()
                plus[k] += delta_step
                minus[k] -= delta_step
                return energy(plus)-energy(minus)
            delta = -difference(h)/(2*h)
            forces[i][k] += delta
            forces[j][k] -= delta
            for l in range(k, 3):
                virial[k][l] += difference(h*d[l])/(4*h)
    return forces, virial


def extrapolated_force_stencil(system):
    full, dv = decimal_stencils(system, H)
    half, _ = decimal_stencils(system, H / 2)
    fourth = [[(4 * b - a) / 3 for a, b in zip(fr, hr)] for fr, hr in zip(full, half)]
    return full, fourth, dv


def relative(a, b):
    return abs(a-b)/max(abs(b), 1e-12)


def evaluate(name, run):
    system = fixture(name)
    folder = run / name
    folder.mkdir(parents=True, exist_ok=True)
    u, f, v = point(folder, system, "switch 0.8", "cpu")
    ref_u, ref_f, _ = point(folder, system, "switch 0.8", "oracle")
    df_2pt, df_4th, dv = extrapolated_force_stencil(system)
    ferr_2pt, _, _ = max((relative(x, float(y)), i, k) for i, (a,b) in enumerate(zip(f,df_2pt))
                         for k,(x,y) in enumerate(zip(a,b)))
    ferr, atom, axis = max((relative(x, float(y)), i, k) for i, (a,b) in enumerate(zip(f,df_4th))
                           for k,(x,y) in enumerate(zip(a,b)))
    verr = max(relative(v[k][l],float(dv[k][l])) for k in range(3) for l in range(k,3))
    metrics = {
        "oracle_energy_rel": relative(u,ref_u),
        "oracle_force_max_abs": max(abs(x-y) for a,b in zip(f,ref_f) for x,y in zip(a,b)),
        "force_fd_max_rel": ferr,
        "force_fd_2pt_diagnostic_rel": ferr_2pt,
        "virial_fd_max_rel": verr,
        "net_force_norm": math.sqrt(sum(math.fsum(a[k] for a in f)**2 for k in range(3)))
    }
    probe = executable().with_name("native-stencil" + executable().suffix)
    native = subprocess.check_output([probe, "input.lj"], cwd=folder, text=True).split()
    metrics["native_force_fd_2pt_diagnostic_rel"] = float(native[0])
    metrics["native_virial_fd_max_rel"] = float(native[3])
    limits = dict(force_fd_max_rel=1e-8, virial_fd_max_rel=1e-7, native_virial_fd_max_rel=1e-7,
                  oracle_energy_rel=1e-13, oracle_force_max_abs=1e-12, net_force_norm=1e-11)
    all_pass = all(math.isfinite(metrics[key]) and metrics[key] < limit for key,limit in limits.items())
    return {"system": name, "atoms": len(f), "metrics": metrics, "worst_fd_component": [atom,axis],
            "run": str(folder),
            "worst_native_force_component":list(map(int,native[1:3])),
            "worst_native_virial_component":list(map(int,native[4:6])),
            "f64_energy_quantization_floor":{"worst_force_rel":float(native[6]),
                                             "component":list(map(int,native[7:9]))},
            "passed": all_pass}


if __name__ == "__main__":
    from pathlib import Path
    from tempfile import mkdtemp
    RUNS.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="g1-", dir=RUNS))
    rows = [evaluate(name, run) for name in ("S0_DIMER","S1_ORTHO_64","S2_TRICLINIC_256")]
    print(json.dumps(rows, indent=2, allow_nan=False))
    raise SystemExit(int(not all(r["passed"] for r in rows)))
