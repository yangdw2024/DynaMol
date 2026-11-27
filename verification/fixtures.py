"""Frozen synthetic input definitions. Coordinates are in nm."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
import math
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / ".cache" / "runs"


@dataclass
class System:
    box: tuple
    xyz: list


def fixture(name):
    if name == "S0_DIMER":
        return System((3, 3, 3, 1.35, -0.75, 1.2), [(2.87, .38, .21), (.24, .47, .30)])
    dims, box, seed = {
        "S1_ORTHO_64": ((4, 4, 4), (2.24, 2.24, 2.24, 0, 0, 0), 6401),
        "S2_TRICLINIC_256": ((8, 8, 4), (4.8, 4.8, 2.4, 2.16, -1.95, 2.04), 25602),
        "S3_TRICLINIC_512": ((8, 8, 8), (4.32, 4.32, 4.32, .8, -.6, .7), 51203)
    }[name]
    ax, by, cz, bx, cx, cy = box
    rng = Random(seed)
    xyz = []
    for index in product(*(range(n) for n in dims)):
        x, y, z = [(i + .5 + rng.uniform(-.13, .13)) / n for i, n in zip(index, dims)]
        xyz.append(tuple(round(v, 5) for v in (ax*x + bx*y + cx*z, by*y + cy*z, cz*z)))
    if name == "S2_TRICLINIC_256":
        # A repulsive pair across the a face, r ~ 0.32 nm vs sigma=0.34 nm.
        x, y, z = xyz[0]
        xyz[-1] = (round(x + ax - .319, 5), round(y + .018, 5), round(z - .024, 5))
    return System(box, xyz)


def executable():
    target = Path(os.environ["CARGO_TARGET_DIR"]).resolve()
    if target != (ROOT / ".cache/cargo_target").resolve():
        raise ValueError("source scripts/enter-build.ps1 first")
    override = os.environ.get("DYNAMOL_EXECUTABLE")
    if override:
        return Path(override).resolve(strict=True)
    name = "dynamol.exe" if os.name == "nt" else "dynamol"
    native = target / "release" / name
    if native.is_file():
        return native
    # WSL validation can invoke an explicitly built Windows binary.
    return (target / "release/dynamol.exe").resolve(strict=True)


def write_point(path, system, modifier, lj=(0.34, 0.997, 1)):
    text = [" ".join(map(str, system.box)), " ".join(map(str, lj)), modifier]
    text.extend(" ".join(map(str, p)) for p in system.xyz)
    path.write_text("\n".join(text) + "\n", encoding="ascii")


def parse_point(output, atoms):
    rows = [line.split() for line in output.splitlines()]
    energy, = [float(r[1]) for r in rows if r[0] == "energy"]

    def vectors(kind, count):
        selected = [row for row in rows if row[0] == kind]
        if len(selected) != count or any(len(row) != 5 or int(row[1]) != index
                                         for index, row in enumerate(selected)):
            raise ValueError(f"invalid single-point {kind} rows or indices")
        return [list(map(float, row[2:])) for row in selected]

    forces, virial = vectors("force", atoms), vectors("virial", 3)
    if not math.isfinite(energy) or not all(math.isfinite(x) for row in forces + virial for x in row):
        raise ValueError("nonfinite single-point output")
    return energy, forces, virial


def point(folder, system, modifier, backend):
    path = folder / "input.lj"
    write_point(path, system, modifier)
    output = subprocess.check_output([executable(), "point", backend, path.name], cwd=folder, text=True)
    (folder / (backend + ".txt")).write_text(output, encoding="ascii")
    return parse_point(output, len(system.xyz))
