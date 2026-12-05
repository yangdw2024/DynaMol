"""Create and record a dense, thermalized S5 initial state using GROMACS 2026 double."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from time import perf_counter

from compare_gromacs import call, inputs
from fixtures import System
from verify_cuda_nve import inputs as nve_inputs
from verify_nve import KB
from verify_softcore import read_geometry


N = 100_000
MASS = 39.948
REDUCED_DENSITY = 0.80
SOURCE_SHA = "82fdb333f9c75b15e000456fd48908868234728574d9632d9eb4cb36c403aa58"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_gromacs(exe, folder):
    version = call(exe, folder, "version", ["--version"])
    if not (re.search(r"^GROMACS version:\s+2026(?:\.|\s|$)", version, re.M)
            and re.search(r"^Precision:\s+double\s*$", version, re.M)):
        raise ValueError("GROMACS 2026 double precision is required")


def numeric_rows(path, columns):
    rows = [tuple(map(float, line.split())) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith(("#", "@", "&"))]
    if not rows or any(len(row) != columns or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError(f"invalid numeric output in {path}")
    return rows


def run_md(exe, folder, label, settings, coordinates, threads, restart=None):
    mdp = folder / f"{label}.mdp"
    mdp.write_text("".join(f"{k} = {v}\n" for k, v in settings.items()), encoding="ascii")
    args = ["grompp", "-f", mdp.name, "-c", coordinates, "-p", "system.top",
            "-o", f"{label}.tpr", "-po", f"{label}-processed.mdp"]
    if restart:
        args.extend(["-t", restart])
    call(exe, folder, f"{label}-grompp", args)
    start = perf_counter()
    call(exe, folder, f"{label}-mdrun", ["mdrun", "-deffnm", label, "-ntmpi", "1",
                                        "-ntomp", str(threads), "-nb", "cpu"])
    return perf_counter() - start


def lattice_order(positions, box):
    """Magnitude of the density modes at the three seeded lattice periods."""
    values = []
    for axis, sites in enumerate((40, 50, 50)):
        q = math.tau * sites / box[axis]
        phase = [q * row[axis] for row in positions]
        values.append(math.hypot(math.fsum(map(math.sin, phase)),
                                 math.fsum(map(math.cos, phase))) / len(phase))
    return values


def local_density(positions, box):
    counts = [0] * 64
    for row in positions:
        x, y, z = (int(4 * ((value / length) % 1.0)) for value, length in zip(row, box[:3]))
        counts[(4*x + y)*4 + z] += 1
    expected = len(positions) / len(counts)
    return {name: value / expected for name, value in
            (("min_over_mean", min(counts)), ("max_over_mean", max(counts)),
             ("std_over_mean", statistics.pstdev(counts)))}


def prepare(exe, source, folder, threads):
    folder.mkdir()
    check_gromacs(exe, folder)
    if sha(source) != SOURCE_SHA:
        raise ValueError("unrecognized S5 lattice seed")
    seeded, lj, modifier = read_geometry(source)
    if len(seeded.xyz) != N or tuple(seeded.box[3:]) != (0, 0, 0) or lj != (0.34, 0.997, 1.2):
        raise ValueError("unexpected seed geometry or LJ parameters")
    switch = float(modifier.split()[1])
    original_density = N * lj[0]**3 / math.prod(seeded.box[:3])
    scale = (original_density / REDUCED_DENSITY)**(1/3)
    box = tuple(v*scale for v in seeded.box)
    initial = System(box, [tuple(v*scale for v in row) for row in seeded.xyz])
    inputs(folder, initial, "Force-switch", cutoff=lj[2], switch_start=switch, decimal_places=15)
    settings = dict(line.split(" = ") for line in (folder / "point.mdp").read_text().splitlines())
    settings.update(nstlist=20, rlist=1.5, nstlog=250, tcoupl="v-rescale", nstfout=0,
                    **{"tc-grps": "System", "tau-t": 0.2, "comm-mode": "Linear",
                       "nstcomm": 100, "nstenergy": 50, "nstcalcenergy": 10, "ld-seed": 97512})
    melt = run_md(exe, folder, "melt",
                  dict(settings, dt=0.001, nsteps=5000, nstxout=0, nstvout=0,
                       **{"ref-t": 180, "gen-vel": "yes", "gen-temp": 180, "gen-seed": 87512}),
                  "frame.gro", threads)
    equil = run_md(exe, folder, "equil",
                   dict(settings, dt=0.002, nsteps=20000, nstxout=20000, nstvout=20000,
                        continuation="yes", **{"ref-t": 100, "gen-vel": "no",
                                               "nstxout-compressed": 250, "compressed-x-precision": 100000}),
                   "melt.gro", threads, "melt.cpt")
    call(exe, folder, "thermo", ["energy", "-f", "equil.edr", "-o", "thermo.xvg",
                                  "-dp", "-xvg", "none"], "Potential\nTemperature\n0\n")
    thermo = numeric_rows(folder / "thermo.xvg", 3)
    if thermo[-1][0] != 40:
        raise ValueError("incomplete NVT trajectory")
    blocks = []
    for start in range(20, 40, 5):
        sample = [row for row in thermo if start < row[0] <= start+5]
        blocks.append({"start_ps": start, "end_ps": start+5,
                       "temperature_K": statistics.mean(row[2] for row in sample),
                       "potential_per_atom_kJ_mol": statistics.mean(row[1] / N for row in sample)})
    call(exe, folder, "state", ["traj", "-f", "equil.trr", "-s", "equil.tpr",
                                "-ox", "pos.xvg", "-ov", "vel.xvg", "-b", "39.999",
                                "-fp", "-xvg", "none"], "0\n")

    def final_frame(name):
        (row,) = numeric_rows(folder / name, 1 + 3*N)
        if row[0] != 40:
            raise ValueError("missing final NVT frame")
        return list(zip(row[1::3], row[2::3], row[3::3], strict=True))

    positions = final_frame("pos.xvg")
    velocities = final_frame("vel.xvg")
    mean = [math.fsum(v[k] for v in velocities) / N for k in range(3)]
    velocities = [tuple(v[k] - mean[k] for k in range(3)) for v in velocities]
    nve_inputs(folder, System(box, positions), velocities, [MASS]*N, lj, modifier)
    call(exe, folder, "msd", ["msd", "-s", "equil.tpr", "-f", "equil.xtc", "-b", "20",
                              "-trestart", "2", "-maxtau", "10.001",
                              "-o", "msd.xvg", "-xvg", "none", "-sel", "all"])
    msd = numeric_rows(folder / "msd.xvg", 2)
    by_t = dict(msd)
    report = {"atoms": N, "box_nm": box, "reduced_density": REDUCED_DENSITY,
              "seed_reduced_density": original_density, "gromacs_sha256": sha(Path(exe)),
              "seed_sha256": SOURCE_SHA, "melt_elapsed_s": melt, "equil_elapsed_s": equil,
              "late_nvt_blocks": blocks, "initial_temperature_K":
              MASS * math.fsum(x*x for v in velocities for x in v) / ((3*N - 3)*KB),
              "lattice_order_seed": lattice_order(initial.xyz, box),
              "lattice_order_equil": lattice_order(positions, box),
              "final_subcell_density": local_density(positions, box), "msd_nm2_10ps": by_t[10.0],
              "initial_sha256": {name: sha(folder / name) for name in ("initial.lj", "initial.vel")}}
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (folder / "preparation.json").write_text(output, encoding="ascii")
    print(output, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads <= 0:
        parser.error("thread count must be positive")
    prepare(str(args.gmx.resolve(strict=True)), args.seed.resolve(strict=True),
            args.output.resolve(), args.threads)
