"""Paired, fixed-affinity Linux CPU timing of DynaMol and double GROMACS on neutral NVE."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import time

from molecular_nve_gromacs import BOUNDS, ENERGIES, box_vectors, image_difference
from generate_molecular_reference import sha

STEPS = 20_000
DT = 0.001
INPUTS = ("initial.gro", "system.top", "a.itp", "b.itp")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(directory, name, cmd, stdin=None, json_output=False):
    output = directory / (name + (".jsonl" if json_output else ".out"))
    with output.open("wb") as out, (directory / (name + ".err")).open("wb") as err:
        start = time.perf_counter_ns()
        subprocess.run(list(map(str, cmd)), cwd=directory, input=stdin, stdout=out,
                       stderr=err, check=True)
        return time.perf_counter_ns() - start


def table(path):
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()
            if line.strip() and not line.startswith(("#", "@"))]
    if not rows or any(not math.isfinite(v) for row in rows for v in row):
        raise ValueError(f"invalid data in {path}")
    return rows


def prepare(gmx, inputs, folder, steps, stride):
    folder.mkdir()
    mdp = Path(__file__).parent / "fixtures/molecular-nve/explicit-force-switch/nve.mdp"
    settings = dict(line.split(" = ", 1) for line in mdp.read_text().splitlines() if line.strip())
    settings.update(nsteps=steps, nstlist=10, rlist=1.15, nstxout=stride, nstvout=stride,
                    nstenergy=stride, nstcalcenergy=min(stride, 100), nstlog=stride)
    (folder / "nve.mdp").write_text("".join(f"{k} = {v}\n" for k, v in settings.items()))
    run(folder, "grompp", [gmx, "grompp", "-f", "nve.mdp", "-c", inputs / "initial.gro",
                           "-p", inputs / "system.top", "-o", "ref.tpr", "-pp", "resolved.top",
                           "-maxwarn", "1"])
    text = (folder / "grompp.err").read_text()
    warnings = re.findall(r"^WARNING \d+ \[.*?\]:\s*([^\n]+)", text, re.MULTILINE)
    if any(w != "You are not using center of mass motion removal (mdp option comm-mode),"
           for w in warnings):
        raise ValueError(f"unexpected preprocessing warning: {warnings}")


def check_state(gmx, inputs, folder, prep, steps, stride, exact):
    run(folder, "energy", [gmx, "energy", "-f", "ref.edr", "-o", "energies.xvg", "-dp"],
        b"Potential\nKinetic-En.\nTotal-Energy\n0\n")
    run(folder, "traj", [gmx, "traj", "-s", prep / "ref.tpr", "-f", "ref.trr",
                         "-ox", "x.xvg", "-ov", "v.xvg", "-fp", "-xvg", "none"], b"0\n")
    labels = re.findall(r'^@\s+s\d+\s+legend\s+"([^"]+)"',
                        (folder / "energies.xvg").read_text(), re.MULTILINE)
    if set(labels) != set(ENERGIES) or len(labels) != 3:
        raise ValueError(f"unexpected energy labels {labels}")
    box = box_vectors(inputs / "initial.gro")
    n = int((inputs / "initial.gro").read_text().splitlines()[1])
    energies = table(folder / "energies.xvg")
    dx, dv = table(folder / "x.xvg"), table(folder / "v.xvg")
    frames = [json.loads(line) for line in (folder / "dynamol.jsonl").read_text().splitlines()]
    worst = dict.fromkeys(BOUNDS, 0.)
    totals = []
    for i, (f, e, x, v) in enumerate(zip(frames, energies, dx, dv, strict=True)):
        step = i * stride
        if (f["step"] != step or any(abs(t - step * DT) > 1e-12 for t in
                                    [f["time_ps"], e[0], x[0], v[0]])):
            raise ValueError(f"timestamp at {step}")
        ref_energy = dict(zip((ENERGIES[k] for k in labels), e[1:], strict=True))
        error = {k: abs(f[k] - val) for k, val in ref_energy.items()}
        for key, values in (("positions_nm", x[1:]), ("velocities_nm_ps", v[1:])):
            if len(f[key]) != n or len(values) != 3*n:
                raise ValueError(f"atom count {key}")
            diffs = []
            for k, xyz in enumerate(f[key]):
                delta = [a-b for a, b in zip(xyz, values[3*k:3*k+3], strict=True)]
                diffs.extend(image_difference(delta, box) if key == "positions_nm" else delta)
            if not all(map(math.isfinite, diffs)):
                raise ValueError(f"nonfinite {key} at {step}")
            error[key] = max(map(abs, diffs))
        for key, delta in error.items():
            if not math.isfinite(delta) or ((exact or i == 0) and delta > BOUNDS[key]):
                raise ValueError(f"{folder}: {key} = {delta} at {step}")
            worst[key] = max(worst[key], delta)
        totals.append((ref_energy["total_kj_mol"], f["total_kj_mol"]))
    if len(frames) != 1 + steps // stride:
        raise ValueError("expected all output frames")
    norm = frames[0]["kinetic_kj_mol"] * 2
    drift = [abs(end-start)/norm for start,end in zip(totals[0], totals[-1], strict=True)]
    if not all(math.isfinite(d) and d < 1e-4 for d in drift):
        raise ValueError(f"energy endpoint change / twice initial kinetic energy: {drift}")
    return dict(max_abs_differences=worst, endpoint_abs_energy_change_over_2K0=drift,
                frames=len(frames), final_total_kj_mol=totals[-1])


def benchmark(binary, gmx, source, output, cpu):
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise ValueError("could not establish a single allowed Linux CPU")
    os.environ.update(OMP_NUM_THREADS="1", GMX_DISABLE_GPU_DETECTION="1", GMX_MAXBACKUP="-1")
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "input"
    inputs.mkdir()
    for name in INPUTS:
        shutil.copyfile(source / name, inputs / name)
    run(output, "version", [gmx, "--version"])
    version = (output / "version.out").read_text() + (output / "version.err").read_text()
    if not re.search(r"GROMACS version:\s+2026\.3\b", version) or not re.search(r"Precision:\s+double\b", version):
        raise ValueError("expected GROMACS 2026.3 double")
    protocol = dict(steps=STEPS, dt_ps=DT, repetitions=4, warmup_steps=1000, short_check_steps=32,
                    timed_stride=STEPS, allowed_cpu=cpu, platform=platform.platform(),
                    short_abs_bounds=BOUNDS, endpoint_abs_change_over_2K0_bound=1e-4,
                    gromacs_nstlist=10, gromacs_rlist_nm=1.15, cutoff_nm=1., switch_nm=.8,
                    gromacs_nstcalcenergy=100, input_sha256={p.name:sha(p) for p in inputs.iterdir()},
                    binary_sha256={"dynamol":sha(binary),"gromacs":sha(gmx)},
                    measurement="wall time of full process incl. startup/read/write, excluding grompp and trajectory analysis")
    save(output / "protocol.json", protocol)
    summaries = []
    for phase, steps, stride, rounds in [("short",32,1,1),("warmup",1000,1000,1),("timed",STEPS,STEPS,4)]:
        prep = output / (phase + "-inputs")
        prepare(gmx, inputs, prep, steps, stride)
        for i in range(rounds):
            folder = output / f"{phase}-{i+1}"
            folder.mkdir()
            cmds = {
                "dynamol":[binary,"molecular-nve","cpu","--gro",inputs/"initial.gro","--top",inputs/"system.top",
                           "--cutoff","1","--modifier","force-switch","--switch","0.8","--dt",str(DT),"--steps",str(steps),"--stride",str(stride)],
                "gromacs":[gmx,"mdrun","-s",prep/"ref.tpr","-deffnm","ref","-ntmpi","1","-ntomp","1",
                           "-nb","cpu","-pin","off","-noconfout","-cpt","-1"],
            }
            order = ["dynamol","gromacs"] if i%2==0 else ["gromacs","dynamol"]
            elapsed = {k:run(folder,k,cmds[k],json_output=(k=="dynamol")) for k in order}
            state = check_state(gmx, inputs, folder, prep, steps, stride, phase=="short")
            summaries.append(dict(phase=phase,round=i+1,order=order,wall_ns=elapsed,state=state,
                                  commands={k:list(map(str,v)) for k,v in cmds.items()}))
            save(output / "trials.json", summaries)
    timed = [s for s in summaries if s["phase"] == "timed"]
    medians = {k:statistics.median(s["wall_ns"][k] for s in timed)/1e9 for k in ("dynamol","gromacs")}
    save(output / "result.json", dict(protocol_sha256=sha(output/"protocol.json"), trials_sha256=sha(output/"trials.json"),
                                      median_seconds=medians, steps_per_s={k:STEPS/s for k,s in medians.items()},
                                      dynamol_over_gromacs_throughput=medians["gromacs"]/medians["dynamol"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary","gmx","input","output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    args = parser.parse_args()
    benchmark(args.binary.resolve(), args.gmx.resolve(), args.input.resolve(), args.output.resolve(), args.cpu)
