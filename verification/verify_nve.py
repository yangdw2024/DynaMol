"""Run the four preregistered S3 velocity-Verlet experiments and adjudicate G3."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fixtures import RUNS, executable

KB=0.00831446261815324

def slope(x,y):
    xm,ym=statistics.mean(x),statistics.mean(y)
    return math.fsum((a-xm)*(b-ym) for a,b in zip(x,y))/math.fsum((a-xm)**2 for a in x)

def trial(initial,run,dt,steps):
    exe=executable()
    output=run/f"dt{dt}-{steps}"
    args=[exe,"nve",initial/"initial.lj",initial/"initial.vel",str(dt),str(steps),output]
    subprocess.run(args,check=True)
    if not (output/"complete.txt").is_file():raise ValueError("incomplete trajectory")
    times,energies=[],[]
    with (output/"thermo.tsv").open() as stream:
        for i,row in enumerate(csv.DictReader(stream,delimiter="\t")):
            values={k:float(v) for k,v in row.items()}
            if not all(map(math.isfinite,values.values())) or values["step"]!=i or values["time_ps"]!=i*dt:
                raise ValueError(f"invalid thermodynamic record {i}")
            times.append(values["time_ps"]);energies.append(values["E"])
            if i==0:initial_momentum=math.hypot(*(values[k] for k in ("Px","Py","Pz")))
    if len(energies)!=steps+1 or initial_momentum>=1e-10:
        raise ValueError("wrong frame count or initial COM momentum")
    final_momentum=math.hypot(*(values[k] for k in ("Px","Py","Pz")))
    drift=slope(times,energies)
    return dict(dt_ps=dt,steps=steps,energy_std=statistics.pstdev(energies),slope_kj_mol_ps=drift,
                normalized_drift_per_ps=abs(drift)/(1533*KB*100.0),initial_momentum=initial_momentum,
                final_momentum=final_momentum)

def main(initial):
    initial=initial.resolve()
    prep=json.loads((initial/"preparation.json").read_text())
    for name,digest in prep["initial_sha256"].items():
        if hashlib.sha256((initial/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"changed initial state {name}")
    if len((initial/"initial.vel").read_text().splitlines())!=512:raise ValueError("expected S3")
    run=Path(tempfile.mkdtemp(prefix="g3-nve-",dir=RUNS))
    cases=[(.002,5000),(.001,10000),(.0005,20000),(.001,100000)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(trial,initial,run,dt,n) for dt,n in cases]
        results=[f.result() for f in futures]
    p=slope([math.log(r["dt_ps"]) for r in results[:3]],[math.log(r["energy_std"]) for r in results[:3]])
    long=results[-1]
    checks=dict(order=1.90<=p<=2.10,drift=long["normalized_drift_per_ps"]<1e-5,momentum=long["final_momentum"]<1e-10)
    report=dict(run=str(run),prep=prep,executable_sha256=hashlib.sha256(executable().read_bytes()).hexdigest(),
                results=results,order=p,checks=checks,passed=all(checks.values()))
    data=json.dumps(report,indent=2,allow_nan=False)+"\n"
    (run/"report.json").write_text(data)
    print(data,end="")
    return int(not report["passed"])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("initial",type=Path)
    raise SystemExit(main(parser.parse_args().initial))
