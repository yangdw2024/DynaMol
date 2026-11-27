"""Replay saved long-trajectory frames through the independent, all-pairs oracle."""
import argparse
import csv
from itertools import groupby
import json
import math
from pathlib import Path
import tempfile
from fixtures import RUNS, System, point

def check(report_path,initial):
    report=json.loads(report_path.read_text(encoding="utf-8-sig"))
    long=Path(report["run"])/"dt0.001-100000"
    box=tuple(map(float,(initial/"initial.lj").read_text().splitlines()[0].split()))
    masses=[float(l.split()[0]) for l in (initial/"initial.vel").read_text().splitlines()]
    with (long/"thermo.tsv").open() as stream:
        reference={int(r["step"]):r for r in csv.DictReader(stream,delimiter="\t") if int(r["step"])%10000==0}
    run=Path(tempfile.mkdtemp(prefix="g3-frames-",dir=RUNS))
    ax,by,cz,bx,cx,cy=box
    results=[]
    with (long/"frames.tsv").open() as stream:
        for step,group in groupby(csv.DictReader(stream,delimiter="\t"),lambda r:int(r["step"])):
            rows=list(group)
            assert len(rows)==512 and [int(r["atom"]) for r in rows]==list(range(512))
            assert all(float(r["time_ps"])==step*.001 for r in rows)
            positions=[]; kinetic=[]
            for m,r in zip(masses,rows):
                x,y,z=[float(r[k]) for k in ("x_nm","y_nm","z_nm")]
                nx,ny,nz=[int(r[k]) for k in ("nx","ny","nz")]
                positions.append((x+ax*nx+bx*ny+cx*nz,y+by*ny+cy*nz,z+cz*nz))
                kinetic.append(.5*m*sum(float(r[k])**2 for k in ("vx","vy","vz")))
            folder=run/str(step);folder.mkdir()
            u,_,_=point(folder,System(box,positions),"switch 0.8","oracle")
            ref=reference[step]
            results.append({"step":step,"rel_U":abs(u-float(ref["U"]))/abs(u),
                            "rel_K":abs(math.fsum(kinetic)-float(ref["K"]))/math.fsum(kinetic)})
    if [r["step"] for r in results]!=list(range(0,100001,10000)):raise ValueError("incomplete trajectory")
    print(json.dumps({"run":str(run),"frames":results},indent=2,allow_nan=False))
    return int(any(not(r["rel_U"]<1e-13 and r["rel_K"]<1e-13) for r in results))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("report",type=Path);p.add_argument("initial",type=Path)
    a=p.parse_args();raise SystemExit(check(a.report,a.initial))
