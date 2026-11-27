"""Independent five-step full-state comparison for DynaMol velocity Verlet."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile
from compare_gromacs import call
from fixtures import RUNS, executable

def compare(gmx,initial,cuda_f64=False):
    folder=Path(tempfile.mkdtemp(prefix="nve-five-",dir=RUNS))
    initial=initial.resolve()
    lines=(initial/"initial.lj").read_text().splitlines()
    box=list(map(float,lines[0].split()))
    xyz=[list(map(float,l.split())) for l in lines[3:]]
    velocities=[list(map(float,l.split()))[1:] for l in (initial/"initial.vel").read_text().splitlines()]
    ax,by,cz,bx,cx,cy=box
    gro=["DynaMol S3 NVE five-step comparison",str(len(xyz))]
    for i,(r,v) in enumerate(zip(xyz,velocities),1):
        gro.append(f"{i:5}ARGON{'AR':>5}{i:5}"+ "".join(f"{a:16.11f}" for a in r)+"".join(f"{a:16.12f}" for a in v))
    gro.append(" ".join(map(str,(ax,by,cz,0,0,bx,0,cx,cy))))
    (folder/"frame.gro").write_text("\n".join(gro)+"\n")
    settings=dict(l.split(" = ") for l in (initial/"point.mdp").read_text().splitlines())
    settings.update(nsteps="5",nstvout="1",nstxout="1",nstenergy="1")
    (folder/"five.mdp").write_text("".join(f"{k} = {v}\n" for k,v in settings.items()))
    call(gmx,folder,"grompp",["grompp","-f","five.mdp","-c","frame.gro","-p",str(initial/"system.top"),"-o","five.tpr"])
    call(gmx,folder,"mdrun",["mdrun","-deffnm","five","-ntmpi","1","-ntomp","1","-nb","cpu"])
    call(gmx,folder,"traj",["traj","-s","five.tpr","-f","five.trr","-fp","-ox","pos.xvg","-ov","vel.xvg","-xvg","none"],"0\n")
    # Use precisely the decimal values encoded in the reference GRO.
    (folder/"state.lj").write_text("\n".join(lines[:3]+[" ".join(f"{a:.11f}" for a in r) for r in xyz])+"\n")
    (folder/"state.vel").write_text("\n".join("39.948 "+" ".join(f"{a:.12f}" for a in v) for v in velocities)+"\n")
    flags = ["--cuda-f64"] if cuda_f64 else []
    subprocess.run([executable(),"nve",*flags,"state.lj","state.vel","0.001","5","rust"],cwd=folder,check=True)
    def rows(name):
        return [list(map(float,l.split())) for l in (folder/name).read_text().splitlines() if l.strip()]
    pos,vel=rows("pos.xvg"),rows("vel.xvg")
    if len(pos)!=6 or len(vel)!=6 or any(len(row)!=1537 for row in pos+vel):raise ValueError("missing reference frames")
    with (folder/"rust/frames.tsv").open() as f: frames=list(csv.DictReader(f,delimiter="\t"))
    if len(frames)!=6*512:raise ValueError("missing native frame rows")
    dp=dv=0.
    for index,row in enumerate(frames):
        n,i=divmod(index,512)
        if int(row["step"])!=n or int(row["atom"])!=i or abs(pos[n][0]-n*.001)>1e-12 or abs(vel[n][0]-n*.001)>1e-12:raise ValueError("frame identity mismatch")
        dx,dy,dz=[float(row[k])-pos[n][1+3*i+j] for j,k in enumerate(("x_nm","y_nm","z_nm"))]
        nz=round(dz/cz); dz-=cz*nz; dy-=cy*nz; dx-=cx*nz
        ny=round(dy/by); dy-=ny*by; dx-=ny*bx; dx-=ax*round(dx/ax)
        dp=max(dp,abs(dx),abs(dy),abs(dz))
        dv=max(dv,*(abs(float(row[k])-vel[n][1+3*i+j]) for j,k in enumerate(("vx","vy","vz"))))
    result={"frames":6,"atoms":512,"backend":"cuda-f64" if cuda_f64 else "cpu",
            "max_abs_position_nm":dp,"max_abs_velocity_nm_ps":dv,"run":str(folder)}
    print(json.dumps(result,indent=2,allow_nan=False))
    # Supplementary regression for the update order and full-step velocities.
    return int(not (dp<1e-9 and dv<1e-8))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("gmx");p.add_argument("initial",type=Path)
    p.add_argument("--cuda-f64", action="store_true")
    a=p.parse_args();raise SystemExit(compare(a.gmx,a.initial,a.cuda_f64))
