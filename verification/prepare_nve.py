"""Prepare S3 dynamics from the fixed S3 geometry with GROMACS double precision."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from compare_gromacs import call, inputs
from fixtures import RUNS, System, fixture

def prepare(exe, folder):
    folder = folder.resolve()
    if not folder.is_relative_to(RUNS.resolve()):
        raise ValueError("preparation directory must be under .cache/runs")
    folder.mkdir(parents=True, exist_ok=False)
    version = call(exe,folder,"version",["--version"])
    if not any(s.startswith("Precision:") and s.split()[-1]=="double" for s in version.splitlines()):
        raise ValueError("double-precision reference required")
    s = fixture("S3_TRICLINIC_512")
    scale = 2.95/s.box[0]
    scaled = System(tuple(t*scale for t in s.box),[tuple(t*scale for t in r) for r in s.xyz])
    inputs(folder,scaled,"Force-switch")
    base = (folder/"point.mdp").read_text().splitlines()
    source = "frame.gro"
    for label, temp, steps in [("melt",200,20000),("equil",100,80000)]:
        settings = dict(line.split(" = ") for line in base)
        settings.update(integrator="md-vv", nsteps=str(steps), nstlist="20",rlist="1.15",
                        tcoupl="v-rescale", **{"tc-grps":"System","tau-t":"0.2","ref-t":str(temp),
                        "gen-vel":"yes" if label=="melt" else "no","gen-temp":str(temp),"gen-seed":"87512",
                        "ld-seed":"97512","comm-mode":"Linear","nstcomm":"100","nstenergy":"100",
                        "nstcalcenergy":"100","nstxout":"100","nstvout":"100","nstfout":"0"})
        mdp = label+".mdp"
        (folder/mdp).write_text("".join(f"{k} = {v}\n" for k,v in settings.items()))
        args = ["grompp","-f",mdp,"-c",source,"-p","system.top","-o",label+".tpr","-po",label+"-processed.mdp"]
        if label=="equil": args.extend(["-t","melt.cpt"])
        call(exe,folder,label+"-grompp",args)
        call(exe,folder,label+"-mdrun",["mdrun","-deffnm",label,"-ntmpi","1","-ntomp","2","-nb","cpu"])
        source = label+".gro"
    call(exe,folder,"thermo",["energy","-f","equil.edr","-o","thermo.xvg","-dp","-xvg","none"],"Potential\nTemperature\n0\n")
    thermo = [list(map(float,r.split())) for r in (folder/"thermo.xvg").read_text().splitlines() if r.strip()]
    end = thermo[-1][0]
    blocks = []
    for b in range(4):
        rows=[r for r in thermo if end-40+b*10 < r[0] <= end-30+b*10]
        blocks.append(dict(mean_T_K=statistics.mean(r[2] for r in rows),mean_U=statistics.mean(r[1] for r in rows)))
    # md-vv stores full-step velocities alongside the coordinates.
    call(exe,folder,"state",["traj","-f","equil.trr","-s","equil.tpr","-ox","pos.xvg","-ov","vel.xvg",
                             "-xvg","none","-fp","-b",str(end-.001)],"0\n")
    def frame(file):
        rows=(folder/file).read_text().strip().splitlines()
        if len(rows)!=1: raise ValueError("expected one final state")
        t,*v=map(float,rows[0].split())
        if t!=end or len(v)!=1536: raise ValueError("unexpected final frame")
        return [v[i:i+3] for i in range(0,len(v),3)]
    pos,vel=frame("pos.xvg"),frame("vel.xvg")
    # Treat the sampled thermal velocities as the initial momenta for a new NVE experiment.
    mean=[math.fsum(v[k] for v in vel)/len(vel) for k in range(3)]
    vel=[[v[k]-mean[k] for k in range(3)] for v in vel]
    def line(row): return " ".join(format(t,".17g") for t in row)
    geom=[line(scaled.box),"0.34 0.997 1","switch 0.8",*(line(r) for r in pos)]
    (folder/"initial.lj").write_text("\n".join(geom)+"\n")
    (folder/"initial.vel").write_text("\n".join(line([39.948,*r]) for r in vel)+"\n")
    call(exe,folder,"msd",["msd","-s","equil.tpr","-f","equil.trr","-b",str(end-40),
             "-trestart","1","-o","msd.xvg","-xvg","none","-sel","all"])
    msd_rows=[list(map(float,l.split())) for l in (folder/"msd.xvg").read_text().splitlines()
              if l.strip() and not l.startswith(("#","@","&"))]
    report=dict(temperature_blocks=blocks,msd_nm2_at_10ps=min(msd_rows,key=lambda row:abs(row[0]-10)),
                initial_temperature_K=39.948*math.fsum(c*c for v in vel for c in v)/(1533*.00831446261815324),
                source=folder.as_posix(),initial_sha256={f:hashlib.sha256((folder/f).read_bytes()).hexdigest()
                for f in ("initial.lj","initial.vel")})
    (folder/"preparation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("gmx")
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    prepare(args.gmx,args.folder)
