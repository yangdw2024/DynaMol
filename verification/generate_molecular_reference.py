"""Generate isolated zero-step GROMACS references for neutral molecular single points."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
from compare_gromacs import call,frame

MDP="""integrator = md-vv
dt = 0.0005
nsteps = 0
cutoff-scheme = Verlet
nstlist = 1
verlet-buffer-tolerance = -1
rlist = 1
vdwtype = Cut-off
vdw-modifier = {modifier}
rvdw = 1
rvdw-switch = 0.8
coulombtype = Cut-off
rcoulomb = 1
DispCorr = no
constraints = none
tcoupl = no
pcoupl = no
gen-vel = no
comm-mode = none
nstenergy = 1
nstcalcenergy = 1
nstfout = 1
nstxout = 1
pbc = xyz
periodic-molecules = yes
"""
LABELS=["Bond","Angle","Proper-Dih.","Per.-Imp.-Dih.","LJ-14","LJ-(SR)","Potential"]
LABELS += ["Vir-"+a+b for a in "XYZ" for b in "XYZ"]

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def generate(gmx,output,fixtures):
    output.mkdir(parents=True,exist_ok=False)
    version=call(str(gmx),output,"version",["--version"])
    if not re.search(r"GROMACS version:\s+2026\.3\b",version) or not re.search(r"Precision:\s+double\b",version):
        raise ValueError("GROMACS 2026.3 double required")
    rows=[]
    for origin in ["explicit","generated"]:
        cases=[("plain","None","base"),("shift","Potential-shift","base"),
               ("force-switch","Force-switch","base"),("long14","Force-switch","long14"),
               ("skew","Force-switch","skew")]
        for variant,modifier,geometry in cases:
            name=f"{origin}-{variant}"
            dest=output/name
            dest.mkdir()
            for file in ["frame.gro","system.top","a.itp","b.itp"]:
                shutil.copyfile(fixtures/origin/file,dest/file)
            gro=dest/"frame.gro"
            lines=gro.read_text().splitlines()
            if geometry=="long14":
                xyz=[(.7,.8,1.1),(1.1,.8,1.1),(1.5,1.08,1.13),(1.9,1.17,1.4),
                     (3.1,1.01,1.4),(3.3,1.13,1.47)]
                for i,(x,y,z) in enumerate(xyz):
                    lines[i+2]=lines[i+2][:20]+f"{x:10.5f}{y:10.5f}{z:10.5f}"
            if geometry=="skew":
                lines[-1]="4.5 4.5 4.5 0 0 2.0 0 -1.8 1.9"
            gro.write_text("\n".join(lines)+"\n")
            (dest/"point.mdp").write_text(MDP.format(modifier=modifier))
            def invoke(tool,args,stdin=None):
                return call(str(gmx),dest,tool,[tool,*args],stdin)
            invoke("grompp",["-f","point.mdp","-c","frame.gro","-p","system.top","-pp","resolved.top","-o","reference.tpr"])
            invoke("mdrun",["-s","reference.tpr","-deffnm","reference","-ntmpi","1","-ntomp","1","-nb","cpu"])
            invoke("energy",["-f","reference.edr","-o","energy.xvg","-dp"],"\n".join(LABELS)+"\n0\n")
            names=[line.split('"')[1].replace(" ","-") for line in (dest/"energy.xvg").read_text().splitlines()
                   if " legend " in line and line.lstrip().startswith("@ s")]
            if set(names)!=set(LABELS):raise ValueError(names)
            energy=dict(zip(names,frame(dest/"energy.xvg",len(names)),strict=True))
            invoke("traj",["-f","reference.trr","-s","reference.tpr","-of","forces.xvg","-fp","-xvg","none"],"0\n")
            forces=frame(dest/"forces.xvg",30)
            rows.append({"case":name,"modifier":"force-switch" if modifier=="Force-switch" else variant,
                         "cutoff_nm":1,"switch_nm":0.8,"energy":energy,"forces":forces,
                         "sha256":{f.name:sha(f) for f in dest.iterdir() if f.is_file()}})
    report={"engine":"GROMACS 2026.3 double","binary_sha256":sha(gmx),"cases":rows}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmx",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--fixtures",type=Path,default=Path(__file__).parent/"fixtures/m2")
    args=parser.parse_args()
    generate(args.gmx.resolve(),args.output.resolve(),args.fixtures.resolve())
