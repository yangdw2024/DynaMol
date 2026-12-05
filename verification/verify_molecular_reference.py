"""Independent neutral molecular scalar-energy derivatives at high precision."""
import argparse
from copy import deepcopy
import itertools
import json
import math
from pathlib import Path
import subprocess
import tempfile
from mpmath import mp
from bonded_reference import read_frame,energy as bonded_energy
from verify_bonded import sha

def parse_topology(path):
    types={}
    molecules={}
    blocks=[]
    for raw in path.read_text().splitlines():
        row=raw.split(";")[0].strip()
        if not row:continue
        if row.startswith("["):
            section=row.strip("[] ")
            continue
        f=row.split()
        if section=="defaults":
            fudge=mp.mpf(f[3])
        elif section=="atomtypes":
            types[f[0]]=(mp.mpf(f[-2]),mp.mpf(f[-1]))
        elif section=="moleculetype":
            current=molecules[f[0]]={"nrexcl":int(f[1]),"types":[],"bonds":[],"pairs":[],"exclusions":[]}
        elif section=="atoms":
            if mp.mpf(f[6])!=0:raise ValueError("charged scalar reference")
            current["types"].append(f[1])
        elif section=="bonds":
            current["bonds"].append((int(f[0])-1,int(f[1])-1))
        elif section=="pairs":
            current["pairs"].append((int(f[0])-1,int(f[1])-1,list(map(mp.mpf,f[3:]))))
        elif section=="exclusions":
            current["exclusions"].extend((int(f[0])-1,int(j)-1) for j in f[1:])
        elif section=="molecules":
            blocks.append((f[0],int(f[1])))
    expanded=[]
    excluded=set()
    special=[]
    for name,copies in blocks:
        m=molecules[name];n=len(m["types"])
        # Independent all-pairs graph distances via Floyd-Warshall.
        distances=[[0 if i==j else math.inf for j in range(n)] for i in range(n)]
        for a,b in m["bonds"]:distances[a][b]=distances[b][a]=1
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    distances[i][j]=min(distances[i][j],distances[i][k]+distances[k][j])
        for _ in range(copies):
            base=len(expanded)
            expanded.extend(types[t] for t in m["types"])
            for i in range(n):
                for j in range(i+1,n):
                    if distances[i][j]<=m["nrexcl"]:excluded.add((base+i,base+j))
            for i,j in m["exclusions"]:excluded.add(tuple(sorted((base+i,base+j))))
            for i,j,p in m["pairs"]:
                if p:sigma,eps=p
                else:
                    a,b=types[m["types"][i]],types[m["types"][j]]
                    sigma=(a[0]+b[0])/2
                    eps=fudge*mp.sqrt(a[1]*b[1])
                special.append((base+i,base+j,sigma,eps,True))
    regular=[]
    for i,a in enumerate(expanded):
        for j,b in enumerate(expanded[i+1:],i+1):
            if (i,j) not in excluded:
                regular.append((i,j,(a[0]+b[0])/2,mp.sqrt(a[1]*b[1]),False))
    return regular+special

def images_for(xyz,box,terms):
    ax,by,cz=box[:3]
    bx,cx,cy=(box[5],box[7],box[8]) if len(box)==9 else (0,0,0)
    cell=mp.matrix([[ax,bx,cx],[0,by,cy],[0,0,cz]])
    inverse=cell**-1
    images={}
    for i,j,*_ in terms:
        delta=mp.matrix([a-b for a,b in zip(xyz[i],xyz[j])])
        f=inverse*delta
        trial=mp.matrix([mp.nint(v) for v in f])
        radius=mp.norm(delta-cell*trial)
        bounds=[radius*mp.norm(inverse[k,:]) for k in range(3)]
        ranges=[range(int(mp.floor(v-r))-1,int(mp.ceil(v+r))+2) for v,r in zip(f,bounds)]
        choices=sorted((mp.norm(delta-cell*mp.matrix(n)),n) for n in itertools.product(*ranges))
        if choices[1][0]-choices[0][0]<mp.mpf("1e-30"):raise ValueError("ambiguous reference image")
        images[i,j]=list(cell*mp.matrix(choices[0][1]))
    return images

def potential(xyz,images,terms,cutoff,start,modifier,strain=None):
    total=mp.mpf(0)
    for i,j,sigma,eps,special in terms:
        d=[a-b-t for a,b,t in zip(xyz[i],xyz[j],images[i,j])]
        if strain is not None:
            a,b,e=strain;d[a]+=e*d[b]
        r=mp.sqrt(mp.fdot(d,d))
        if not special and r>=cutoff:continue
        for power,coefficient in [(12,4*eps*sigma**12),(6,-4*eps*sigma**6)]:
            term=r**(-power)
            if not special and modifier=="shift":
                term-=cutoff**(-power)
            elif not special and modifier=="force-switch":
                width=cutoff-start
                a=-power*((power+4)*cutoff-(power+1)*start)/(cutoff**(power+2)*width**2)
                b=power*((power+3)*cutoff-(power+1)*start)/(cutoff**(power+2)*width**3)
                constant=cutoff**(-power)-a*width**3/3-b*width**4/4
                x=max(r-start,mp.mpf(0))
                term-=constant+a*x**3/3+b*x**4/4
            total+=coefficient*term
    return total

def verify(binary,reference,temp_root):
    mp.dps=75
    rows=[]
    for item in json.loads((reference/"report.json").read_text())["cases"]:
        folder=reference/item["case"]
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            tmp=Path(tmp)
            (tmp/"frame.gro").write_bytes((folder/"frame.gro").read_bytes())
            (tmp/"system.top").write_bytes((folder/"resolved.top").read_bytes())
            xyz,bond_images,bonds=read_frame(tmp)
            pairs=parse_topology(tmp/"system.top")
        box=list(map(mp.mpf,(folder/"frame.gro").read_text().splitlines()[-1].split()))
        images=images_for(xyz,box,pairs)
        def scalar(coords,strain=None):
            return bonded_energy(coords,bond_images,bonds,strain)+potential(coords,images,pairs,
                mp.mpf(str(item["cutoff_nm"])),mp.mpf(str(item["switch_nm"])),item["modifier"],strain)
        def displaced(t,i,j):
            trial=deepcopy(xyz);trial[i][j]+=t
            return scalar(trial)
        forces=[-mp.diff(lambda t:displaced(t,i,j),0) for i,j in itertools.product(range(len(xyz)),range(3))]
        virial=[mp.diff(lambda t:scalar(xyz,(i,j,t)),0)/2 for i,j in itertools.product(range(3),repeat=2)]
        for backend in ["cpu","oracle"]:
            cmd=[binary,"molecular-point",backend,"--gro",folder/"frame.gro","--top",folder/"system.top",
                 "--cutoff",str(item["cutoff_nm"]),"--modifier",item["modifier"]]
            if item["modifier"]=="force-switch":cmd+=["--switch",str(item["switch_nm"])]
            out=json.loads(subprocess.check_output(cmd,text=True))
            def err(a,b):return float(abs(a-mp.mpf(str(b))))
            errors={"energy":err(scalar(xyz),out["energy_kj_mol"]),
                    "force":max(err(a,b) for a,b in zip(forces,sum(out["forces_kj_mol_nm"],[]),strict=True)),
                    "virial":max(err(a,b) for a,b in zip(virial,sum(out["virial_kj_mol"],[]),strict=True))}
            if not all(math.isfinite(value) and value<=1e-9 for value in errors.values()):
                raise ValueError((item["case"],backend,errors))
            rows.append({"case":item["case"],"backend":backend,"errors":errors})
    return {"scope":"neutral_molecular_independent_scalar","precision":mp.dps,"binary_sha256":sha(binary),"cases":rows,"passed":True}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary",required=True,type=Path)
    p.add_argument("--reference",required=True,type=Path)
    p.add_argument("--temp-root",required=True,type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.binary.resolve(),args.reference.resolve(),args.temp_root.resolve()),indent=2,allow_nan=False))
