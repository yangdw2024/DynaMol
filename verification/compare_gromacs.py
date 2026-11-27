"""G2 on a user-supplied GROMACS 2026 executable. Preserve engine inputs and logs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from fixtures import RUNS, fixture, point


COMPONENTS = tuple((i, j) for i in range(3) for j in range(3))
VIRIAL_NAMES = tuple(f"Vir-{'XYZ'[i]}{'XYZ'[j]}" for i, j in COMPONENTS)
PRESSURE_NAMES = tuple(f"Pres-{'XYZ'[i]}{'XYZ'[j]}" for i, j in COMPONENTS)
ENERGY_NAMES = ("Potential", "Kinetic-En.", "Pressure", *VIRIAL_NAMES, *PRESSURE_NAMES)


def call(exe, folder, label, args, selection=None):
    p = subprocess.run([exe,*args], cwd=folder, input=selection, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    (folder / (label+".log")).write_text(p.stdout, encoding="utf-8")
    if p.returncode:
        raise ValueError(f"{label} returned {p.returncode}, see {folder / (label+'.log')}")
    return p.stdout


def inputs(folder, system, modifier, cutoff=1, switch_start=0.8, decimal_places=5):
    ax,by,cz,bx,cx,cy = system.box
    gro = ["DynaMol G2 synthetic neutral LJ",str(len(system.xyz))]
    for i, (x,y,z) in enumerate(system.xyz, 1):
        display = i % 100_000
        xyz = "".join(f"{value:{decimal_places + 5}.{decimal_places}f}" for value in (x, y, z))
        gro.append(f"{display:5}ARGON{'AR':>5}{display:5}{xyz}")
    gro.append(" ".join(map(str,(ax,by,cz,0,0,bx,0,cx,cy))))
    (folder/"frame.gro").write_text("\n".join(gro)+"\n",encoding="ascii")
    (folder/"system.top").write_text(f"""[ defaults ]
1 2 no 1 1
[ atomtypes ]
AR 18 39.948 0 A 0.34 0.997
[ moleculetype ]
AR 1
[ atoms ]
1 AR 1 ARGON AR 1 0 39.948
[ system ]
neutral Lennard-Jones fixture
[ molecules ]
AR {len(system.xyz)}
""",encoding="ascii")
    (folder/"point.mdp").write_text(f"""integrator = md-vv
dt = 0.001
nsteps = 0
cutoff-scheme = Verlet
nstlist = 1
verlet-buffer-tolerance = -1
rlist = {cutoff}
vdwtype = Cut-off
vdw-modifier = {modifier}
rvdw = {cutoff}
rvdw-switch = {switch_start}
coulombtype = Cut-off
rcoulomb = {cutoff}
DispCorr = no
constraints = none
tcoupl = no
pcoupl = no
comm-mode = none
nstenergy = 1
nstcalcenergy = 1
nstfout = 1
nstxout = 1
pbc = xyz
""",encoding="ascii")


def frame(path, count):
    data = [line for line in path.read_text().splitlines() if line.strip() and not line.startswith(("#","@"))]
    if len(data)!=1:
        raise ValueError(f"expected one frame in {path}")
    t,*values = map(float,data[0].split())
    if t != 0 or len(values)!=count or not all(map(math.isfinite,values)):
        raise ValueError(f"invalid static frame in {path}")
    return values


def reference_point(exe, folder, atoms):
    call(exe,folder,"grompp",["grompp","-f","point.mdp","-c","frame.gro","-p","system.top","-o","point.tpr"])
    call(exe,folder,"mdrun",["mdrun","-s","point.tpr","-deffnm","point","-ntmpi","1","-ntomp","1","-nb","cpu"])
    call(exe,folder,"energy",["energy","-f","point.edr","-o","energy.xvg","-dp"],"\n".join(ENERGY_NAMES)+"\n0\n")
    call(exe,folder,"traj",["traj","-f","point.trr","-s","point.tpr","-of","forces.xvg","-fp","-xvg","none"],"0\n")
    # gmx energy emits columns in menu order. Read legends rather than assuming order.
    labels = []
    for line in (folder/"energy.xvg").read_text().splitlines():
        if " legend " in line and line.lstrip().startswith("@ s"):
            label = line.split('"')[1]
            labels.append({"Kinetic En.":"Kinetic-En."}.get(label,label))
    if sorted(labels) != sorted(ENERGY_NAMES):
        raise ValueError(f"incomplete energy selection: {labels}")
    energies = dict(zip(labels,frame(folder/"energy.xvg",len(ENERGY_NAMES))))
    if energies["Kinetic-En."] != 0.0:
        raise ValueError("reference frame has nonzero kinetic energy")
    return energies, frame(folder / "forces.xvg", 3 * atoms)


def compare(exe,folder,name,modifier,local,backend="cpu"):
    folder.mkdir()
    system = fixture(name)
    inputs(folder,system,modifier)
    energy,forces,virial = point(folder,system,local,backend)
    energies, reference = reference_point(exe, folder, len(forces))
    flat = [v for force in forces for v in force]
    diff = [a-b for a,b in zip(flat,reference)]
    rel = lambda a,b: abs(a-b)/max(abs(b),1e-12)
    metrics = {"energy_rel": rel(energy,energies["Potential"]),
               "force_rmsd": math.sqrt(math.fsum(x*x for x in diff)/len(diff)),
               "force_max_abs": max(map(abs,diff)),
               "virial_max_rel": max(rel(virial[i][j],energies[k]) for (i,j),k in zip(COMPONENTS,VIRIAL_NAMES))}
    limits = dict(energy_rel=1e-6,force_rmsd=1e-6,force_max_abs=1e-5,virial_max_rel=1e-5)
    volume = math.prod(system.box[:3])
    pressure = [[-2*x*16.6053906660/volume for x in row] for row in virial]
    return {"metrics":metrics, "within_limits":all(x < limits[k] for k,x in metrics.items()),
            "reference_kinetic_kj_mol":energies["Kinetic-En."],
            "pressure_max_abs_bar":max(abs(pressure[i][j]-energies[k]) for (i,j),k in zip(COMPONENTS,PRESSURE_NAMES)),
            "pressure_iso_abs_bar":abs(sum(pressure[k][k] for k in range(3))/3-energies["Pressure"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gmx",default="gmx")
    parser.add_argument("--backend", choices=("cpu", "oracle", "cuda-f64", "cuda-tiled-f64"), default="cpu")
    args = parser.parse_args()
    path = shutil.which(args.gmx)
    if path is None:
        parser.error(f"cannot execute {args.gmx}")
    exe = Path(path).resolve(strict=True)
    RUNS.mkdir(exist_ok=True,parents=True)
    folder = Path(tempfile.mkdtemp(prefix="g2-",dir=RUNS))
    version = call(str(exe),folder,"version",["--version"])
    if not any(line.startswith("GROMACS version:") and "2026." in line for line in version.splitlines()):
        raise ValueError("requires GROMACS 2026")
    precision = next(line.split(":",1)[1].strip() for line in version.splitlines() if line.startswith("Precision:"))
    report = {"precision":precision,"backend":args.backend,"executable":str(exe), "sha256":hashlib.sha256(exe.read_bytes()).hexdigest(),
              "runs":str(folder), "cases":[]}
    for name in ("S1_ORTHO_64","S3_TRICLINIC_512"):
        for modifier,local in (("None","plain"),("Potential-shift","shift"),("Force-switch","switch 0.8")):
            case = {"fixture":name,"modifier":modifier}
            try:
                case.update(compare(str(exe),folder/(name+"_"+modifier),name,modifier,local,args.backend))
            except ValueError as error:
                case.update(error=str(error),within_limits=False)
            report["cases"].append(case)
    print(json.dumps(report,indent=2,allow_nan=False))
    raise SystemExit(int(not all(case["within_limits"] for case in report["cases"])))
