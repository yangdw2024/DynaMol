"""Compare candidate analytic bonded forces/virials to 75-digit scalar differentiation."""
import argparse
import itertools
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from mpmath import mp
import mpmath
from bonded_reference import read_frame,energy
from verify_bonded import sha

def verify(binary,fixtures):
    mp.dps=75
    rows=[]
    manifest=fixtures/"reference.json"
    for item in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
        folder=fixtures/item["case"]
        process=subprocess.run([binary,"bonded-point","--gro",folder/"frame.gro","--top",folder/"system.top"],
                               check=True,capture_output=True,text=True)
        result=json.loads(process.stdout)
        xyz,images,terms=read_frame(folder)
        def coordinate(t,atom,axis):
            trial=deepcopy(xyz)
            trial[atom][axis]+=t
            return energy(trial,images,terms)
        forces=[-mp.diff(lambda t:coordinate(t,i,j),0) for i,j in itertools.product(range(len(xyz)),range(3))]
        virial=[mp.diff(lambda t:energy(xyz,images,terms,(i,j,t)),0)/2 for i,j in itertools.product(range(3),repeat=2)]
        def error(a,b):
            return float(abs(a-mp.mpf(str(b))))
        delta={
            "energy":error(energy(xyz,images,terms),result["energy_kj_mol"]),
            "force":max(error(a,b) for a,b in zip(forces,itertools.chain.from_iterable(result["forces_kj_mol_nm"]),strict=True)),
            "virial":max(error(a,b) for a,b in zip(virial,itertools.chain.from_iterable(result["virial_kj_mol"]),strict=True)),
        }
        if max(delta.values())>1e-9:
            raise ValueError((item["case"],delta))
        rows.append({"case":item["case"],"errors":delta})
    return {"scope":"candidate_independent_scalar_derivatives","mpmath_version":mpmath.__version__,
            "decimal_precision":mp.dps,"binary_sha256":sha(binary),"cases":rows,"passed":True}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",required=True,type=Path)
    parser.add_argument("--fixtures",type=Path,default=Path(__file__).parent/"fixtures/bonded")
    args=parser.parse_args()
    print(json.dumps(verify(args.binary.resolve(),args.fixtures.resolve()),indent=2,allow_nan=False))
