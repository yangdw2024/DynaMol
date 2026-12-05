"""Reproduce candidate bonded-only single points against archived GROMACS double outputs.

verify_bonded_reference.py independently differentiates the scalar potentials
with mpmath. The L2 diagnostic absolute budget is 1e-9 in the output's internal units.
This candidate check does not certify the frozen M0/M1 gates or molecular NVE.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def verify(binary,fixtures):
    data=json.loads((fixtures/"reference.json").read_text(encoding="utf-8"))
    rows=[]
    for item in data["cases"]:
        folder=fixtures/item["case"]
        for name,digest in item["input_sha256"].items():
            if sha(folder/name)!=digest:
                raise ValueError(f"altered input {folder/name}")
        process=subprocess.run([binary,"bonded-point","--gro",folder/"frame.gro","--top",folder/"system.top"],
                               check=True,capture_output=True,text=True)
        result=json.loads(process.stdout)
        if result["scope"]!="bonded_only_candidate":
            raise ValueError("expected bonded-only candidate output")
        reference=item["reference"]
        force=[v for xyz in result["forces_kj_mol_nm"] for v in xyz]
        if len(force)!=len(reference["forces"]):
            raise ValueError("force component count")
        errors={
            "energy":abs(result["energy_kj_mol"]-reference["energy"][item["term"]]),
            "force":max(abs(a-b) for a,b in zip(force,reference["forces"],strict=True)),
            "virial":max(abs(result["virial_kj_mol"][a][b]-reference["energy"]["Vir-"+x+y])
                         for a,x in enumerate("XYZ") for b,y in enumerate("XYZ")),
        }
        for name,component in result["components"].items():
            expected=item.get("energy_components",{item["term"]:result["energy_kj_mol"]}).get(name,0)
            if abs(component["energy_kj_mol"]-expected)>1e-9:
                raise ValueError(f"unexpected energy component {item['case']} {name}")
        if not all(value<=1e-9 for value in errors.values()):
            raise ValueError(f"{item['case']}: {errors}")
        rows.append({"case":item["case"],"errors":errors,"force_components":len(force),"virial_components":9})
    return {"scope":"bonded_only_candidate","binary_sha256":sha(binary),"fixture_manifest_sha256":sha(fixtures/"reference.json"),
            "cases":rows,"passed":True}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",required=True,type=Path)
    parser.add_argument("--fixtures",type=Path,default=Path(__file__).parent/"fixtures/bonded")
    args=parser.parse_args()
    print(json.dumps(verify(args.binary.resolve(),args.fixtures.resolve()),indent=2,allow_nan=False))
