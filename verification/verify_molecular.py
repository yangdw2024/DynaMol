"""Verify neutral molecular candidates against independently generated GROMACS outputs."""
import argparse
import json
import math
from pathlib import Path
import subprocess
from verify_bonded import sha

def verify(binary,reference):
    data=json.loads((reference/"report.json").read_text(encoding="utf-8"))
    rows=[]
    for item in data["cases"]:
        folder=reference/item["case"]
        for filename in ["frame.gro","system.top","a.itp","b.itp"]:
            if sha(folder/filename)!=item["sha256"][filename]:
                raise ValueError(f"altered reference input {folder/filename}")
        outputs={}
        for backend in ["cpu","oracle"]:
            command=[binary,"molecular-point",backend,"--gro",folder/"frame.gro","--top",folder/"system.top",
                     "--cutoff",str(item["cutoff_nm"]),"--modifier",item["modifier"]]
            if item["modifier"]=="force-switch":command+=["--switch",str(item["switch_nm"])]
            run=subprocess.run(command,capture_output=True,text=True,check=True)
            out=json.loads(run.stdout)
            if out["scope"]!="neutral_molecular_candidate":
                raise ValueError("wrong molecular output scope")
            energy=item["energy"]
            forces=[v for xyz in out["forces_kj_mol_nm"] for v in xyz]
            errors={"energy":abs(out["energy_kj_mol"]-energy["Potential"]),
                    "force":max(abs(a-b) for a,b in zip(forces,item["forces"],strict=True)),
                    "virial":max(abs(out["virial_kj_mol"][a][b]-energy["Vir-"+x+y])
                                 for a,x in enumerate("XYZ") for b,y in enumerate("XYZ"))}
            components={label:abs(value["energy_kj_mol"]-energy[label]) for label,value in out["components"].items()}
            if not all(math.isfinite(value) and value<=1e-9 for value in list(errors.values())+list(components.values())):
                raise ValueError((item["case"],backend,errors,components))
            outputs[backend]=out
            rows.append({"case":item["case"],"backend":backend,"errors":errors,"component_errors":components})
        cpu,oracle=outputs["cpu"],outputs["oracle"]
        delta=max(abs(a-b) for key in ["forces_kj_mol_nm","virial_kj_mol"] for a,b in
                  zip(sum(cpu[key],[]),sum(oracle[key],[]),strict=True))
        if not math.isfinite(delta) or delta>1e-10 or abs(cpu["energy_kj_mol"]-oracle["energy_kj_mol"])>1e-10:
            raise ValueError(("CPU/Oracle",item["case"],delta))
    return {"scope":"neutral_molecular_single_points","binary_sha256":sha(binary),"reference_manifest_sha256":sha(reference/"report.json"),
            "cases":rows,"passed":True}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary",required=True,type=Path)
    parser.add_argument("--reference",required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.binary.resolve(),args.reference.resolve()),indent=2,allow_nan=False))
