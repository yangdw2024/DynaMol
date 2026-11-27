"""Non-gating proposal. Compare the frozen stencil and an extrapolated reference."""
import json
import tempfile
from decimal import Decimal as D, getcontext
from pathlib import Path
import verify_l1 as l1
from fixtures import RUNS, System, fixture, point

def study(name,run):
    s=fixture(name)
    folder=run/name
    folder.mkdir()
    _,forces,_=point(folder,s,"switch 0.8","cpu")
    exact=lambda x:D.from_float(float(x))
    raw=System(tuple(map(exact,s.box)),[tuple(map(exact,row)) for row in s.xyz])
    l1.H=D("1e-6")
    full,_=l1.decimal_stencils(raw)
    l1.H/=2
    half,_=l1.decimal_stencils(raw)
    max_two=max_four=D(0)
    for i,f in enumerate(forces):
        for k,value in enumerate(f):
            central=full[i][k]
            richardson=(4*half[i][k]-central)/3
            actual=exact(value)
            max_two=max(max_two,abs(actual-central)/max(abs(central),D("1e-12")))
            max_four=max(max_four,abs(actual-richardson)/max(abs(richardson),D("1e-12")))
    return dict(system=name,components=len(forces)*3,two_point_relative=float(max_two),
                extrapolated_relative=float(max_four))

if __name__=="__main__":
    getcontext().prec=65
    l1.SIGMA,l1.EPSILON,l1.START=map(D.from_float,(.34,.997,.8))
    l1.POWERS=tuple(l1.coefficients(n) for n in (6,12))
    run=Path(tempfile.mkdtemp(prefix="proposed-fd-",dir=RUNS))
    print(json.dumps({"status":"diagnostic only","systems":[study(s,run) for s in
                     ("S0_DIMER","S1_ORTHO_64","S2_TRICLINIC_256")]},indent=2,allow_nan=False))
