"""Investigate the frozen S2 result. Diagnostic step sizes never participate in G1."""
import json
import math
from decimal import Decimal as D
import verify_l1 as l1
from fixtures import RUNS, System, fixture, point

s = fixture("S2_TRICLINIC_256")
folder = RUNS/"l1"/"S2_TRICLINIC_256"
folder.mkdir(parents=True, exist_ok=True)
_,cpu,_ = point(folder,s,"switch 0.8","cpu")
_,oracle,_ = point(folder,s,"switch 0.8","oracle")
difference,i,k = max((abs(x-y),i,k) for i,(a,b) in enumerate(zip(cpu,oracle))
                     for k,(x,y) in enumerate(zip(a,b)))
component = (227,1)
report = {"fd_component_zero_based":component,"step_study":[]}
for step in ("1e-6","5e-7","2.5e-7"):
    l1.H = D(step)
    f,_ = l1.decimal_stencils(s)
    atom,axis = component
    report["step_study"].append({"step_nm":step,"fd":str(f[atom][axis]),
                                 "relative_difference":l1.relative(cpu[atom][axis],float(f[atom][axis]))})

# Resolve the force on the *actual binary inputs* with a high-precision stencil.
# 50 decimal digits and a 1e-14 step leave ample guard digits at f64 resolution.
exact = lambda x: D.from_float(float(x))
binary = System(tuple(map(exact,s.box)),[tuple(map(exact,r)) for r in s.xyz])
l1.SIGMA, l1.EPSILON, l1.START = map(exact,(.34,.997,.8))
l1.POWERS = tuple(l1.coefficients(n) for n in (6,12))
l1.H = D("1e-14")
f,_ = l1.decimal_stencils(binary)
report["largest_backend_difference"] = {"component_zero_based":[i,k],"cpu":cpu[i][k],
    "oracle":oracle[i][k],"abs_difference":difference,"ulp":math.ulp(cpu[i][k]),
    "independent_50_digit_force":str(f[i][k]),"nearest_f64":float(f[i][k]),
    "cpu_ulp_error":(cpu[i][k]-float(f[i][k]))/math.ulp(cpu[i][k]),
    "oracle_ulp_error":(oracle[i][k]-float(f[i][k]))/math.ulp(cpu[i][k])}
print(json.dumps(report,indent=2))
