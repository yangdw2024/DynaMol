"""Locate pair-evaluation and accumulation errors using exact binary input values."""
import json
import math
import subprocess
import tempfile
from pathlib import Path
from decimal import Decimal as D, localcontext
from fixtures import fixture, point, RUNS, executable

def trace():
    folder=Path(tempfile.mkdtemp(prefix="g1-pair-trace-",dir=RUNS))
    s=fixture("S2_TRICLINIC_256")
    _,f,_=point(folder,s,"switch 0.8","cpu")
    _,ref,_=point(folder,s,"switch 0.8","oracle")
    _,i,k=max((abs(x-y),i,k) for i,(a,b) in enumerate(zip(f,ref)) for k,(x,y) in enumerate(zip(a,b)))
    exe=executable()
    out=subprocess.check_output([exe.with_name("pair-forces"+exe.suffix),"input.lj",str(i)],cwd=folder,text=True)
    (folder/"pairs.txt").write_text(out)
    exact=lambda x:D.from_float(float(x))
    ax,by,cz,bx,cx,cy=map(exact,s.box)
    sigma,eps,start=map(exact,(.34,.997,.8))
    totals=[D(0)]*3
    rows=[]
    for line in out.splitlines():
        j,*v=line.split();j=int(j)
        dx,dy,dz=[exact(x)-exact(y) for x,y in zip(s.xyz[i],s.xyz[j])]
        nz=(dz/cz).to_integral_value();dx-=nz*cx;dy-=nz*cy;dz-=nz*cz
        ny=(dy/by).to_integral_value();dx-=ny*bx;dy-=ny*by
        dx-=ax*(dx/ax).to_integral_value()
        d=[dx,dy,dz];r=sum(t*t for t in d).sqrt()
        value=D(0)
        if r<1:
            x=max(D(0),r-start);w=1-start
            for n,sign in ((12,1),(6,-1)):
                a=-n*((n+4)-(n+1)*start)/w**2
                b=n*((n+3)-(n+1)*start)/w**3
                value+=sign*4*eps*sigma**n*(n/r**(n+1)+a*x*x+b*x**3)*d[k]/r
        cpu,oracle=exact(float(v[k])),exact(float(v[k+3]))
        for n,t in enumerate((value,cpu,oracle)):totals[n]+=t
        if value:rows.append(dict(j=j,r=float(r),analytic=float(value),cpu_pair_error=float(cpu-value),oracle_pair_error=float(oracle-value)))
    rows.sort(key=lambda row:abs(row["analytic"]),reverse=True)
    result={"atom":i,"axis":k,"run":str(folder),"analytic":str(totals[0]),"largest_pair":rows[0]}
    for label,total,final in (("cpu",totals[1],f[i][k]),("oracle",totals[2],ref[i][k])):
        result[label]=dict(final=final,pair_errors_sum=float(total-totals[0]),
                           accumulation_error=float(exact(final)-total),correctly_summed_pairs=float(total))
    return result

if __name__=="__main__":
    with localcontext() as ctx:
        ctx.prec=65
        print(json.dumps(trace(),indent=2,allow_nan=False))
