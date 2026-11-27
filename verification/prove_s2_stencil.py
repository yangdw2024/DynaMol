"""Compare the exact analytic S2 force and the frozen finite-h stencil on binary inputs."""
from decimal import Decimal as D, localcontext
import json
from fixtures import fixture

def compare(precision):
    with localcontext() as c:
        c.prec=precision
        exact=lambda x: D.from_float(float(x))
        s=fixture("S2_TRICLINIC_256")
        ax,by,cz,bx,cx,cy=map(exact,s.box)
        sigma,eps,r1=map(exact,(0.34,0.997,0.8))
        h=D("0.000001")
        coeff=[]
        for n,sign in [(6,-1),(12,1)]:
            w=1-r1
            a=-n*((n+4)-(n+1)*r1)/w**2
            b=n*((n+3)-(n+1)*r1)/w**3
            coeff.append((n,sign*4*eps*sigma**n,a,b,1-a*w**3/3-b*w**4/4))
        def term(d):
            r=sum(t*t for t in d).sqrt()
            if r>=1:return D(0),D(0)
            x=max(D(0),r-r1)
            energy=force=D(0)
            for n,scale,a,b,shift in coeff:
                energy+=scale*(r**(-n)-shift-a*x**3/3-b*x**4/4)
                force+=scale*(n*r**(-n-1)+a*x*x+b*x**3)*d[1]/r
            return energy,force
        analytic=fd=D(0)
        origin=s.xyz[227]
        for j,row in enumerate(s.xyz):
            if j==227:continue
            dx,dy,dz=[exact(x)-exact(y) for x,y in zip(origin,row)]
            nz=(dz/cz).to_integral_value();dx-=nz*cx;dy-=nz*cy;dz-=nz*cz
            ny=(dy/by).to_integral_value();dx-=ny*bx;dy-=ny*by
            dx-=ax*(dx/ax).to_integral_value()
            analytic+=term((dx,dy,dz))[1]
            fd+=(term((dx,dy-h,dz))[0]-term((dx,dy+h,dz))[0])/(2*h)
        return dict(precision=precision,analytic=str(analytic),finite_difference=str(fd),
                    relative_error=str(abs((analytic-fd)/fd)),limit="1e-8")
if __name__=="__main__":
    print(json.dumps([compare(65),compare(85)],indent=2))
