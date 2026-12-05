"""Independent scalar-energy reference and complete nearest-lattice-point search.

Requires mpmath. All coordinates are lifted from the literal GRO decimals.
"""
from mpmath import mp
import itertools

def dot(a,b): return mp.fdot(a,b)
def cross(a,b): return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def norm(a): return mp.sqrt(dot(a,a))
def read_frame(folder):
    rows=(folder/"frame.gro").read_text().splitlines()
    sample=rows[2][20:]
    dots=[i for i,c in enumerate(sample) if c=="."]
    width=dots[1]-dots[0]
    xyz=[[mp.mpf(row[i:i+width].strip()) for i in (20,20+width,20+2*width)] for row in rows[2:-1]]
    box=list(map(mp.mpf,rows[-1].split()))
    templates={}
    blocks=[]
    section=""
    for row in (folder/"system.top").read_text().splitlines():
        row=row.split(";")[0].strip()
        if row.startswith("["): section=row.strip("[] ")
        elif row and section=="moleculetype":
            name=row.split()[0]
            current=templates[name]={"count":0,"terms":[]}
        elif row and section=="atoms":
            current["count"]+=1
        elif row and section=="molecules":
            name,copies=row.split()
            blocks.append((name,int(copies)))
        elif row and section in ("bonds","angles","dihedrals"):
            n={"bonds":2,"angles":3,"dihedrals":4}[section]
            fields=row.split()
            current["terms"].append((section,[int(k)-1 for k in fields[:n]],list(map(mp.mpf,fields[n+1:]))))
    terms=[]
    offset=0
    for name,copies in blocks:
        template=templates[name]
        for _ in range(copies):
            terms.extend((kind,[offset+i for i in ids],parameters) for kind,ids,parameters in template["terms"])
            offset+=template["count"]
    if offset!=len(xyz):
        raise ValueError("independent topology/coordinate count mismatch")
    ax,by,cz=box[:3]
    bx,cx,cy=(box[5],box[7],box[8]) if len(box)==9 else (0,0,0)
    cell=mp.matrix([[ax,bx,cx],[0,by,cy],[0,0,cz]])
    inv=cell**-1
    images={}
    for _,ids,_ in terms:
        for i,j in zip(ids,ids[1:]):
            delta=mp.matrix([b-a for a,b in zip(xyz[i],xyz[j])])
            f=inv*delta
            trial=mp.matrix([mp.nint(v) for v in f])
            radius=mp.norm(delta-cell*trial)
            # Every image at least as close as the trial must be in these bounds.
            bounds=[radius*mp.norm(inv[d,:]) for d in range(3)]
            # Include a guard lattice plane on each side for numerical endpoint rounding.
            ranges=[range(int(mp.floor(v-r))-1,int(mp.ceil(v+r))+2) for v,r in zip(f,bounds)]
            choices=sorted((mp.norm(delta-cell*mp.matrix(n)),n) for n in itertools.product(*ranges))
            if choices[1][0]-choices[0][0] < mp.mpf("1e-30"): raise ValueError("undefined image")
            images[i,j]=list(cell*mp.matrix(choices[0][1]))
    return xyz,images,terms

def energy(xyz,images,terms,strain=None):
    def link(i,j):
        b=[y-x for x,y in zip(xyz[i],xyz[j])]
        b=[v-t for v,t in zip(b,images[i,j])]
        if strain is not None:
            a,c,e=strain
            b[a]+=e*b[c]
        return b
    u=mp.mpf("0")
    for kind,ids,p in terms:
        b=[link(i,j) for i,j in zip(ids,ids[1:])]
        if kind=="bonds":
            u+=p[1]*(norm(b[0])-p[0])**2/2
        elif kind=="angles":
            theta=mp.atan2(norm(cross(*b)),-dot(*b))
            u+=p[1]*(theta-mp.radians(p[0]))**2/2
        else:
            n1,n2=cross(b[0],b[1]),cross(b[1],b[2])
            phi=mp.atan2(dot(cross(n1,n2),b[1])/norm(b[1]),dot(n1,n2))
            u+=p[1]*(1+mp.cos(p[2]*phi-mp.radians(p[0])))
    return u
