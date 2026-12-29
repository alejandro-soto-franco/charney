"""Independent signed-incidence and metric arithmetic audit of Charney mesh receipts."""
import csv,hashlib,json,math,sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
import tarskian as t
p=Path(sys.argv[1])
def check(c):
    if not c: raise ValueError("mesh receipt mismatch")
def finite_pos(x):
    return math.isfinite(x) and x>0
def frac(x): return Fraction.from_float(x)
def sign(x): return 1 if x>0 else -1
def parse_inc(xs):
    return [(int(e),float(v)) for e,v in (x.split(":") for x in xs)]
def exact_residual(area, native, terms):
    # Certified comparison of the exact binary64 input rational arithmetic
    # against the actual native result. Bound applies to these finite inputs.
    value=frac(area)*frac(native)
    independent=sum(terms)
    scale=sum(abs(x) for x in terms)
    check(abs(value-independent)<=Fraction(1,10**12)*max(Fraction(1),scale))
    return float(abs(value-independent)/max(Fraction(1),scale))
meshes=[];cur=None
for r in csv.reader(p.open()):
    kind=r[0]
    if kind=="M":
        n,e,d=map(int,r[3:])
        cur={"name":r[1],"level":int(r[2]),"n":n,"e":e,"d":d,"E":{},"C":{},"D":{}}
        meshes.append(cur)
        continue
    check(cur is not None and kind in ("E","C","D"))
    i=int(r[1]);check(i not in cur[kind]);cur[kind][i]=r[2:]
check([(m["name"],m["level"]) for m in meshes]==[(name,level) for level in range(4) for name in ("sphere","wgs84")])
a_vals=[];b_vals=[];expected=[]
# Encode signed accumulation q into unsigned lanes offset + q.
offset=1<<20; shift=128
def add_checked(acc,term):
    check(-shift<=term<=shift and acc>=-offset and acc+term>=-offset)
    a_vals.append(offset+acc);b_vals.append(shift+term);expected.append(offset+acc+term)
    return acc+term
counts=Counter();worst_div=worst_curl=0.0
for m in meshes:
    n,e,d=m["n"],m["e"],m["d"];level=m["level"]
    check((n,e,d)==(10*4**level+2,30*4**level,20*4**level))
    check(set(m["E"])==set(range(e)) and set(m["C"])==set(range(n)) and set(m["D"])==set(range(d)))
    edges={}
    for k,r in m["E"].items():
        a,b=map(int,r[:2]);dc,dv,u,g=map(float,r[2:]);check(0<=a<n and 0<=b<n and a!=b and finite_pos(dc) and finite_pos(dv))
        check(u==((13*k+7*level)%31)-15 and math.isfinite(g))
        edges[k]=(a,b,dc,dv,int(u),g)
    seen=Counter();dual_seen=Counter();div_total=0
    for c,r in m["C"].items():
        area,pot,div=map(float,r[:3]);inc=parse_inc(r[3:]);check(finite_pos(area) and math.isfinite(div) and pot==(17*c+11*level)%97)
        check(len(inc) in (5,6) and len({e for e,w in inc})==len(inc))
        acc=0;terms=[]
        for k,w in inc:
            check(k in edges)
            a,b,dc,dv,u,g=edges[k]
            check(c in (a,b) and w==(dv if c==a else -dv))
            seen[k,c]+=1
            acc=add_checked(acc,sign(w)*u)
            terms.append(frac(w)*u)
        div_total=add_checked(div_total,acc)
        worst_div=max(worst_div,exact_residual(area,div,terms))
    check(div_total==0)
    for k,(a,b,*_) in edges.items(): check(seen[k,a]==seen[k,b]==1)
    check(len(seen)==2*e)
    for v,r in m["D"].items():
        area,curl=map(float,r[:2]);inc=parse_inc(r[2:]);check(finite_pos(area) and math.isfinite(curl) and len(inc)==3 and len({k for k,w in inc})==3)
        acc=0;terms=[]
        for k,w in inc:
            check(k in edges)
            a,b,dc,dv,u,g=edges[k]
            check(abs(w)==dc);dual_seen[k,sign(w)]+=1
            pa=(17*a+11*level)%97;pb=(17*b+11*level)%97
            # Check actual numerical edge gradient against a rational quotient.
            check(abs(frac(g)*frac(dc)-(pb-pa))<=Fraction(1,10**12)*max(1,abs(pb-pa)))
            acc=add_checked(acc,sign(w)*(pb-pa))
            terms.append(frac(w)*frac(g))
        check(acc==0)
        worst_curl=max(worst_curl,exact_residual(area,curl,terms))
    check(all(dual_seen[k,-1]==dual_seen[k,1]==1 for k in edges) and len(dual_seen)==2*e)
    counts.update(meshes=1,cells=n,edges=e,duals=d,cell_incidence=2*e,dual_incidence=2*e)
check(t.abi_version()==1 and t.backend_flags()==0)
ctx=t.context_new();N=len(expected)
a,b,o=(t.alloc(ctx,N) for _ in range(3));prog=t.program_new(ctx)
check(all((ctx,a,b,o,prog)))
for op,arg in ((1,0),(2,0),(4,0),(3,shift),(6,0)):
    check(t.program_push(ctx,prog,op,arg)==0)
check(t.program_seal(ctx,prog)==0)
for i,(x,y) in enumerate(zip(a_vals,b_vals)):check(t.set(ctx,a,i,x)==t.set(ctx,b,i,y)==0)
check(t.wait(ctx,t.submit(ctx,prog,a,b,o))==0)
for i,x in enumerate(expected):check(t.get(ctx,o,i)==x)
for h in (a,b,o):check(t.free(ctx,h)==0)
check(t.program_drop(ctx,prog)==t.context_drop(ctx)==0)
print(json.dumps(dict(schema="charney-mesh-certificate-v1",receipt_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),**counts,tarskian_checked_lanes=N,worst_scaled_divergence_residual=worst_div,worst_scaled_curl_residual=worst_curl,scope="Exact finite oriented incidence/cochain balances and rational metric-factor comparisons; no general floating point conservation or time-integration stability guarantee."),indent=2))
