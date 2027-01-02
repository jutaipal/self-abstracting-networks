"""Exact expected prices at every scale. No sampled trajectories."""
import csv
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'eight'))
from check import encode,decode,fields,shape,controls

N=256
P=8
LABELS=('short_first','equal','long_first')


def changes(u,v):
    # Counts by last hidden bit and number of output ones.
    a,b=[u],[v]
    for n in range(1,N+1):
        a,b=([u*(x+y) for x,y in zip(a+[0],[0]+b)],
             [v*(x+y) for x,y in zip(b+[0],[0]+a)])
        if n & (n-1)==0:
            dist=[x+y for x,y in zip(a,b)]
            assert sum(dist)==(u+v)**(n+1)
            yield n,dist


def binomial(n,u,v):
    return [comb(n,i)*(v**i)*(u**(n-i)) for i in range(n+1)]


def average(dist,cost):
    return Fraction(sum(w*cost(i) for i,w in enumerate(dist)),sum(dist))


def exhaustive():
    # Enumerate every hidden string giving 8 output bits for each source.
    for u,v in [(1,1),(5,1),(3,2)]:
        expected=dict(changes(u,v))
        for n in [1,2,4,8]:
            hist=[0]*(n+1)
            for xs in product((0,1),repeat=n+1):
                w=v**sum(xs)*u**(n+1-sum(xs))
                y=''.join(str(a^b) for a,b in zip(xs,xs[1:]))
                hist[y.count('1')]+=w
                for d in range(1,n.bit_length()):
                    stream,e=encode(y,d,'short_first')
                    assert decode(stream)==y
                    assert len(stream)==len(fields(n.bit_length()-1,4))+d+2*(n>>d)+e*(d+1)
                if n==8:
                    for name,s in controls(y):
                        assert decode(s)==y
            assert hist==expected[n]


def row(j,kind):
    u,v=64-j,j
    # Independent control matches the per-bit event probability exactly.
    rate=2*u*v
    curves={h:[] for h in LABELS}
    minority=[]
    for q,weights in changes(u,v):
        if kind=='iid':
            weights=binomial(q,4096-rate,rate)
        assert average(weights,lambda i:i)==Fraction(q*rate,4096)
        if q==1:
            continue
        d=q.bit_length()-1
        B=N//q
        E=B*average(weights,lambda i:min(i,q-i))
        minority.append(E)
        for h in LABELS:
            curves[h].append(len(fields(P,4))+len(shape(P,d,h))+2*B+(d+1)*E)
    # One flag for polarity, P+1 bits for the count and an enumerative
    # subset index, using the actual full-record count distribution.
    raw=len(fields(P,0))+N
    sparse=len(fields(P,2))+2+(P+1)*minority[-1]
    subset=len(fields(P,3))+1+P+1+average(weights,lambda i:(comb(N,i)-1).bit_length())
    result=dict(j=j,kind=kind,density=str(Fraction(rate,4096)),literal=raw,
                sparse=round(float(sparse),6),subset=round(float(subset),6))
    for h,a in curves.items():
        result[h]='/'.join(str(2**i) for i,z in enumerate(a,1) if z==min(a))
    a=curves[LABELS[0]]
    result['beats_controls']=int(min(a)<min(raw,sparse,subset))
    for i,z in enumerate(a,1):
        result['cost_'+str(2**i)]=round(float(z),6)
        result['exceptions_'+str(2**i)]=round(float(minority[i-1]),6)
    return result


if __name__=='__main__':
    exhaustive()
    rows=[row(j,kind) for j in range(33) for kind in ('bonds','iid')]
    with Path(sys.argv[1]).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
