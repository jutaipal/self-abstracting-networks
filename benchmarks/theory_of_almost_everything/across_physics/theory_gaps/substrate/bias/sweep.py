"""Exact temporal orbit and spatial price checks. No long simulation."""
import csv
import sys
from fractions import Fraction
from itertools import permutations
from pathlib import Path
from math import comb

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'density'))
from costs import changes,average,fields,shape,LABELS,N,P


def small():
    # Every reversible two-bit update, versus a biased product distribution.
    counts=[0,1,1,2]
    cases=0
    for f in permutations(range(4)):
        conserves=all(counts[i]==counts[f[i]] for i in range(4))
        cases+=int(conserves)
        for a,b in [(1,1),(3,1),(1,7)]:
            prob=[a*a,a*b,a*b,b*b]
            assert (prob==[prob[i] for i in f])==(a==b or conserves)
    assert cases==2
    # Directly traverse a four-digit orbit. Check every label word, not only its mean.
    for k in range(2,9):
        for m in (1,2):
            hist=[0]*16
            x=0
            for _ in range(k**4):
                word=sum((x//k**i%k<m)<<i for i in range(4))
                hist[word]+=1
                x=(x+1)%k**4
            assert x==0
            for word,v in enumerate(hist):
                w=word.bit_count()
                assert v==m**w*(k-m)**(4-w)


def prices(k,m):
    # At uniform orbital phase, each digit has m marked and k-m unmarked states.
    curves={h:[] for h in LABELS}
    for q,hist in changes(k-m,m):
        if q==1:
            assert Fraction(hist[1],sum(hist))==Fraction(2*m*(k-m),k*k)
            continue
        d=q.bit_length()-1
        count=N//q
        e=count*average(hist,lambda i:min(i,q-i))
        for h in LABELS:
            curves[h].append(len(fields(P,4))+len(shape(P,d,h))+2*count+(d+1)*e)
    subset=len(fields(P,3))+1+P+1+average(hist,lambda i:(comb(N,i)-1).bit_length())
    raw=len(fields(P,0))+N
    row=dict(K=k,marked=m,bias=str(Fraction(m,k)),link_density=str(Fraction(2*m*(k-m),k*k)))
    for h,curve in curves.items():
        row[h]='/'.join(str(2**i) for i,c in enumerate(curve,1) if c==min(curve))
    default=curves['short_first']
    row.update(literal=raw,subset=round(float(subset),6),
               beats_both=int(min(default)<min(raw,subset)))
    for d,v in enumerate(default,1):
        row['cost_'+str(2**d)]=round(float(v),6)
    return row


if __name__=='__main__':
    small()
    rows=[prices(k,m) for k in range(2,33) for m in (1,2)]
    assert rows[0]['cost_4']==380 and rows[0]['cost_8']==449
    with Path(sys.argv[1]).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
