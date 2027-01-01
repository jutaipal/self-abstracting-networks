"""Exact lower certificate from integer circulations and printed wavelengths."""
import csv
import math
from fractions import Fraction as F
from collections import defaultdict
import statistics
import re
from pathlib import Path

import numpy as np
from measurements import data,state,CORE,DEV,TARGET


def printed(s,keys):
    obs=defaultdict(list)
    with Path("raw",s+".tsv").open(encoding="latin1") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            k=tuple(state(row,z,CORE[s]) for z in "ik")
            t=row["obs_wl_vac(nm)"]
            if re.fullmatch(r"\d+(?:\.\d+)?",t) and F(t)>0:
                obs[k].append(F(10_000_000)/F(t))
    return [statistics.median(obs[k]) for k in keys]


def circulation(a,y):
    # Floating point proposes a witness. Integer tree balancing repairs it.
    w=np.linalg.lstsq(a,y,rcond=None)[0]
    c=[round(float(t)*10**6) for t in y-a@w]
    neighbours=defaultdict(list)
    balance=[0]*a.shape[1]
    for e,row in enumerate(a):
        i,j=int(row.argmax()),int(row.argmin())
        neighbours[i].append((j,e))
        neighbours[j].append((i,e))
        balance[i]+=c[e]
        balance[j]-=c[e]
    visited=set()
    for root in range(len(balance)):
        if root in visited:
            continue
        visited.add(root)
        tree=[(root,None,None)]
        for i,_,_ in tree:
            for j,k in neighbours[i]:
                if j not in visited:
                    tree.append((j,i,k))
                    visited.add(j)
        for i,parent,e in reversed(tree[1:]):
            c[e]-=balance[i]*int(a[e,i])
            balance[parent]+=balance[i]
        assert not balance[root]
    return c


def verify(a,truth,c):
    if len(a)!=len(c) or len(a)!=len(truth) or any(type(t)!=int for t in c):
        raise ValueError("invalid witness")
    for col in a.T:
        if sum(int(x)*y for x,y in zip(col,c))!=0:
            raise ValueError("nonzero divergence")
    numerator=sum(x*y for x,y in zip(c,truth))**2
    denominator=len(c)*sum(x*x for x in c)
    if denominator==0:
        raise ValueError("zero witness")
    return numerator/denominator


def run(out):
    with out.open("w",newline="") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(["species","lower_RMS_display","excludes_e1","integer_circulation"])
        for s in DEV+TARGET:
            v,a,y,_,_,_,ids,_=data(s)
            exact=printed(s,ids)
            np.testing.assert_allclose(y,np.array(exact,float),atol=1.e-9,rtol=1.e-14)
            c=circulation(a,y)
            bound=verify(a,exact,c)
            writer.writerow([s,math.sqrt(float(bound)),int(bound>1),",".join(map(str,c))])


if __name__=="__main__":
    run(Path("results/dual.tsv"))
