"""Load the observed-only NIST ASD exports with no level-energy columns."""
from pathlib import Path
import csv
import re
from collections import defaultdict
import numpy as np

CORE=dict(H="",Li="1s2.",Na="2p6.",K="3p6.",Rb="4p6.",Cs="5p6.",
          Be="1s2.",Mg="2p6.",Ca="3p6.",Sr="4p6.",Ba="")
DEV=("H","Li","Na","K","Be")
TARGET=("Rb","Cs","Mg","Ca","Sr","Ba")
LS="spdfghiklmnoqrtuvwxyz"


def state(r,k,prefix):
    conf=r["conf_"+k].strip()
    j=r["J_"+k].strip()
    m=re.fullmatch(re.escape(prefix)+r"(\d+)(["+LS+"])",conf)
    if not m or not re.fullmatch(r"\d+/2",j):
        return
    n,l=int(m[1]),LS.index(m[2])
    jj=int(j[:-2])
    if not (n>l and jj in [2*l-1,2*l+1] and r["term_"+k].strip("* ")=="2"+LS[l].upper()):
        return
    return n,l,jj


def data(s):
    lines=defaultdict(list)
    refs=defaultdict(set)
    with Path("raw",s+".tsv").open(encoding="latin1") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if any("ritz" in k.lower() or k in ("Ei","Ek") for k in r if k):
                raise ValueError("no derived targets allowed")
            a,b=[state(r,k,CORE[s]) for k in "ik"]
            t=r["obs_wl_vac(nm)"]
            if not (a and b and a!=b and re.fullmatch(r"\d+(?:\.\d+)?",t) and float(t)>0):
                continue
            lines[a,b].append(float(t))
            for ref in re.findall(r"L\d+",r["line_ref"]):
                refs[a,b].add(ref)
    ids=sorted(lines)
    vertices=sorted(set(z for ij in ids for z in ij))
    index={key:i for i,key in enumerate(vertices)}
    mat=np.zeros((len(ids),len(vertices)))
    for i,(a,b) in enumerate(ids):
        mat[i,index[a]]=1
        mat[i,index[b]]=-1
    y=np.array([np.median(1.e7/np.asarray(lines[k])) for k in ids])
    # Union by unresolved multiplet, same endpoints, and identical wavelength.
    def groups(keys):
        parent=list(range(len(keys)))
        def root(i):
            while i!=parent[i]:
                parent[i]=parent[parent[i]]
                i=parent[i]
            return i
        prev={}
        for i,ks in enumerate(keys):
            for key in ks:
                parent[root(i)]=root(prev.setdefault(key,i))
        return np.array([root(i) for i in range(len(keys))])
    meta=[{(a[:2],b[:2]),*lines[a,b]} for a,b in ids]
    grp=groups(meta)
    refgrp=groups([set(m)|refs[k] for m,k in zip(meta,ids)])
    # Reference rather than multiplet is the main held-out unit in the stress test.
    refonly=groups([refs[k]|set(lines[k]) for k in ids])
    scale=109737. if s in ("H","Li","Na","K","Rb","Cs") else 4*109737.
    return np.array(vertices),mat,y,grp,refonly,scale,ids,refs


def split(group,seed):
    # Assign whole multiplets in shuffled order. No targets used for allocation.
    u=np.random.default_rng(seed).permutation(np.unique(group))
    if len(u)<5:
        raise ValueError("too few groups")
    blocks=np.array_split(u,5)
    return tuple(np.isin(group,part) for part in (np.concatenate(blocks[2:]),blocks[1],blocks[0]))


if __name__=="__main__":
    for s in DEV+TARGET:
        v,x,y,g,r,scale,edges,refs=data(s)
        a,b,c=split(g,90311)
        print(s,len(v),len(y),len(set(g)),[int(q.sum()) for q in (a,b,c)],
              "origin blocks",np.unique(r,return_counts=True)[1].tolist())
