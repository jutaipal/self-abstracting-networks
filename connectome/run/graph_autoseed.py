"""Exact, small-graph AutoSeed reference and path audit. No occurrence enumeration."""
import argparse
from collections import defaultdict,Counter
import json,zipfile
from pathlib import Path

def decode(path):
    """4095 reciprocal four-clique followed by directed incidence words."""
    g=[15^(1<<i) for i in range(4)]
    for s in path:
        n=len(g)
        if not 0<s<1<<(2*n):raise ValueError('invalid extension')
        for i in range(n):g[i]|=((s>>i)&1)<<n
        g.append(s>>n)
    return tuple(g)

def key(g,labels=None):
    """Exact labelled directed isomorphism via refinement and individualisation."""
    n=len(g)
    if labels is None:labels=(0,)*n
    if len(labels)!=n:raise ValueError('label count')
    groups=defaultdict(list)
    for i,c in enumerate(labels):groups[c].append(i)
    incoming=[sum(((g[j]>>i)&1)<<j for j in range(n)) for i in range(n)]
    def visit(parts):
        while True:
            masks=[sum(1<<i for i in cell) for cell in parts]
            new=[]
            for cell in parts:
                if len(cell)==1:new.append(cell);continue
                bins=defaultdict(list)
                for i in cell:
                    bins[tuple(((g[i]&m).bit_count(),(incoming[i]&m).bit_count()) for m in masks)].append(i)
                new.extend(bins[k] for k in sorted(bins))
            if len(new)==len(parts):break
            parts=new
        if len(parts)==n:
            order=[c[0] for c in parts]
            return tuple(sum(((g[i]>>j)&1)<<b for b,j in enumerate(order)) for i in order)
        j=next(j for j,c in enumerate(parts) if len(c)>1)
        cell=parts[j];choices=[];seen=[]
        for i in cell:
            # Only prune a transposition that is an actual automorphism.
            if any(not (((g[i]^g[v])|(incoming[i]^incoming[v])) & ~((1<<i)|(1<<v)))
                   and ((g[i]>>v)&1)==((g[v]>>i)&1) for v in seen):continue
            seen.append(i)
            choices.append(visit(parts[:j]+[[i],[v for v in cell if v!=i]]+parts[j+1:]))
        return min(choices)
    return tuple(sorted(labels)),visit([groups[k] for k in sorted(groups)])

def delete(g,i):
    low=(1<<i)-1
    return tuple((r&low)|((r>>(i+1))<<i) for j,r in enumerate(g) if j!=i)

def connected(g):
    if not g:return False
    seen=1
    while True:
        old=seen
        for i,r in enumerate(g):
            if seen>>i&1:seen|=r
            if seen&r:seen|=1<<i
        if seen==old:return seen==(1<<len(g))-1

def neighbourhood(g,labels):
    """Bucket keys for one relabelling or a connected one-node replacement."""
    for i in range(len(g)):
        h=delete(g,i)
        if connected(h):yield ('shift',key(h,labels[:i]+labels[i+1:]))
        marked=tuple((j==i,0 if j==i else c) for j,c in enumerate(labels))
        yield ('change',key(g,marked))

def classify(patterns,scores):
    """Strict maxima, exact ties and single stronger peak shoulders within one screen.
    Each bucket is a clique. Two best distinct rivals suffice for the shoulder rule.
    Inputs must be unique labelled graph classes at each size.
    """
    return indexed(((p,key(g,labels),neighbourhood(g,labels)) for p,(g,labels) in patterns.items() if scores[p]>0),scores)

def indexed(records,scores):
    buckets=defaultdict(list);membership={};seen=set()
    for p,k,links in records:
        if k in seen:raise ValueError('duplicate class within screen, resolve support first')
        seen.add(k)
        membership[p]=set(links)
        for b in membership[p]:
            top=buckets[b];top.append(p);top.sort(key=scores.get,reverse=True);del top[3:]
    peaks=set();candidate={};ties=set()
    for p,bs in membership.items():
        rivals={q for b in bs for q in buckets[b] if q!=p and scores[q]>=scores[p]}
        if not rivals:peaks.add(p)
        elif max(scores[q] for q in rivals)==scores[p]:ties.add(p)
        elif len(rivals)==1:candidate[p]=next(iter(rivals))
    return peaks,{p:q for p,q in candidate.items() if q in peaks},ties

def audit(d):
    if d['parameters']['motif']!=4095:raise ValueError('only clique roots supported')
    groups=defaultdict(list)
    for r in d['rows']:
        if not r['pass']:continue
        path=tuple(r['parent']+r['path']);g=decode(path)
        if len(g)!=r['k']:raise ValueError('path length')
        groups[key(g)[1]].append(dict(path=path,kind=r['kind'],observed=r['observed'],
            expected=r['expected'],p=r['p'],seed_key=key(g,(1,)*4+(0,)*len(path))[1]))
    out=[]
    for k,rs in sorted(groups.items(),key=lambda item:(len(item[0]),item[0])):
        out.append(dict(k=len(k),canonical_rows=k,paths=rs,
            anchored_classes=len({r['seed_key'] for r in rs}),
            same_count=len({r['observed'] for r in rs})==1))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('input');ap.add_argument('output')
    args=ap.parse_args()
    if args.input.endswith('.zip'):
        with zipfile.ZipFile(args.input) as z:d=json.loads(z.read('fly_owner12.json'))
    else:d=json.loads(Path(args.input).read_text())
    result=audit(d)
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print(Counter((r['k'],len(r['paths'])) for r in result))
    for r in result:
        if len(r['paths'])>1:print(r)
