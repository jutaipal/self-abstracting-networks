"""Replicated conditional product-excess contrast, before motif weighting."""
from collections import Counter
from itertools import combinations, product
from math import erfc, sqrt
import numpy as np
BASE='ACGT'
COMP=str.maketrans(BASE,'TGCA')
def rc(s): return s.translate(COMP)[::-1]
def canon(s): return min(s,rc(s))
def _counts(seqs,k,non_acgt='split'):
    out=[]
    for s in seqs:
        s=s.upper()
        if non_acgt=='skip' and any(b not in BASE for b in s): continue
        c=Counter(canon(w) for w in (s[i:i+k] for i in range(len(s)-k+1)) if all(b in BASE for b in w))
        if c: out.append((c,2*sum(c.values())))
    return out
def _rate_cov(rows,words):
    if len(rows)<2: return np.full(4,np.nan),np.full((4,4),np.nan)
    keys=[canon(w) for w in words]; mult=np.array([2 if w==rc(w) else 1 for w in words])
    x=np.array([[c.get(w,0) for w in keys] for c,l in rows],float)*mult
    L=np.array([l for c,l in rows],float); total=L.sum(); rate=x.sum(axis=0)/total
    u=x-L[:,None]*rate
    return rate,(u.T@u)*(len(rows)/(len(rows)-1))/total**2
def contrast(e,cov):
    if not np.all(np.isfinite(e)) or not np.all(np.isfinite(cov)): return -np.inf,-np.inf
    if np.any(e<=0) or e[0]<=4*sqrt(max(cov[0,0],0)): return -np.inf,-np.inf
    a,b,c,d=e; grad=np.array([b*c/a**2,-c/a,-b/a,1.]); var=float(grad@cov@grad)
    if var<=0:return -np.inf,-np.inf
    return (d-b*c/a)/sqrt(var),d/max(sqrt(max(cov[3,3],0)),1e-30)
def _test(rows,words):
    a,ca=_rate_cov(rows[0],words);b,cb=_rate_cov(rows[1],words)
    return contrast(a-b,ca+cb)
def propose_shoulders(table,parents,discovery,confirmation,*,z_discovery=3.,z_confirmation=2.,alpha=.05,max_proposals=50,max_parents=60,min_count=10,non_acgt='split'):
    """Current find_seeds(all_kmers=True) table; keep existing peaks unchanged.
    Independent read-level confirmation; asymptotic conditional-null p-values."""
    words=table['kmer']; excess=np.asarray(table['excess'],float);counts=np.asarray(table['signal'],float);bg=np.asarray(table['background'],float);maxima=np.asarray(table['localmax'],bool)
    lookup={}
    for i,w in enumerate(words):
        if all(b in BASE for b in w):
            key=canon(w)
            if key not in lookup or maxima[i]:lookup[key]=i
    best={};seen=set()
    for i in parents[:max_parents]:
        p=words[i]
        if any(b not in BASE for b in p) or canon(p) in seen:continue
        seen.add(canon(p))
        for j,k in combinations(range(len(p)),2):
            if k-j<2:continue
            for a,b in product(BASE,repeat=2):
                if a==p[j] or b==p[k]:continue
                u=p[:j]+a+p[j+1:];v=p[:k]+b+p[k+1:];q=u[:k]+b+u[k+1:]
                rect=[p,u,v,q];keys=[canon(w) for w in rect]
                if len(set(keys))!=4 or any(w not in lookup for w in keys):continue
                ids=[lookup[w] for w in keys];qi=ids[3]
                if maxima[qi] or counts[qi]<min_count:continue
                e=excess[ids]
                if np.any(e<=0) or e[0]<e[3]:continue
                scale=np.divide(counts[ids]-e,bg[ids],out=np.zeros(4),where=bg[ids]>0)
                z,ze=contrast(e,np.diag(counts[ids]+scale**2*bg[ids]))
                if z<1 or ze<1:continue
                if keys[3] not in best or z>best[keys[3]][0]:best[keys[3]]=(z,qi,rect)
    proposals=sorted(best.values(),key=lambda r:-r[0])[:max_proposals*4];caches={};nominated=[]
    for _,qi,rect in proposals:
        k=len(rect[0])
        if k not in caches:caches[k]=[tuple(_counts(s,k,non_acgt) for s in part) for part in (discovery,confirmation)]
        za,ea=_test(caches[k][0],rect)
        if za>=z_discovery and ea>=z_discovery:nominated.append((qi,rect,za,ea))
    tested=[]
    for qi,rect,za,ea in nominated:
        zb,eb=_test(caches[len(rect[0])][1],rect)
        pval=.5*erfc(zb/sqrt(2)) if np.isfinite(zb) else 1.
        tested.append(dict(index=qi,kmer=words[qi],parent=rect[0],rectangle=rect,discovery_z=float(za),confirmation_z=float(zb),discovery_excess_z=float(ea),confirmation_excess_z=float(eb),p=pval))
    accepted=[];m=len(tested)
    for i,t in enumerate(sorted(tested,key=lambda r:r['p'])):
        if t['p']>alpha/(m-i):break
        if t['confirmation_z']>=z_confirmation and t['confirmation_excess_z']>=z_confirmation:accepted.append(t)
    accepted=accepted[:max_proposals]
    return [t['index'] for t in accepted],accepted
