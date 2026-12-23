"""Experimental parallel-slope screen, using exchangeable cached null rows.
No feature subtraction; four-point contrasts of conditional excess counts.
"""
import ast
import csv
from pathlib import Path
import numpy as np
import owner_search as search
import overnight_counts as oc

def square(k,i,j,n,norm):
    def flip(bits):
        q=list(k)
        for p,b in bits:q[p]^=1<<b
        if not all(q):return None
        return norm(tuple(q))
    return (k,flip([i]),flip([j]),flip([i,j]))

def slopes(observed,paths,n,norm,draws,limit=128):
    # Pooled selection is invariant under permutation of observed/null labels.
    from collections import Counter
    totals=Counter(observed)
    for start,path in paths:
        for _,x,y,v in oc.read(path):
            totals[(int(x),int(y)) if y else (int(x),)]+=int(v)
    candidates=sorted(totals,key=lambda k:(-totals[k],k))[:limit]
    contrasts=[]
    for k in candidates:
        bits=[(p,b) for p in range(len(k)) for b in range(2*(n+p))]
        for ii,i in enumerate(bits):
            for j in bits[ii+1:]:
                q=square(k,i,j,n,norm)
                if None not in q and len(set(q))==4:
                    contrasts.append(q)
    if not contrasts:return []
    keys=sorted(set(k for q in contrasts for k in q))
    idx={k:i for i,k in enumerate(keys)}
    H=np.zeros((draws+1,len(keys)),dtype=np.float64)
    for k,v in observed.items():
        if k in idx:H[0,idx[k]]=v
    for start,path in paths:
        for i,x,y,v in oc.read(path):
            k=(int(x),int(y)) if y else (int(x),)
            if k in idx:H[start+1+int(i),idx[k]]=v
    H-=H.mean(axis=0)
    maxima=np.zeros(draws+1)
    best={}
    for q in contrasts:
        a,b,c,d=(H[:,idx[k]] for k in q)
        # Positive contrast means decline from b to a is less than d to c.
        t=a-b-c+d
        # Require positive excess and an uphill neighbour: a shoulder, not noise.
        t=np.where((a>0)&((b>a)|(c>a)),t,0.)
        np.maximum(maxima,t,out=maxima)
        if t[0]>0 and (q[0] not in best or t[0]>best[q[0]][0]):
            best[q[0]]=(float(t[0]),q)
    return [(k,z,q,float(np.mean(maxima>=z))) for k,(z,q) in best.items()]

def screen(job,rng,args,obs,n,norm,observed_counts=None):
    # Reuse original screen and its cache; locate folder by identical hash.
    import hashlib
    hub,mask,steps,_,emb,_,_,width=job[:8]
    d=hashlib.sha256()
    for x in (hub,mask,np.asarray(emb,dtype=np.int64)):
        d.update(str(x.shape).encode());d.update(x.tobytes())
    d.update(str((steps,width,args.draws,rng.bit_generator.state)).encode())
    folder=Path(args.checkpoint)/d.hexdigest()[:24]
    rows=oc.screen(job,rng,args,obs,n,norm,observed_counts)
    for r,_ in rows:r['p']=min(1.,2*r['p'])
    paths=[(i,folder/f'{i}.npz') for i in range(0,args.draws,32)]
    extra=slopes(observed_counts,paths,n,norm,args.draws)
    existing={tuple(r['path']):r for r,_ in rows}
    with (folder/'slope_scores.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['path','contrast','square','adjusted_p'])
        for k,z,q,p in extra:
            p=min(1.,2*p);w.writerow([k,z,q,p])
            if k in existing and existing[k]['p']<=p:continue
            if k in existing:
                existing[k].update(p=p,slope=z,square=q)
                continue
            v=observed_counts.get(k,0)
            if not v:continue
            # Recover the exact conditional mean from original score table.
            with (folder/'scores.tsv').open() as g:
                record=next(r for r in csv.DictReader(g,delimiter='\t') if ast.literal_eval(r['path'])==k)
            mu=float(record['expected'])
            rows.append((dict(path=k,kind='shoulder',shoulder_of=None,observed=v,
                expected=mu,excess=v-mu,p=p,slope=z,square=q,cache=folder.name),None))
    return rows

if __name__=='__main__':
    search.screen=screen
    search.main()
