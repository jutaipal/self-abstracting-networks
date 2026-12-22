"""Checkpoint one parent in small, deterministic batches. Sparse maxima retain singletons."""
from collections import Counter
from excess_score import excess_numerator
from pathlib import Path
import csv,hashlib,os
import numpy as np

def save(path,rows):
    # Flat records: draw number within batch, first signature, optional second, count.
    block=np.array([(i,k[0],k[1] if len(k)==2 else 0,v)
                    for i,row in enumerate(rows) for k,v in row.items()],dtype=np.int64).reshape(-1,4)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,records=block)
    os.replace(tmp,path)
    return block

def read(path):
    with np.load(path,allow_pickle=False) as f:return f['records']

def shoulders(scores,peaks,n,norm):
    """A strict local maximum after ignoring one stronger adjacent peak."""
    import local_extension as le
    adjacent={k:set() for k,z in scores.items() if z>0}
    for k in adjacent:
        for q in le.neighbours(k,n,norm):
            if q in adjacent and q!=k:
                adjacent[k].add(q)
                adjacent[q].add(k)
    result={}
    for k,near in adjacent.items():
        above=[q for q in near if scores[q]>=scores[k]]
        if len(above)==1 and above[0] in peaks and scores[above[0]]>scores[k]:
            result[k]=above[0]
    return result

def screen(job,rng,args,obs,n,norm,observed_counts=None):
    import local_extension as le
    hub,mask,steps,_,emb,_,_,width=job[:8]
    d=hashlib.sha256()
    for x in (hub,mask,np.asarray(emb,dtype=np.int64)):
        d.update(str(x.shape).encode())
        d.update(x.tobytes())
    d.update(str((steps,width,args.draws,rng.bit_generator.state)).encode())
    folder=Path(args.checkpoint)/d.hexdigest()[:24]
    folder.mkdir(parents=True,exist_ok=True)
    print('parent',n,'ordered embeddings',len(emb),'cache',folder,flush=True)
    observed=le.counts(obs) if observed_counts is None else observed_counts
    totals=Counter(observed)
    paths=[]
    for start in range(0,args.draws,32):
        size=min(32,args.draws-start)
        path=folder/f'{start}.npz'
        paths.append((start,path))
        if path.exists():
            # Advance the exact generator state, including rejection sampling.
            m=int(hub.sum())
            for _ in range(size):rng.integers(m,size=(steps,2))
            block=read(path)
        else:
            block=save(path,le.simulate(job,rng,size,args.workers))
        for _,x,y,v in block.tolist():
            totals[(x,y) if y else (x,)]+=v
        print('draws',start+size,'/',args.draws,flush=True)
    if not totals:return []
    draws=args.draws
    group={k:sum(t>=(draws+1)*cut for cut in (1,4,16,64)) for k,t in totals.items()}
    strata=len(set(group.values()))
    # Only observed positive excess can be a peak. Missing counts have
    # nonpositive excess and cannot beat any positive threshold.
    maxima=np.zeros((5,draws+1),np.int64)
    scores={k:excess_numerator(v,totals[k]-v,draws) for k,v in observed.items()}
    for k,z in scores.items():maxima[group[k],0]=max(maxima[group[k],0],z)
    for start,path in paths:
        for i,x,y,v in read(path).tolist():
            k=(x,y) if y else (x,)
            j=start+1+i
            g=group[k]
            maxima[g,j]=max(maxima[g,j],v*(draws+1)-totals[k])
    peaks=set(le.local_peaks(scores,n,norm))
    shoulder=shoulders(scores,peaks,n,norm)
    rows=[]
    tmp=folder/'scores.tmp'
    with tmp.open('w') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow(['path','count','expected','excess','stratum','peak','shoulder_of','adjusted_p_positive','excess_numerator','draws'])
        for k in sorted(scores,key=lambda k:(-scores[k],k)):
            z=scores[k]
            p=min(1.,strata*float(np.mean(maxima[group[k]]>=z))) if z>0 else 1.
            mu=(totals[k]-observed[k])/draws
            w.writerow([k,observed[k],mu,z/draws,group[k],int(k in peaks),shoulder.get(k),p,z,draws])
            if k in peaks or k in shoulder:
                rows.append((dict(path=k,kind='peak' if k in peaks else 'shoulder',shoulder_of=shoulder.get(k),observed=observed[k],expected=mu,excess=z/draws,
                                  p=p,tests=len(totals),strata=strata,cache=folder.name),obs[k] if obs is not None else None))
    os.replace(tmp,folder/'scores.tsv')
    return rows
