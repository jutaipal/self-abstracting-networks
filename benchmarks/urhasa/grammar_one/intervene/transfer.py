"""Exact experiment design across empirical instrument responses, including abstention."""
from functools import lru_cache
import sys
import numpy as np
from sharing.plan import verify
from exceptions.design import read as earlier
from fit import save
from .discover import OUT,read,contrasts


def control(codes,roots):
    # A supplied archive case, filtered solely by visible inconsistency and
    # unique radius-two repair. No test target or state names are involved.
    for i,j in contrasts(codes):
        for x in roots:
            r=x^(1<<i)^(1<<j)
            match=[z for z in codes if (z^r).bit_count()<=2]
            if match==[x]:
                return x,r
    raise ValueError('no visible reference')


def predict(e,roots,y):
    shift=np.arange(20)
    index=2*(np.array(roots)[:,None]>>shift&1)+(y>>shift&1)
    return e[:,np.arange(20),index].transpose(1,0,2).reshape(len(roots),-1)


def build(effects,roots,ref):
    rows=[]
    for e in effects:
        target=predict(e,roots,roots[0])
        test=predict(e,[ref[0]],ref[1])
        # The decision is intrinsically ambiguous if a changed and a clean
        # origin in the SAME regime have identical target transcripts.
        indist=np.all(target[1:]==target[0],axis=1)
        labels=[2 if indist.any() else 0]+[2 if b else 1 for b in indist]
        rows.append((target,np.tile(test,(len(roots),1)),labels))
    return rows


def columns(rows,ref,words):
    target=np.vstack([z[0] for z in rows])
    label=tuple(v for z in rows for v in z[2])
    data=np.hstack([target,np.vstack([z[1] for z in rows])]) if ref else target
    # Drop constants, duplicate and inverted partitions, retaining the
    # shortest button program. Every candidate sensor was considered.
    bits=data^data[0]
    active=np.flatnonzero(bits.any(0)).tolist()
    unique={}
    for q in sorted(active,key=lambda q:(len(words[(q//20)%len(words)]),q)):
        unique.setdefault(bytes(bits[:,q]),q)
    indices=[unique[z] for z in sorted(unique)]
    matrix=tuple(tuple(map(int,row)) for row in bits[:,indices])
    return label,matrix,indices,data[0,indices].tolist()


def solver(binary):
    @lru_cache(None)
    def proof(label,matrix):
        if len(set(label))==1:
            return [[0],[0]]
        if len(set(zip(matrix,label)))>len(set(matrix)):
            return None
        assert 0<len(matrix[0])<=20
        return verify(binary,list(range(len(matrix[0]))),
                      [dict(row=row,label=v) for row,v in zip(matrix,label)])
    return proof


def decision(matrix,label,mass,depth):
    a=np.array(matrix)
    @lru_cache(None)
    def dp(live,d):
        if len({label[j] for j in live})==1:
            return 0.,label[live[0]]
        if d<=0:
            return None
        group=sum(mass[j] for j in live)
        best=None
        for q in range(a.shape[1]):
            left=tuple(i for i in live if not a[i,q])
            if not left or len(left)==len(live):
                continue
            u=dp(left,d-1)
            if u is None:
                continue
            v=dp(tuple(i for i in live if a[i,q]),d-1)
            if v is None:
                continue
            cost=group+u[0]+v[0]
            if best is None or cost<best[0]-1.e-12:
                best=cost,[q,u[1],v[1]]
        return best
    live=tuple(range(len(label)))
    assert depth==0 or dp(live,depth-1) is None
    value,tree=dp(live,depth)
    dp.cache_clear()
    return tree


def run(binary):
    codes=earlier('model')['tables']
    weights=dict(zip(codes,earlier('deletions')['weights'],strict=True))
    programs=read('programs')
    search=read('search')['devices']
    solve=solver(binary)
    out={}
    cache={}
    with np.load(OUT/'effects.npz') as data:
        for seed,p in programs.items():
            # The device library consists of response functions estimated
            # solely on the original calibration examples.
            fold=seed+'_0_0'
            ref=control(codes,search[fold]['roots'])
            rec=dict(ref=ref,devices={})
            for y in codes:
                roots=[y]+[z for z in codes if (z^y).bit_count()==2]
                f=int(y in search[fold]['roots'])
                archive=[data[k] for k in sorted(data) if k.startswith(seed+'_') and k.endswith('_'+str(f))]
                rows=build(archive,roots,ref)
                assert len(rows)==3
                plans={}
                for n in [2,3]:
                    for allow in [0,1]:
                        label,matrix,indices,flips=columns(rows[:n],allow,p['words'])
                        proof=solve(label,matrix)
                        key=str(n)+str(allow)
                        if proof is None:
                            plans[key]=None
                            continue
                        record=dict(indices=indices,flips=flips,adaptive=proof[0][0],fixed=proof[1][0],
                                    witness=proof[1][1] if proof[1][0] else 0)
                        for arm in ('off','on'):
                            mass=tuple([weights[x] if arm=='on' else 1. for x in roots]*n)
                            signature=(matrix,label,mass)
                            if signature not in cache:
                                cache[signature]=decision(matrix,label,mass,proof[0][0])
                            record[arm]=cache[signature]
                        plans[key]=record
                rec['devices'][y]=plans
            out[seed]=rec
            print(seed,'visible reference',ref,'proofs',solve.cache_info().currsize,flush=True)
    save(OUT/'transfer.json',out)


if __name__=='__main__':
    run(sys.argv[1])
