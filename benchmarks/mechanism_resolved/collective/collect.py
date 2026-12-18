"""Paired additive MR004 pilot. Usage: python collect.py SEED"""
import ctypes as ct
import time
import csv
import os
from pathlib import Path
import sys
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
import numpy as np
from scipy.special import expit
from sklearn.linear_model import Ridge

from numpy_reference import (M, V, K, POW, canon, construct, design, feats, gen,
                             grow, matrix, pairs_test, truth)

lib = ct.CDLL(str(Path(__file__).with_name('search.so').resolve()))
lib.best.argtypes = [ct.c_void_p]*3 + [ct.c_int]*2 + [ct.c_void_p]
if lib.init() != 10616832:
    raise RuntimeError('Unexpected candidate count')

def union_features(X, groups):
    # The pinned routine is expensive for thousands of random column slices.
    H = np.zeros((X.shape[0], len(groups)), np.float32)
    for i, group in enumerate(groups):
        for k in group:
            H[X.indices[X.indptr[k]:X.indptr[k+1]], i] = 1
    return H

def collective(X, y, c, gated):
    parts = [X[c==j] for j in (0,1)]
    S = np.zeros((V, 4), np.float64)
    for j, block in enumerate(parts):
        S[:,2*j+1] = np.asarray(block.sum(0)).ravel()
    blocked = np.zeros(V, np.uint8)
    result = np.empty((2048,4), np.int32)
    bank = []
    residual = y.copy()
    for step in range(8):
        for j, block in enumerate(parts):
            z = residual[c==j]
            S[:,2*j] = block.T @ (z-z.mean())
        individual = (S[:,::2]**2/(S[:,1::2]+1)).sum(axis=1)
        individual[(S[:,1::2].sum(axis=1)<3) | (blocked>0)] = -1
        seeds = np.zeros(V, np.uint8)
        seeds[np.argpartition(individual,-64)[-64:]] = 1
        n = lib.best(S.ctypes.data, blocked.ctypes.data, seeds.ctypes.data,
                     gated, len(result), result.ctypes.data)
        groups = list(dict.fromkeys(tuple(sorted(set(row))) for row in result[:n]))
        H = union_features(X, groups)
        strength = np.zeros(len(groups))
        for j in (0,1):
            z = residual[c==j]
            h = H[c==j]
            strength += (h.T @ (z-z.mean()))**2/(h.sum(0)+1)
        for i in np.argsort(-strength, kind='stable'):
            g = groups[i]
            if blocked[list(g)].any() or H[:,i].sum()<3:
                continue
            bank.append(g)
            blocked[list(g)] = 1
            if len(bank)==12*(step+1):
                break
        assert len(bank)==12*(step+1)
        A = design(union_features(X, bank),c)
        residual = y - Ridge(alpha=5).fit(A,y).predict(A)
    return bank

def run(seed):
    r, pwm, p, beta, gate, pairs, gamma = construct(seed)
    gamma[:] = 0
    lo = np.log2(np.maximum(pwm, 1e-5) / .25)
    f = (lo - lo.max(1, keepdims=True)).astype('f')
    x, c = gen(r, 9500, pwm, p, pairs)
    w = np.arange(V)
    digits = (w[:, None] // POW) % 4
    rev = (3 - digits[:, ::-1]) @ POW
    scores = np.zeros((V, M), dtype='f')
    for j in range(K):
        scores += f[:, digits[:, j], j].T
    scores = np.maximum(scores, scores[rev])

    def affinity(x):
        keys = np.lib.stride_tricks.sliding_window_view(x, K, axis=1) @ POW
        peak = np.concatenate([scores[z].max(1) for z in np.array_split(keys, 40)])
        return expit(3 * (peak + 1.5))

    a = affinity(x)
    t = truth(a, c, beta, gate, pairs, gamma)
    y = t + r.normal(0, 2, len(x))
    ab, c1, _ = pairs_test(r, pwm, p, pairs)
    a0, a1 = map(affinity, ab[:2])
    td = truth(a1, c1, beta, gate, pairs, gamma) - truth(a0, c1, beta, gate, pairs, gamma)
    X = matrix(np.vstack([x, ab[0], ab[1]])).tocsc()
    D = X[:4500].tocsc()
    families = [set(np.flatnonzero((w<rev) & (col > -1.5))) for col in scores.T]
    with open(f'pilot_{seed}.tsv','w',newline='') as file:
        out = csv.writer(file, delimiter='\t', lineterminator='\n')
        out.writerow('seed method alpha total recovered rare rare_rec rare_skill excess null_mse rare_hit rare_full contrast_mse null_large seconds'.split())
        for name in ('original','top64','collective'):
            start=time.perf_counter()
            bank = (grow(D,y[:4500],c[:4500],'supported') if name=='original'
                    else collective(D,y[:4500],c[:4500],int(name=='top64')))
            elapsed=time.perf_counter()-start
            members=set().union(*bank)
            tail=[g for i,g in enumerate(families) if i>=72 and beta[i]]
            hit=sum(bool(g&members) for g in tail)
            full=sum(any(g<=set(b) for b in bank) for g in tail)
            H=union_features(X,bank)
            assert np.array_equal(H[:100],feats(X[:100],bank))
            A=design(H,np.r_[c,c1,c1])
            models=[Ridge(alpha=l).fit(A[:6000],y[:6000]) for l in (1,5,20,80)]
            m=min(models,key=lambda z:np.mean((z.predict(A[6000:7500])-y[6000:7500])**2))
            pred=m.predict(A)
            delta=pred[9500+len(c1):]-pred[9500:9500+len(c1)]
            rows, null, large=[],[],[]
            for j in range(M):
                for k in (0,1):
                    ix=(np.arange(len(td))//32==j)&(c1==k)
                    u,v=td[ix],delta[ix]
                    if not beta[j]:
                        null.append(np.mean((u-v)**2))
                        large.append(abs((u-v).mean())>1)
                    if beta[j] and gate[j] in (0,k+1):
                        ratio=v.mean()/u.mean() if abs(u.mean())>1e-8 else np.nan
                        rows.append([j,.5<=ratio<=1.5,1-np.mean((u-v)**2)/max(np.mean(u*u),1e-6)])
            rows=np.array(rows)
            rare=rows[rows[:,0]>=72]
            errors=[]
            for k in (0,1):
                cc=np.full(2000,k)
                errors.append(m.predict(design(H[7500:9500],cc))-truth(a[7500:],cc,beta,gate,pairs,gamma))
            row=[seed,name,m.alpha,len(rows),int(rows[:,1].sum()),len(rare),int(rare[:,1].sum()),
                 rare[:,2].mean(),np.mean((pred[7500:9500]-t[7500:])**2),np.mean(null),hit,full,
                 np.mean((errors[1]-errors[0])**2),sum(large),round(elapsed,3)]
            out.writerow(row)
            file.flush()
            print(*row,flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]))
