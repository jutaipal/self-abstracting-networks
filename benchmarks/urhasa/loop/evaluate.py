"""Read-only scorer for frozen weights, including exact multilinear expansion."""
import json
import itertools
import numpy as np

from terrain import D,SEEDS,WORLDS,signal,key,truth,splits,fingerprint
from fit import TEST_ARMS,name,load,OUT

# Boolean inputs obey x_i^2 = 1. Odd multiplicities determine a monomial.
axes = np.indices((D+1,)*3).reshape(3,-1)
ids = np.bitwise_xor.reduce(np.where(axes==D,0,1<<axes),axis=0)
codes,idx = np.unique(ids,return_inverse=True)
terms = [tuple(j for j in range(D) if i&(1<<j)) for i in codes]


def expand(m):
    a,b,c = m.proj.detach().numpy().transpose(1,0,2)
    coefs = np.einsum('ki,kj,kl,k->ijl',a,b,c,m.mix.detach().numpy())
    out = np.bincount(idx,weights=coefs.ravel(),minlength=len(codes))
    skip = m.skip.detach().numpy()
    out[np.searchsorted(codes,1<<np.arange(D))] += skip[:-1]
    out[0] += skip[-1]
    return out


def mechanism(m,seed):
    coefs = expand(m)
    expected = dict(zip(truth(seed),(1.90,1.55,1.25,-.95)))
    found = {terms[j] for j in np.argsort(-abs(coefs)) if len(terms[j])>1 and abs(coefs[j])>.40}
    true = set(expected)
    order = [terms[j] for j in np.argsort(-abs(coefs)) if len(terms[j])>1]
    return dict(terms=sorted(found),recall=len(true&found)/4,
                precision=len(true&found)/max(len(found),1),
                top4=len(true&set(order[:4]))/4,fp=len(found-true),
                nested=sum(k in found for k in list(expected)[2:])/2,
                coefficients=[float(coefs[terms.index(t)]) for t in expected],
                nested_rmse=float(np.mean([(coefs[terms.index(t)]-expected[t])**2
                                             for t in list(expected)[2:]])**.5))


def rmse(x):
    return float(np.mean(x*x)**.5)


def metrics(x,y,mu,hat,cal,rare):
    err = abs(hat-mu)
    se = max(1.e-8,rmse(cal))
    width = np.quantile(abs(cal),.9,method='higher')
    big = err>2.
    return dict(rmse=rmse(err),mae=err.mean(),observed=rmse(y-hat),
        q99=np.quantile(err,.99),catastrophic=big.mean(),resistance=1-big.mean(),
        severity=float(err[big].mean()) if big.any() else None,
        rare=rmse(err[rare]),common=rmse(err[~rare]),
        worst_resistance=1-max(big[rare].mean(),big[~rare].mean()),
        slope=float((hat-hat.mean())@mu/(len(mu)*np.var(mu))) if np.var(mu)>0 else None,
        sign_miss=float(np.mean(np.sign(hat)!=np.sign(mu))) if np.var(mu)>0 else None,
        nll=.5*np.log(2*np.pi*se**2)+.5*np.mean((y-hat)**2)/se**2,
        width90=2*width,coverage90=(abs(y-hat)<=width).mean(),
        rare_coverage=(abs(y[rare]-hat[rare])<=width).mean())


def exact(d):
    return sum(abs(np.dot(z,d))>=abs(sum(d))-1.e-10 for z in
               itertools.product((-1,1),repeat=len(d)))/2**len(d)


def evaluate():
    report = {}
    for w in WORLDS:
        entries = {a:[] for a in TEST_ARMS[w]}
        arrays = {}
        for seed in SEEDS:
            data = splits(seed,w,True)
            hashes = json.loads(name(w,seed).with_suffix('.json').read_text())['hashes']
            assert all(fingerprint(data)[k]==v for k,v in hashes.items())
            for arm in TEST_ARMS[w]:
                m,fit = load(w,seed,arm)
                hx = fit['history']
                mem = hx[-1]['memory']
                score = dict(seed=seed,seconds=fit['seconds'],edits=len(mem),
                    accepted_rounds=sum(int(r['revision'].get('accepted',False)) for r in hx),
                    lost=0 if w!='masked' else len(set(map(tuple,mem.values()))-set(truth(seed))))
                if w=='masked':
                    score['mechanism']=mechanism(m,seed)
                xc,yc = data['calibration']
                cal = yc-m.compute(xc)
                for which in ('iid','shift'):
                    x,y = data[which]
                    expected = signal(x,seed,w)
                    hat = m.compute(x)
                    arrays[f'{seed}_{which}_{arm}'] = hat
                    score[which]=metrics(x,y,expected,hat,cal,x[:,key(seed)[10]]>0)
                entries[arm].append(score)
        np.savez_compressed(OUT/f'{w}_pred.npz',**arrays)
        report[w] = entries
    return report


def summarize(report):
    results = {}
    for world,aa in report.items():
        results[world] = {}
        for arm,records in aa.items():
            avg = {}
            for k in ('seconds','edits','accepted_rounds'):
                avg[k] = np.mean([v[k] for v in records])
            for part in ('iid','shift','mechanism'):
                if part not in records[0]:
                    continue
                avg[part] = {}
                for k in records[0][part]:
                    if k=='terms':
                        continue
                    vals=[v[part][k] for v in records if v[part][k] is not None]
                    avg[part][k]=np.mean(vals,axis=0).tolist() if vals else None
            effects=[a['shift']['rmse']-b['shift']['rmse'] for a,b in zip(aa['ordinary'],records)]
            avg.update(effects=effects,p=exact(effects),wins=sum(v>1.e-10 for v in effects))
            results[world][arm] = avg
    return results


if __name__=='__main__':
    runs = evaluate()
    summary = summarize(runs)
    for k,v in [('scores',runs),('summary',summary)]:
        (OUT/(k+'.json')).write_text(json.dumps(v,indent=1,allow_nan=False)+'\n')
    for w,a in summary.items():
        for label,r in a.items():
            print(w,label,*[round(v,4) for v in (r['iid']['rmse'],r['shift']['rmse'],
                r['shift']['rare'],r['edits'],r['wins'],r['p'],r['seconds'])])
