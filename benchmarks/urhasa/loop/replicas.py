"""Independent-replica gate. Extra training cost, unchanged deployed graph."""
import itertools
import json
from time import perf_counter

import numpy as np
import torch

from terrain import splits,signal,fingerprint,key
from loop import Graph,gradient,STEPS,fit,feature
from fit import OUT
from evaluate import metrics,exact

SEEDS2 = tuple(range(73201,73209))
MEMBERS = 8
ARMS2 = ('ordinary','unfiltered','sphere','oval')


def bank(train,seed):
    xs,ys = train['warm']
    models,batches = [],[]
    for i in range(MEMBERS):
        torch.manual_seed(seed*100+i)
        models.append(Graph(xs.shape[1]))
        batches.append([(xs[i::MEMBERS],ys[i::MEMBERS])])
    result = []
    for t in range(2):
        x,y = train[f'e{t}']
        residuals = np.empty_like(y)
        for i,model in enumerate(models):
            gradient(model,batches[i],STEPS[t],[])
            residuals[i::MEMBERS] = y[i::MEMBERS]-model.compute(x[i::MEMBERS])
            for part in ('d','e','v'):
                u,z = train[part+str(t)]
                batches[i].append((u[i::MEMBERS],z[i::MEMBERS]))
        result.append(residuals)
    return result


def screen(errors):
    def apply(net,batch,proposals,arm,seed):
        if not proposals:
            return [],{}
        x,y = batch
        design = np.column_stack([*[feature(x,k)*np.sign(a) for k,a in proposals],x])
        by_model = (design*errors[:,None]).reshape(-1,MEMBERS,design.shape[1]).mean(0)
        mean = by_model.mean(0)
        centered = by_model-mean
        cov = centered.T@centered/(MEMBERS*(MEMBERS-1))
        isotropic = np.eye(len(mean))*max(np.trace(cov)/len(mean),1.e-12)
        v = isotropic if arm=='sphere' else .8*cov+.2*isotropic
        prec = np.linalg.inv(v)
        weights = (prec/np.sqrt(np.diag(prec)))[:,:len(proposals)]
        score = mean@weights
        flips = np.array(list(itertools.product((-1,1),repeat=MEMBERS)))
        simulated = flips@centered@weights/MEMBERS
        cutoff = float(np.quantile(np.max(abs(simulated),axis=1),.95,method='higher'))
        selected = [int(j) for j in np.argsort(-score) if score[j]>cutoff]
        return selected,dict(scores=score.tolist(),threshold=cutoff,projections=by_model.tolist())
    return apply


def run(s,w):
    data = splits(s,w)
    start = perf_counter()
    residuals = bank(data,s)
    info = dict(seed=s,world=w,seconds_bank=perf_counter()-start,hashes=fingerprint(data),arms={})
    arrays = dict(e0=residuals[0],e1=residuals[1])
    ready = {}
    for a in ARMS2:
        start = perf_counter()
        screens = [screen(v) for v in residuals] if a in ('sphere','oval') else None
        net,h = fit(data,a,s,screeners=screens)
        info['arms'][a] = dict(seconds=perf_counter()-start,
            decisions=[r['revision'] for r in h[1:]],edits=len(h[-1]['memory']))
        ready[a] = net
        for k,v in net.state_dict().items():
            arrays[a+'_'+k] = v.numpy()
    held = splits(s,w,True)
    for a,net in ready.items():
        u,v = held['calibration']
        for panel in ('iid','shift'):
            x,y = held[panel]
            pred = net.compute(x)
            arrays[a+'_'+panel] = pred
            info['arms'][a][panel] = metrics(x,y,signal(x,s,w),pred,v-net.compute(u),x[:,key(s)[10]]>0)
    np.savez_compressed(OUT/f'replica_{w}_{s}.npz',**arrays)
    return info


if __name__=='__main__':
    report = {}
    for w in ('masked','shuffle'):
        rows = [run(s,w) for s in SEEDS2]
        report[w] = rows
        for arm in ARMS2:
            diff = [v['arms']['ordinary']['shift']['rmse']-v['arms'][arm]['shift']['rmse'] for v in rows]
            print(w,arm,np.mean([v['arms'][arm]['shift']['rmse'] for v in rows]),
                  [v['arms'][arm]['edits'] for v in rows],exact(diff))
        (OUT/'replica.json').write_text(json.dumps(report,allow_nan=False,indent=1)+'\n')
