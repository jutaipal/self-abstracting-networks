"""Only one number in total. The identity of the executed program is hidden."""
import numpy as np
from san.hasa.red_plenty import apply_kantorovich_continuous_mixer
from benchmarks.urhasa.compose_one.compare import average
from .design import separate


def normalise(a):
    return a/a.sum(axis=1,keepdims=True)


def credit(p,i):
    tied = abs(p-p.max(axis=0))<1.e-12
    return tied[i]/tied.sum(axis=0)


def score(y,priors,targets,mix):
    # Equal regime probability. Joint prior over (regime, unknown function).
    # Condition on one numeric output, then mix posterior distributions.
    flat = normalise(priors>0)*.5
    pop = normalise(priors)*.5
    g = np.unique(y,return_inverse=True)[1].ravel()
    def total(p):
        return np.stack([np.bincount(g,weights=row) for row in p])
    def posterior(p):
        d = total(p).sum(axis=0)[g]
        return p/np.where(d==0,1,d)
    a,b = posterior(flat),posterior(pop)
    on = apply_kantorovich_continuous_mixer(mix,a,b).reshape(a.shape)
    out = {}
    for mode,p in [('off',a),('on',on)]:
        probs = total(p)
        best = np.zeros(probs.shape[1])
        np.maximum.at(best,g,p.max(axis=0))
        top = (p>0)&(abs(p-best[g])<1.e-12)
        ties = np.bincount(g,weights=top.sum(axis=0))
        count = np.bincount(g,weights=(p>0).sum(axis=0))
        records = []
        for i,ids in enumerate(targets):
            h = g[ids]
            joint = top[i,ids]/np.maximum(1,ties[h])
            sure = (probs[:,h]>0).sum(axis=0)==1
            records.append(dict(regime=float(credit(probs[:,h],i).mean()),
                regime_unique=float((sure&(probs[i,h]>0)).mean()),
                regime_wrong_unique=float((sure&(probs[i,h]==0)).mean()),
                joint=float(joint.mean()),unique=float(((count[h]==1)&(p[i,ids]>0)).mean()),
                unsupported=float((count[h]==0).mean()),
                bits=float(-np.log2(np.maximum(p[i,ids],1.e-12)).mean())))
        out[mode]=average(records)
    return out


def single(cat,priors,pools,targets,mix):
    larger,smaller=targets
    assert set(smaller)<=set(larger)
    # Total variation between two uniform nested populations of functions.
    ceiling = 1-.5*len(smaller)/len(larger)
    support = np.flatnonzero(np.any(priors>0,axis=0))
    records,rows = [],[]
    for pool in pools:
        point = separate(cat.predict(pool,support),(priors[:,support]>0).astype(float))
        rows.append(point)
        y = cat.predict(pool[point:point+1])[0]
        res = score(y,priors,targets,mix)
        assert all(v['regime']<=ceiling+1.e-10 for v in res.values())
        records.append(res)
    return dict(ceiling=ceiling,counts=list(map(len,targets)),selected=rows,scores=records,mean=average(records))
