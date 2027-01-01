"""Independent short-task calibration. No access to any deeper target."""
import hashlib,json
import numpy as np
from san.hasa.red_plenty import fit_kantorovich_continuous_mixer
from fit import OUT,save
from data import CAL,pools
from induce import infer,parse
from search import Catalogue,Response,choose

MODES = ('random','active','bit')


def digest():
    return hashlib.sha256((OUT/'fit.json').read_bytes()+(OUT/'train.npz').read_bytes()).hexdigest()


def mix(grams):
    rows = []
    for g in grams:
        v,U = np.linalg.eigh(g)
        assert min(v)>-1.e-10
        r = np.sqrt(2*np.maximum(v,0))[:,None]*U.T
        np.testing.assert_allclose(r.T@r/2,g,atol=1.e-12)
        rows.extend(r)
    p,q = np.asarray(rows).T
    mx = fit_kantorovich_continuous_mixer(p,q,np.zeros_like(p),groups=np.repeat(CAL,2))
    grid = np.arange(41)/40
    vec = np.stack([1-grid,grid],axis=1)
    risks = np.einsum('ij,bjk,ik->bi',vec,grams,vec)
    obj = .65*risks.mean(0)+.35*risks.max(0)
    assert np.isclose(mx.alpha_star,grid[np.argmin(obj)])
    return dict(mix=mx.to_dict(),objective=obj.tolist(),grams=np.array(grams).tolist())


def run():
    memory = json.loads((OUT/'fit.json').read_text())
    trace,blocks = {},{m:[] for m in MODES}
    with np.load(OUT/'train.npz',allow_pickle=False) as raw:
        for s in CAL:
            bank = memory[str(s)]['source']
            cat = Catalogue(bank,3)
            scores = {m:[] for m in MODES}
            for w in range(2):
                x,y = [raw[f'b{s}_{w}_{k}'] for k in ('x','y')]
                # Split complete functions (including their aliases) by response vector.
                _,first,ix = np.unique(y,axis=0,return_index=True,return_inverse=True)
                held = np.random.default_rng([s,w,17]).permutation(len(first))[:16]
                keep = ~np.isin(ix.ravel(),held)
                prog,_ = parse(bank,x,y[keep])
                g = infer(prog,cat.lang,x.shape[1])
                _,prior = cat.grammar(g)
                permitted = cat.predict(x)
                index = {r.tobytes():j for j,r in enumerate(permitted.T)}
                ids = np.array([index[r.tobytes()] for r in y[first[held]]])
                assert not any(index[v.tobytes()] in ids for v in y[keep])
                trace[f'{s}_{w}'] = dict(held=first[held].tolist(),train=np.flatnonzero(keep).tolist(),
                                          grammar=g,covered=int((prior[ids]>0).sum()))
                for pool in pools(s,w):
                    for mode in MODES:
                        i = choose(cat,prior,pool) if mode=='active' else 0
                        out = cat.predict(pool[i:i+1])[0]
                        response = Response(out>0 if mode=='bit' else out,prior)
                        scores[mode].append(response.calibration(ids))
            for m in MODES:
                blocks[m].append(np.mean(scores[m],axis=0))
            print('calibration bank',s,flush=True)
    return dict(fit_sha256=digest(),trace=trace,modes={m:mix(v) for m,v in blocks.items()})


if __name__=='__main__':
    results = run()
    save(OUT/'calibration.json',results)
    print({k:v['mix']['alpha_star'] for k,v in results['modes'].items()})
