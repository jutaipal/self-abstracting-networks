"""One projected world per fit. The observer sees only triples of real contrasts."""
from itertools import product
import csv
import gzip
import io
from pathlib import Path
import numpy as np


def inject(seed,n,mode,noise):
    rng = np.random.default_rng(seed)
    left,right = np.exp(1j*rng.uniform(-np.pi,np.pi,(2,n)))
    signs = rng.choice([-1,1],(2,n))
    errors = rng.uniform(-noise,noise,(3,n))
    visible = []
    for step in range(3):
        visible.append((left*right.conjugate()).real+errors[step])
        if step==2:
            break
        phase = .2*(signs[step] if mode=="random" else 1.)
        left *= np.exp(1j*phase)
        if mode=="common":
            right *= np.exp(1j*phase)
    return np.array(visible).T


def features(triples,form):
    previous,present,_ = triples.T
    poly = np.column_stack([present**k for k in range(6)])
    if form=="present":
        return poly
    if form=="memory":
        return np.column_stack([poly,previous])
    if form=="recurrence":
        return np.column_stack([present,previous])
    raise ValueError(form)


def fit(train):
    return {name:np.linalg.lstsq(features(train,name),train[:,2],rcond=None)[0]
            for name in ("present","memory","recurrence")}


def evaluate(test,coeff):
    scores = {}
    for name,w in coeff.items():
        residual = test[:,2]-features(test,name)@w
        scores[name] = np.mean(residual**2)
    scores["gain"] = scores["present"]-scores["memory"]
    return scores


def save(name,rows):
    content = io.StringIO()
    w = csv.DictWriter(content,delimiter="\t",lineterminator="\n",fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    data = content.getvalue().encode()
    Path(name).write_bytes(gzip.compress(data,mtime=0) if name.endswith(".gz") else data)


def main():
    if not __debug__:
        raise ValueError("run with assertions enabled")
    raw,weights,blocks,summary = [],[],[],[]
    gains = {}
    for noise,mode in product((0.,.01),("common","relative","random")):
        local = []
        for seed in range(75600,75609):
            x = inject(seed,1024 if seed==75600 else 256,mode,noise)
            raw.extend(dict(noise=noise,mode=mode,seed=seed,i=i,previous=a,present=b,next=c)
                       for i,(a,b,c) in enumerate(x))
            if seed==75600:
                coeff = fit(x)
                for name,w in coeff.items():
                    weights.extend(dict(noise=noise,mode=mode,form=name,index=i,value=v)
                                   for i,v in enumerate(w))
            else:
                result = evaluate(x,coeff)
                local.append(result)
                blocks.append(dict(noise=noise,mode=mode,seed=seed,**result))
        mean = {k:np.mean([s[k] for s in local]) for k in local[0]}
        gains[noise,mode] = np.array([r["gain"] for r in local])
        a,b = coeff["recurrence"]
        summary.append(dict(noise=noise,mode=mode,**mean,now=a,previous=b,
                            blocks_better=sum(r["gain"]>1.e-14 for r in local)))
        if not noise:
            predicted = np.sin(.2)**2/2
            if mode=="common":
                assert max(mean["present"],mean["memory"])<1e-24
            else:
                assert abs(mean["present"]-predicted)<.002
                if mode=="relative":
                    np.testing.assert_allclose([a,b],[2*np.cos(.2),-1],atol=1e-12,rtol=0)
                    assert mean["memory"]<1e-24
                else:
                    assert abs(mean["memory"]-predicted)<.002
    for noise in (0.,.01):
        assert np.all(gains[noise,"relative"]>gains[noise,"random"])
    save("triples.tsv.gz",raw)
    save("fits.tsv",weights)
    save("blocks.tsv",blocks)
    save("summary.tsv",summary)


if __name__=="__main__":
    main()
