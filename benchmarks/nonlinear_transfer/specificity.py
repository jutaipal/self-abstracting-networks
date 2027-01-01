"""Exploratory follow-up. Are the nonlinear contributions interchangeable?"""
from pathlib import Path
import sys

import numpy as np
from benchmarks.recipient_transfer.prepare import PANELS, blocks, exchange, store, read
from san.hasa.switch_reader import decode
from .discover import intervention

DRAWS = range(39801,39900)


def swaps(y,same):
    permutations = []
    for seed in DRAWS:
        rng = np.random.default_rng(seed)
        p = np.arange(len(y))
        for label in np.unique(y) if same else [None]:
            i = rng.permutation(np.flatnonzero(y==label) if same else np.arange(len(y)))
            p[i] = np.roll(i,1)
        if np.any(p==np.arange(len(y))) or (same and not np.all(y[p]==y)):
            raise AssertionError("invalid correction permutation")
        permutations.append(p)
    return np.array(permutations)


def detail(net,x,y,within,all_,idx,record):
    u = x.astype(float)/net.divisor
    l = u.copy().reshape(-1,8,8)
    l[:,:,4:] = 0
    l = l.reshape(-1,64)
    conditions = np.stack([np.zeros_like(u),u-l,l,u])
    (one,h),(two,v) = intervention(net,conditions)
    additive = h[2]+h[1]-h[0]
    delta = h[3]-additive
    def win2(z):
        return (z@net.weights[2].astype(float)+net.biases[2]).argmax(-1)
    def win(z):
        a = np.maximum(z,0)
        return win2(np.maximum(a@net.weights[1].astype(float)+net.biases[1],0))
    actual = win2(v[3])
    base = win(additive)
    if (actual.tolist()!=record["reference"]["prediction"] or
            base.tolist()!=record["clipped"]["prediction"]):
        raise ArithmeticError("baseline changed")
    def score(pred):
        return dict(correct=int((pred==y).sum()),changed=int((pred!=actual).sum()))
    def swapped(index):
        values = []
        for part in np.array_split(index,11):
            predictions = win(additive[None]+delta[part])
            values.extend((predictions==y).sum(1).tolist())
        return values
    # At the second layer, both XOR and equivalence are replaced, including
    # silent responses that would be missed by simple unit deletion.
    parity = np.isin(two,[6,9])
    predicted2 = np.maximum(0,v[1]+v[2]-v[0])
    corrected2 = win2(np.where(parity,predicted2,v[3]))
    d = dict(actual=score(actual),clipped=score(base),
             no_positive=score(win(h[3]-np.maximum(delta,0))),
             no_negative=score(win(h[3]-np.minimum(delta,0))),
             no_parity=score(corrected2),within=swapped(within),any=swapped(all_))
    examples = {}
    take = np.flatnonzero((actual==y)&(base!=y))
    if len(take):
        i = int(take[0])
        j = int(np.argmax(np.abs(delta[i])))
        z = conditions[:,i]@net.weights[0][:,j].astype(float)+net.biases[0][j]
        examples["change"] = dict(index=int(idx[i]),row=i,x=x[i].astype(int).tolist(),
            label=int(y[i]),observed=int(actual[i]),clipped=int(base[i]),unit=j+1,
            before=z.tolist(),after=h[:,i,j].tolist(),add=float(additive[i,j]),delta=float(delta[i,j]))
    take = np.argwhere(two==6)
    if len(take):
        i,j = map(int,take[0])
        examples["xor"] = dict(index=int(idx[i]),row=i,x=x[i].astype(int).tolist(),
            label=int(y[i]),predictions=win2(v[:,i]).tolist(),unit=j+1,after=v[:,i,j].tolist())
    return d,examples


def run(out):
    rows,examples = {},{}
    for panel in PANELS:
        (x,y),idx = (lambda a:(a[0]["test"],a[1]["indices"]["test"]))(
            blocks() if panel in ("original","repeat") else exchange())
        within,all_ = swaps(y,True),swaps(y,False)
        models = decode((out/(panel+".bin")).read_bytes())
        prev = read(out/(panel+".json.gz"))
        for k,m in zip(PANELS[panel],models,strict=True):
            rows[k],examples[k] = detail(m,x,y,within,all_,idx,prev[str(k)])
    store(out/"specificity.json.gz",dict(rows=rows,examples=examples,seeds=list(DRAWS)))
    for group in ([k for k in rows if k not in PANELS["random_labels"]], PANELS["random_labels"]):
        for name in ("actual","clipped","no_positive","no_negative","no_parity"):
            print(name,[sum(rows[k][name][metric] for k in group) for metric in ("correct","changed")])
        for mode in ("within","any"):
            a = np.sum([rows[k][mode] for k in group],axis=0)
            print(mode,a.min(),a.mean(),a.max())
    print(examples[75201])


if __name__=="__main__":
    run(Path(sys.argv[1]))
