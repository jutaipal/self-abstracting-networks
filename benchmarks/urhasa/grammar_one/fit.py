"""Freeze source fits, inferred programs, selected grammars and two controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
import data
import induce

OUT = Path('results')


def save(path,d):
    path.write_text(json.dumps(d,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n')


def fit():
    out,raw = {},{}
    for seed,abc in data.banks():
        samples = data.fit_inputs(seed,abc)
        bank = induce.source(samples,seed)
        lang = induce.operators(bank)
        rows = []
        for w in range(2):
            x,y,thin,_ = data.past(seed,w,abc)
            n = x.shape[1]
            perm = np.random.default_rng([seed,w,16]).permutation(len(x))
            expr,trace = induce.parse(bank,x,y)
            sparse,_ = induce.parse(bank,x,y[thin])
            noise,noise_trace = induce.parse(bank,x,y[:,perm])
            assert all(i is None for i in noise)
            rec = dict(expr=expr,trace=trace,permutation_trace=noise_trace,
                       full=induce.infer(expr,lang,n),sparse=induce.infer(sparse,lang,n),
                       permuted=induce.infer(noise,lang,n))
            rows.append(rec)
            for key,v in dict(x=x,y=y,thin=thin,perm=perm).items():
                raw[f'b{seed}_{w}_{key}']=v
        out[str(seed)] = dict(source=bank,worlds=rows)
        print(seed,[(q['full']['order'],q['sparse']['order'],q['trace']['attempts']) for q in rows],flush=True)
    return out,raw


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    d,raw=fit()
    np.savez_compressed(OUT/'train.npz',**raw)
    save(OUT/'fit.json',d)
