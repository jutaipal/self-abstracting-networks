"""Whole-bank spectral transfer with a common renderer and alternative sharing rules."""
import json
from pathlib import Path
import sys
import numpy as np

from ..adapt import convert
from ..data import BANKS, VOWELS
from ..model import spectrum, rows
from ..train import rms, split, write
from .derive import SEED, verified, vowel_fit, PREVIOUS, consonant_fit

MODES = ('fixed','scalar','family','misplaced','independent')


def weights(record):
    w = np.array(record['carry'])
    return dict(fixed=np.full_like(w,.25), scalar=np.full_like(w,record['global_weight']),
                family=w, misplaced=np.random.default_rng(SEED).permutation(w),
                independent=np.array(record['per_bin']))


def edit(x, fit, source, target, mode='family'):
    p = np.array(fit['template'])
    i,j = VOWELS.index(source),VOWELS.index(target)
    # convert adds .25 times the source residual. Replace its contribution
    # without changing its phase handling, attack, passes or numerical limits.
    w = weights(fit)[mode]
    p[j] += (w-.25)*(spectrum(x)-p[i])
    return convert(x,p,source,target)


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    data = verified(root)
    # Freeze every donor-only template before the first transfer evaluation.
    models = {b:vowel_fit(split(data,b)) for b in BANKS}
    attack = consonant_fit({b:data[b] for b in BANKS[:2]})
    write(out/'folds.json',dict(vowel=models,consonant=attack))
    print('Folds ready', flush=True)
    prior = json.loads((PREVIOUS/'validation.json').read_text())['transfer']
    results = {}
    for b,fit in models.items():
        if b in fit['banks'] or sorted(fit['banks'])!=sorted(set(BANKS)-{b}):
            raise ValueError('bank leak')
        refs = rows(data[b])
        old = [r for r in prior[b]['trials'] if r[0]=='pool']
        stats = {}
        for mode in MODES:
            rows_out = []
            for k,(c,row) in enumerate(data[b].items()):
                for i,v in enumerate(VOWELS):
                    x = row[v]
                    for j,t in enumerate(VOWELS):
                        if i==j:
                            continue
                        y = edit(x,fit,v,t,mode)
                        distances = rms(spectrum(y)-refs[k])
                        p = old[len(rows_out)]
                        if [c,v,t]!=p[1:4] or abs(rms(refs[k,i]-refs[k,j])-p[4])>1.e-8:
                            raise ValueError('different trial in prior baseline')
                        rows_out.append([c,v,t,VOWELS[int(distances.argmin())],float(distances[j])])
            stats[mode] = dict(hits=sum(r[2]==r[3] for r in rows_out),
                               n=len(rows_out),db=float(np.mean([r[4] for r in rows_out])),
                               trials=rows_out)
        stats['old'] = dict(hits=prior[b]['scores']['pool']['nearest'],
                            n=len(old),db=prior[b]['scores']['pool']['db'])
        results[b] = stats
        print(b, {k:(v['hits'],round(v['db'],3)) for k,v in stats.items()},flush=True)
    summary = {m:dict(hits=sum(d[m]['hits'] for d in results.values()),
                      db=float(np.mean([d[m]['db'] for d in results.values()])))
               for m in (*MODES,'old')}
    write(out/'vowels.json',dict(summary=summary,folds=results,
          columns=['context','source','target','nearest','db']))
    write(out/'inventory.json',dict(vowel=vowel_fit(data),consonant=attack))
    print(summary)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
