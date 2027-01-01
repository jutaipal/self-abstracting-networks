"""Read frozen forecasts first. Score withheld estimates and fixed negative controls."""
from itertools import permutations, product
from pathlib import Path
import csv
import json
import sys
import numpy as np
from fit import load, write, SEED


def results(data, out):
    n,d = [json.loads((out/(k+'.json')).read_text()) for k in ('neutrons','dwarfs')]
    tn = load(data/'neutrons_targets.csv')
    with (data/'dwarfs_targets.csv').open() as stream:
        stars = list(csv.DictReader(stream))
    td = {k:np.array([s[k] if s[k]!='-' else np.nan for s in stars],
                      dtype=str if k=='id' else float) for k in stars[0]}
    assert n['ids']==list(tn['id']) and d['ids']==list(td['id'])
    rows = []
    def score(unit,ids,y,sigma,predictions):
        metrics = {}
        for name,yp in predictions.items():
            res = np.array(yp)-y
            ape = np.abs(res/y)*100
            assert np.isfinite(ape).all()
            metrics[name] = dict(mae=np.abs(res).mean(),mape=ape.mean(),
                                 within_quoted=int((abs(res)<=sigma).sum()))
            for i,s in enumerate(ids):
                rows.append([unit,s,name,y[i],sigma[i],yp[i],res[i],ape[i],res[i]/sigma[i]])
        return metrics
    def score_n(idx):
        return score('Hz', tn['id'][idx],tn['Hz'][idx],tn['dHz'][idx],
                     {k:np.array(v)[idx] for k,v in n['pred'].items()})
    report = dict(new_lines=score_n(slice(1,None)),repeat=score_n(slice(1)))
    h = np.genfromtxt(data/'heights_targets.csv',delimiter=',',names=True)
    report['height']=score('um',h['level'],h['um'],np.hypot(h['syst'],h['stat']),n['heights'])
    # These rounded ratios are scoring context only. Do not feed them to fit.py.
    y = td['R']
    report['radii']=score('R_sun',td['id'],y,td['dR'],d['pred'])
    co,he = td['R_over_CO'],td['R_over_He']
    m = load(data/'dwarfs_inputs.csv')['M']
    assert np.all(np.isfinite(he[m<.50]))
    def ratio_error(ratio):
        return 100*np.mean(abs(1/ratio-1))
    report['rounded_literature_mape']=dict(CO=ratio_error(co),
        helium_below_half=ratio_error(np.where(m<.5,he,co)))
    with (out/'errors.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow('unit id model observed quoted_error predicted residual abs_pct quoted_error_units'.split())
        w.writerows(rows)

    # Exact within-campaign reassignments, retaining the frequencies in each.
    # Training fit and selection are distinct diagnostics. Use all 2!*3! permutations.
    obs = load(data/'neutrons_train.csv')['Hz']
    train = np.asarray(n['train_pred'])
    shuffled = np.array([a+b for a,b in product(permutations(obs[:2]),permutations(obs[2:]))])
    null = abs(shuffled[:,None,:]-train[None,:,:]).mean(2)
    assert np.allclose(null[0],n['train_mae'])
    # Refitting an independent overall scale to each shape removes a large
    # amplitude advantage. Diagnostic only, after freezing the main forecasts.
    amps = (train@obs)/(train**2).sum(1)
    errors = abs(train*amps[:,None]-obs).mean(1)
    report['shape_check'] = dict(scales=amps,refit_train_mae=errors,
            selected=n['powers'][int(errors.argmin())],
            reassigned_winners=np.array(n['powers'])[null.argmin(1)],
            reassigned_best_mae=null.min(1),at_least_as_good=int((null.min(1)<=null[0].min()).sum()),
            total=len(null))

    # Within-paper diagnostics. One row per distinct test binary. Paired
    # resampling cannot represent a systematic offset shared by the paper.
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(y),size=(9999,len(y)))
    perm = rng.random(idx.shape).argsort(axis=1)
    # Within two broad mass strata. Keep mass and temperature paired.
    blocked = np.broadcast_to(np.arange(len(y)),idx.shape).copy()
    for flag in [m<.5,m>=.5]:
        ids = np.flatnonzero(flag)
        blocked[:,ids] = ids[rng.random((len(idx),len(ids))).argsort(axis=1)]
    def err(v):
        return 100*abs(np.array(v)/y-1)
    chosen = np.array(d['pred']['selected'])
    e = err(chosen)
    report['paired_mape_points']={}
    for comparator in ('empirical_MT','mass','cold_Nauenberg','degenerate_only','matched_no_tools'):
        delta = e - err(d['pred'][comparator])
        report['paired_mape_points'][comparator]=dict(
           mean=delta.mean(),lower_upper=np.quantile(delta[idx].mean(1),[.025,.975]),
           wins=int((delta < -1e-10).sum()))
    report['controls'] = dict(seed=SEED,draws=len(perm))
    raw = {'bootstrap_indices':idx, 'permutation_indices':perm, 'within_indices':blocked}
    for label,order in [('random',perm),('within_mass_group',blocked)]:
        error = 100*abs(chosen/y[order]-1).mean(axis=1)
        report['controls'][label] = dict(median_mape=np.median(error),
                  at_least_as_good=int((error<=e.mean()).sum()),
                  conditional_tail=(1+int((error<=e.mean()).sum()))/(1+len(error)))
        raw[label] = error
    # Save every assignment compactly as hex and both null scores.
    with (out/'controls.tsv').open('w') as fp:
        fp.write('bootstrap\tfull\twithin\tfull_mape\twithin_mape\n')
        for triple in zip(idx,perm,blocked,raw['random'],raw['within_mass_group'],strict=True):
            labels=[''.join(format(int(i),'x') for i in ix) for ix in triple[:3]]
            fp.write('\t'.join(labels+[str(x) for x in triple[3:]])+'\n')
    report['omit_train_ref']={k:dict(chosen=v['index'],mape=err(v['pred']).mean())
                               for k,v in d['omit_reference'].items()}
    report['tool_ablation_max_abs']={k:float(np.max(np.abs(np.array(q['pred']['selected'])-
              q['pred']['matched_no_tools']))) for k,q in [('Hz',n),('R_sun',d)]}
    write(out/'summary.json',report)


if __name__=='__main__':
    results(Path(sys.argv[1]),Path(sys.argv[2]))
