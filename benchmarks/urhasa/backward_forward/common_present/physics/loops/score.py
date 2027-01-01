"""Score the joint holdout. Alternative trees and controls are secondary."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys
import numpy as np
from discover import POWERS, all_forms, apply, errors, routes, values
from prepare import add,path,package,read,split,dump

SEED=20270102


def neutron(root):
    graph=defaultdict(list)
    with (root/'neutrons_train.csv').open() as f:
        for k,r in enumerate(csv.DictReader(f),1):
            add(graph,r['i'],r['j'],k)
    with (root/'neutrons_inputs.csv').open() as f:
        paths={r['id']:path(graph,r['i'],r['j']) for r in csv.DictReader(f)}
    assert paths['ramsey18'] and all(p is None for k,p in paths.items() if k!='ramsey18')
    return paths


def info(rows):
    keep,hide=split(rows)
    w,walks=routes(keep,hide)
    assert np.all(w.sum(axis=1)==1)
    nodes={s for a,b,*_ in rows for s in (a,b)}
    return dict(edges=len(rows),vertices=len(nodes),connected_components=len(nodes)-len(keep),
                predictions=len(hide),lengths=[len(v) for v in walks],
                distinct_path_inputs=int((abs(w).sum(axis=0)>0).sum()),
                maximum_uses=int(abs(w).sum(axis=0).max()),
                distinct_roles=not bool({r[0] for r in rows}&{r[1] for r in rows}))


def score(data,root,out):
    saved=json.loads((out/'forecasts.json').read_text())
    q=float(saved['chosen'])
    assert q==POWERS[np.argmin(saved['training_mae'])]
    raw=read(data)
    train,test=(package(raw,k) for k in ('HgI','HgII'))
    known,hide=split(test)
    w,walks=routes(known,hide)
    assert saved['queries']==[list(r[:2]) for r in hide] and saved['walks']==walks
    true=values(hide)
    forecasts={k:np.asarray(v,dtype=float) for k,v in saved['forecasts'].items()}
    pred=forecasts['selected']
    np.testing.assert_allclose(pred,apply(w,values(known),q),rtol=0,atol=1e-8)
    scores={}
    for k,y in forecasts.items():
        scores[k]=dict(mae_nm=errors(y,true),median_error_nm=float(np.nanmedian(abs(y-true))),
                       issued=int(np.isfinite(y).sum()))
    report=dict(train=info(train),test=info(test),scores=scores,neutron_paths=neutron(root))
    # Local propagation for context only. Line errors may share calibration.
    x=values(known)
    dx=np.array([r[3] for r in known])
    dy=np.array([r[3] for r in hide])
    delta=np.diag(dx)
    prop=(apply(w,x+delta,q)-apply(w,x-delta,q))/2
    full_error=np.sqrt(dy**2+(prop**2).sum(axis=0))
    report.update(within_one_combined=int((abs(pred-true)<=full_error).sum()),
                  max_abs_nm=max(abs(pred-true)),median_relative_ppm=float(np.median(abs(pred/true-1))*1.e6),
                  difference_direct_nm=max(abs(pred-forecasts['direct'])))
    dump(out,'lines.csv',[['lower','upper','observed_nm','forecast_nm','residual_nm',
                 'combined_uncertainty_nm','air_wavelength_addition_nm']]+[
        [a,b,z,y,y-z,s,u] for (a,b,*_),z,y,s,u in
        zip(hide,true,pred,full_error,forecasts['wavelength'],strict=True)])
    # A thousand alternative edge orders do not constitute independent data.
    alt=[]
    for j in range(100):
        t1,t2=split(package(raw,'HgI',str(j)))
        a,b=split(package(raw,'HgII',str(j)))
        losses=errors(all_forms(routes(t1,t2)[0],values(t1)),values(t2))
        winner=POWERS[int(losses.argmin())]
        y=apply(routes(a,b)[0],values(a),winner)
        alt.append([j,winner,float(errors(y,values(b)))])
    dump(out,'forests.csv',[['seed','power','mae_nm']]+alt)
    report['alternative_forests']=dict(selected=dict(Counter(x[1] for x in alt)),
            min_median_max_mae_nm=np.quantile([x[2] for x in alt],[0,.5,1]).tolist())
    # Keep topology, counts and each set's wavelength distribution. Shuffle
    # assignments separately. No claim of exchangeability of real spectral lines.
    rng=np.random.default_rng(SEED)
    tk,th=split(train)
    tw=routes(tk,th)[0]
    train_perm=rng.random((999,len(train))).argsort(axis=1)
    shuffled=values(tk+th)[train_perm]
    loss=errors(all_forms(tw,shuffled[:,:len(tk)]),shuffled[:,None,len(tk):])
    win=np.array(POWERS)[loss.argmin(axis=1)]
    test_perm=rng.random((999,len(known))).argsort(axis=1)
    blinded=apply(w,x[test_perm],q)
    null=errors(blinded,true)
    dump(out,'shuffles.csv',[['draw','learned_power','train_loss_nm','test_with_shuffled_inputs_nm']]+[
        [j,float(a),float(b),float(c)] for j,(a,b,c) in enumerate(zip(win,loss.min(1),null,strict=True))])
    report['destroyed_assignments']=dict(seed=SEED,draws=len(win),same_power=int((win==q).sum()),
        train_as_good=int((loss.min(1)<=min(saved['training_mae'])).sum()),
        test_as_good=int((null<=scores['selected']['mae_nm']).sum()),test_median_nm=float(np.median(null)))
    (out/'summary.json').write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(report)


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
