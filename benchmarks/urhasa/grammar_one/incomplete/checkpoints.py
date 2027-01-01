"""Persist a full intervention ledger before scoring one-shot functions."""
import json
from pathlib import Path
import sys
import numpy as np
from fit import save
from benchmarks.urhasa.compose_one.compare import average,paired
from san.hasa.red_plenty import ContinuousKantorovichMixResult
import data
from sharing.learn import response_table
from sharing.assess import run
from sharing.transfer import run_bank
from sharing.check_blind import hidden
from .plan import OUT
from .transfer import fresh


def read(key):
    return json.loads((OUT/(key+'.json')).read_text())


def collect():
    study=read('derived')['off']['model']
    fits=read('four_fit')
    assert {(tuple(w['group']),tuple(w['state'])) for w in study['worlds']}==set(hidden(4))
    records={}
    sensor=response_table()
    for s,abc in fresh():
        trials=run(study,fits[str(s)],sensor,s,abc)
        unique={}
        for row in trials:
            steps=row.pop('resets')
            for v in steps:
                assert unique.setdefault(v['id'],v)==v
            row['resets']=[v['id'] for v in steps]
        records[str(s)]=dict(trials=trials,resets=[unique[i] for i in range(len(unique))])
    trials=[t for r in records.values() for t in r['trials']]
    summary={k:float(np.mean([z[k] for z in trials])) for k in ('baseline_equal','shuffled','broken')}
    summary.update(cases=len(trials),passive_unique=sum(z['alternatives']==1 for z in trials),
                   refreshes=sum(len(z['resets']) for z in trials))
    save(OUT/'checkpoint.json',dict(records=records,summary=summary))
    print(summary,flush=True)


def score():
    study=read('derived')['off']['model']
    fits=read('four_fit')
    checkpoint=read('checkpoint')
    cal=json.loads(Path('results/calibration.json').read_text())
    mix={k:ContinuousKantorovichMixResult(**v['mix']) for k,v in cal['modes'].items()}
    arr,rows={},[]
    for s,abc in fresh():
        pools=data.pools(s,0)
        assert len(np.unique(pools.reshape(-1,3),axis=0))==pools.size//3
        r=run_bank(s,abc,fits[str(s)],checkpoint['records'][str(s)],pools[1:5],study['worlds'],mix,arr)
        rows.append(r)
        print(s,'missing',sum(v['missing'] for v in r['states'].values()),
              'extra',sum(v['extras'] for v in r['states'].values()),flush=True)
    delta=paired(np.array([r['mean']['random']['setup']['on']['exact']-
                           r['mean']['random']['setup']['off']['exact'] for r in rows]))
    summary=dict(scores=average([r['mean'] for r in rows]),primary=delta,
                 reset=average([r['reset_mean'] for r in rows]),
                 cases=checkpoint['summary']['cases'],unique=sum(r['states']['1111']['n'] for r in rows))
    print(summary['primary'],summary['cases'],summary['unique'])
    save(OUT/'four_rows.json',rows)
    save(OUT/'four_summary.json',summary)
    np.savez_compressed(OUT/'four_raw.npz',**arr)


if __name__=='__main__':
    {'collect':collect,'score':score}[sys.argv[1]]()
