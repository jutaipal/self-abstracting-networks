"""Freeze recovered languages, open unseen arithmetic and test disjoint one-shot tasks."""
import json,sys
from itertools import combinations
from pathlib import Path
import numpy as np
from fit import save
from benchmarks.urhasa.compose_one.compare import average,paired
from san.hasa.red_plenty import ContinuousKantorovichMixResult
from replicate import replication
import data
from sharing.learn import fit,response_table
from sharing.simulator import banks,history
from sharing.blind import empirical
from sharing.assess import run
from sharing.transfer import run_bank
from sharing.check_blind import hidden
from branch.freeze import banks as previous
from branch.stress import stress_banks
from .plan import OUT
from .acquire import recover,digest


def fresh():
    used={tuple(sorted((a*c,b*c))) for seq in (data.banks(),replication(),previous('primary'),
        previous('replica'),stress_banks(),banks()) for _,abc in seq for a,b,c in abc}
    rng=np.random.default_rng(86100)
    pool=[(a,b) for a,b in combinations(range(-12,13),2) if a*b and a!=-b and (a,b) not in used]
    rng.shuffle(pool)
    for s in range(86101,86109):
        abc=[]
        for _ in range(4):
            a,b=pool.pop()
            c=int(rng.choice([-1,1]))
            if rng.integers(2):
                a,b=b,a
            abc.append([a*c,b*c,c])
        yield s,np.array(abc)


def induce(binary):
    stored={}
    # Most difficult rotation under the off policy. Never read the missing
    # slots that are still uncertain at the chosen policy's terminal node.
    for mode in ('off','on'):
        result,trace=recover('severe_1',mode)
        panels=[tuple(tuple(map(int,row)) for row in p) for p in result]
        model=empirical(panels,binary)
        for h in model['worlds']:
            g=h['group']
            h['state']=[h['bits'][g.index(c)] for c in range(max(g)+1)]
        stored[mode]=dict(sha=digest(result),trace=trace,model=model)
    # With the same learned family, downstream experiments can be paired exactly.
    assert stored['on']['model']==stored['off']['model']
    save(OUT/'derived.json',stored)
    print([(k,d['trace']['count'],len(d['model']['worlds']),
             d['model']['label']['exact']['worst']) for k,d in stored.items()])


def freeze():
    fits={}
    for s,abc in fresh():
        sample,x,y,points=history(s,abc)
        record=fit(sample,x,y,points[0],s)
        print(s,len(record['tests']),[p['status'] for p in record['tests'].values()],flush=True)
        fits[str(s)]=record
    save(OUT/'four_fit.json',fits)


def evaluate():
    study=json.loads((OUT/'derived.json').read_text())['off']['model']
    fits=json.loads((OUT/'four_fit.json').read_text())
    # Independent ground-truth generator available on the evaluation side only.
    assert {(tuple(w['group']),tuple(w['state'])) for w in study['worlds']}==set(hidden(4))
    reader=response_table()
    cal=json.loads(Path('results/calibration.json').read_text())
    mix={k:ContinuousKantorovichMixResult(**v['mix']) for k,v in cal['modes'].items()}
    records,arr,rows={},{},[]
    for s,abc in fresh():
        record=fits[str(s)]
        tests=run(study,record,reader,s,abc)
        seen={}
        for d in tests:
            steps=d['resets']
            d['resets']=[item['id'] for item in steps]
            for item in steps:
                assert seen.setdefault(item['id'],item)==item
        resets=[seen[i] for i in range(len(seen))]
        # The model is already in its JSON representation. Match it before
        # the strict permission-vector equality check in sharing.transfer.
        for item in resets:
            item['inferred']=list(item['inferred'])
        result=dict(trials=tests,resets=resets)
        records[str(s)]=result
        rows.append(run_bank(s,abc,record,result,data.pools(s,0)[1:5],study['worlds'],mix,arr))
        print(s,'missing and extra functions',
              sum(v['missing'] for v in rows[-1]['states'].values()),
              sum(v['extras'] for v in rows[-1]['states'].values()),flush=True)
    delta=paired(np.array([r['mean']['random']['setup']['on']['exact']-
                           r['mean']['random']['setup']['off']['exact'] for r in rows]))
    summary=dict(scores=average([r['mean'] for r in rows]),primary=delta,
                 reset=average([r['reset_mean'] for r in rows]),
                 cases=sum(len(r['trials']) for r in records.values()),
                 unique=sum(r['states']['1111']['n'] for r in rows))
    print(summary['primary'],summary['cases'],summary['unique'])
    save(OUT/'four_paths.json',records)
    save(OUT/'four_rows.json',rows)
    save(OUT/'four_summary.json',summary)
    np.savez_compressed(OUT/'four_raw.npz',**arr)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        induce(sys.argv[2])
        freeze()
    elif sys.argv[1]=='score':
        evaluate()
    else:
        raise SystemExit('choose fit or score')
