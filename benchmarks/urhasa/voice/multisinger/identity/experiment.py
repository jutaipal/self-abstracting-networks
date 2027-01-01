"""Full take, joint checks and exact rollback. No label from the test voice in selection."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from scipy.io import wavfile

from .whole import load, save, SEED, RATE
from .learn import observe, trials, predict_observation
from .continuous import RANKS, basis, make, restore, decode, choose, losses, preservation


def process(x,b,model,original):
    items, packets, details, decoded = {},[],[],{}
    for k in RANKS:
        p = make(x,b,k)
        if restore(p.payload,p.detail,b)!=x.tobytes():
            raise ValueError('inexact restore')
        y = decode(p.payload,b)
        decoded[str(k)] = y
        err = losses(x,y)
        missing = None
        try:
            rec,_ = observe(y)
        except ValueError as e:
            if str(e) not in ('no voiced span','insufficient vocal energy'):
                raise
            rec = None
            missing = str(e)
        pred = predict_observation(model,rec)
        audit = preservation(err,original,pred)
        items[sha256(p.payload).hexdigest()] = dict(errors=err,audit=audit)
        packets.append(p)
        reasons = [f.name for f in audit.failed] if audit is not None else ['unobserved']
        details.append(dict(k=k,errors=err,prediction=pred,reasons=reasons,missing=missing,
                            live=len(p.payload),archive=p.archive_bytes,
                            pcm=sha256(y.tobytes()).hexdigest()))
    decoded['source']=x
    d=dict(initial=original,ladder=details,source_bytes=x.nbytes)
    for tag,full in [('whole',False),('guard',True)]:
        gate=choose(x,b,packets,items,full)
        d[tag] = gate.selected.level if gate.selected else 'source'
        d[tag+'_stop']=asdict(gate.trace[-1])
    return d,decoded


def run(root,out):
    rows,waves=load(root)
    results,listen,models = {},[],{}
    out.mkdir(exist_ok=True,parents=True)
    for bank,_,test,model,z in trials(rows,waves):
        train=[i for i,r in enumerate(rows) if r['bank']!=bank]
        b = basis([waves[i] for i in train])
        models[bank]=dict(bytes=b.nbytes,digest=sha256(b.tobytes()).hexdigest(),
                          train=[rows[i]['local'] for i in train])
        for i in test:
            r=rows[i]
            initial=predict_observation(model,z[i][0])
            decision,decoded=process(waves[i],b,model,initial)
            results[r['local']]=decision
            # No format-check recording in this balanced panel. Within each
            # stratum review the entire line, with no repeats spliced into it.
            if r['v']==('o' if bank=='Doro' else 'a'):
                for arm in ('whole','guard','source'):
                    level=decision.get(arm,'source')
                    y=decoded[level]
                    listen.append((r['local'],arm,level,y))
        print(bank,Counter(results[rows[i]['local']]['guard'] for i in test),flush=True)
        save(out/'steps.json',dict(folds=models,cases=results))
    if len(listen)!=72:
        raise ValueError('incorrect listening panel')
    key=[]
    for j,i in enumerate(np.random.default_rng(SEED+19).permutation(len(listen))):
        name,arm,level,y=listen[i]
        wavfile.write(out/f'blind-{j:02d}.wav',RATE,y)
        key.append([name,arm,level,sha256(y.tobytes()).hexdigest()])
    save(out/'key.json',key)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
