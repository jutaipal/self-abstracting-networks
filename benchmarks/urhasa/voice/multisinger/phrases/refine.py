"""Post-hoc articulation rescue using only training-bank targets. Original checks stay fixed."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import sys
import json

import numpy as np
from scipy.io import wavfile
from scipy.special import expit
from san.hasa import backtrack_perceptual,f45_check
from .analysis import Engine,DT,RATE,load,save,BANKS
from .score import scenarios,clock,contour
from .external import fresh
from .fit import Fit,check_split
from .dynamics import dynamic_codes,variations,perform
from .cepstra import SP,decode
from .judge import Reader
from .rollback import packet,recover,unpack,inspect,probes

# Whole-phrase controls only. Increase contrast in spectral envelope detail
# relative to the learned vowel prediction and shorten glides on brief notes.
TRIALS=[(1.1,1.08,.48),(1.23,1.15,.60),(.92,1.12,.32),(1.,1.,.58)]


def trial(model,engine,s,style,sigma,seed,reader,settings):
    factor,attack,straight=settings
    vowel=model.predict(s,'vowel')
    xy=model.predict(s,'context')
    raw=perform(xy,s,sigma,seed)
    reference=decode(engine,s,style,raw)
    t=clock(s)
    p=contour(s,style)
    centre=contour(s,style,True)
    # Blend toward note centre only in the interior. Avoid pitch jumps.
    dist=abs(t[:,None]-np.array(s['t'])[None,:]).min(1)
    offset=straight*(centre-p)*np.clip(dist/.070,0,1)**2
    frames=raw.copy()
    frames[:,-2]+=offset
    frames[:,1:SP]+=(attack-1)*(xy[:,1:SP]-vowel[:,1:SP])
    frames[:,1:SP]+=(factor-1)*vowel[:,1:SP]
    base=frames.astype('<f8').tobytes()
    info={}
    packets=[]
    clips={}
    evaluations={}
    for k in [72,56,36]:
        step=packet(base,frames,str(k),k)
        out=decode(engine,s,style,unpack(step.payload,k,len(t)))
        result=inspect(engine,out,s,reader)
        audit,scores=probes(reference,out,s,result)
        info[str(k)]=dict(**result,**scores)
        packets.append(step)
        clips[str(k)]=out
        evaluations[step.payload]=audit,scores
        if not audit.passed:
            break
    result=backtrack_perceptual(base,packets,restore=recover,
         listen=lambda p:evaluations[p][1]['pitch_pass'],
         invariants={'F45':f45_check(lambda p:evaluations[p][0])})
    selected=result.selected.level if result.selected else None
    return dict(settings=settings,selected=selected,trace=[asdict(t) for t in result.trace],
                assessments=info),clips.get(selected)


def run(root,out):
    tags=json.loads((out/'alignment.json').read_text())
    style=json.loads((out/'style.json').read_text())
    held=json.loads((out/'holdouts.json').read_text())
    dev=json.loads((out/'generation.json').read_text())
    rows,waves=load(root)
    x={r['local']:w for r,w in zip(rows,waves)}
    engine=Engine(out)
    report={}
    listens=[]
    for bank in ('pooled',*BANKS):
        labels={n:r for n,r in tags.items() if r['bank']!=bank}
        if bank!='pooled':
            check_split(tags,labels,bank)
        data={n:np.load(out/(n+'.cep.npy')) for n in labels}
        model=Fit(labels,data,dynamic_codes,['context','vowel'])
        sigma=variations(labels,data)
        reader=Reader([(r,x[n]) for n,r in labels.items()])
        previous=dev['render'] if bank=='pooled' else held[bank]['predictions']
        trials=[]
        for i,(s,old) in enumerate(zip([*scenarios(),*fresh()],previous,strict=True)):
            if old['selected']['kept'] is not None:
                continue
            attempts=[]
            for settings in TRIALS:
                step,clip=trial(model,engine,s,style,sigma,50011+i,reader,settings)
                attempts.append(step)
                if clip is not None:
                    listens.append((bank,i,clip))
                    break
            trials.append(dict(score=i,attempts=attempts))
        report[bank]=trials
        save(out/'refine.json',report)
        print(bank,len(trials),sum(t['attempts'][-1]['selected'] is not None for t in trials),flush=True)
    key=[]
    for j,k in enumerate(np.random.default_rng(8402).permutation(len(listens))):
        bank,i,y=listens[k]
        wavfile.write(out/f'extra{j}.wav',RATE,y)
        key.append([bank,i,sha256(y.tobytes()).hexdigest()])
    save(out/'extra_key.json',key)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
