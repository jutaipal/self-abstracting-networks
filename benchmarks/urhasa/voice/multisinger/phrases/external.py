"""External exercise prediction and new lyrics. Never train the generator on the external data."""
from hashlib import sha256,sha1
from pathlib import Path
import json
import sys
from collections import defaultdict
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .analysis import HERE,DT,RATE,Engine,load,save
from .fit import Fit,MODES
from .dynamics import variations,dynamic_codes
from .score import scenarios
from .cepstra import project,SP
from .judge import Reader
from .rollback import generate

SEED=672412


def fresh():
    for a in json.loads((HERE/'fresh.json').read_text()):
        cv=a['cv'].split()
        t=.30+np.r_[0,np.cumsum(np.array(a['beats'])*60/a['bpm'])]
        if not (len(cv)==len(t)-1==len(a['midi'])):
            raise ValueError('score')
        yield dict(cv=cv,t=t[:-1].tolist(),midi=a['midi'],end=float(t[-1]),title=a['title'])


def read_voice(raw,milk):
    for r in json.loads((HERE/'xi.json').read_text()):
        p=raw/r['file']
        b=p.read_bytes()
        if sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=r['sha']:
            raise ValueError(p.name)
        c,v=r['file'][3:5]
        cv=[c+i for i in ('aaiauea' if v=='a' else 'eeuoeoo')]
        yield 'Xi',p,cv,r['t']
    for r in json.loads((HERE.parent.parent/'syllables'/'manifest.json').read_text()):
        p=milk/r['path']
        cv=p.stem.split('_')
        if p.parent.name=='D4' and cv[0][:-1] in ('k','m','n','p','r','s'):
            if sha256(p.read_bytes()).hexdigest()!=r['sha256']:
                raise ValueError(p.name)
            yield 'Milk',p,cv,r['marks']


def validate_independence(a,b):
    if len(a)!=len(set(a)) or len(b)!=len(set(b)) or set(a)&set(b):
        raise ValueError('shared recording')
    if not a or not b:
        raise ValueError('empty split')


def external_inputs(raw,milk,training):
    pairs=defaultdict(list)
    digests=[]
    for name,p,cv,t in read_voice(raw,milk):
        fs,x=wavfile.read(p)
        if x.ndim!=1 or len(cv)!=len(t) or len(t)!=7 or fs!=44100:
            raise ValueError('protocol '+str(p))
        y=resample_poly(x.astype(float),RATE,fs)
        x=np.rint(y*(27000/np.max(abs(y)))).astype('<i2')
        digest=sha256(x.tobytes()).hexdigest()
        digests.append(digest)
        pairs[name].append((dict(cv=cv,t=(np.array(t)/1000).tolist(),digest=digest,name=p.name),x))
    validate_independence(training,digests)
    if [len(pairs[k]) for k in ['Xi','Milk']]!=[16,12]:
        raise ValueError('incomplete panels')
    return pairs


def rotate_onsets(cv):
    ring='bgkmnprs'
    return [z if z=='N' else ring[(ring.index(z[0])+1)%len(ring)]+z[1:] for z in cv]


def measures(model,engine,r,x):
    # Fresh target observations. Evaluate at the real exercise clock.
    truth=project(engine,x.astype(float)/32768)
    t=np.arange(len(truth))*DT
    j=np.rint(np.array(r['t'])/DT).astype(int)
    keep=(t>=r['t'][0]-.10)&(t<r['t'][-1]+.30)
    onset=(t[:,None]-np.array(r['t'])[None,:])
    windows=((onset>=-.115)&(onset<.025)).T
    def score(y):
        # RMS log envelope error. Parseval normalisation for the full FFT.
        error=y[:,:SP]-truth[:,:SP]
        rms=lambda a:float(np.sqrt(np.mean(np.sum(a*a,axis=1)/513)))
        return dict(global_db=rms(error[keep]),local_db=rms(error[windows.any(0)]),
            motion_db=rms((error[4:]-error[:-4])[windows.any(0)[2:-2]]),
            worst_db=max(rms(error[w]) for w in windows),
            voiced=float(np.mean((y[keep,-3]>=.5)==(truth[keep,-3]>=.5))))
    result={mode:score(model.predict(r,mode,t)) for mode in MODES}
    # Mismatched onsets with identical timing and vowel contexts.
    fake=dict(r,cv=rotate_onsets(r['cv']))
    result['wrong']=score(model.predict(fake,'context',t))
    return result


def run(root,raw,milk,out):
    engine=Engine(out)
    style=json.loads((out/'style.json').read_text())
    tags=json.loads((out/'alignment.json').read_text())
    rows,waves=load(root)
    training=[sha256(x.tobytes()).hexdigest() for x in waves]
    if set(tags)!={r['local'] for r in rows}:
        raise ValueError('training names')
    train_reader=Reader([(tags[r['local']],x) for r,x in zip(rows,waves)])
    d={n:np.load(out/(n+'.cep.npy')) for n in tags}
    model=Fit(tags,d,dynamic_codes)
    sigma=variations(tags,d)
    dev=json.loads((HERE/'development.json').read_text())
    scenes=list(scenarios())+list(fresh())
    records=[]
    sounds=[]
    for j,s in enumerate(scenes):
        if any(s['cv']==r['cv'] for r in tags.values()):
            raise ValueError('existing score')
        report,clips=generate(engine,model,s,style,sigma,50011+j,train_reader)
        if j<3 and dev['phrases'][j]!=report:
            raise ValueError('locked development replay changed')
        for mode,x in clips.items():
            wavfile.write(out/f'take-{j}-{mode}.wav',RATE,x)
        records.append(report)
        sounds.append(clips)
    result=dict(training=training,scores=scenes,render=records,external={})
    save(out/'generation.json',result)
    # Only now read test audio. Neither the keys nor any generator inputs depend on it.
    pairs=external_inputs(raw,milk,training)
    for bank,held in pairs.items():
        available=sorted({cv[0] for r,_ in held for cv in r['cv']})
        reader=Reader(held)
        scored=[]
        for i,(r,x) in enumerate(held):
            loo=Reader(held[:i]+held[i+1:])
            scored.append(dict(**r,calibration=loo.score(x,r),training_readout=train_reader.score(x,r),
                               quality=measures(model,engine,r,x)))
        reports=[{k:reader.score(x,s) for k,x in clips.items()} for clips,s in zip(sounds,scenes)]
        result['external'][bank]=dict(inventory=available,observed=scored,predictions=reports)
        print(bank,len(held),available,flush=True)
        save(out/'external.json',result)
    order=[]
    for k,s in enumerate(scenes):
        level=records[k]['selected']['kept']
        for mode in [level or 'context','vowel','label','plain','group']:
            order.append((k,mode,records[k]['render'] if 'render' in records[k] else records[k]['states'][mode]['digest']))
    shuffled=[]
    for j,i in enumerate(np.random.default_rng(SEED).permutation(len(order))):
        k,mode,h=order[i]
        wavfile.write(out/f'play{j}.wav',RATE,sounds[k][mode])
        shuffled.append([k,mode,h])
    save(out/'audition.json',shuffled)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
