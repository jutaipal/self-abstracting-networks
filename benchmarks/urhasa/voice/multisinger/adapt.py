"""Train a common change plus voice offsets. Evaluate on omitted recording rows."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io.wavfile import write as wavwrite
from scipy.signal import istft

from .data import load, BANKS, HERE, VOWELS, RATE
from .model import analyze, spectrum, FFT, CENTERS, FREQ
from .train import rms, write, SEED

WEIGHTS = {'shared':0., 'partial':.8, 'local':1.}


def remaining(bank,row,source,omitted):
    if source=='Martin' or bank=='Martin':
        return (bank,row)!=(source,omitted)
    return row!=omitted


def train(table,holdout=None):
    means = {}
    for bank,rows in table.items():
        allowed = [y for row,y in rows.items() if holdout is None or remaining(bank,row,*holdout)]
        if not allowed:
            raise ValueError('empty voice')
        means[bank] = np.mean(allowed,axis=0)
    centre = {b:p.mean(0) for b,p in means.items()}
    common = np.mean([p-centre[b] for b,p in means.items()],axis=0)
    return dict(version=1,vowels=VOWELS,rate=RATE,bands= CENTERS.tolist(),
                common=common.tolist(),centre={b:c.tolist() for b,c in centre.items()},
                residual={b:(p-centre[b]-common).tolist() for b,p in means.items()},
                units=hashlib.sha256((HERE/'units.json').read_bytes()).hexdigest(),
                notices=['notices/'+b+'.txt' for b in BANKS])


def profiles(model,bank,detail):
    if (model['version']!=1 or model['rate']!=RATE or model['bands']!=CENTERS.tolist()
        or model['vowels']!=VOWELS or not 0<=detail<=1 or bank not in BANKS):
        raise ValueError('invalid editor configuration')
    p = np.array(model['centre'][bank])+model['common']+detail*np.array(model['residual'][bank])
    if p.shape!=(5,len(CENTERS)) or not np.isfinite(p).all():
        raise ValueError('invalid profile')
    return p


def convert(x,profile,source,target):
    """One active mono syllable at 24 kHz. Resynthesise each step from the source."""
    if source not in tuple(VOWELS) or target not in tuple(VOWELS):
        raise ValueError('invalid vowel')
    if source==target:
        return x.copy()
    u,z,_ = analyze(x)
    goal = profile[VOWELS.index(target)]+.25*(spectrum(x)-profile[VOWELS.index(source)])
    mix = .5-.5*np.cos(np.pi*np.clip((u-.17)/.26,0,1))
    cross = .5-.5*np.cos(np.pi*np.clip((np.arange(len(x))/len(x)-.14)/.2,0,1))
    original = np.linalg.norm(x)
    gain = np.zeros(len(CENTERS))
    y = x
    for factor in (1.,.85):
        gain = np.clip(gain+factor*(goal-spectrum(y)),-24.,24.)
        g = np.interp(FREQ,np.r_[0,CENTERS,7000.],np.r_[0,gain,0])
        _,out = istft(z*10**(g[:,None]*mix/20),**FFT)
        out = out[:len(x)]
        out *= min(original/max(np.linalg.norm(out),1e-12), .995/max(1e-12,np.abs(out).max()))
        y = x+cross*(out-x)
    if not np.isfinite(y).all() or not np.array_equal(x[:int(.14*len(x))],y[:int(.14*len(x))]):
        raise ValueError('invalid synthesis')
    return y


def edit(x,bank,source,target,*,detail=.8,checkpoint=HERE/'voices.json'):
    model = json.loads(Path(checkpoint).read_text())
    return convert(x,profiles(model,bank,detail),source,target)


def audit(root,out):
    data,units = load(root)
    if units!=json.loads((HERE/'units.json').read_text()):
        raise ValueError('unit manifest changed')
    features = {b:{key:np.array([spectrum(row[v]) for v in VOWELS])
                   for key,row in rows.items()} for b,rows in data.items()}
    log = {}
    listen = []
    out.mkdir(exist_ok=True,parents=True)
    for b,rows in data.items():
        log[b] = {}
        held = {key:train(features,(b,key)) for key in rows}
        for mode,w in WEIGHTS.items():
            trials = []
            for key,row in rows.items():
                profile = profiles(held[key],b,w)
                targets = features[b][key]
                for i,s in enumerate(VOWELS):
                    for j,t in enumerate(VOWELS):
                        if i==j:
                            continue
                        y = convert(row[s],profile,s,t)
                        if mode=='partial' and key==('0' if b=='Martin' else 'm') and s=='a':
                            listen.append((b,key,s,t,y))
                        d = rms(spectrum(y)-targets)
                        trials.append([key,s,t,float(d[j]),VOWELS[d.argmin()]])
            log[b][mode]=dict(db=float(np.mean([r[3] for r in trials])),
                              nearest=sum(r[2]==r[4] for r in trials),n=len(trials),trials=trials)
            print(b,mode,log[b][mode]['db'],log[b][mode]['nearest'],flush=True)
    write(out/'conditioned.json',dict(results=log,weights=WEIGHTS,seed=SEED,
                                    columns=['row','from','to','db','nearest']))
    order = np.random.default_rng(SEED+11).permutation(len(listen))
    key = []
    waves = []
    for i in order:
        b,c,s,t,y = listen[i]
        pcm = np.rint(y*(.8*32767/np.abs(y).max())).astype('<i2')
        key.append([b,c,s,t,hashlib.sha256(pcm.tobytes()).hexdigest()])
        waves.extend([pcm,np.zeros(round(.48*RATE),dtype='<i2')])
    write(out/'key.json',key)
    wavwrite(out/'audit.wav', RATE, np.concatenate(waves))
    write(out/'voices.json',train(features))


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
