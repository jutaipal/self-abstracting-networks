"""Falsify a consonant interpretation of the earlier vowel score. No refitting on tests."""
from hashlib import sha256
from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np
from scipy.io import wavfile

from .. import adapt
from ..data import BANKS, RATE, VOWELS, ONSETS
from ..model import rows,spectrum
from ..train import rms,write
from .derive import verified, PREVIOUS, SEED
from . import attacks
from .listen import audition

C = ONSETS[1:]


def erase(x,fraction):
    # Keep the sample count and zero the start with a 4 ms fade at the cut.
    return x*np.clip((np.arange(len(x))-int(fraction*len(x)))/(.004*RATE),0.,1.)


def bare_forced(data,bank):
    train, = [b for b in BANKS[:2] if b!=bank]
    features = attacks.features(data[train])
    bare = [attacks.trajectory(data[bank][''][v]) for v in VOWELS]
    queries = tuple(np.tile(np.stack(x)[None],(6,)+(1,)*np.stack(x).ndim)
                    for x in zip(*bare))
    g,_ = attacks.grouping([attacks.attack_table(data[train])])
    comparison = attacks.compare(features,queries,g)
    return comparison['learned']['pred'][:5]


def run(root,out,prior_wav):
    data = verified(root)
    read = lambda p:json.loads(p.read_text())
    published = read(PREVIOUS/'conditioned.json')['results']
    expected = read(PREVIOUS/'preview.json')['sha256']
    if sha256(prior_wav.read_bytes()).hexdigest()!=expected:
        raise ValueError('unexpected Three-voices.wav')
    rate,prior = wavfile.read(prior_wav)
    if rate!=RATE or prior.ndim!=1:
        raise ValueError('wrong preview format')
    key = {(b,c,t):h for b,c,s,t,h in read(PREVIOUS/'key.json') if s=='a'}
    panel = []
    offset = 0
    for b in BANKS:
        c = '0' if b=='Martin' else 'm'
        n = len(data[b][c]['a'])
        for t in 'eiou':
            pcm = prior[offset:offset+n]
            if sha256(pcm.tobytes()).hexdigest()!=key[b,c,t]:
                raise ValueError('wrong previous preview order')
            panel.append(('preview',b,'-' if b=='Martin' else c,t,pcm.astype(float)))
            offset += n+round(.38*RATE)
        offset += round(.48*RATE)
    if offset-round(.86*RATE)!=len(prior):
        raise ValueError('unexpected preview length')
    features = {b:dict(zip(bank,rows(bank),strict=True)) for b,bank in data.items()}
    scores = {}
    for b in BANKS[:2]:
        d = data[b]
        outwaves = {}
        summary = Counter()
        log = []
        for c,row in d.items():
            f = adapt.profiles(adapt.train(features,(b,c)),b,.8)
            for s,x in row.items():
                for t in VOWELS:
                    if s!=t:
                        outwaves[c,s,t] = adapt.convert(x,f,s,t)
        for c,s,t,err,label in published[b]['partial']['trials']:
            y = outwaves[c,s,t]
            ref = features[b][c]
            def grade(w):
                distance = rms(spectrum(w)-ref)
                return VOWELS[distance.argmin()],float(distance[VOWELS.index(t)])
            pred,e = grade(y)
            if abs(e-err)>1.e-8 or label!=pred:
                raise ValueError('prior score not reproduced')
            if not c:
                continue
            wrong = C[(C.index(c)+1)%len(C)]
            cases = dict(intact=y,muted30=erase(y,.30),muted50=erase(y,.50),
                         bare=outwaves['',s,t],wrong=outwaves[wrong,s,t])
            result = {k:grade(w) for k,w in cases.items()}
            summary.update({k:int(p[0]==t) for k,p in result.items()})
            log.append([c,s,t,result])
        for i,c in enumerate(C):
            target = 'io'[i%2]
            panel.append(('original',b,c,target,d[c][target]))
            # Use different edits from the original preview to avoid replay.
            x = outwaves[c,'e',target]
            panel.append(('prior_cv',b,c,target,x))
            panel.append(('mute',b,c,target,erase(x,.5)))
        for v in VOWELS:
            panel.append(('bare',b,'-',v,d[''][v]))
        scores[b] = dict(vowel_hits=dict(summary),n=len(log),blank_predictions=bare_forced(data,b),trials=log)
        print(b,dict(summary),scores[b]['blank_predictions'],flush=True)
    sr,audio = wavfile.read(out/'c.wav')
    if sr!=RATE:
        raise ValueError('wrong resynthesis sample rate')
    for (v,mode,c,h),(a,n) in zip(read(out/'c-key.json'),read(out/'c-offsets.json'),strict=True):
        pcm = audio[a:a+n]
        if sha256(pcm.tobytes()).hexdigest()!=h:
            raise ValueError('different attack waveform')
        if mode=='family':
            panel.append(('synth','Martin',c,v,pcm.astype(float)))
    write(out/'audit.json',scores)
    # Write six-clip blocks with only an index. Key indices remain private until rating.
    order = np.random.default_rng(SEED+401).permutation(len(panel))
    manifest = []
    for j in range(0,len(order),6):
        clips = []
        for i in order[j:j+6]:
            mode,b,c,t,x = panel[i]
            if mode=='mute':
                x=x[len(x)//2:]
            pcm = np.rint(x*(.77*32767/np.abs(x).max())).astype('<i2')
            manifest.append([mode,b,c,t,sha256(pcm.tobytes()).hexdigest(),len(pcm)])
            clips.extend([pcm,np.zeros(round(.54*RATE),dtype='<i2')])
        wavfile.write(out/f'check-{j//6:02d}.wav',RATE,np.concatenate(clips))
    write(out/'audit-key.json',manifest)
    print('Audition count',len(panel))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
