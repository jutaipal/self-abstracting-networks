"""Measure attack, vowel and joint accuracy, including explicit no-attack controls."""
import json
from hashlib import sha256
from pathlib import Path
import sys

from scipy.io import wavfile
from .derive import HERE
from ..data import RATE


def grade(c,v,heard):
    if len(heard)!=2 or v not in 'aeiou' or len(c)!=1 or c not in '-bgmnpr':
        raise ValueError('one attack and vowel required')
    attack = heard[0]==c
    vowel = heard[1]==v
    return dict(attack=attack,vowel=vowel,both=attack and vowel,
                absent=heard[0]=='-',unknown=heard[0]=='?')


def run(folder):
    key = json.loads((folder/'audit-key.json').read_text())
    v = json.loads((HERE/'audit-votes.json').read_text())['blocks']
    cases = []
    for j,block in enumerate(v):
        rate,pcm = wavfile.read(folder/f'check-{j:02d}.wav')
        if rate!=RATE or pcm.ndim!=1 or pcm.dtype!='int16':
            raise ValueError('audition format')
        start = 0
        for heard in block.split():
            mode,bank,c,t,h,n = key[len(cases)]
            x = pcm[start:start+n]
            if sha256(x.tobytes()).hexdigest()!=h:
                raise ValueError('wrong audition')
            start += n+round(.54*RATE)
            group = ('preview_blank' if c=='-' else 'preview_m') if mode=='preview' else mode
            cases.append(dict(group=group,bank=bank,intended=c+t,heard=heard,**grade(c,t,heard)))
        if start!=len(pcm):
            raise ValueError('wrong trial count')
    if len(cases)!=len(key) or len(key)!=70:
        raise ValueError('incomplete audition')
    stats = {}
    for group in sorted(set(x['group'] for x in cases)):
        data = [x for x in cases if x['group']==group]
        stats[group] = dict(n=len(data),**{k:sum(x[k] for x in data)
                           for k in ('attack','vowel','both','absent','unknown')})
    return dict(scores=stats,cases=cases)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
