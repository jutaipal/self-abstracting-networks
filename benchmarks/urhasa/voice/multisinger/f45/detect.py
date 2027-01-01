"""Pre-grade discovery. Run before grade.py. No listener responses used here."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

from san.hasa.urhasa import UrHASA
from ..data import load, HERE, RATE, BANKS
from ..model import analyze
from ..train import write

SEED = 45017
BASE = HERE/'sharing'


def trace(x):
    u,_,z = analyze(x)
    grid = (np.arange(64)+.5)/64
    return np.stack([np.interp(grid,u,r) for r in z.T],axis=1)


def blind_audio(folder):
    # Strip metadata before feature extraction. Recheck all segment digests.
    lengths = [(h,n) for *_,h,n in json.loads((BASE/'audit-key.json').read_text())]
    result = []
    for j in range(0,len(lengths),6):
        sr, audio = wavfile.read(folder/f'check-{j//6:02d}.wav')
        if sr!=RATE or audio.dtype!=np.int16 or audio.ndim!=1:
            raise ValueError('wrong file format')
        offset = 0
        for h,n in lengths[j:j+6]:
            x = audio[offset:offset+n]
            if sha256(x.tobytes()).hexdigest()!=h:
                raise ValueError('audio mismatch')
            result.append(trace(x.astype(float)/32768))
            offset += n+round(.54*sr)
        if offset!=len(audio):
            raise ValueError('audit offsets')
    return np.stack(result)


def bank_arrays(root):
    data, provenance = load(root)
    if provenance != json.loads((HERE/'units.json').read_text()):
        raise ValueError('different reference recordings')
    arrays = {}
    for b in BANKS[:2]:
        records = [r for r in provenance if r['bank']==b]
        # Absolute file identity only for blocking. Remove paths, semantic
        # names and record order before passing inputs to discovery.
        x = np.stack([trace(x) for row in data[b].values() for x in row.values()])
        groups = np.array([r['raw_sha256'] for r in records])
        arrays[b] = (x,groups)
    if set(arrays[BANKS[0]][1]) & set(arrays[BANKS[1]][1]):
        raise ValueError('overlapping sources')
    return arrays


def fit(x,groups):
    rng = np.random.default_rng(SEED+1)
    ix = rng.permutation(len(x))
    x = x[ix]
    _,g = np.unique(groups[ix],return_inverse=True)
    phases = rng.integers(x.shape[1],size=int(g.max()+1))
    null = np.stack([np.roll(z,phases[i],axis=0) for z,i in zip(x,g)])
    return {name:UrHASA.discover_f45(z,g,seed=SEED)
            for name,z in [('fit',x),('reversed',x[:,::-1]),('phase_null',null)]}


def predict(rule,x):
    return [[rule.measure(t),rule.deficit(t)] for t in x]


def run(root,folder,out):
    panels = bank_arrays(root)
    held = blind_audio(folder)
    if len(held)!=70:
        raise ValueError('incomplete panel')
    out.mkdir(exist_ok=True,parents=True)
    result = {'seed':SEED}
    for source,test in (BANKS[:2],BANKS[:2][::-1]):
        x,groups = panels[source]
        models = fit(x,groups)
        model = models['fit']
        result[source] = dict(test=test,source_files=len(set(groups)),
            models={name:asdict(m) for name,m in models.items()},
            opposite=predict(model,panels[test][0]),audition=predict(model,held))
    dest = out/'predictions.json'
    write(dest,result)
    print('Predictions',sha256(dest.read_bytes()).hexdigest())
    for b in BANKS[:2]:
        for name,m in result[b]['models'].items():
            print(b,name,m['bins'],m['index'],m['p'],m['threshold'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
