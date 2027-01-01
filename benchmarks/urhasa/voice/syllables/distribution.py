"""Post-selection divergence checks, with matched count-preserving nulls."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.cluster.vq import vq
from scipy.spatial.distance import jensenshannon
from scipy.signal import resample_poly
from .bank import HERE
from .codec import ladder, decode, pcm
from .discover import frames, grams


def evaluate(folder):
    study = json.loads((HERE/'hierarchy.json').read_text())
    centers = np.array(study['codebook'])
    targets = {k: [np.array(s) for s, row in zip(study['symbols'],study['panel'])
                   if row['split']==k] for k in ('fit','string')}
    choices = json.loads((HERE/'decisions.json').read_text())['decisions']
    for i in range(6):
        for mode in ('control','random','global','ordered','fixed','learned'):
            original = pcm(np.load(folder/f'{i}-{mode}.npy'))
            waves = {mode:original}
            if mode=='learned':
                waves.update({p.level:decode(p.payload) for p in ladder(original)})
                chosen = next(d['selected'] for d in choices if d['mode']==mode and d['request']==i)
                if chosen is not None:
                    waves['chosen'] = waves[mode if chosen=='full' else chosen]
            for key,raw in waves.items():
                signal = resample_poly(np.frombuffer(raw,'<i2')/32768,147,80)
                z,_,_ = frames(signal)
                targets.setdefault(key,[]).append(vq(z,centers)[0])
    def distribution(paths,k):
        counts = grams(paths,k)
        return np.average(counts,axis=0,weights=[len(p)-k+1 for p in paths])
    def divergences(reference,query):
        return [float(jensenshannon(distribution(reference,k), distribution(query,k),base=2)**2)
                for k in (1,2,3,4)]
    ref = targets['string']
    js = {key:divergences(ref,rows) for key, rows in targets.items()}
    selected = targets['chosen']
    rng = np.random.default_rng(81562)
    null = [divergences(ref,[rng.permutation(z) for z in selected]) for _ in range(39)]
    if not np.allclose(np.array(null)[:,0],js['chosen'][0],atol=1e-12,rtol=0):
        raise AssertionError("marginal changed")
    return dict(js_bits=js, shuffles=null,seed=81562)


if __name__=='__main__':
    print(json.dumps(evaluate(Path(sys.argv[1])),indent=2,allow_nan=False))
