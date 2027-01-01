"""Discover vowel contexts across repetitions, with pitch as a nuisance."""
from pathlib import Path
import sys
import json
from collections import Counter
import numpy as np
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from san.hasa.urhasa import UrHASA
from .bank import read, HERE


def spectrum(y, frames):
    samples = resample_poly(y,80,147)
    indices = frames[:,None]*240 + np.arange(600,3600)
    seg = np.pad(samples,(0,3600))[indices]
    z = np.lib.stride_tricks.sliding_window_view(seg,960,axis=1)[:,::240]
    mag = np.abs(np.fft.rfft(z*np.hanning(960),2048,axis=-1))
    env = gaussian_filter1d(mag.mean(1), 12, axis=1)
    x = np.log(np.maximum(env[:,12:424:5],1e-5))
    return x-x.mean(1,keepdims=True)


def checked_training(result, original, manifest):
    ids = [i for i,r in enumerate(result['panel']) if r['split']=='fit']
    if len(ids) != 48 or ids != original['train'] or len(set(ids)) != len(ids):
        raise ValueError("different training rows")
    for i in ids:
        if any(result['panel'][i][k]!=manifest[i][k] for k in ('path','sha256','split')):
            raise ValueError("recording identity changed")
    return ids


def induce(root, result):
    # Positional correspondence between parallel rows is supplied. Use the
    # most frequent inferred row length only to exclude unalignable tracks.
    panels = {}
    train = checked_training(result, json.loads((HERE/'first.json').read_text()),
                            json.loads((HERE/'manifest.json').read_text()))
    for i in train:
        r = result['panel'][i]
        from hashlib import sha256
        if sha256((root/r['path']).read_bytes()).hexdigest() != r['sha256']:
            raise ValueError("recording contents changed")
        peaks = np.array(result['peaks'][i])
        panels.setdefault(r['block'], []).append((i,spectrum(read(root,r['path']),peaks)))
    common = Counter(len(z) for block in panels.values() for _,z in block).most_common(1)[0][0]
    pitch_means, lines, blocks = {}, {}, {}
    for panel, pairs in panels.items():
        good = [(i,z) for i,z in pairs if len(z)==common]
        lines.update(good)
        blocks[panel] = np.median([z for _,z in good],axis=0)
    patterns = sorted({b[-1] for b in blocks})
    for pitch in ('A3','F3'):
        z = np.vstack([blocks[pitch+p] for p in patterns])
        pitch_means[pitch] = z-z.mean(0)
    x,y = pitch_means.values()
    shared = (x+y)/2
    model = UrHASA.primitives(shared, .75*shared+.25*x, minimum=2,floor=.12)
    order = np.array(model.groups)
    names, contexts = {}, {}
    for i in sorted(lines):
        p = result['panel'][i]
        ix = patterns.index(p['block'][-1])*common
        ids = order[ix:ix+common]
        target = [w[-1] for w in Path(p['path']).stem.split('_')]
        contexts[i] = ids.tolist()
        for c,t in zip(ids,target):
            names.setdefault(int(c),Counter())[t] += 1
    return dict(verified=len(train), groups=names,contexts=contexts,curve=model.curve, sequence=order.tolist(),
                aligned=len(lines), slot_count=common, patterns=patterns)


if __name__=='__main__':
    print(json.dumps(induce(Path(sys.argv[1]),json.loads((HERE/'hierarchy.json').read_text())),indent=2))
