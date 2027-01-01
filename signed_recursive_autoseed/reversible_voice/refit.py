"""Rebuild learned controls from committed grids or a new manifest of isolated sounds."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from .controls import Controls, means
from .data import read
from .model import frames, Hierarchy

RESULTS = Path(__file__).with_name('results')


def from_manifest(manifest):
    with manifest.open() as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    seen, speakers = set(), {}
    groups = {}
    for r in rows:
        split,task = r['split'],r['task']
        if split not in ('train','dev','test') or task not in ('onset','vowel') or not r['speaker']:
            raise ValueError('invalid split, speaker or task')
        if speakers.setdefault(r['speaker'],split)!=split:
            raise ValueError('speaker crosses splits')
        if split=='test':
            continue
        x = read(manifest.parent/r['path'])
        key = sha256(x.astype('<f4').tobytes()).digest()
        if key in seen:
            raise ValueError('duplicate recording')
        seen.add(key)
        groups.setdefault((task,split),[]).append((frames(x,task=='onset'),r['label']))
    for task in ('onset','vowel'):
        if (task,'train') in groups:
            if (task,'dev') not in groups:
                raise ValueError('provide independent validation speakers')
            tr = groups[task,'train']
            dev = groups[task,'dev']
            if len(set(t[1] for t in tr))<2:
                raise ValueError('need at least two different labels for grounding')
            yield task,(np.stack([t[0] for t in tr]),np.stack([t[0] for t in dev]),
                        np.array([t[1] for t in tr]))


def rebuild(manifest=None,depth=3):
    overrides = dict(from_manifest(manifest)) if manifest else {}
    if manifest and not overrides:
        raise ValueError('no training audio')
    palettes = {}
    for task in ('onset','vowel'):
        if task in overrides:
            x,v,y = overrides[task]
        else:
            with np.load(RESULTS/(task+'_train.npz'),allow_pickle=False) as z:
                x,v,y = z['x'],z['dev'],z['y']
        h = Hierarchy().fit(x,v)
        palettes[task] = means(h,x,y,depth=depth)
    return Controls.ground(palettes['onset'],palettes['vowel'])


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--manifest',type=Path)
    ap.add_argument('--depth',type=int,choices=range(4),default=3)
    args = ap.parse_args()
    rebuild(args.manifest,args.depth).save(args.output)
