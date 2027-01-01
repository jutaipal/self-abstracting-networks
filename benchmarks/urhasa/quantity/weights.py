"""Portable, pickle-free archive for the selected checkpoints. Bitwise validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fit import KINDS, Encoder, state_hash
from terrain import SEEDS

DEST = Path('results')
VARIANTS = KINDS+('diverse',)


def export(cache):
    for s in SEEDS:
        pack = {}
        for name in VARIANTS:
            state = torch.load(cache/f'{s}_{name}.pt',map_location='cpu',weights_only=True)
            for k,v in state.items():
                pack[f'{name}/{k}'] = v.numpy()
        np.savez_compressed(DEST/f'{s}_weights.npz',**pack)


def verify(cache=None):
    if cache:
        cache.mkdir(parents=True,exist_ok=True)
    for s in SEEDS:
        with np.load(DEST/f'{s}_weights.npz',allow_pickle=False) as z:
            for name in VARIANTS:
                state = {k.split('/',1)[1]:torch.from_numpy(z[k]) for k in z if k.startswith(name+'/')}
                h = json.loads((DEST/f'{s}_{name}.json').read_text())['sha256']
                assert h==state_hash(state)
                Encoder(name!='no_position').load_state_dict(state,strict=True)
                if cache:
                    torch.save(state,cache/f'{s}_{name}.pt')
    print(len(SEEDS)*len(VARIANTS),'selected checkpoints verified')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument('--export',type=Path)
    g.add_argument('--restore',type=Path)
    a = p.parse_args()
    if a.export:
        export(a.export)
    verify(a.restore)
