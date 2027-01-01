"""Supplementary listening, restricted to disagreement cases. No re-fitting."""
from pathlib import Path
import sys
import json
import random
import numpy as np
from scipy.io import wavfile
from .synth import build, combine, HERE
from .codec import RATE, pcm
from hashlib import sha256

SEED = 6281


def compare(root, folder):
    bank,_ = build(root)
    rows = json.loads((HERE/'more.json').read_text())
    diff = [i for i,r in enumerate(rows) if r['learned']['slots']!=r['fixed']['slots']]
    rng = random.Random(SEED)
    indices = rng.sample(diff,9)
    items = [(i,k) for i in indices for k in ('fixed','learned')]
    rng.shuffle(items)
    key = []
    for j in range(0,len(items),3):
        block = []
        for i,k in items[j:j+3]:
            path = [bank[z] for z in rows[i][k]['slots']]
            y,_ = combine(path)
            block.extend([y,np.zeros(RATE//2)])
            key.append(dict(id=i,method=k,sha=sha256(pcm(y)).hexdigest()))
        wavfile.write(folder/f'extra-{j//3}.wav',RATE,np.frombuffer(pcm(np.concatenate(block[:-1])),'<i2'))
    (folder/'extra-key.json').write_text(json.dumps(key,indent=2)+'\n')


if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
