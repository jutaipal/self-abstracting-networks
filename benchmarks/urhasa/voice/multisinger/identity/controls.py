"""Secondary challenge after the primary key was opened. Do not pool the two."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.io import wavfile
from .whole import load, BANKS, RATE, SEED, save
from .continuous import basis, encode, decode


def run(root,out):
    rows,waves=load(root)
    index=json.loads((out/'steps.json').read_text())
    panel={name for name,*_ in json.loads((out/'key.json').read_text())}
    plays=[]
    for bank in BANKS:
        b=basis([x for r,x in zip(rows,waves) if r['bank']!=bank])
        if sha256(b.tobytes()).hexdigest()!=index['folds'][bank]['digest']:
            raise ValueError('changed transform')
        for r,x in zip(rows,waves):
            name=r['local']
            if r['bank']!=bank or name not in panel:
                continue
            levels=['3']
            if r['c'] in {'b','p'}:
                levels.append('source')
            if name=='Kumi-ra.wav':
                levels.extend(['220','168'])
            expected={str(v['k']):v['pcm'] for v in index['cases'][name]['ladder']}
            for level in levels:
                y=x if level=='source' else decode(encode(x,b,int(level)),b)
                h=sha256(y.tobytes()).hexdigest()
                if level!='source' and expected[level]!=h:
                    raise ValueError('changed control')
                plays.append((name,level,h,y))
    if len(plays)!=32:
        raise ValueError('missing control')
    key=[]
    for j,i in enumerate(np.random.default_rng(SEED+111).permutation(len(plays))):
        name,level,h,y=plays[i]
        key.append([name,level,h])
        wavfile.write(out/f'check-{j:02d}.wav',RATE,y)
    save(out/'controls.json',key)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
