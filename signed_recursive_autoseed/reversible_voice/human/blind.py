"""One ordering-blind model listening check, with a committed key digest."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import secrets
import numpy as np
from scipy.io import wavfile
from .cycles import SR, Packet, pcm, encode, analysis
from .edit import sources, VOWELS, RANK, edit, speech_examples, HERE

CLASSES = ('l','r','m','w','s','sh','t','k')


def create(root,work,seed):
    work.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    speech=speech_examples(root/'speech')
    with np.load(HERE/'results/palette.npz',allow_pickle=False) as z:
        palette={v:z[v] for v in VOWELS}
    bank=sources(root)
    trials=[]
    # Two balanced onset blocks. No identity vowel edits and no target waveform.
    for i,(src,shift) in enumerate([('i',-3),('o',4)]):
        packet=Packet.load(encode(analysis(bank[src][-1][1]),RANK))
        vs=[v for v in VOWELS if v!=src]*2
        rng.shuffle(vs)
        ys=[]
        for c,v in zip(rng.permutation(CLASSES),vs,strict=True):
            y=edit(packet,palette,src,v,shift,c,speech)
            ys.extend([y,np.zeros(round(.32*SR))])
            trials.append(dict(source=src,shift=shift,onset=str(c),vowel=v))
        wavfile.write(work/f'blind{i}.wav',SR,pcm(np.concatenate(ys)))
    data=json.dumps(dict(seed=seed,trials=trials),sort_keys=True,indent=2)+'\n'
    (work/'key.json').write_text(data)
    print(sha256(data.encode()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--seed',type=int)
    a=p.parse_args()
    create(a.data,a.work,secrets.randbits(48) if a.seed is None else a.seed)
