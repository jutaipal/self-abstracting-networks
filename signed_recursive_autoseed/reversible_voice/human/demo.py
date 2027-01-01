"""Re-render listening tests entirely from the archived packets and Flite."""
from pathlib import Path
import argparse
import hashlib
import json
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from .cycles import SR, Packet, encode, analysis, restore, pcm
from .edit import HERE, VOWELS, speech_examples, taper, edit


def export(path,items):
    chunks=[]
    index=[]
    for name,x,pause in items:
        start=sum(map(len,chunks))/SR
        x=taper(x)
        x=x*(.82/max(abs(x)))
        index.append(dict(clip=name,start=round(start,4),seconds=round(len(x)/SR,4)))
        chunks.extend([x,np.zeros(round(SR*pause))])
    samples=pcm(np.concatenate(chunks[:-1]))
    wavfile.write(path,SR,samples)
    return dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                duration=round(len(samples)/SR,4),examples=index)


def demos(out,folder=HERE/'results'):
    out.mkdir(exist_ok=True,parents=True)
    blob=(folder/'voice.npz').read_bytes()
    packet=Packet.load(blob)
    # Rendering edits does not use the restoration sidecar.
    with np.load(folder/'palette.npz',allow_pickle=False) as p:
        palette={v:p[v] for v in VOWELS}
    with TemporaryDirectory() as temp:
        refs=speech_examples(temp)

    def changed(v='a',steps=0,c=''):
        return edit(packet,palette,'a',v,steps,c,refs)

    edits=[('original pitch',changed(),.28),('minus three semitones',changed(steps=-3),.28),
           ('plus four semitones',changed(steps=4),.84)]
    for v in VOWELS:
        edits.append((v,changed(v),.20 if v!='u' else .84))
    for c,v in [('l','a'),('r','a'),('m','a'),('w','a'),('s','i'),('sh','o'),('k','u')]:
        edits.append((c+v,changed(v,0,c),.24))
    trial=export(out/'Vela-edits.wav',edits)
    # Only the listening ladder reads the original via lossless restoration.
    raw=restore(blob,(folder/'voice.delta').read_bytes())
    model=analysis(raw)
    ladder=[('human original',raw.astype(float)/32768,.26)]
    for k in [24,8,3,1,0]:
        ladder.append((f'rank {k}',Packet.load(encode(model,k)).render(),.24 if k else .65))
    ladder.append(('rollback to 8',packet.render(),0))
    stair=export(out/'Vela-ladder.wav',ladder)
    return [trial,stair]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(demos(args.out),indent=2))
