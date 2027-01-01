"""Audited edits and missing-attack controls. Never export raw bank recordings."""
import json
from hashlib import sha256
from pathlib import Path
import struct
import sys
import numpy as np
from scipy.io import wavfile

from ..data import BANKS,RATE,ONSETS
from .derive import PREVIOUS
from .joint import run


def make(folder):
    report = run(folder)
    key = json.loads((folder/'audit-key.json').read_text())
    selected = {}
    for i,(mode,b,c,t,h,n) in enumerate(key):
        if mode not in ('prior_cv','mute','synth'):
            continue
        _,audio = wavfile.read(folder/f'check-{i//6:02d}.wav')
        start = sum(k[-1]+round(.54*RATE) for k in key[(i//6)*6:i])
        x = audio[start:start+n]
        if sha256(x.tobytes()).hexdigest()!=h:
            raise ValueError('changed stimulus')
        selected[mode,b,c+t] = (x,i)
    parts,blocks = [],[]
    for b,mode in [('Matteo','prior_cv'),('Matteo','mute'),('Yin','prior_cv'),
                   ('Yin','mute'),('Martin','synth')]:
        start = round(sum(map(len,parts))/RATE,4)
        seq = [c+('o' if b=='Martin' else 'io'[j%2]) for j,c in enumerate(ONSETS[1:])]
        heard = []
        for target in seq:
            x,i = selected[mode,b,target]
            parts.extend([x,np.zeros(round(.34*RATE),dtype='<i2')])
            heard.append(report['cases'][i]['heard'])
        blocks.append(dict(bank=b,mode=mode,start=start,intended=seq,heard=heard))
        parts.append(np.zeros(round(.58*RATE),dtype='<i2'))
    path = folder/'Consonant-check.wav'
    wavfile.write(path,RATE,np.concatenate(parts[:-2]))
    notice = ['Edited BI GO MI NO PI RO, then cut attacks for each of Matteo by Matteo Domolo and Yin Xinglan by Zaiyi. Synthesized BO GO MO NO PO RO on Martin by Vocobox last.']
    notice.extend((PREVIOUS/'notices'/(b+'.txt')).read_text() for b in BANKS)
    comment = ('\n\n'.join(notice)+'\0').encode()
    meta = b'INFOICMT'+struct.pack('<I',len(comment))+comment+b'\0'*(len(comment)%2)
    buf = path.read_bytes()+b'LIST'+struct.pack('<I',len(meta))+meta
    path.write_bytes(buf[:4]+struct.pack('<I',len(buf)-8)+buf[8:])
    return dict(blocks=blocks,sha256=sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    print(json.dumps(make(Path(sys.argv[1])),indent=2))
