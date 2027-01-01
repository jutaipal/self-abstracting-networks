"""Unmask the frozen listener votes, validating every PCM digest before export."""
import json
from hashlib import sha256
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.io import wavfile
from .derive import HERE, PREVIOUS
from ..data import ONSETS, BANKS, RATE


def unmask(folder,name):
    sr,audio = wavfile.read(folder/(name+'.wav'))
    if sr!=RATE or audio.dtype!='int16' or audio.ndim!=1:
        raise ValueError('expected original 24 kHz mono PCM')
    key,offsets = [json.loads((folder/(name+'-'+suffix+'.json')).read_text())
                   for suffix in ('key','offsets')]
    votes = json.loads((HERE/('votes-'+name+'.json')).read_text())['votes']
    rows,clips = [],{}
    for (b,m,t,h),(a,n),vote in zip(key,offsets,votes,strict=True):
        x = audio[a:a+n]
        if sha256(x.tobytes()).hexdigest()!=h or (b,m,t) in clips:
            raise ValueError('wrong or duplicate trial')
        grade,heard = vote.split()
        rows.append([b,m,t,heard,grade,heard==t])
        clips[b,m,t] = x
    if len(clips)!=24:
        raise ValueError('incomplete panel')
    summary = {}
    for method in sorted({r[1] for r in rows}):
        group = [r for r in rows if r[1]==method]
        summary[method] = dict(hits=sum(r[-1] for r in group),
                               human=sum(r[4]=='H' for r in group), n=len(group))
    return clips,dict(rows=rows,scores=summary)


def export(folder):
    blocks,parts,report = [],[],{}
    for name,contexts,targets,comparators in [('v',BANKS,'eiou',('fixed','family')),
                                               ('c','ao',ONSETS[1:],('pooled','family'))]:
        clips,report[name] = unmask(folder,name)
        for b in contexts:
            blocks.append([round(sum(map(len,parts))/RATE,4),b])
            for t in targets:
                for mode in comparators:
                    parts.extend([clips[b,mode,t],np.zeros(round(.22*RATE),dtype='<i2')])
                parts.append(np.zeros(round(.32*RATE),dtype='<i2'))
            parts.append(np.zeros(round(.4*RATE),dtype='<i2'))
    path = folder/'Unseen-voices-AB.wav'
    wavfile.write(path,RATE,np.concatenate(parts[:-3]))
    note = ['Paired synthesis, baseline then learned families. Vowels E I O U on Matteo by Matteo Domolo, Yin Xinglan by Zaiyi, and Martin by Vocobox. Then B G M N P R onto A and O on Martin.']
    note.extend((PREVIOUS/'notices'/(b+'.txt')).read_text() for b in BANKS)
    comment = ('\n\n'.join(note)+'\0').encode()
    meta = b'INFOICMT'+struct.pack('<I',len(comment))+comment+b'\0'*(len(comment)%2)
    buf = path.read_bytes()+b'LIST'+struct.pack('<I',len(meta))+meta
    path.write_bytes(buf[:4]+struct.pack('<I',len(buf)-8)+buf[8:])
    report.update(start_seconds=blocks,sha256=sha256(path.read_bytes()).hexdigest(),
                  columns=['bank_or_vowel','method','target','heard','quality','correct'])
    return report


if __name__=='__main__':
    print(json.dumps(export(Path(sys.argv[1])),indent=2))
