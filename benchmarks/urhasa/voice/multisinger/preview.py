"""Check each voted digest. Group the same edits by voice and embed the MIT notices."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.io import wavfile

from .data import BANKS, HERE, RATE


def preview(root):
    read = lambda name: json.loads((HERE/(name+'.json')).read_text())
    key = read('key')
    if key != json.loads((root/'key.json').read_text()):
        raise ValueError('audition order changed')
    sr,audio = wavfile.read(root/'audit.wav')
    if sr!=RATE or audio.dtype!='int16':
        raise ValueError('wave format')
    lengths = {(row['bank'],row['row'],row['vowel']):np.diff(row['crop']).item() for row in read('units')}
    segments = {}
    start = 0
    count = 0
    for (bank,row,v,target,digest),vote in zip(key,read('votes')['votes'],strict=True):
        end = start+lengths[bank,row,v]
        pcm = audio[start:end]
        if sha256(pcm.tobytes()).hexdigest()!=digest:
            raise ValueError('waveform changed')
        segments[bank,target] = pcm
        start = end+round(.48*RATE)
        count += int(vote==target)
    if start!=len(audio) or len(segments)!=12:
        raise ValueError('panel mismatch')
    out,index = [],{}
    for b in BANKS:
        index[b] = round(sum(map(len,out))/RATE,4)
        for t in 'eiou':
            out.extend([segments[b,t],np.zeros(round(.38*RATE),dtype='<i2')])
        out.append(np.zeros(round(.48*RATE),dtype='<i2'))
    path = root/'Three-voices.wav'
    wavfile.write(path,RATE,np.concatenate(out[:-2]))
    notices = ['Synthesis edits in order: Matteo V1.7 by Matteo Domolo, Yin Xinglan Japanese by Zaiyi, Martin by Vocobox. Changed vowels E I O U.']
    notices.extend((HERE/'notices'/(b+'.txt')).read_text() for b in BANKS)
    comment = ('\n\n'.join(notices)+'\0').encode()
    meta = b'INFOICMT'+struct.pack('<I',len(comment))+comment+b'\0'*(len(comment)%2)
    buf = path.read_bytes()+b'LIST'+struct.pack('<I',len(meta))+meta
    path.write_bytes(buf[:4]+struct.pack('<I',len(buf)-8)+buf[8:])
    return dict(heard=count,total=len(segments),starts=index,sha256=sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    print(json.dumps(preview(Path(sys.argv[1])),indent=2))
