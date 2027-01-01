"""Render the randomized comparison. Keep the key separate until the ratings freeze."""
from pathlib import Path
import json
from hashlib import sha256
import sys
import random
import numpy as np
from scipy.io import wavfile
from .codec import pcm, ladder, decode, restore, RATE

ORDER_SEED = 294823


def panel(folder):
    bank = {}
    for i in range(6):
        for mode in ('learned','fixed','random','control'):
            samples = np.load(folder/f'{i}-{mode}.npy')
            original = pcm(samples)
            candidates = [('full',original)]
            if mode in ('learned','fixed'):
                for p in ladder(original):
                    if restore(p.payload, p.detail)!=original:
                        raise AssertionError("restoration")
                    candidates.append((p.level,decode(p.payload)))
            for level, raw in candidates:
                digest = sha256(raw).hexdigest()
                if digest not in bank:
                    bank[digest] = (raw,[])
                bank[digest][1].append([i,mode,level])
    codes = sorted(bank)
    random.Random(ORDER_SEED).shuffle(codes)
    key = []
    for j in range(0,len(codes),3):
        part = []
        for digest in codes[j:j+3]:
            raw, tags = bank[digest]
            y = np.frombuffer(raw,'<i2').astype(float)
            key.append(dict(sha=digest,entries=tags))
            part.extend([y*(24000/max(abs(y))),np.zeros(round(.50*RATE))])
        wavfile.write(folder/f'panel-{j//3}.wav', RATE, np.rint(np.concatenate(part[:-1])).astype('<i2'))
    (folder/'key.json').write_text(json.dumps(key,indent=2)+'\n')
    print(len(key),"distinct waveforms")


if __name__=='__main__':
    panel(Path(sys.argv[1]))
