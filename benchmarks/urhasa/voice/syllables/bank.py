"""Pinned Milk Japanese exercise manifest and local loader for the singing synthesizer."""
from pathlib import Path
from hashlib import sha256
import json
import wave
import numpy as np

HERE = Path(__file__).resolve().parent
SR = 44100
SEED = 81031


def read(root, name):
    with wave.open(str(root/name)) as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (SR, 2, 1):
            raise ValueError(name)
        return np.frombuffer(f.readframes(f.getnframes()), '<i2').astype(float)/32768


def split(name):
    pitch, tail = name.split('/')
    new = tail.split('_')[0].endswith('e')
    if pitch == 'D4':
        return 'both' if new else 'pitch'
    return 'string' if new else 'fit'


def reference(root, name):
    pitch, tail = name.split('/')
    lines = (root/pitch/'oto.ini').read_text().splitlines()
    t = []
    for l in lines:
        if l.startswith(tail+'='):
            a = l.split(',')
            if a[0].endswith(' R'+pitch):
                continue
            t.append(float(a[1])+float(a[4]))
    return sorted(t)


def make_manifest(root):
    paths = []
    for pitch in ('F3', 'A3', 'D4'):
        for c in ('k','m','n','p','r','s','sh','t'):
            for pattern in ('aaiauea','eeuoeoo','iiuaeie','uuioaoi'):
                if pitch == 'D4' and pattern[0] in 'iu':
                    continue
                paths.append(pitch+'/'+'_'.join(c+v for v in pattern)+'.wav')
    np.random.default_rng(SEED).shuffle(paths)
    return [dict(path=p, sha256=sha256((root/p).read_bytes()).hexdigest(),
                 split=split(p), marks=reference(root, p)) for p in paths]


def load(root):
    items = json.loads((HERE/'manifest.json').read_text())
    for r in items:
        if sha256((root/r['path']).read_bytes()).hexdigest() != r['sha256']:
            raise ValueError("unexpected exercise "+r['path'])
    return items, [read(root, r['path']) for r in items]


if __name__ == '__main__':
    import sys
    print(json.dumps(make_manifest(Path(sys.argv[1])), indent=2))
