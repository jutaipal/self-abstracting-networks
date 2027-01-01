"""Closed three-release data loader for MIT voice-unit training."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import wave
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
BANKS = ('Matteo', 'Yin', 'Martin')
ONSETS = ('', 'b', 'g', 'm', 'n', 'p', 'r')
VOWELS = 'aeiou'
RATE = 24000


def checked(blob, digest):
    if sha256(blob).hexdigest() != digest:
        raise ValueError('release digest mismatch')
    return blob


def release(root, bank):
    if bank not in BANKS:
        raise ValueError('unreviewed voicebank')
    entry = json.loads((HERE/'sources.json').read_text())[bank]
    if entry['license'] != 'MIT':
        raise ValueError('unexpected license')
    result = {}
    for path, digest in entry['files'].items():
        result[path] = checked((Path(root)/bank/path).read_bytes(), digest)
    if result['LICENSE'] != (HERE/'notices'/(bank+'.txt')).read_bytes():
        raise ValueError('notice mismatch')
    return result


def clips(bank, files):
    if bank == 'Martin':
        for vowel in VOWELS:
            prefix = '_-' + ('ou' if vowel=='u' else vowel) + '-c3'
            takes = sorted(n for n in files if Path(n).name.startswith(prefix))
            if len(takes) != 4:
                raise ValueError('missing vowel recording')
            for i, name in enumerate(takes):
                yield str(i), vowel, name, files[name], 0., None
        return
    single, = (p for p in files if p.endswith('.zip'))
    with ZipFile(BytesIO(files[single])) as archive:
        if bank == 'Matteo':
            prefix = 'MATTEO_1.7/MATTEO_1.7/'
            lines = archive.read(prefix+'oto.ini').decode('cp932').splitlines()
            for c in ONSETS:
                wav = '_'.join(c+v for v in VOWELS)+'.wav'
                starts = []
                for v in VOWELS:
                    row, = [r for r in lines if r.startswith(wav+'='+c+v+',')]
                    starts.append(float(row.split(',')[1])/1000)
                if np.min(np.diff(starts)) < .3:
                    raise ValueError('overlapping onset offsets')
                raw = archive.read(prefix+wav)
                for i,v in enumerate(VOWELS):
                    yield c,v,wav,raw, max(0.,starts[i]-.055),starts[i]+.245
        elif bank == 'Yin':
            for c in ONSETS:
                for v in VOWELS:
                    name, = [s for s in archive.namelist() if Path(s).name==c+v+'.wav']
                    yield c,v,Path(name).name,archive.read(name),0.,None
        else:
            raise ValueError(bank)


def load(root):
    releases = {b:release(root,b) for b in BANKS}
    seen, provenance, panel = set(), [], {}
    for b, files in releases.items():
        rows = {}
        for c,v,name,raw,start,stop in clips(b,files):
            with wave.open(BytesIO(raw)) as f:
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (44100,1,2):
                    raise ValueError(name)
                pcm = np.frombuffer(f.readframes(f.getnframes()),'<i2')
            a = round(start*44100)
            z = len(pcm) if stop is None else min(len(pcm),round(stop*44100))
            digest = sha256(pcm[a:z].tobytes()).hexdigest()
            if digest in seen or z-a < 4410:
                raise ValueError('duplicate or truncated unit')
            seen.add(digest)
            x = resample_poly(pcm[a:z]/32768.,80,147)
            x -= x.mean()
            power = np.sqrt(np.convolve(x*x,np.ones(120)/120,mode='same'))
            active = np.flatnonzero(power>.055*power.max())
            if len(active)<600:
                raise ValueError('missing active vowel')
            lo,hi = max(0,active[0]-120), min(len(x),active[-1]+121)
            x = x[lo:hi]
            rows.setdefault(c,{})[v] = x
            provenance.append(dict(bank=b, row=c, vowel=v, path=name, raw_sha256=sha256(raw).hexdigest(),
                                   samples=[a,z], pcm_sha256=digest, crop=[int(lo),int(hi)]))
        if len(rows)!=(4 if b=='Martin' else 7) or any(''.join(row)!=VOWELS for row in rows.values()):
            raise ValueError('incomplete panel')
        panel[b] = rows
    if len(seen)!=90:
        raise ValueError('wrong panel size')
    return panel,provenance


if __name__ == '__main__':
    import sys
    print(json.dumps(load(sys.argv[1])[1],indent=2))
