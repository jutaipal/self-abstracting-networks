"""One predeclared fallback. Restore a learned within-vowel trajectory."""
from pathlib import Path
import sys
import random
import json
import numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile
from scipy.interpolate import interp1d
from scipy.fft import rfft, irfft

from signed_recursive_autoseed.reversible_voice.human.edit import segment, invert, rms, NFFT
from .render import (fit, score, OUT, sources, VOWELS, distance_feature, tone, taper,
                     pcm, restore, Packet, checksum)

KNOTS = 24
SEED = 1074397


def smooth_curve(y):
    """Normalised log spectrum with the attack and release, in duration coordinates."""
    f, t, z, s = segment(y/rms(y))
    grid = np.linspace(0, t[-1], KNOTS)
    w = np.exp(-.5*((t[:, None]-grid[None, :])/(.6*grid[1]))**2)
    return s @ (w / w.sum(0))


def animate(y, goal):
    f, t, spec, observed = segment(y/rms(y))
    # Keep fine motion. Replace the slower evolution in the voiced band.
    desired = interp1d(np.linspace(t[0], t[-1], KNOTS), goal, axis=1)(t)
    source = interp1d(np.linspace(t[0], t[-1], KNOTS), smooth_curve(y), axis=1)(t)
    band = np.clip((6500 - f[:, None])/1300, 0, 1)
    gain = np.clip(desired - source, -5.5, 5.5) * band
    # A short minimum-phase filter per frame reduces pre-echo at transitions.
    cep = irfft(gain, n=NFFT, axis=0)
    cep[1:NFFT//2] *= 2
    cep[NFFT//2+1:] = 0
    shaped = invert(spec*np.exp(rfft(cep, axis=0)), len(y))
    return taper(shaped)*(.88/max(abs(shaped)))


def generate(root, cache):
    bank = sources(root)
    model, names, profiles, report = fit(bank)
    lookup = {name: x for takes in bank.values() for name, x in takes[:2]}
    curves = np.stack([smooth_curve(lookup[name]/32768) for name in report['order']])
    goals = {v: curves[np.array(model.groups)==i].mean(0) for i, v in names.items()}
    refs = [np.stack([np.mean([distance_feature(x/32768) for _, x in bank[v][:2]], 0)
                      for v in VOWELS]),
            np.stack([distance_feature(bank[v][2][1]/32768) for v in VOWELS])]
    before = json.loads((OUT/'decisions.json').read_text())['decisions']
    records = json.loads((OUT/'renders.json').read_text())
    rows, items = [], []
    for r in records:
        i, v = r['id'], r['source']
        if before[i]['selected'] != 'original':
            continue
        raw = restore((cache/f'{v}.8').read_bytes(), (cache/f'{v}.delta').read_bytes())
        if checksum(raw) != r['original_sha']:
            raise AssertionError("bad source")
        p = Packet.load((cache/f'{v}.24').read_bytes())
        wave = animate(p.render(r['steps']), goals[r['target']])
        rec = score(wave, tone(raw/32768), r['steps'], r['target'], len(raw), refs)
        rows.append(dict(id=i, **rec))
        np.save(cache/f'{i}_motion.npy', wave)
        items.extend([('motion', i, r['target'], wave),
                      ('repeat', i, r['target'], np.load(cache/f'{i}_project24.npy'))])
    for v in VOWELS:
        items.append(('reference', None, v, bank[v][2][1]/32768))
    random.Random(SEED).shuffle(items)
    key = []
    for j in range(0, len(items), 7):
        chunk = []
        for method, i, v, wave in items[j:j+7]:
            x = resample_poly(taper(wave), 80, 147)
            chunk.extend([x*(.8/max(abs(x))), np.zeros(4800)])
            key.append(dict(method=method, id=i, target=v))
        wavfile.write(cache/f'motion{j//7}.wav', 24000, pcm(np.concatenate(chunk[:-1])))
    (cache/'motion-key.json').write_text(json.dumps(key, indent=2)+'\n')
    print(json.dumps(rows, indent=2, sort_keys=True))


if __name__ == '__main__':
    generate(*map(Path, sys.argv[1:]))
