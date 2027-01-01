"""Rebuild the original test, then evaluate restoration and learned envelope alternatives."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import rfft, irfft, next_fast_len

from signed_recursive_autoseed.reversible_voice.human.cycles import (
    restore, keep_detail, pcm, analysis, encode, Packet, SR)
from signed_recursive_autoseed.reversible_voice.human.edit import (
    edit, sources, VOWELS, steady, taper)
from signed_recursive_autoseed.reversible_voice.human.pilot import tone, distance_feature
from .learn import OUT, fit

PARENT = OUT.parent
TOL = 10


def checksum(x):
    return sha256(x.tobytes()).hexdigest()


def classify(y, centers):
    d = np.linalg.norm(centers - distance_feature(y), axis=1)
    return VOWELS[d.argmin()]


def project(y, goal, strength=1.0):
    # Transfer an inferred envelope on the rendered pitch clock. No target
    # waveform or reference from either observer. Preserve phase and local motion.
    n = next_fast_len(2*len(y))
    hz = np.linspace(0, SR/2, len(goal))
    ramp = np.clip((6500-hz)/1300, 0, 1)
    spectrum = rfft(y, n)
    gain = np.zeros_like(goal)
    out = y
    for rate in (1., .8, .6):
        gain = np.clip(gain + rate*(goal-steady(out)), -5.5, 5.5)
        g = np.interp(np.fft.rfftfreq(n, 1/SR), hz, strength*gain*ramp)
        out = irfft(spectrum*np.exp(g), n)[:len(y)]
    return taper(out)*(.88/max(abs(out)))


def setup(root):
    bank = sources(root)
    model, names, profiles, report = fit(bank)
    if len(names) != len(model.left):
        raise ValueError("unresolved primitive cannot be named")
    by_name = {v: profiles[i] for i, v in names.items()}
    old, seen, separate = {}, [], []
    for v in VOWELS:
        old[v] = np.mean([steady(Packet.load(encode(analysis(x), 8)).render())
                          for _, x in bank[v][:2]], 0)
        seen.append(np.mean([distance_feature(x/32768) for _, x in bank[v][:2]], 0))
        separate.append(distance_feature(bank[v][2][1]/32768))
    return bank, old, by_name, np.stack(seen), np.stack(separate)


def score(y, f, steps, target, length, refs):
    cents = float(1200*np.log2(tone(y)/f))
    labels = [classify(y, c) for c in refs]
    return dict(cents=round(cents, 6), labels=labels, n=len(y), sha=checksum(pcm(y)),
                passed=abs(cents-steps*100) <= TOL and len(y)==length and labels==[target]*2)


def generate(root, cache):
    cache.mkdir(parents=True, exist_ok=True)
    bank, old, profiles, *refs = setup(root)
    prior = json.loads((PARENT / 'results.json').read_text())['trials']['compound']
    effects = json.loads((PARENT / 'effects.json').read_text())['rows']
    rows = []
    for source, takes in bank.items():
        group, x = takes[3]
        f = tone(x/32768)
        packed = encode(analysis(x), 8)
        detail = keep_detail(x, packed)
        raw = restore(packed, detail)
        if not np.array_equal(raw, x):
            raise AssertionError("source rollback")
        (cache/f'{source}.delta').write_bytes(detail)
        (cache/f'{source}.8').write_bytes(packed)
        (cache/f'{source}.24').write_bytes(encode(analysis(raw), 24))
        for i, row in enumerate(prior):
            if row['group'] != group:
                continue
            steps = row['expected'][0]//100
            target = row['expected'][1]
            def save(label, y):
                np.save(cache/f'{i}_{label}.npy', y, allow_pickle=False)
                return score(y, f, steps, target, len(raw), refs)
            baseline = save('old', edit(Packet.load(packed), old, source, target, steps))
            expected_alt = effects[group]['alt'][' '.join(row['proposed'])][0]
            if ([baseline['cents'], baseline['labels'][0], baseline['n']] != row['observed']
                    or baseline['labels'][1] != expected_alt
                    or baseline['passed'] != row['both_release']):
                raise AssertionError(f'failed to reproduce row {i}')
            record = dict(id=i, group=group, source=source, target=target, steps=steps,
                          original_sha=checksum(x), old=baseline)
            if not baseline['passed']:
                p24 = Packet.load((cache/f'{source}.24').read_bytes())
                record['rank_only'] = save('rank_only', edit(p24, old, source, target, steps))
                for k, p in [(24, p24), (8, Packet.load(packed))]:
                    record[f'project{k}'] = save(f'project{k}', project(p.render(steps), profiles[target]))
                print(i, source, steps, target, *(record[k]['labels'] for k in
                      ('old', 'rank_only', 'project24', 'project8')), flush=True)
            rows.append(record)
            (cache/'renders.json').write_text(json.dumps(rows, indent=2, sort_keys=True)+'\n')
    if len(rows)!=40 or sum(r['old']['passed'] for r in rows)!=19:
        raise AssertionError("case set changed")


if __name__ == '__main__':
    generate(*map(Path, sys.argv[1:]))
