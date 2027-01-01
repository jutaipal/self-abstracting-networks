"""Enforce the motion veto and export a hash-checked, reversible decision manifest."""
from hashlib import sha256
from dataclasses import asdict
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.io import wavfile

from san.hasa import DetailPacket, backtrack_perceptual
OUT = Path(__file__).resolve().parent


def verify_motion(trial_id, measured, stored):
    """UR-V01. Compare ID and complete measurements, including the PCM hash."""
    if stored.get('id') != trial_id:
        raise AssertionError("wrong motion trial")
    if 'id' in measured or stored != dict(measured, id=trial_id):
        raise AssertionError("changed score")


def load(name):
    return json.loads((OUT/name).read_text())


def write_audio(path, items):
    """WAV with embedded Vocobox notice and explicit separation of isolated trials."""
    from signed_recursive_autoseed.reversible_voice.human.edit import HERE
    from .render import SR, taper, pcm
    chunks, index = [], []
    for label, y, pause in items:
        index.append([label, round(sum(map(len, chunks))/SR, 4)])
        y = taper(y)
        chunks.extend([pcm(.80*y/max(abs(y))), np.zeros(round(SR*pause), dtype='<i2')])
    wavfile.write(path, SR, np.concatenate(chunks[:-1]))
    notice = (HERE/'VOCObox-LICENSE.txt').read_bytes() + b'\0'
    field = b'INFOICMT' + struct.pack('<I', len(notice)) + notice + b'\0'*(len(notice)%2)
    audio = path.read_bytes() + b'LIST' + struct.pack('<I', len(field)) + field
    path.write_bytes(audio[:4] + struct.pack('<I', len(audio)-8) + audio[8:])
    return dict(file=path.name, sha=sha256(path.read_bytes()).hexdigest(), index=index)


def finalize(root, cache, out):
    from signed_recursive_autoseed.reversible_voice.human.cycles import keep_detail
    from .render import pcm, checksum, sources, restore, score, tone, distance_feature, VOWELS
    bank = sources(root)
    out.mkdir(exist_ok=True, parents=True)
    rows = load('renders.json')
    before = load('decisions.json')['decisions']
    records = load('motion.json')
    motion = {r['id']: r for r in records}
    if len(records) != len(motion) or set(motion) != {
            r['id'] for r in before if r['selected'] == 'original'}:
        raise ValueError("motion panel ID mismatch")
    key = json.loads((cache/'motion-key.json').read_text())
    if key != load("motion-key.json"):
        raise ValueError("listening key changed")
    ratings = ' '.join(load('motion-votes.json')['groups']).split()
    if len(ratings)!=19 or len(key)!=19:
        raise ValueError("incomplete motion listening panel")
    for trial, vote in zip(key, ratings):
        trial.update(heard=vote[0], rating=vote[1], accepted=vote==trial['target']+'H')
    votes = {s['id']: s for s in key if s['method']=='motion'}
    refs = [np.stack([np.mean([distance_feature(x/32768) for _, x in bank[v][:2]], 0)
                      for v in VOWELS]),
            np.stack([distance_feature(bank[v][2][1]/32768) for v in VOWELS])]
    decisions, accepted = [], []

    def read(i, tag):
        y = np.load(cache/f'{i}_{tag}.npy')
        expected = motion[i] if tag == 'motion' else rows[i][tag]
        if checksum(pcm(y)) != expected['sha']:
            raise AssertionError("waveform changed")
        return y

    for r, previous in zip(rows, before, strict=True):
        i, source, target = r['id'], r['source'], r['target']
        if previous['id'] != i or i != len(decisions):
            raise ValueError("wrong decision index")
        selected = previous['selected']
        raw = bank[source][-1][1]
        entry = dict(id=i, source=source, target=target, steps=r['steps'])
        if selected == 'original':
            if votes[i]['target'] != target:
                raise AssertionError("wrong trial")
            payload = (cache/f'{source}.24').read_bytes()
            proposal = DetailPacket('24-motion', payload, keep_detail(raw, payload))
            y = read(i, 'motion')
            measured = score(y, tone(raw/32768), r['steps'], target, len(raw), refs)
            verify_motion(i, measured, motion[i])
            result = backtrack_perceptual(
                raw.tobytes(), [proposal], restore=lambda b,d: restore(b,d).tobytes(),
                listen=lambda _: votes[i]['accepted'],
                invariants={'pitch duration vowel': lambda _: measured['passed']})
            entry['retry'] = asdict(result.trace[0])
            if result.selected:
                selected = 'motion'
        if selected == 'original':
            entry.update(state='abstain', rollback_sha=checksum(raw))
        else:
            y = read(i, selected)
            entry.update(state=selected, sha=checksum(pcm(y)))
            if selected != 'old':
                accepted.append((f'{i} {target}', y, .35))
        decisions.append(entry)

    # Three successful comparisons and an audible failure. Human references
    # are unshifted third takes and never enter the editing path.
    items = []
    for i in (8, 38, 2, 24):
        v = rows[i]['target']
        tag = decisions[i]['state']
        if tag == 'abstain':
            tag = 'motion'
        items.extend([(f'{i} {v} reference', bank[v][2][1]/32768, .24),
                      (f'{i} old', read(i, 'old'), .24),
                      (f'{i} {decisions[i]["state"]}', read(i, tag), .85)])
    previews = [write_audio(out/'Vela-vowel-comparison.wav', items),
                write_audio(out/'Vela-17-repairs.wav', accepted)]
    return dict(choices=decisions, auditions=key, audio=previews)


if __name__ == '__main__':
    print(json.dumps(finalize(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
