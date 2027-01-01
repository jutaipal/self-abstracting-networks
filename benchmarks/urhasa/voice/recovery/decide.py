"""Apply the existing H-ASA perceptual controller to the learned edit ladder."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
from san.hasa import DetailPacket, backtrack_perceptual
from signed_recursive_autoseed.reversible_voice.human.cycles import (
    Packet, keep_detail, restore, pcm)
from .render import OUT, checksum, score, sources, VOWELS, distance_feature, tone


def reveal(cache):
    votes = json.loads((OUT/'votes.json').read_text())
    items = json.loads((cache/'key.json').read_text())
    ratings = " ".join(votes['groups']).split()
    if len(items) != len(ratings) or len(items) != 73:
        raise ValueError("wrong listening batch")
    for item, v in zip(items, ratings):
        item.update(heard=v[0], quality=v[1],
                    accepted=v[0] == item["target"] and v[1] == "H")
    return items


def decide(root, cache):
    items = reveal(cache)
    lookup = {(i['id'], i['method']): i for i in items if i['id'] is not None}
    rows = json.loads((cache/'renders.json').read_text())
    if rows != json.loads((OUT/'renders.json').read_text()):
        raise ValueError('candidate records changed')
    bank = sources(root)
    refs = [np.stack([np.mean([distance_feature(x/32768) for _, x in bank[v][:2]], 0)
                      for v in VOWELS]),
            np.stack([distance_feature(bank[v][2][1]/32768) for v in VOWELS])]
    decisions = []
    for r in rows:
        i, v = r['id'], r['source']
        original = bank[v][3][1]
        if checksum(original) != r['original_sha']:
            raise ValueError("wrong original")
        if r['old']['passed']:
            if checksum(pcm(np.load(cache/f'{i}_old.npy'))) != r['old']['sha']:
                raise ValueError("old passing render changed")
            decisions.append(dict(id=i, selected="old", sha=r['old']['sha']))
            continue
        # Undo the old edit by restoring the source before applying any replacement.
        x = restore((cache/f'{v}.8').read_bytes(), (cache/f'{v}.delta').read_bytes())
        if not np.array_equal(x, original):
            raise ValueError("source restoration failed")
        f = tone(x/32768)

        def ladder():
            for k in (24, 8):
                payload = (cache/f'{v}.{k}').read_bytes()
                yield DetailPacket(str(k), payload, keep_detail(x, payload))

        def method(payload):
            return 'project'+str(Packet.load(payload).rank)

        def acoustic(payload):
            tag = method(payload)
            y = np.load(cache/f'{i}_{tag}.npy')
            measured = score(y, f, r['steps'], r['target'], len(x), refs)
            if measured != r[tag]:
                raise AssertionError('changed proposal')
            return measured['passed']

        def listen(payload):
            return lookup[i, method(payload)]['accepted']

        result = backtrack_perceptual(
            original.tobytes(), ladder(), restore=lambda b, d: restore(b, d).tobytes(),
            listen=listen, invariants={'pitch duration vowel': acoustic})
        chosen = method(result.selected.payload) if result.selected else 'original'
        decisions.append(dict(id=i, selected=chosen, trace=[asdict(s) for s in result.trace],
                              sha=r['original_sha'] if chosen=='original' else r[chosen]['sha']))

    summary = {}
    for method in sorted({r['method'] for r in items}):
        panel = [r for r in items if r['method'] == method]
        summary[method] = dict(n=len(panel), correct=sum(t['target']==t['heard'] for t in panel),
                               accepted=sum(t['accepted'] for t in panel),
                               ratings=dict(Counter(t['quality'] for t in panel)))
    return dict(summary=summary, selected=dict(Counter(t['selected'] for t in decisions)),
                decisions=decisions, unblinded=items)


if __name__ == '__main__':
    print(json.dumps(decide(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
