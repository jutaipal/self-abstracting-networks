"""Out-of-loop English speech diagnostic. Never controls singing or rollback."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from signed_recursive_autoseed.reversible_voice.human.edit import HERE
from signed_recursive_autoseed.reversible_voice.human.pilot import decimate
from signed_recursive_autoseed.reversible_voice.speech_critic import Critic, VOWELS
from .render import sources, OUT


def probe(root, cache):
    hashes = json.loads((HERE.parent/'vela_results/critic_hashes.json').read_text())
    for name, digest in hashes.items():
        if sha256((root/'acoustic'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    rows = json.loads((OUT/'renders.json').read_text())
    bank = sources(root)
    with closing(Critic(root/'acoustic', VOWELS)) as classify:
        raw = {v: classify(decimate(takes[3][1]/32768)) for v, takes in bank.items()}
        audit = []
        for row in rows:
            if row['old']['passed']:
                continue
            result = dict(id=row['id'], target=row['target'])
            for tag in ('old','project24','project8'):
                y = np.load(cache/f"{row['id']}_{tag}.npy")
                result[tag] = classify(decimate(y))
            audit.append(result)
    return dict(raw=raw, audit=audit)


if __name__ == '__main__':
    print(json.dumps(probe(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
