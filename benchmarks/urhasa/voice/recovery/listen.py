"""Shuffle errors, both edit depths and real/static controls before listening."""
import json
from pathlib import Path
import random
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from signed_recursive_autoseed.reversible_voice.human.cycles import (
    restore, analysis, encode, Packet, pcm)
from signed_recursive_autoseed.reversible_voice.human.edit import VOWELS, taper
from .render import checksum


def shuffled(cache):
    rows = json.loads((cache/'renders.json').read_text())
    items = []
    for r in rows:
        if r["old"]["passed"]:
            continue
        for name in ("old", "project24", "project8"):
            wave = np.load(cache/f"{r['id']}_{name}.npy")
            if checksum(pcm(wave)) != r[name]['sha']:
                raise ValueError("wrong render")
            items.append((name, r['id'], r['target'], wave))
    for v in VOWELS:
        x = restore((cache/f'{v}.8').read_bytes(), (cache/f'{v}.delta').read_bytes())
        items.append(("raw", None, v, x/32768))
        items.append(("static", None, v, Packet.load(encode(analysis(x), 0)).render()))
    random.Random(1302017).shuffle(items)
    key = []
    for i in range(0, len(items), 8):
        block = []
        for method, idx, vowel, y in items[i:i+8]:
            y = resample_poly(taper(y), 80, 147)
            block.extend([y*(.8/max(abs(y))), np.zeros(4800)])
            key.append(dict(method=method, id=idx, target=vowel))
        wavfile.write(cache/f'blind{i//8}.wav', 24000, pcm(np.concatenate(block[:-1])))
    (cache/'key.json').write_text(json.dumps(key, indent=2)+'\n')


if __name__ == '__main__':
    shuffled(Path(sys.argv[1]))
