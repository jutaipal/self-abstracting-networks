"""Export aligned measurements. Keep the acoustic code key out of fitting."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import random
import numpy as np

from signed_recursive_autoseed.reversible_voice.human.cycles import analysis, encode, Packet
from signed_recursive_autoseed.reversible_voice.human.edit import (
    VOWELS, edit, sources, steady)
from signed_recursive_autoseed.reversible_voice.human.pilot import compare, decimate, distance_feature, tone
from signed_recursive_autoseed.reversible_voice.speech_critic import Critic, VOWELS as PHONES


SEED = 71023
RANK = 8
SHIFTS = {"down": -3, "up": 4}


def observe(root, critic):
    bank = sources(root)
    packets = {name: Packet.load(encode(analysis(x), RANK))
               for items in bank.values() for name, x in items}
    # Only the first two takes per vowel define the editor and measurement references.
    palette = {v: np.mean([steady(packets[n].render()) for n, _ in bank[v][:2]], 0)
               for v in VOWELS}
    centers = np.stack([np.mean([distance_feature(x/32768) for _, x in bank[v][:2]], 0)
                        for v in VOWELS])
    # A separate set of references for the compound-only sensitivity analysis.
    separate = np.stack([distance_feature(bank[v][2][1]/32768) for v in VOWELS])
    codes = [f"k{i}" for i in range(7)]
    meanings = [*SHIFTS, *VOWELS]
    random.Random(SEED).shuffle(meanings)
    key = dict(zip(codes, meanings))
    singles = [(c,) for c in codes]
    compounds = [(p, v) for p in codes for v in codes
                 if key[p] in SHIFTS and key[v] in VOWELS]
    rows = {}
    for source, items in bank.items():
        for i, (name, x) in enumerate(items):
            p = packets[name]
            f = tone(x/32768)
            def measure(y):
                return [round(float(1200*np.log2(tone(y)/f)), 6), compare(y, centers), len(y)]

            def render(program):
                shift, vowel = 0, source
                for code in program:
                    op = key[code]
                    if op in SHIFTS:
                        shift = SHIFTS[op]
                    else:
                        vowel = op
                return edit(p, palette, source, vowel, shift)

            stage = ("fit", "fit", "single", "compound")[i]
            outputs = {" ".join(cs): render(cs) for cs in (compounds if i == 3 else singles)}
            rows[name] = dict(stage=stage, source=source, samples=len(x),
                              unchanged=measure(p.render()), raw=measure(x/32768),
                              effects={k: measure(y) for k, y in outputs.items()})
            if i == 3:
                def stress(y):
                    return [compare(y, separate), critic(decimate(y))]
                rows[name]["alt_raw"] = stress(x/32768)
                rows[name]["alt"] = {k: stress(y) for k, y in outputs.items()}
    return dict(seed=SEED, rank=RANK, key=key, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="directory containing box/")
    root = parser.parse_args().root
    with closing(Critic(root / "acoustic", PHONES)) as critic:
        print(json.dumps(observe(root, critic), indent=2, sort_keys=True, allow_nan=False))
