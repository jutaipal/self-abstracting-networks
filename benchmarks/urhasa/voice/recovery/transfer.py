"""Two new pitch shifts, scored without best-of selection on the same five sources."""
from pathlib import Path
import json
import sys
from .render import setup, score, project, tone, Packet, analysis, encode, edit, VOWELS


def probe(root):
    bank, old, prototypes, *refs = setup(root)
    results = []
    for source, takes in bank.items():
        name, x = takes[3]
        p = Packet.load(encode(analysis(x), 8))
        f = tone(x/32768)
        for step in (-2, 2):
            base = p.render(step)
            for target in VOWELS:
                if source == target:
                    continue
                row = dict(source=source, target=target, group=name, step=step)
                for k, y in [('old', edit(p, old, source, target, step)),
                             ('project8', project(base, prototypes[target]))]:
                    row[k] = score(y, f, step, target, len(x), refs)
                results.append(row)
    return results


if __name__ == '__main__':
    print(json.dumps(probe(Path(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False))
