"""Additional count check with extra recordings. Never used for synthesis."""
import json
from pathlib import Path
import sys
import numpy as np

from .learn import views, extend, sources, UrHASA, SEED


def examine(bank):
    rows = [(v, name, *views(x/32768)) for v, takes in bank.items() for name, x in takes[:3]]
    rng = np.random.default_rng(SEED)
    rng.shuffle(rows)
    truth, recordings, x, y = zip(*rows)
    model = UrHASA.primitives(x, y)
    z = np.array(model.groups)
    return dict(order=recordings, groups=model.groups, count=len(model.left), curve=model.curve,
                partition_correct=bool(np.array_equal(z[:, None] == z,
                                           np.array(truth)[:, None] == np.array(truth))))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    bank = sources(root)
    print(json.dumps({n: examine(t) for n, t in
                      [('original', bank), ('extended', extend(bank, root))]}, indent=2))
