"""Exploratory conditional permutation diagnostic. No images or labels are read.

Randomize the input indices independently within each signed output column.
Pair each draw across training seeds, retaining coordinate-wise alignment
between runs in that column. Test only the mean additions across seeds for
the fixed neutral compiler. Also report a permuted-label negative control.
"""
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from san.hasa import DenseReLU, read_archive, write_sums


def cost(net):
    g,_ = write_sums(net,prices=(1.,))
    return sum(l.additions for l in g.layers)


def run(root, output):
    models = {}
    for path in sorted(root.glob("*.zip")):
        if path.stem!="linear":
            with zipfile.ZipFile(path) as f:
                k, = [name[:-4] for name in f.namelist() if name.endswith(".sgn")]
                models[k] = read_archive(f.read(k+".snr"))
    observed = {k:cost(m) for k,m in models.items()}
    null = {}
    for seed in range(82001,82040):
        rng = np.random.default_rng(seed)
        perms = [np.stack([rng.permutation(w.shape[0]) for j in range(w.shape[1])],axis=1)
                 for w in next(iter(models.values())).weights]
        draw = {}
        for k,m in models.items():
            W = tuple(np.take_along_axis(w,p,axis=0) for w,p in zip(m.weights,perms))
            for w,v in zip(m.weights,W):
                np.testing.assert_array_equal(np.sort(w,axis=0), np.sort(v,axis=0))
            draw[k] = cost(DenseReLU(W,m.biases,m.divisor))
        null[seed] = draw
    summary = {}
    for label, prefix in [("trained","int"), ("label_control","null_int")]:
        def mean(d):
            return float(np.mean([v for k,v in d.items() if k.startswith(prefix)]))
        n = np.array([mean(d) for d in null.values()])
        summary[label] = dict(observed=mean(observed), permuted=float(n.mean()),
                              minimum=float(n.min()), maximum=float(n.max()),
                              lower_tail=float((1+(n<=mean(observed)).sum())/(1+len(n))))
    output.write_text(json.dumps(dict(observed=observed,draws=null,summary=summary),
                                 sort_keys=True,indent=1)+"\n")
    print(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
