"""Order sensitivity, same cost calculation, without paying to deploy a permutation."""
from pathlib import Path
import sys
import numpy as np

from san.hasa.neural_archive import DenseReLU
from san.hasa.weighted_translation import _layer, translate
from benchmarks.recipient_transfer.prepare import PANELS, models, store, sha
from .study import BASE, teacher64

DRAWS = tuple(range(99301,99320))


def permutation(net, seed, draw, pixels):
    # Same input order across recipients for each draw. Independent hidden
    # relabellings. Carry permutations through the next layer and biases.
    rng = np.random.default_rng([seed,draw])
    d = len(net.weights[0])
    first = np.random.default_rng(draw).permutation(d) if pixels else np.arange(d)
    axes = [first] + [rng.permutation(len(b)) for b in net.biases[:-1]]
    axes += [np.arange(len(net.biases[-1]))]
    weights = tuple(w[np.ix_(i,j)] for w,i,j in zip(net.weights,axes,axes[1:]))
    biases = tuple(b[j] for b,j in zip(net.biases,axes[1:]))
    return DenseReLU(weights,biases,net.divisor), first


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    sample = np.random.default_rng(99500).uniform(size=(64,64))
    for panel in PANELS:
        group = {}
        for seed, net in models(BASE,panel).items():
            base = teacher64(net,sample)
            records = group[seed] = {}
            for i,draw in enumerate(DRAWS):
                pair = records[draw] = {}
                for pixels,tag in ((False,"hidden"),(True,"pixels_hidden")):
                    alt,idx = permutation(net, seed, draw, pixels)
                    err = float(np.max(np.abs(base-teacher64(alt, sample[:,idx]))))
                    if err>1e-10:
                        raise ArithmeticError("order change did not preserve computation")
                    parts = [_layer(np.vstack((w,b)),1,16) for w,b in zip(alt.weights,alt.biases)]
                    if not all(len(body)==g for body,_,g in parts):
                        raise ArithmeticError("unexpected literals in control")
                    head = 11+2*len(parts)
                    total = head+sum(g for _,_,g in parts)
                    if i==0 and len(translate(alt,math_weight=16).blob)!=total:
                        raise ArithmeticError("header or layer disagreement")
                    pair[tag] = dict(bytes=total, layer_sha=[sha(a) for a,_,_ in parts],
                                     max_error=err)
        store(out/(panel+"_controls.json.gz"),group)
        print(panel,len(group),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
