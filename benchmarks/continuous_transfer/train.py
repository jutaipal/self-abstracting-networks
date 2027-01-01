"""Train deeper independent recipients using the unchanged SAN digit optimizer."""
from pathlib import Path
from types import FunctionType
import sys
import numpy as np
from benchmarks.neural_graph.train import fit
from benchmarks.recipient_transfer.prepare import blocks, store, sha
from benchmarks.residual_transfer.study import compare
from san.hasa.neural_archive import write_archive, read_archive
from san.hasa.prefix_return import graph_record, direct_record
from .induce import cycle, reverse

WIDTHS = (64,72,48,32,10)
TRAINED = tuple(range(81101,81109))
NEGATIVE = tuple(range(81201,81205))


def load(out,keys):
    return [read_archive((out/f"{k}.snr").read_bytes()) for k in keys]


def run(out):
    data,indices = blocks()
    store(out/"splits.json.gz",indices)
    # Private namespace for this width schedule. Do not mutate training module defaults.
    deeper = FunctionType(fit.__code__,dict(fit.__globals__,WIDTHS=WIDTHS),fit.__name__,fit.__defaults__)
    history = {}
    for k in TRAINED+NEGATIVE:
        net,epochs = deeper(data["target_train"],data["target_validation"],k,permute=k in NEGATIVE)
        if tuple(map(len,net.biases))!=WIDTHS[1:]:
            raise ValueError("architecture mismatch")
        blob,_ = write_archive(net)
        compare(net,read_archive(blob))
        (out/f"{k}.snr").write_bytes(blob)
        g,a = cycle(net)
        direct = direct_record(net)
        paths = graph_record(g)
        np.testing.assert_array_equal(paths.words,direct.words)
        recovered,b = reverse(g,net)
        compare(net,recovered)
        history[k] = dict(sha=sha(blob),trace=[a,b],epochs=epochs)
        print(k,min(t[1] for t in epochs),len(blob),flush=True)
    store(out/"training.json.gz",history)


if __name__=="__main__":
    run(Path(sys.argv[1]))
