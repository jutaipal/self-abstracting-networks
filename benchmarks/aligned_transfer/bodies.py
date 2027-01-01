"""Evaluate the transfer of complete ordered donor computations, separate from token costs."""
from pathlib import Path
import sys

import numpy as np

from benchmarks.float_primitives.pilot import store
from benchmarks.primitive_transfer.retrieve import Bank
from san.hasa import FrozenExpressions,TransferSession,learn_vocabulary
from san.hasa.primitive_transfer import _keys
from .study import Panel,TARGETS,DONORS,SEEDS


def forced(net,book):
    session = TransferSession(net,book)
    return tuple(session.advance() for _ in range(4))


def audit(donors,recipients,book):
    grammar = FrozenExpressions(donors,book)
    paths = [forced(m,book) for m in donors]
    programs = {k:forced(m,book) for k,m in recipients.items()}
    out = {}
    for j in (1,2,3):
        width = 2**(j+1)
        bank = Bank(grammar,j+1)
        table = grammar.tables[j]
        scores = out[width] = {}
        for layer in range(len(donors[0].weights)):
            # Nearest donor among exactly corresponding input and output slots.
            tokens = np.stack([_keys(p[j].layers[layer].tokens).ravel() for p in paths])
            idx = np.searchsorted(table,tokens)
            if not np.array_equal(table[idx],tokens):
                raise ValueError("missing donor expression")
            vectors = bank.bodies[idx]
            lens = np.linalg.norm(vectors,axis=2)
            for k,net in recipients.items():
                w = net.weights[layer]
                x = w.reshape(-1,width,w.shape[1]).transpose(0,2,1).reshape(-1,width).astype(float)
                q = _keys(programs[k][j].layers[layer].tokens).ravel()
                _,_,sse,norm = bank.fit(w)
                if not np.all(norm>0):
                    raise ValueError("zero-energy block")
                sim = abs((vectors*x[None]).sum(axis=2))/(lens*norm[None])
                best = sim.max(0)
                rel = np.sqrt(np.maximum(0.,1.-best*best))
                row = dict(blocks=len(x),exact_any=int(np.isin(q,table).sum()),
                    exact_slot=int((tokens==q[None]).any(axis=0).sum()),
                    approximate_any=int((sse<=(.005*norm)**2).sum()),
                    approximate_slot=int((rel<=.005).sum()),
                    mean_slot_cosine=float(best.mean()),mean_slot_error=float(rel.mean()),
                    mean_any_error=float((np.sqrt(sse)/norm).mean()))
                scores.setdefault(k,[]).append(row)
    return out


def run(out):
    panel = Panel()
    broken = {k:panel.permuted(k,SEEDS[0]).apply(panel.net[k]) for k in TARGETS}
    shuffled = panel.shuffled(SEEDS[0])
    original = [panel.net[k] for k in DONORS]
    data = {}
    for name,donors,targets,book in (
        ("aligned",panel.donors,panel.aligned,panel.book),
        ("probe_null",panel.donors,broken,panel.book),
        ("weight_null",shuffled,panel.aligned,learn_vocabulary(shuffled)),
        ("original",original,panel.net,learn_vocabulary(original))):
        data[name] = audit(donors,{k:targets[k] for k in TARGETS},book)
        print(name,[(n,sum(v["exact_any"] for layers in models.values() for v in layers))
                    for n,models in data[name].items()],flush=True)
    store(out/"bodies.json.gz",data)


if __name__=="__main__":
    run(Path(sys.argv[1]))
