"""Stimulus preparation. Only this side of the experiment may call a classifier."""
from pathlib import Path
import numpy as np
from benchmarks.recipient_transfer.prepare import blocks, exchange, PREVIOUS,get_models,DONORS,store,read,sha
from benchmarks.continuous_transfer.train import load,TRAINED,NEGATIVE
from benchmarks.continuous_transfer.intervene import masks
from san.hasa.switch_reader import decode

BASE = Path(__file__).resolve().parents[1]
MASKS = masks()
MASKS["vertical"] = np.indices((8,8))[1]<4
GROUPS = ("trained","exchanged","permuted")


def panel(name):
    dataset,meta = exchange() if name=="exchanged" else blocks()
    group = "target"
    if name=="donors":
        all_nets = get_models(PREVIOUS,0)
        nets = [all_nets[k] for k in DONORS]
        group = "donor"
    elif name=="exchanged":
        nets = decode((BASE/"nonlinear_transfer/results/exchanged.bin").read_bytes())
    else:
        if name not in GROUPS:
            raise ValueError(name)
        nets = load(BASE/"continuous_transfer/results",TRAINED if name=="trained" else NEGATIVE)
    tags = [group+"_train",group+"_validation","test"]
    ids = [set(meta["indices"][t]) for t in tags]
    assert all(not (s&r) for i,s in enumerate(ids) for r in ids[:i])
    return nets,[dataset[t] for t in tags]


def observe(nets,x,key):
    l = x*MASKS[key].ravel()
    r = x-l
    def measure(net):
        return np.stack((net.logits(l),net.logits(r)),axis=1)
    parts = np.stack([measure(net) for net in nets])
    target = np.stack([net.logits(x) for net in nets])
    assert parts.dtype==target.dtype==np.float32
    return parts,target


def train_rows(name):
    nets,data = panel(name)
    for k in ("centre","horizontal","checkerboard"):
        yield k,[observe(nets,x,k) for x,_ in data[:2]]
