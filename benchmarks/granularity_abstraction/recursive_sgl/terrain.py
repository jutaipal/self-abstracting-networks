"""Fixed split manifests. Only evaluator code has access to latent programs."""
from itertools import product
from dataclasses import dataclass
import numpy as np
from context import GraphInstance, GraphBatch

SEEDS = (93041, 93043, 93047, 93053)
OLD_SEED = 97631
SOURCE = ["n"+c for c in "abc"] + ["n"+a+"n"+b for a,b in product("abc", repeat=2)]
# No overlap at expanded program level, even between cap and closure.
def family(shape):
    out = []
    for args in product("abc", repeat=shape.count("?")):
        it = iter(args)
        out.append("".join(next(it) if c == "?" else c for c in shape))
    return out


def manifest():
    rng = np.random.default_rng(90623)
    repair, meta, held = [], [], []
    for tag, templates in [
        ("triple", ["n?n?n?"]), ("quad", ["n?n?n?n?"]),
        ("gap", ["nnn?n?", "nn?nn?", "n?nnn?"]),
        ("shift", ["nn?n?nn?", "nnnn?n?n", "n?nn?nn?"])]:
        words = sorted({w for t in templates for w in family(t) if w != "nbncna"})
        rng.shuffle(words)
        if tag == "shift":
            held.extend((tag,w) for w in words[:8])
        else:
            repair.extend((tag,w) for w in words[:4])
            meta.extend((tag,w) for w in words[4:14])
            held.extend((tag,w) for w in words[14:22])
    all_words = SOURCE + [w for _,w in repair+meta+held] + ["nbncna"]
    assert len(all_words) == len(set(all_words)) and max(map(len, all_words)) <= 8
    return repair, meta, held


def truth(g, word, repeat):
    # Independent set semantics, scanning edges rather than bit sets.
    reached = {g.seed}
    while True:
        current = reached.copy()
        for op in word:
            if op == "n":
                current = ({a for a,b in g.edges if b in current} |
                           {b for a,b in g.edges if a in current})
            else:
                current = {x for x in current if int(g.node_states[x]) == ord(op)-96}
        prev = len(reached)
        reached.update(current)
        if not repeat or prev == len(reached):
            return sum(float(g.node_feats[i,0]) for i in reached)


def sample(rng, large):
    n = 34 if large else 16
    if large:
        # Preferential attachment plus a cycle through all nodes.
        edges = {(i-1,i) for i in range(1,n)} | {(0,n-1)}
        pool = [0]
        for i in range(1,n):
            k = int(rng.choice(pool))
            edges.add((k,i))
            pool.extend([k,i])
    else:
        # Connected random trees with sparse independent extra edges.
        edges = {(int(rng.integers(i)), i) for i in range(1,n)}
        edges.update((int(a), int(b)) for a,b in zip(*np.where(np.triu(rng.random((n,n)) < .055, 1))))
    z = rng.integers(1,4,size=n)
    s = int(rng.integers(n))
    z[s] = 1
    w = rng.normal(size=(n,1))
    return GraphInstance(n, sorted(edges), z, s, w)


@dataclass
class Problem:
    train: tuple
    confirm: tuple
    test: tuple


def task(seed, word, repeat, null=False):
    def split(phase, size):
        rng = np.random.default_rng([seed,phase])
        gs = [sample(rng, phase == 3) for _ in range(size)]
        y = np.array([truth(g, word, repeat) for g in gs])
        if null:
            y = rng.permutation(y)  # shuffle graph-level labels, leave nodes intact
        return gs,y
    return Problem(split(1,16), split(2,12), split(3,32))


def old_tasks(seed=OLD_SEED):
    from granularity_abstraction.granularity_tasks import build_granularity_transfer_suite
    parity, bridge = build_granularity_transfer_suite(seed)[-2:]
    assert parity.task_id.startswith("G11") and bridge.task_id.startswith("G12")
    return parity, bridge
