"""Population, observation streams and scorer. No proposal code."""
import numpy as np
from itertools import combinations

TRIPLES = np.array(list(combinations(range(8), 3)))
GROUPS = np.array(list(combinations(range(8), 4)))
SEEDS = range(291001, 291257)


def data(seed, cue):
    # Pair hidden target, sampling, independent signs, noise and permutation
    # streams across cue types. Column labels give no clue about the target.
    streams = np.random.SeedSequence(seed).spawn(10)
    choose = np.random.default_rng(streams[0])
    target = int(choose.integers(len(TRIPLES)))
    others = choose.permutation(np.setdiff1d(np.arange(8), TRIPLES[target]))
    ids = np.r_[TRIPLES[target], others[0]] if cue != 'wrong' else others[:4]

    def draw(n, idx):
        rng = np.random.default_rng(streams[idx])
        x = 2*rng.integers(2, size=(n, 8), dtype=np.int8)-1
        if cue != 'absent':
            flip = 1 - 2*(rng.integers(4, size=n) == 0)
            x[:, ids[3]] = flip * x[:, ids[:3]].prod(axis=1)
        return x

    def outcome(x, idx):
        return 2*(x[:,TRIPLES[target]].prod(axis=1) + np.random.default_rng(streams[idx]).normal(size=len(x)))

    u, x, z = draw(512,1), draw(48,2), draw(32,3)
    return (target,u,x,outcome(x,4),z,outcome(z,5),np.random.default_rng(streams[6]),
            np.random.default_rng(streams[7]).permutation(56))


def evaluate(target, selected, accepted, null):
    # Population is evaluated against clean conditional means, with x0
    # always deployed for the common context. The null destroys the mapping.
    if null:
        return (4 if accepted else 0, 0, 2 if accepted else 0)
    if not accepted:
        return (4, 0, 2)
    return (0,0,0) if selected == target else (8,2,4)
