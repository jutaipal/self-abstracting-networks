"""No access to labels outside discovery, world identity or truth."""
import numpy as np
from population import TRIPLES, GROUPS


def shortlist(u):
    # Remove sampling noise only by averaging. No access to outcome labels.
    moments = u[:,GROUPS].prod(axis=2).sum(axis=0)
    group = GROUPS[moments.argmax()]
    return np.flatnonzero(np.isin(TRIPLES, group).all(axis=1))


def plans(u, blind):
    top = shortlist(u)
    ordered = np.r_[blind[np.isin(blind, top)], blind[~np.isin(blind, top)]]
    for b in (4, 8, 12):
        yield "blind" + str(b), blind[:b]
        yield "hint" + str(b), ordered[:b]
    yield "all56", blind


def nominate(x, y, ids):
    # Amplitude +2 fixed. All candidates have the same squared norm.
    scores = y @ x[:,TRIPLES[ids]].prod(axis=2)
    return int(ids[scores.argmax()])


def confirm(z, y, nominee):
    agree = (y * z[:,TRIPLES[nominee]].prod(axis=1) > 0).sum()
    return int(agree)
