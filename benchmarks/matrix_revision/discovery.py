"""Generate candidate directions from residual second moments or random controls."""
import numpy as np

from revision import fit, unit


def propose(x, y, model, *, random_seed=None, size=2):
    """Use fitting rows only. Return columns in the original input coordinates."""
    z = (x - model.mean) @ model.transform
    r = y - model.predict(x)
    if size < 1 or size > min(z.shape[1], min(r.shape)):
        raise ValueError("Insufficient rank dimensions for requested search")
    if random_seed is None:
        u = np.linalg.svd(r, full_matrices=False)[0][:, :size]
        directions = []
        for score in u.T:
            m = z.T @ (score[:, None]*z)
            ev, v = np.linalg.eigh((m + m.T)/2)
            directions.append(v[:, np.argmax(np.abs(ev))])
        v = np.column_stack(directions)
    else:
        rng = np.random.default_rng(random_seed)
        v = unit(rng.standard_normal((z.shape[1], size)))
    # The eigenvector sign is arbitrary. Include both polarities and
    # neighbouring versions of every learned feature in both searches.
    both = np.column_stack((v, -v))
    candidates = np.column_stack([both] + [w[:, None]+.5*both for w in model.w.T])
    return model.transform @ candidates


def discover(x, y, anchors, validation, *, mode="adaptive", random_seed=None,
             conditional=True, steps=12):
    initial = fit(x, y, anchors, mode=mode, steps=steps)
    bank = propose(x, y, initial, random_seed=random_seed)
    return fit(x, y, anchors, mode=mode, steps=steps,
               candidates=bank, validation=validation, conditional=conditional)
