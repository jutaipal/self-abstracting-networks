"""One hidden layer proposes two edits. Labels come from exact coding, never generator IDs."""
import numpy as np


def inputs(y, x, view):
    if view == "both":
        raw = x.reshape(len(y), -1)
    else:
        v = y if view == "values" else x[:, int(view)]
        raw = np.concatenate([v, v], axis=1)
    return np.arcsinh(raw.astype(float))


def infer(params, features):
    center, spread, w, b, u, v = params
    return np.tanh((features-center)/spread @ w + b) @ u + v


def fit(features, labels, classes, seed, width=48, steps=200):
    rng = np.random.default_rng(seed)
    n, p = features.shape
    center, spread = features.mean(0), np.maximum(features.std(0), 0.1)
    f = (features-center)/spread
    pars = [rng.normal(size=(p, width))/np.sqrt(p), np.zeros(width),
            rng.normal(size=(width, classes))/np.sqrt(width), np.zeros(classes)]
    moments = [np.zeros_like(v) for v in pars]
    squares = [np.zeros_like(v) for v in pars]
    for t in range(1, steps+1):
        w, b, u, v = pars
        h = np.tanh(f @ w + b)
        logits = h @ u + v
        prob = np.exp(logits-logits.max(1, keepdims=True))
        delta = prob/prob.sum(1, keepdims=True)
        delta[np.arange(n), labels] -= 1
        delta /= n
        hidden = (delta @ u.T)*(1-h*h)
        grad = [f.T @ hidden, hidden.sum(0), h.T @ delta, delta.sum(0)]
        for param, m, s, g in zip(pars, moments, squares, grad):
            m *= 0.9
            m += 0.1*g
            s *= 0.999
            s += 0.001*g*g
            param -= 0.012*(m/(1-0.9**t))/(np.sqrt(s/(1-0.999**t))+1e-8)
    return [center, spread, *pars]


def shortlist(logits):
    """Always allow no call (index 0), plus the two highest-ranked nonzero calls."""
    best = np.argsort(-logits[:, 1:], axis=1, kind="stable")[:, :2]+1
    return np.column_stack([np.zeros(len(best), dtype=np.int32), best])


def matching(x, lib):
    """Cheap non-neural heuristic. Count exact nonzero coefficient matches."""
    return ((x[:, None] == lib[None]) & (lib[None] != 0)).sum(axis=-1).max(axis=-1)
