"""Mine single-source bypasses. No labels, data generator or ground truth here."""
import numpy as np


def trace(x, net):
    h, pre = [], []
    for w, b in net[:-1]:
        z = x@w + b
        pre.append(z)
        x = np.maximum(z, 0.)
        h.append(x)
    return h, pre, (x@net[-1][0] + net[-1][1]).ravel()


def correlations(a, b):
    def standard(x):
        z = x - x.mean(axis=0)
        return z / np.maximum(np.linalg.norm(z, axis=0), 1.e-12)
    return standard(a).T@standard(b)


def linear_fit(h, d):
    """Rows are examples. The direct edge has no bias."""
    return np.sum(h*d, axis=0) / np.maximum(np.sum(h*h, axis=0), 1.e-18)


def energy(d):
    return np.mean(d*d, axis=0)


def ratios(error, effect):
    return energy(error) / np.maximum(energy(effect), 1.e-18)


def deletion(net, record, layer, ids, paths=False):
    """Exact batch of individual ablations. Optional terms grouped by first edge."""
    h, z, pred = record
    source = h[layer][:, ids].T[:, :, None]
    incoming = net[layer+1][0][ids, None, :]
    cut, factors = None, []
    for k in range(layer+1, len(h)):
        before = z[k]
        if k == layer+1:
            after = before - source*incoming
        else:
            after = cut@net[k][0] + net[k][1]
        cut = np.maximum(after, 0.)
        if paths:
            delta = before - after
            sec = np.divide(h[k]-cut, delta, out=np.zeros_like(delta), where=delta!=0)
            sec[delta==0] = np.broadcast_to(before>0,delta.shape)[delta==0]
            factors.append(sec)
    out = (cut@net[-1][0] + net[-1][1])[:, :, 0].T
    effect = pred[:, None] - out
    if not paths:
        return effect
    grad = factors[-1]*net[-1][0][:, 0]
    for k in range(len(h)-2, layer, -1):
        grad = (grad@net[k+1][0].T)*factors[k-layer-1]
    parts = (source*incoming*grad).transpose(1, 0, 2)
    np.testing.assert_allclose(parts.sum(axis=2), effect, atol=1.e-10, rtol=1.e-9)
    return effect, parts


def path_stats(x, parts):
    """Separate variable contributions and cancellation of their deviations."""
    beta = linear_fit(x[:, :, None], parts)
    residual = parts - x[:, :, None]*beta
    total = energy(residual.sum(axis=2))
    individual = energy(residual).sum(axis=1)
    cancel = np.where(individual>1.e-15, 1.-total/np.maximum(individual,1.e-15), 0.)
    e = energy(parts)
    breadth = e.sum(axis=1)**2 / np.maximum((e*e).sum(axis=1), 1.e-24)
    return cancel, breadth, individual


def derivative(net, record, layer):
    h, z, _ = record
    grad = (z[-1]>0)*net[-1][0][:, 0]
    weights = net[-1][0]
    for k in range(len(h)-1, layer, -1):
        grad = grad@net[k][0].T
        weights = net[k][0]@weights
        if k > layer+1:
            grad *= z[k-1]>0
    return grad, weights[:, 0]


def mine(net, record, layer):
    h = record[0]
    x = h[layer]
    effect, parts = deletion(net, record, layer, np.arange(x.shape[1]), True)
    power = energy(effect)
    eligible = np.argsort(-power, kind='stable')[:8]
    if power[eligible[-1]] <= 1.e-14:
        raise ValueError('Need eight nontrivial sources')
    beta = linear_fit(x, effect)
    fit = ratios(effect - x*beta, effect)
    cancel, breadth, variable = path_stats(x, parts)
    grad, static = derivative(net, record, layer)
    differential = x*grad
    slope = linear_fit(x, differential)
    linear = ratios(differential-x*slope, differential)
    linear[energy(differential)<1.e-14] = np.inf
    # Maximum binary gate agreement to any later unit, near or distant.
    gate = (x>0).astype(float)
    downstream = np.hstack(h[layer+1:])>0
    cofire = np.max(correlations(gate, downstream), axis=1)
    last = np.max(correlations(gate, h[-1]>0), axis=1)
    scores = dict(finite=fit, derivative=linear, cofire=-cofire, weights=-abs(static),
                  impact=-power)
    winners = {key:int(eligible[np.argmin(values[eligible])]) for key,values in scores.items()}
    info = dict(power=power, beta=beta, slope=slope, fit=fit, derivative=linear,
                cofire=cofire, distant=last, cancel=cancel, breadth=breadth,
                variable=variable, weight=static)
    return eligible, winners, info


def rewritten(x, net, layer, ids, beta):
    """Physically cut outgoing edges and add direct edges to the output."""
    new = [(w.copy(), b.copy()) for w,b in net]
    new[layer+1][0][ids,:] = 0.
    h, _, out = trace(x, new)
    return out + h[layer][:, ids]@beta
