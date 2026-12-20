"""Test a unimodal mixture in two dimensions. No peak labels used in fitting."""
import csv
from pathlib import Path
import numpy as np
from shoulder import distances, margins, protect

CASES = ("across", "omitted", "accurate", "along", "null", "permuted")
RULES = ("frozen", "free", "radius", "direction")
A = np.array([[0., 1.], [0., 0.]])


def kernels(x, w):
    return np.exp(-.5*np.sum((x[:, :, None]-w[None, :, :])**2, axis=1))


def data(seed, case, n=512):
    rng = np.random.default_rng(seed)
    x = rng.uniform([-3., -3.], [4., 3.], (2*n,2))
    shift = dict(across=[0.,.6], omitted=[0.,0.], accurate=[0.,0.],
                 along=[.7,0.], null=[0.,.6], permuted=[0.,.6])[case]
    truth = A+np.array(shift)[:, None]
    amps = np.array([12., 0. if case == "null" else 1.])
    f = kernels(x, truth)*amps
    mu = f.sum(1)
    if case == "omitted":
        mu += 6*kernels(x, np.array([[.20],[.88]]))[:,0]
    y = mu[:n]+rng.normal(0,.15,n)
    if case == "permuted":
        y = rng.permutation(y)
    return x[:n], y, x[n:], mu[n:], f[n:,1], truth


def fit(x, y, rule, keep=.5):
    def solve(w):
        h = kernels(x, w)
        b = np.linalg.lstsq(h, y, rcond=1e-10)[0]
        r = y-h @ b
        return h, b, r, r @ r
    w = A.copy()
    h, b, r, loss = solve(w)
    radius = .5*(1-keep)*np.sqrt(distances(A).min(axis=0))
    for _ in range(0 if rule == "frozen" else 24):
        j = ((x[:, :, None]-w[None, :, :])*(h*b)[:, None, :]).reshape(len(x),-1)
        j -= h @ np.linalg.lstsq(h, j, rcond=1e-10)[0]
        step = np.linalg.solve(j.T @ j + .001*len(x)*np.eye(j.shape[1]),j.T @ r)
        for k in range(10):
            v = w + step.reshape(w.shape)*.5**k
            if rule == "direction":
                v = protect(A, v, keep)
            elif rule == "radius":
                v = A+(v-A)/np.maximum(1., np.linalg.norm(v-A,axis=0)/radius)
            elif rule != "free":
                raise ValueError(rule)
            trial = solve(v)
            if trial[-1] < loss-1e-11:
                w = v
                h, b, r, loss = trial
                break
        else:
            break
    return w, b


def rows(seed, case):
    x, y, xt, mu, weak, truth = data(seed, case)
    for rule in RULES:
        w, b = fit(x, y, rule)
        parts = kernels(xt,w)*b
        yield dict(seed=seed, case=case, rule=rule,
                   mse=np.mean((parts.sum(1)-mu)**2),
                   weak_mse=np.mean((parts[:,1]-weak)**2),
                   weak_power=np.mean(weak**2),
                   weak_distance=np.linalg.norm(w[:,1]-truth[:,1]),
                   weak_amplitude=b[1], crossed=int(margins(A,w)[0,1]<0),
                   margin=margins(A,w)[0,1])


def save(path, stream):
    with Path(path).open("x", newline="") as f:
        writer = None
        for row in stream:
            if writer is None:
                writer = csv.DictWriter(f,row.keys(),delimiter="\t",lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    save("bumps_run.tsv", (row for seed in range(901,931) for case in CASES
                           for row in rows(seed,case)))
