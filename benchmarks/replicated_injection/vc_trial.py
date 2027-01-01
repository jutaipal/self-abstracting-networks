"""Predeclared replication and comparator ablations on the exact v0.5 simulator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import resource
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.stats import chi2, t
from benchmarks.rsgl_v05 import variance_component_eb as old
from audit_screen import screen, MODE
from gate import admit

R5 = "R5_PureNull"
SAME = "SharedSign_Correlated"
# Budgets are nested, all other panels use disjoint seeds, including +777 and +1009*m.
CELLS = [
    (MODE, .35, 600, 128),
    (MODE, .35, 300, 128),
    (MODE, .35, 150, 128),
    (MODE, .20, 600, 128),
    (MODE, .60, 600, 64),
    (SAME, .35, 600, 64),
    ("permuted", .35, 600, 256),
    (R5, .35, 600, 256),
]


def make(mode, size, seed, n):
    # Prefixes of the parent's three independent pools. The test size stays fixed.
    parent = MODE if mode == "permuted" else mode
    tasks = {}
    for m in range(8):
        key = seed + 1009*m
        a, b, c, d, e, f, p = old._gen_vc_task(parent, key, snr_scale=size)
        if mode == "permuted":
            g = np.random.default_rng([key, 98127])
            d, e, f = map(g.permutation, (d, e, f))
        tasks[key] = a[:n], b[:n//2], c, d[:n], e[:n//2], f, p
    return tasks


def clean_targets(mode, size, seed, tasks):
    # Reconstruct the parent coefficients only inside evaluation. Fail on RNG drift.
    truth = np.zeros((8, 2))
    clean = []
    for m, (key, task) in enumerate(tasks.items()):
        test = task[2]
        if mode in (MODE, SAME):
            rng = np.random.default_rng(key)
            rng.normal(size=(1500, 8))
            if mode == MODE:
                truth[m] = rng.choice([-1.,1.], size=2) * [.28,.27] * size
            else:
                truth[m] = rng.normal(np.array([.28,.27])*size, .025)
            mu = test[:, [0,8]] @ truth[m]
            np.testing.assert_allclose(mu + rng.normal(scale=.95,size=1500)[-600:], task[5], atol=1e-13)
        else:
            mu = np.zeros(len(test))
        clean.append(mu)
    return truth, np.array(clean)


def fisher(xc, yc):
    """Exact marginal tests under independent Gaussian tasks and a complete null."""
    m, n, k = xc.shape
    r = np.einsum("mnk,mn->mk", xc, yc) / (
        np.linalg.norm(xc, axis=1) * np.linalg.norm(yc, axis=1)[:, None])
    p = 2*t.sf(np.abs(r)*np.sqrt((n-2) / np.maximum(1-r**2, 1e-15)), n-2)
    return chi2.sf(-2*np.log(np.maximum(p, 1e-300)).sum(0), 2*m)


def proposals(xt, yt, xv, yv):
    idx, scores = screen(xt, yt)
    k = len(idx)
    z = np.stack([x[:,idx] for x in xt])
    z0 = z.mean(1, keepdims=True)
    base = yt.mean(1, keepdims=True)
    yc = yt - base
    zc = z - z0
    s = np.sum(zc**2, axis=1)
    raw = np.einsum("mnk,mn->mk", zc, yc) / s
    noise = np.mean(np.var(yc, axis=1, ddof=1)[:, None] / s, axis=0)
    coef = raw * np.maximum(0., 1 - noise / np.maximum((raw**2).mean(0), 1e-14))
    val = np.stack([x[:,idx] for x in xv])
    g = (val - z0) * coef[:, None, :]
    b = np.broadcast_to(base, yv.shape)
    rho = 1 / np.arange(1, k+1, dtype=float)**2
    gate = admit(yv, b, g, priorities=rho)
    flat = admit(yv, b, g)
    # A sign-blind replication test, a train-only test and a simple signed test.
    test = fisher(val - val.mean(1,keepdims=True), yv - yv.mean(1,keepdims=True))
    train = fisher(zc, yc)
    # Global-null calibration conditional on discovery. Centre within task so
    # the estimated intercept is irrelevant, and use one direction per candidate.
    gc = g - g.mean(1,keepdims=True)
    vc = yv - yv.mean(1,keepdims=True)
    den = np.maximum(np.linalg.norm(gc, axis=(0,1)) * np.linalg.norm(vc), 1e-30)
    r = np.einsum("mnk,mn->k", gc, vc) / den
    df = vc.size - len(vc) - 1
    p = t.sf(r*np.sqrt(df/np.maximum(1-r*r, 1e-15)), df)
    signed = p < .05/max(1,k)
    arms = dict(
        rollback=np.zeros(k), eager2=(np.arange(k)<2),
        train_fisher=train < .05/xt[0].shape[1],
        confirm_fisher=test < .05/max(1,k),
        confirm_signed=signed, half_signed=.5*signed,
        uniform=np.array(flat.weights), ranked=np.array(gate.weights),
    )
    return idx, base, z0, coef, arms, gate.lower, flat.lower


def trial(job):
    mode, size, seed, n = job
    start = perf_counter()
    tasks = make(mode,size,seed,n)
    data_time = perf_counter()-start
    xt, xv, xe, yt, yv, ye, _ = zip(*tasks.values())
    yt, yv, ye = map(np.array, [yt,yv,ye])
    tic = perf_counter()
    idx, base, z0, coef, arms, ranked, uniform = proposals(xt, yt, xv, yv)
    joint_time = perf_counter()-tic
    tic = perf_counter()
    # Substitute only the data loader, once per process. All v0.5 fit and
    # selection logic, including the allocation of MDL bits, runs unchanged.
    parent = MODE if mode == "permuted" else mode
    def loader(label, key, *, snr_scale):
        assert label == parent and snr_scale == size
        return tasks[key]
    with patch.object(old, "_gen_vc_task", loader):
        ref = old.run_variance_component_trial(parent, "VarianceComponent_EB_v05", seed, snr_scale=size)
    ref_time = perf_counter()-tic
    assert set(ref["selected_idx"]) <= set(idx[:2])
    arms["parent_support"] = np.isin(idx, ref["selected_idx"])
    truth, mu = clean_targets(mode, size, seed, tasks)
    active = {0,8} if mode in (MODE,SAME) else set()
    test = np.stack([x[:,idx] for x in xe])
    edits = (test-z0)*coef[:,None,:]
    rows = []
    for arm, a in arms.items():
        selected = set(idx[a>0])
        pred = base + edits @ a
        signs = 0
        for j, feat in enumerate([0,8]):
            if feat in selected:
                w = (coef*a)[:,np.flatnonzero(idx==feat)[0]]
                signs += np.sum(w * np.sign(truth[:,j]) >= .25*np.abs(truth[:,j]))
        err = np.abs(pred-mu)
        mask = err > .35
        r2 = 1 - np.mean(((ye-pred)**2).mean(1) / (ye.var(1)+1e-12))
        lower = {"ranked":ranked, "uniform":uniform}.get(arm, "")
        rows.append(dict(mode=mode, scale=size, n=n, seed=seed, arm=arm, top2=len(active.intersection(idx[:2])),
            shortlist=len(idx), kept=len(selected), both=int(bool(active) and active <= selected),
            exact=int(active == selected), fp=len(selected-active), fwer=int(bool(selected-active)),
            signed=signs/16 if active else "", r2=r2, clean_mse=np.mean(err**2),
            hurt=int(np.mean(err**2)>np.mean((base-mu)**2)+1e-14), catastrophic=mask.mean(),
            severity=err[mask].mean() if mask.any() else "", lower=lower,
            native_parent_r2=ref["test_r2"] if arm=="parent_support" else "",
            edits=",".join(f"{j}={v:.8g}" for j,v in zip(idx, a) if v>0)))
    return rows, (seed,n,data_time,joint_time,ref_time,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def jobs(pilot):
    for i,(mode,size,n,count) in enumerate(CELLS):
        for j in range(2 if pilot else count):
            # 10,000 separates all RNG offsets of one panel from another.
            yield mode,size,(100_000_000+1_000_000*i if pilot else 10_000_000+5_000_000*max(0,i-2))+10_000*j,n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w",newline="") as f, \
            args.out.with_suffix(".times").open("w",newline="") as log:
        timer = csv.writer(log, delimiter="\t", lineterminator="\n")
        timer.writerow(["seed","n","data_s","all_ablation_s","parent_s","worker_peak_KiB"])
        for i,(rows, times) in enumerate(pool.map(trial,jobs(args.pilot))):
            if i==0:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
                w.writeheader()
            w.writerows(rows)
            timer.writerow(times)
            if i%32==0:
                f.flush()
                log.flush()
                print(i,times,flush=True)
