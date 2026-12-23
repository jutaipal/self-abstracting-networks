"""Paired matrix benchmark. No sequence data, no fitted objects across splits."""
import argparse
import csv
from pathlib import Path

import numpy as np

from revision import features, fit, unit

# angle between weak and dominant profiles is represented by its cosine.
# (profile cosine, omitted effect, strong correction, weak prior error, shuffle)
CASES = {
    "distinct": (0.0, 0., .35, .18, False),
    "aligned": (.98, 0., .35, .18, False),
    "missing": (0.0, 1., .35, .18, False),
    "missing_aligned": (.98, 1., .35, .18, False),
    "dominant_variant": (.98, 7., 0., .18, False),
    "accurate": (0.0, 0., 0., 0., False),
    "wrong": (0.0, 0., 1.5, .18, False),
    "permuted": (0.0, 0., .35, .18, True),
}
METHODS = {
    "frozen": dict(steps=0),
    "gradient": dict(mode="free", update="gradient"),
    "gradient_cap": dict(mode="adaptive", update="gradient"),
    "free": dict(mode="free"),
    "fixed": dict(mode="fixed"),
    "adaptive": dict(mode="adaptive"),
    "residual_add": dict(conditional=False),
    "free_add": dict(mode="free", conditional=True),
    "conditional_add": dict(conditional=True),
}


def problem(seed, case, n):
    rho, miss, correction, error, shuffle = CASES[case]
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((3*n, 10))
    # Overlapping, distinct score channels. X1 also correlates with a correction
    # to the dominant feature, creating an incentive to repurpose it.
    x[:, 1] = .55*x[:, 0] + .55*x[:, 3] + np.sqrt(1-2*.55**2)*x[:, 1]
    e = np.eye(x.shape[1])
    anchors = e[:, :3]
    bank = e[:, 3:]
    truth = unit(np.stack([e[0]+correction*e[3], e[1]+error*e[4],
                           e[2], e[5]+.2*e[6]], axis=1))
    if case == "dominant_variant":
        # An additional large, nearby component competes for the weak channel.
        truth[:, 3] = unit((e[0]+.65*e[3])[:, None])[:, 0]
        bank = np.column_stack((bank, e[0]+.75*e[3]))
    # X1 and X4 are independent with unit variance, as are X0 and X3.
    a = np.array([[12., 0., 0.], [rho, np.sqrt(1-rho*rho), 0.],
                  [0., 0., 2.], [miss*rho, 0., miss*np.sqrt(1-rho*rho)]])
    rotation = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    a = a @ rotation
    mu = features(x, truth) @ a
    y = mu + rng.normal(0, .4, mu.shape)
    if shuffle:
        y[:n] = y[rng.permutation(n)]
        y[n:2*n] = y[n+rng.permutation(n)]
    test = x[2*n:]
    # Move along the component unique to the weak input. Other teacher
    # channels remain unchanged. Matched pairs use test backgrounds only.
    # Do not remove the correlated component of X1.
    alt = test.copy()
    alt[:, 1] += 1.
    effect = features(alt, truth) @ a - mu[2*n:]
    return x, y, mu, anchors, bank, alt, effect


def evaluate(seed, case, n):
    x, y, mu, anchors, bank, alt, effect = problem(seed, case, n)
    test = x[2*n:]
    for method, cfg in METHODS.items():
        opts = dict(cfg)
        if method.endswith("_add"):
            opts.update(candidates=bank, validation=(x[n:2*n], y[n:2*n]))
        model = fit(x[:n], y[:n], anchors, **opts)
        pred = model.predict(test)
        delta = model.predict(alt) - pred
        a = unit(((x[:n]-model.mean) @ anchors))
        w = unit((x[:n]-model.mean) @ model.transform @ model.w)
        yield dict(seed=seed, case=case, method=method, n=n,
                   excess_mse=np.mean((pred-mu[2*n:])**2),
                   weak_skill=1-np.sum((delta-effect)**2)/np.sum(effect**2),
                   glide=w[:, 1] @ a[:, 0] - a[:, 1] @ a[:, 0],
                   crossed=int(w[:, 1] @ a[:, 0] > w[:, 1] @ a[:, 1]),
                   retention=w[:, 1] @ a[:, 1], overlap=w[:, 0] @ w[:, 1],
                   proposal=model.proposal, added=int(model.added),
                   selection_gain=model.gain)


def summarise(rows):
    for case in CASES:
        print(case, " "*(16-len(case)), "MSE    skill   glide   cross   keep   added")
        for name in METHODS:
            group = [r for r in rows if r["case"] == case and r["method"] == name]
            print(f"{name:18}", " ".join(f"{np.mean([r[k] for r in group]):7.3f}"
                  for k in ("excess_mse","weak_skill","glide","crossed","retention","added")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=501)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--n", type=int, default=768, help="rows per split")
    parser.add_argument("--out", type=Path, default=Path("run.tsv"))
    args = parser.parse_args()
    if args.seeds < 1 or args.n < 64:
        parser.error("Use at least one seed and 64 rows per split")
    rows = []
    with args.out.open("x", newline="") as f:
        for seed in range(args.first, args.first+args.seeds):
            for case in CASES:
                for row in evaluate(seed, case, args.n):
                    if not rows:
                        writer = csv.DictWriter(f, row.keys(), delimiter="\t", lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
            f.flush()
            print("Completed seed", seed, flush=True)
    summarise(rows)
