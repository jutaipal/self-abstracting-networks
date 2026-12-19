"""Paired depth experiment. Requires Python 3.10+, NumPy and PyTorch.
Run python wormhole.py --device cuda --hours 4 --out wormhole3060
Repeat to resume with additional time. Use --smoke for a tiny separate run.
"""
import argparse
import copy
import csv
import datetime
import fcntl
import hashlib
import io
import itertools
import json
import math
import os
import platform
import signal
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from torch import nn

GRID = tuple(itertools.product((1024, 4096), (2, 4, 8), (3, 10)))
ARMS = ("adam", "last", "sham", "route")
STOP = False


def design(i, first, smoke):
    if smoke:
        return dict(seed=first+i, n=128, depth=4, scale=5, width=32, pre=8, steps=[0, 2, 8])
    cycle, pos = divmod(i, len(GRID))
    seed = first + cycle
    order = np.random.default_rng([seed, 5]).permutation(len(GRID))
    n, depth, scale = GRID[order[pos]]
    return dict(seed=seed, n=n, depth=depth, scale=scale, width=128,
                pre=256, steps=[0, 8, 32, 128, 512])


def dataset(cfg, device):
    """Parity split, independent tag reassignment, disjoint states at test."""
    seed, n = cfg["seed"], cfg["n"]
    rng = np.random.default_rng([seed, n, 1])
    d = n.bit_length()
    bits = 2*((np.arange(n*2)[:, None] >> np.arange(d)) & 1) - 1
    parity = bits.prod(1)
    train, test = (rng.permutation(bits[parity == s]) for s in (1, -1))
    rot = np.linalg.qr(rng.normal(size=(128, 128)))[0]
    signal, fresh = train @ rot[:d], test @ rot[:d]
    codes = rng.normal(size=(n, 128-d))
    tags = cfg["scale"] * ((codes-codes.mean(0)) @ rot[d:]) / np.sqrt(128-d)

    def effects(x):
        a = (x[:, :2] > 0).all(1)
        b = (x[:, :4] > 0).all(1)
        return np.column_stack((a-.25, b-.0625))

    # Permute around a random cycle. No row sees the same ID in two views.
    order = rng.permutation(n)
    views = [signal+tags]
    for shift in rng.choice(np.arange(1, n), size=3, replace=False):
        perm = np.empty(n, dtype=int)
        perm[order] = np.roll(order, shift)
        views.append(signal+tags[perm])
    y = effects(train) @ [2., -3.]
    tx = np.vstack([fresh + rng.permutation(tags) for _ in range(2)])
    te = np.tile(effects(test), (2, 1))

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    return (tensor(np.vstack(views[:3])), tensor(np.tile(y, 3)),
            tensor(views[3]), tensor(tx), te)


def init(cfg, device):
    torch.manual_seed(cfg["seed"])
    sizes = [128] + [cfg["width"]]*cfg["depth"] + [1]
    layers = nn.ModuleList()
    for i, j in zip(sizes, sizes[1:]):
        layer = nn.Linear(i, j)
        nn.init.normal_(layer.weight, std=math.sqrt((2 if j > 1 else 1)/i))
        nn.init.zeros_(layer.bias)
        layers.append(layer)
    return layers.to(device)


def forward(net, x):
    h = []
    for i in range(len(net)-1):
        x = net[i](x).relu()
        h.append(x)
    return h, net[-1](x).flatten()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def fit(net, x, y, steps, rate, device, update):
    """Fresh Adam state for every arm. Cumulative train time excludes evaluation."""
    opt = torch.optim.Adam(net.parameters(), lr=rate, foreach=(device == "cuda"))
    previous, cost = 0, 0.
    for step in steps:
        sync(device)
        start = time.monotonic()
        for j in range(previous, step):
            opt.zero_grad(set_to_none=True)
            loss = .5 * (forward(net, x)[1]-y).square().mean()
            loss.backward()
            opt.step()
            if (j+1) % 64 == 0:
                update(j+1)
        sync(device)
        cost += time.monotonic()-start
        yield step, cost
        previous = step


def array(t):
    return t.detach().cpu().numpy().astype(np.float64, copy=False)


def mse(r):
    return float(np.mean(r*r))


def ridge(h, r):
    g = h-h.mean(0)
    gram = g.T @ g
    penalty = max(.02 * np.trace(gram)/len(gram), 1e-12)
    v = np.linalg.solve(gram + penalty*np.eye(len(gram)), g.T @ (r-r.mean()))
    return v, float(r.mean()-h.mean(0) @ v)


def cofire(h):
    """Compare every layer pair. Compute coverage of all consecutive chains from H1."""
    gates, act, norms, rows = [], [], [], []
    # Limit diagnostic cost, using evenly spaced samples from all three views.
    stride = max(1, math.ceil(len(h[0])/2048))
    for a in h:
        x = a[::stride]
        g = (x > 0).astype(float)
        g -= g.mean(0)
        gates.append(g/np.maximum(np.linalg.norm(g, axis=0), 1e-12))
        x = x-x.mean(0)
        act.append(x)
        norms.append(float(np.linalg.norm(x.T @ x)))
    paths = np.eye(h[0].shape[1])
    chains = []
    for i, j in itertools.combinations(range(len(h)), 2):
        block = gates[i].T @ gates[j]
        align = np.linalg.norm(act[i].T @ act[j])**2 / max(norms[i]*norms[j], 1e-15)
        rows.append(dict(src=i+1, dst=j+1, gate=float(block.max(1).mean()),
                         cka=float(align)))
        if j == i+1:
            paths = ((paths @ (block > .5)) > 0).astype(float)
            chains.append(float(paths.any(1).mean()))
    return rows, chains


def tangent(net, prediction, q):
    """Squared sensitivity of each original affine map to a centred output mode."""
    v = torch.as_tensor(q-q.mean(), dtype=prediction.dtype, device=prediction.device)
    v = v / v.norm().clamp_min(1e-12)
    grad = torch.autograd.grad(prediction, tuple(net.parameters()), grad_outputs=v)
    energies = torch.stack([g.square().sum() for g in grad])
    return array(energies).reshape(-1, 2).sum(1)


def inspect(net, x, y, vx):
    h, p = forward(net, x)
    with torch.no_grad():
        vh, vp = forward(net, vx)
    h, vh = list(map(array, h)), list(map(array, vh))
    r, vr = array(y)-array(p), array(y[:len(vx)])-array(vp)
    probes, params = [], []
    for i, a in enumerate(h):
        v, b = ridge(a, r)
        params.append((v, b))
        probes.append(dict(layer=i+1, fit=mse(r-a@v-b), valid=mse(vr-vh[i]@v-b)))
    src = min(range(len(h)-1), key=lambda i: probes[i]["valid"])
    v, b = params[src]
    mode = h[src] @ v + b
    sensitivity = tangent(net, p, mode)
    for row, value in zip(probes, sensitivity):
        row["tangent"] = float(value)
    pairs, chain = cofire(h)
    # Select the least active outgoing contributions in each downstream layer.
    donors = {}
    for j in range(src+1, len(h)):
        score = np.sqrt((h[j]**2).mean(0))*np.linalg.norm(array(net[j+1].weight), axis=0)
        donors[j] = np.argsort(score)[:2].tolist()
    last = probes[-1]["valid"]
    early = probes[src]["valid"]
    stats = dict(source=src+1, hops=len(h)-src-1, chain=chain[-1],
                 base_valid=mse(vr), early_valid=early, last_valid=last,
                 probe_gain=last-early, flag=int(early < min(last, mse(vr))),
                 tangent_head=float(sensitivity[-1]),
                 tangent_total=float(sensitivity.sum()))
    for i, c in enumerate(chain):
        probes[i+1]["chain_from_H1"] = c
    probes[0]["chain_from_H1"] = 1.
    return src, donors, params[-1], stats, probes, pairs


@torch.no_grad()
def edit(base, kind, src, donors, last, x, y, seed):
    """Return a same-shape model. The two occupied channels carry ReLU(+/-z)."""
    model = copy.deepcopy(base)
    if kind == "adam":
        return model
    if kind == "last":
        v, b = last
        model[-1].weight[0].add_(model[-1].weight.new_tensor(v))
        model[-1].bias.add_(b)
        return model
    if kind not in ("sham", "route"):
        raise ValueError(kind)
    # Isolate the two channels at each layer before fitting the correction.
    for j, pair in donors.items():
        for k in pair:
            model[j].weight[k].zero_()
            model[j].bias[k].zero_()
            model[j+1].weight[:, k].zero_()
    h, pred = forward(model, x)
    a, r = array(h[src]), array(y)-array(pred)
    v, b = ridge(a, r)
    if kind == "sham":
        v = np.random.default_rng([seed, 71]).permutation(v)
        b = float(r.mean()-a.mean(0) @ v)
    for j, pair in donors.items():
        for s, k in enumerate(pair):
            if j == src+1:
                sign = 1-2*s
                model[j].weight[k].copy_(model[j].weight.new_tensor(sign*v))
                model[j].bias[k] = sign*b
            else:
                model[j].weight[k, donors[j-1][s]] = 1.
    for s, k in enumerate(donors[len(h)-1]):
        model[-1].weight[0, k] = 1-2*s
    return model


@torch.no_grad()
def measure(net, x, y, vx, tx, te):
    train = array(forward(net, x)[1])-array(y)
    val = array(forward(net, vx)[1])-array(y[:len(vx)])
    out = array(forward(net, tx)[1])
    err = out-te @ [2., -3.]
    gain = np.linalg.lstsq(te, out, rcond=None)[0] / [2., -3.]
    rare = te[:, 1] > 0
    return dict(train=mse(train), valid=mse(val), test=mse(err), rare=mse(err[rare]),
                common=mse(err[~rare]), parent_gain=float(gain[0]),
                exception_gain=float(gain[1]))


def run_one(cfg, device, progress=lambda phase, step: None):
    started = time.monotonic()
    x, y, vx, tx, te = dataset(cfg, device)
    n = cfg["n"]
    base = init(cfg, device)
    progress("initial", 0)
    _, pre_time = next(fit(base, x[:n], y[:n], [cfg["pre"]], .004, device,
                           lambda j: progress("initial", j)))
    with torch.no_grad():
        residual = array(y)-array(forward(base, x)[1])
    start = time.monotonic()
    src, donors, last, stats, probes, pairs = inspect(base, x, y, vx)
    stats.update(initial_train=mse(residual[:n]), conflict=mse(residual[n:]),
                 pre_seconds=pre_time, diagnostic_seconds=time.monotonic()-start)
    rows = []
    # Rotate evaluation order without consuming any training random numbers.
    order = np.random.default_rng([cfg["seed"], 8]).permutation(ARMS)
    for name in order.tolist():
        progress(name, 0)
        start = time.monotonic()
        net = edit(base, name, src, donors, last, x, y, cfg["seed"])
        sync(device)
        setup = time.monotonic()-start
        for step, cost in fit(net, x, y, cfg["steps"], .002, device,
                              lambda j: progress(name, j)):
            metrics = measure(net, x, y, vx, tx, te)
            rows.append(dict(arm=name, step=step, edit_seconds=setup, train_seconds=cost,
                             **metrics))
    stats["total_seconds"] = time.monotonic()-started
    return dict(design=cfg, stats=stats, probes=probes, pairs=pairs, results=rows)


def write_atomic(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def tabular(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def summary(trials):
    groups = defaultdict(list)
    for t in trials:
        cfg = t["design"]
        lookup = {(r["arm"], r["step"]): r for r in t["results"]}
        for step in cfg["steps"]:
            rows = [lookup[a, step] for a in ARMS]
            a, b, c, d = rows
            groups[cfg["n"], cfg["depth"], cfg["scale"], step].append(dict(
                **{r["arm"]+"_mse": r["test"] for r in rows},
                adam_minus_route=a["test"]-d["test"],
                last_minus_route=b["test"]-d["test"],
                sham_minus_route=c["test"]-d["test"],
                adam_minus_route_rare=a["rare"]-d["rare"],
                route_beats_adam=int(d["test"] < a["test"]),
                flagged=t["stats"]["flag"]))
    rows = []
    for (n, depth, scale, step), group in sorted(groups.items()):
        means = {k: float(np.mean([r[k] for r in group])) for k in group[0]}
        rows.append(dict(n=n, depth=depth, scale=scale, step=step, trials=len(group), **means))
    return rows


def report(out, trials):
    if not trials:
        return
    tables = {s: [] for s in ("trials", "probes", "pairs", "results")}
    for i, t in enumerate(trials):
        key = dict(trial=i, **{k: v for k, v in t["design"].items() if k != "steps"})
        tables["trials"].append(dict(**key, **t["stats"]))
        for name in ("probes", "pairs", "results"):
            tables[name].extend(dict(**key, **r) for r in t[name])
    tables["summary"] = summary(trials)
    tmp = out/"morning.zip.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        z.write(out/"manifest.json", "manifest.json")
        z.write(__file__, "wormhole.py")
        for name, table in tables.items():
            data = tabular(table)
            z.writestr(name+".tsv", data)
            if name == "summary":
                write_atomic(out/"summary.tsv", data)
    tmp.replace(out/"morning.zip")


def stop(signum, frame):
    global STOP
    if STOP:
        raise KeyboardInterrupt
    STOP = True
    print("\nFinishing this paired trial. Press Ctrl-C again to drop only this trial.", flush=True)


def device_info(device):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable. Activate your CUDA PyTorch environment.")
        torch.backends.cuda.matmul.allow_tf32 = False
        return torch.cuda.get_device_name(0)
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS unavailable. Activate your Apple Silicon PyTorch environment.")
    return platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument("--hours", type=float, default=4., help="additional hours this session")
    parser.add_argument("--first", type=int, default=110001)
    parser.add_argument("--max-blocks", type=int, default=0, help="limit additional paired trials")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.first < 0 or args.max_blocks < 0 or not math.isfinite(args.hours*3600) or args.hours <= 0:
        parser.error("Use positive hours and nonnegative first and max-blocks.")
    torch.set_num_threads(1)
    out = args.out or Path("wormhole_smoke" if args.smoke else "wormhole_"+args.device)
    root, path = out/"trials", out/"manifest.json"
    if args.report_only and not path.exists():
        parser.error("Missing manifest. Select the existing run with --out.")
    root.mkdir(parents=True, exist_ok=True)
    lock = (out/".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another process is writing this run.")
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.report_only:
        meta = json.loads(path.read_text())
        if meta["sha256"] != digest:
            parser.error("Use the original script to rebuild this report.")
    else:
        name = device_info(args.device)
        meta = dict(sha256=digest, first=args.first, smoke=args.smoke,
                    device=args.device, hardware=name, python=platform.python_version(),
                    system=platform.system(), torch=str(torch.__version__),
                    cuda=torch.version.cuda, numpy=np.__version__)
        if path.exists():
            if json.loads(path.read_text()) != meta:
                parser.error("Run settings, code or environment changed. Use another --out.")
        elif any(root.glob("*.json")):
            parser.error("Existing trials with no manifest. Use another --out.")
        else:
            write_atomic(path, json.dumps(meta, indent=2))
    trials = []
    for i, file in enumerate(sorted(root.glob("*.json"))):
        t = json.loads(file.read_text())
        if file.name != f"{i:08d}.json" or t["design"] != design(i, meta["first"], meta["smoke"]):
            parser.error("Gap or incompatible design in saved trials.")
        trials.append(t)
    if args.report_only:
        report(out, trials)
        print((out/"morning.zip").resolve() if trials else "No completed trials.")
        return
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    start = last_report = last_print = time.monotonic()
    budget = args.hours*3600
    limit = args.max_blocks or (1 if args.smoke else math.inf)
    new = 0
    print(f"{name} | {args.device} | {len(trials)} restored | {args.hours:g} h | "
          "Ctrl-C finishes the current trial", flush=True)

    def progress(phase, step):
        nonlocal last_print
        now = time.monotonic()
        if phase != "start" and now-last_print < 10:
            return
        last_print = now
        elapsed = now-start
        frac = min(1., max(elapsed/budget, new/limit))
        bar = ("#"*int(frac*24)).ljust(24, "-")
        left = datetime.timedelta(seconds=max(0, int(budget-elapsed)))
        line = (f"[{bar}] {frac:6.1%}  budget left {left}  done {len(trials)}  "
                f"n={cfg['n']} d={cfg['depth']} ID={cfg['scale']} seed={cfg['seed']} "
                f"{phase} {step}   ")
        print(("\r" if sys.stdout.isatty() else "")+line,
              end="" if sys.stdout.isatty() else "\n", flush=True)

    try:
        while not STOP and new < limit and time.monotonic()-start < budget:
            i = len(trials)
            cfg = design(i, args.first, args.smoke)
            progress("start", 0)
            result = run_one(cfg, args.device, progress)
            write_atomic(root/f"{i:08d}.json", json.dumps(result, allow_nan=False))
            trials.append(result)
            new += 1
            if new == 1 or time.monotonic()-last_report >= 300:
                report(out, trials)
                last_report = time.monotonic()
    except KeyboardInterrupt:
        print("\nInterrupted. All completed trials retained.")
    finally:
        print(f"\n{new} new paired trials | {len(trials)} total | "
              f"{time.monotonic()-start:.1f}s this session")
        report(out, trials)
        if trials:
            print("Send", (out/"morning.zip").resolve())
        lock.close()


if __name__ == "__main__":
    main()
