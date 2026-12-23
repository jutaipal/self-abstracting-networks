"""Execute through launch.sh. Outputs and checkpoints live outside the checkout.

Six arms over the PWM500 v2 power-law panel. The arms differ in two things only:
which detectors are permitted to influence the prediction, and whether confirmed
redundant learning directions are suppressed in the detector gradient. Panels,
splits, probes, training budget and metrics are shared with v2 and the evaluation
functions are imported from it rather than restated.
"""
import sys
import time
import json
import zipfile
import hashlib
import fcntl
import argparse
import platform
from pathlib import Path

HERE = Path(__file__).resolve().parent
# This directory first: v2 has modules of the same name (audit) and they must not
# shadow the ones here. The shared PWM500 modules are appended, not prepended.
sys.path.insert(0, str(HERE))
sys.path += [str(HERE.parent / 'v2'), str(HERE.parent)]

import numpy as np
import torch
import motifteach
from power import PowerPanel
from data import M, C, DIGEST, check_splits
from fit import tensor, onehot, batches, dump
from run import save_npz
from sequence import measure, heads, scores
from feedback import ARMS, ORDER
from trainloop import train_feedback

REFERENCE = ('pooled', 'joint', 'shuffle')


def gated(z, y, h, n):
    """Ridge head under a per-detector permission gate, matching v2's heads().

    h = 0 withholds a detector entirely, h = 1 admits it. The gate scales the
    ridge problem rather than deleting columns, so permission is continuous and
    reversible. Only the first n rows of z carry labels; the rest are predicted.
    """
    y = y.astype(float)
    mu = y.mean(0)
    center = z[:n].mean(0)
    scale = z[:n].std(0).clip(.01)
    x = (z - center) / scale
    X = x[:n].astype(float)
    gram = X.T @ X / n
    rhs = X.T @ (y - mu) / n

    def ridge(g):
        w = np.sqrt(g)
        return w[:, None] * np.linalg.solve(gram * w[:, None] * w[None, :] + np.eye(len(w)),
                                            w[:, None] * rhs)
    full = ridge(np.ones(X.shape[1]))
    common = full.mean(1, keepdims=True)
    w = ridge(h)
    coef = common + w - w.mean(1, keepdims=True)
    return x[n:] @ coef.astype('f') + mu


def matched(p, truth, response, target):
    """Primary endpoint. Sensitivity is read at the response threshold where decoy
    specificity equals a fixed target, so arms are compared at equal specificity
    rather than at a shared absolute cutoff that each arm meets differently."""
    null = p.kind == 0
    peak = abs(response).max(1)
    tau = float(np.quantile(peak[null], target))
    mask = abs(truth) > .01
    hit = ((response * np.sign(truth) >= .5 * abs(truth)) & mask).sum(1) / mask.sum(1).clip(1)
    detected = (hit >= .75) & (peak >= tau) & (p.kind > 0)
    out = {'matched_threshold': tau, 'matched_target': target,
           'matched_false': int(((peak >= tau) & null).sum()),
           'matched_specificity': float((peak < tau)[null].mean())}
    for name, m in p.groups.items():
        out['matched_' + name + '_found'] = int(detected[m].sum())
        out['matched_' + name + '_rate'] = float(detected[m].mean())
    for name, m in [('weak', p.kind == 1), ('strong', p.kind == 2)]:
        out['matched_' + name + '_found'] = int(detected[m].sum())
    return out


def run_job(root, p, cfg, n, perm, arm, device, method):
    path = root / f'{p.seed}_{n}_{perm}_{arm}'
    path.mkdir(exist_ok=True)
    spec = ARMS[arm]
    f = tensor(p.filters, device)
    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    counts = np.zeros(M, dtype=int)
    x, _, y = p.sample(n, 1, 'base', counts)
    v, _, vy = p.sample(cfg['val'], 2, 'base')
    test, clean, _ = p.sample(cfg['test'], 3, 'base')
    pre, post, delta = p.probes(cfg['reps'], 'base')
    check_splits(x, v, test, pre)
    check_splits(x, v, test, post)
    cut = n // 2
    # Identical block structure to v2, so a permuted run keeps the dependence of
    # each block and the two confirmation partitions stay disjoint.
    if perm:
        for i, part in enumerate([y[:cut], y[cut:cut + n // 4], y[cut + n // 4:], vy]):
            p.rng(700 + i).shuffle(part, axis=0)
    mu = y[:cut].mean(0)
    sd = y[:cut].std(0).clip(1e-4)
    inputs = np.concatenate([x[cut:], test, pre, post])
    bs = cfg['batch']
    held = {}

    @torch.no_grad()
    def snapshot(model, b, epoch, gates):
        acts = []
        preds = []
        for chunk in batches(inputs, bs):
            pred, z, _ = model(onehot(tensor(chunk, device)), b)
            acts.append(z.cpu().numpy())
            preds.append(pred.cpu().numpy())
        save_npz(path / f'e{epoch}.npz', z=np.vstack(acts),
                 native=np.vstack(preds)[cut:] * sd + mu,
                 confirmed=gates['confirmed'].cpu().numpy(),
                 independent=gates['independent'].cpu().numpy())

    # Confirmation reads the head rows x[cut:], never fitted by the weights. Its two
    # halves are the two label blocks permuted separately above, so a permuted run
    # keeps each block's dependence and the partitions stay disjoint.
    _, b, gates, fb, info = train_feedback(path, method, cfg, spec, x[:cut], (y[:cut] - mu) / sd,
                                           v, (vy - mu) / sd, f, p.seed, snapshot,
                                           confirm_x=x[cut:], confirm_y=(y[cut:] - mu) / sd)
    info['arm'] = arm
    info['method'] = method
    times = [max(1, cfg['epochs'] // 2), cfg['epochs']]
    rows = []
    memory = {}
    for epoch in times:
        with np.load(path / f'e{epoch}.npz') as saved:
            z = saved['z']
            native = saved['native']
            confirmed = saved['confirmed']
            independent = saved['independent']
        truth = delta.reshape(M, cfg['reps'], C).mean(1)
        # Permission by arm. The baseline admits every detector; the memory arm
        # reads historical confirmation instead of the current epoch's.
        if spec['permission'] == 'all':
            h = np.ones(M)
        elif spec['permission'] == 'memory':
            h = fb.evidence_memory.cpu().numpy().astype(float)
        else:
            h = confirmed.astype(float)

        def record(name, pred, gate):
            prior = memory.get(name, (None, None))
            row, state, diff = measure(p, clean, delta, pred, cfg['reps'], prior)
            row.update(matched(p, truth, diff.mean(1), cfg['target']))
            row.update(confirmed_count=int((confirmed > .5).sum()),
                       independent_count=int((independent > .5).sum()),
                       permission_mass=float(gate.sum()) if gate.size else None)
            if epoch == times[0]:
                memory[name] = state
            rows.append(dict(seed=p.seed, n=n, perm=perm, arm=arm, method=method,
                             epoch=epoch, head=name, **row))
            save_npz(path / f'raw_{epoch}_{name}.npz', test=pred[:len(test)].astype('f'),
                     diff=diff.astype('f'), permission=gate)
        record('native', native, np.empty(0))
        record('gated', gated(z, y[cut:], h, len(y) - cut), h)
        for name, pred, g in heads(z, y[cut:], p.seed):
            if name in REFERENCE:
                record(name, pred, g)
    save_npz(path / 'truth.npz', clean=clean, delta=delta, counts=counts, y=y, vy=vy)
    p.save(path / 'panel.npz')
    save_npz(path / 'exposure.npz', counts=counts, **p.groups)
    save_npz(path / 'feedback.npz', memory=fb.memory.cpu().numpy().astype('f'),
             current=fb.current.cpu().numpy().astype('f'),
             evidence_memory=fb.evidence_memory.cpu().numpy(),
             activation_rate=fb.activation_rate.cpu().numpy(),
             held=fb.release().cpu().numpy())
    dump(path / 'training.json', dict(info=info, elapsed=time.monotonic() - start,
         peak_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None))
    dump(path / 'rows.json', rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['smoke', 'pilot', 'long'])
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--mode', choices=['independent', 'aligned', 'opposed'],
                        default='independent')
    parser.add_argument('--method', default='A', help='detector method from models.Net')
    args = parser.parse_args()
    smoke = args.stage == 'smoke'
    long = args.stage == 'long'
    cfg = dict(batch=8 if smoke else 32,
               epochs=2 if smoke else 32 if long else 12,
               val=32 if smoke else 1024,
               test=64 if smoke else 16384 if long else 4096,
               reps=1 if smoke else 32 if long else 8,
               target=.99)
    sizes = [64] if smoke else [4096, 16384] if long else [4096]
    seeds = range(67001, 67001 + (8 if long else 1))
    grid = [(s, n, k, a) for s in seeds for n in sizes for k in (0, 1) for a in ORDER]
    root = args.out / args.mode / args.stage
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device = torch.device(args.device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    files = ([HERE / f for f in ('feedback.py', 'trainloop.py', 'run_feedback.py',
                                 'test_feedback.py', 'launch.sh')]
             + [HERE.parent / 'v2' / f for f in ('power.py', 'sequence.py')]
             + [HERE.parent / f for f in ('data.py', 'fit.py', 'run.py', 'models.py', 'metrics.py')])
    config = dict(mode=args.mode, cfg=cfg, grid=grid, arms=ARMS, method=args.method,
                  source=DIGEST, torch=str(torch.__version__), numpy=np.__version__,
                  python=platform.python_version(),
                  device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
                  teacher=motifteach.__version__,
                  files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    manifest = root / 'config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
        raise ValueError('New configuration requires a new --out')
    dump(manifest, config)
    todo = [j for j in grid if not (root / '_'.join(map(str, j)) / 'rows.json').exists()]
    print('Remaining', len(todo), 'of', len(grid), config['device'], cfg, flush=True)
    start = time.monotonic()
    panel = None
    for i, (seed, n, k, a) in enumerate(todo, 1):
        if panel is None or panel.seed != seed:
            panel = PowerPanel(args.source, seed, args.mode)
        print('Starting', seed, n, k, a, flush=True)
        run_job(root, panel, cfg, n, k, a, device, args.method)
        elapsed = time.monotonic() - start
        print(f'{len(grid) - len(todo) + i}/{len(grid)} elapsed {elapsed:.0f}s '
              f'ETA {elapsed * (len(todo) - i) / i:.0f}s', flush=True)
    for full in [False, True]:
        dest = root / ('raw.zip' if full else 'compact.zip')
        with zipfile.ZipFile(dest.with_suffix('.tmp'), 'w', zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, 'source/' + f.name)
            z.write(manifest, 'config.json')
            for job in grid:
                folder = root / '_'.join(map(str, job))
                for f in sorted(folder.iterdir()):
                    if (f.suffix == '.json' or f.name in ('panel.npz', 'exposure.npz',
                                                          'feedback.npz')
                            or (full and f.suffix == '.npz')):
                        z.write(f, str(f.relative_to(root)))
        dest.with_suffix('.tmp').replace(dest)
        print(dest, flush=True)


if __name__ == '__main__':
    main()
