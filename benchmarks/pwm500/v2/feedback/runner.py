"""Resumable six-arm PWM500 v2 feedback runner for RTX 3060 (and CPU smoke preflight).

Reuses PowerPanel from benchmarks/pwm500/v2/power.py, data/splits/models/fit/run utilities from
benchmarks/pwm500/, and v2/sequence.py evaluation semantics without modifying existing runners.

Six arms:
  1. baseline                - no feedback, no feature memory, un-gated joint ridge readout
  2. two_hit                 - no feedback, no feature memory, two-hit gated readout (Q3, Q4)
  3. memory_two_hit          - no feedback, historical [mid, final] memory + two-hit readout
  4. direct_feedback_two_hit - direct gradient feedback (Q_t = P_t) + two-hit readout
  5. memory_feedback_two_hit - memory-mediated feedback (Q_t = M_t) + two-hit readout
  6. combined_feedback       - combined feedback (Q_t = beta P_t + (1-beta) M_t) + historical
                               [mid, final] feature memory + two-hit readout

Full RTX 3060 trial: 4,096 and 16,384 training sequences, 8 seeds (67001..67008),
genuine (perm=0) and dependence-preserving permuted (perm=1) labels, 6 arms = 192 fits.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import fcntl
import hashlib
import io
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import motifteach

HERE = Path(__file__).resolve().parent
V2_DIR = HERE.parent
PWM500_DIR = V2_DIR.parent
for d in (str(HERE), str(V2_DIR), str(PWM500_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from data import C, DIGEST, M, check_splits  # noqa: E402
from fit import atomic, batches, dump, tensor  # noqa: E402
from models import onehot  # noqa: E402
from power import PowerPanel  # noqa: E402
from grid import GridPanel  # noqa: E402
import grid as grid_defaults  # noqa: E402
from run import save_npz  # noqa: E402

from feedback_op import FeedbackConfig  # noqa: E402
from readout import fit_confirmation_heads, measure_feedback  # noqa: E402
from trainer import train_with_feedback  # noqa: E402


ARM_SPECS: dict[str, dict] = {
    'baseline': dict(
        feedback_mode='none',
        use_feature_memory=False,
        primary_readout='joint',
        description='No detector feedback, final features only, un-gated joint ridge on Q3 U Q4',
    ),
    'two_hit': dict(
        feedback_mode='none',
        use_feature_memory=False,
        primary_readout='two_hit',
        description='No detector feedback, final features only, independent two-hit gate on Q3, Q4',
    ),
    'wiring_cost': dict(
        feedback_mode='none',
        use_feature_memory=False,
        primary_readout='two_hit',
        description='two_hit + L1 on head.weight (detector-to-context effects), weight --wiring-lambda',
    ),
    'memory_two_hit': dict(
        feedback_mode='none',
        use_feature_memory=True,
        primary_readout='memory_two_hit',
        description='No detector feedback, historical [mid, final] feature memory + two-hit gate',
    ),
    'direct_feedback_two_hit': dict(
        feedback_mode='direct',
        use_feature_memory=False,
        primary_readout='two_hit',
        description='Direct gradient feedback Q_t = P_t + independent two-hit gate on Q3, Q4',
    ),
    'memory_feedback_two_hit': dict(
        feedback_mode='memory',
        use_feature_memory=False,
        primary_readout='two_hit',
        description='Memory-mediated gradient feedback Q_t = M_t + independent two-hit gate',
    ),
    'combined_feedback': dict(
        feedback_mode='combined',
        use_feature_memory=True,
        primary_readout='memory_two_hit',
        description='Combined feedback Q_t = beta P_t + (1-beta) M_t + historical feature memory + two-hit gate',
    ),
}
# wiring_cost is opt-in via --arms, so the default six arms / 192 fits are unchanged.
ARM_ORDER = [a for a in ARM_SPECS if a != 'wiring_cost']


def stage_plan(stage: str) -> tuple[dict, list[int], list[int]]:
    if stage == 'smoke':
        cfg = dict(batch=8, epochs=2, val=32, test=64, reps=1)
        sizes = [64]
        seeds = [67001]
    elif stage == 'pilot':
        cfg = dict(batch=32, epochs=12, val=1024, test=4096, reps=8)
        sizes = [4096]
        seeds = [67001, 67002]
    elif stage == 'full':
        cfg = dict(batch=32, epochs=32, val=1024, test=16384, reps=32)
        sizes = [4096, 16384]
        seeds = list(range(67001, 67009))
    else:
        raise ValueError(f'Unknown stage: {stage}')
    return cfg, sizes, seeds


def make_feedback_config(arm: str, lam: float, rho: float, beta: float) -> FeedbackConfig:
    spec = ARM_SPECS[arm]
    return FeedbackConfig(mode=spec['feedback_mode'], lam=lam, rho=rho, beta=beta)


def run_job(
    root: Path,
    panel: PowerPanel,
    cfg: dict,
    n: int,
    perm: int,
    arm: str,
    fb_cfg: FeedbackConfig,
    device: torch.device,
    wiring_lambda: float = 0.0,
) -> None:
    path = root / f'{panel.seed}_{n}_{perm}_{arm}'
    path.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    # Paired data generation identical to v2/sequence.py.
    counts = np.zeros(M, dtype=int)
    x, _, y = panel.sample(n, 1, 'base', counts)
    v, _, vy = panel.sample(cfg['val'], 2, 'base')
    test, clean, _ = panel.sample(cfg['test'], 3, 'base')
    pre, post, delta = panel.probes(cfg['reps'], 'base')
    check_splits(x, v, test, pre)
    check_splits(x, v, test, post)

    cut = n // 2
    q = n // 4
    if perm:
        # Dependence-preserving joint row permutation within each disjoint partition block
        # (Q1, Q2, Q3, Q4, val). Preserves cross-context covariance and satisfies both
        # 4-quarter and 3-block (v2/audit.py) permutation invariants.
        blocks = [y[:q], y[q:cut], y[cut:cut + q], y[cut + q:], vy]
        for i, part in enumerate(blocks):
            panel.rng(700 + i).shuffle(part, axis=0)

    mu = y[:cut].mean(axis=0)
    sd = np.clip(y[:cut].std(axis=0), 1e-4, None)
    inputs = np.concatenate([x[cut:], test, pre, post])
    bs = int(cfg['batch'])

    @torch.no_grad()
    def snapshot(model, b, epoch: int) -> None:
        acts = []
        preds = []
        for chunk in batches(inputs, bs):
            pred, z, _ = model(onehot(tensor(chunk, device)), b)
            acts.append(z.cpu().numpy())
            preds.append(pred.cpu().numpy())
        save_npz(
            path / f'e{epoch}.npz',
            z=np.vstack(acts).astype(np.float32),
            native=(np.vstack(preds)[cut:] * sd + mu).astype(np.float32),
        )

    info, fb_trace = train_with_feedback(
        job=path,
        config=cfg,
        train_x=x[:cut],
        train_y=(y[:cut] - mu) / sd,
        val_x=v,
        val_y=(vy - mu) / sd,
        seed=panel.seed,
        fb_cfg=fb_cfg,
        device=device,
        observe=snapshot,
        wiring_lambda=wiring_lambda if arm == 'wiring_cost' else 0.0,
    )

    mid_epoch = max(1, int(cfg['epochs']) // 2)
    final_epoch = int(cfg['epochs'])
    times = [mid_epoch, final_epoch] if mid_epoch != final_epoch else [final_epoch]
    spec = ARM_SPECS[arm]

    rows: list[dict] = []
    first_z = None
    prior_state: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for epoch in times:
        with np.load(path / f'e{epoch}.npz') as saved:
            z = saved['z']
            native = saved['native']

        def record(readout_name: str, pred: np.ndarray, perm_gate: np.ndarray) -> None:
            base_key = readout_name.removeprefix('memory_')
            prev = prior_state.get(base_key, (None, None))
            row, state, diff = measure_feedback(
                panel, clean, delta, pred, cfg['reps'], prev, counts, n
            )
            if epoch == times[0]:
                prior_state[readout_name] = state
            is_primary = bool(epoch == final_epoch and readout_name == spec['primary_readout'])
            rows.append(dict(
                seed=panel.seed,
                n=n,
                perm=perm,
                arm=arm,
                feedback_mode=fb_cfg.mode,
                epoch=epoch,
                readout=readout_name,
                is_primary=is_primary,
                fit_s=float(info['fit_s']),
                feedback_s=float(info['feedback_s']),
                params=int(info['params']),
                steps=int(info['steps']),
                val_best=float(info['val']),
                val_final=float(info['final_val']),
                best_epoch=int(info['best_epoch']),
                final_q_trace=float(fb_trace[-1]['q_trace']) if fb_trace else 0.0,
                final_m_trace=float(fb_trace[-1]['m_trace']) if fb_trace else 0.0,
                final_suppressed_frac=float(fb_trace[-1]['mean_suppressed_frac']) if fb_trace else 0.0,
                final_confirmed=float(fb_trace[-1]['confirmed_count']) if fb_trace else 0.0,
                final_protected=float(fb_trace[-1]['protected_count']) if fb_trace else 0.0,
                **row,
            ))
            save_npz(
                path / f'raw_{epoch}_{readout_name}.npz',
                test=pred[:len(test)].astype(np.float32),
                diff=diff.astype(np.float32),
                permission=perm_gate.astype(np.float32),
            )

        record('native', native, np.empty(0, dtype=np.float32))
        head_preds = fit_confirmation_heads(z, y[cut:], panel.seed)
        for rname, (pred, gate) in head_preds.items():
            record(rname, pred, gate)

        if first_z is not None:
            mem_preds = fit_confirmation_heads(np.column_stack((first_z, z)), y[cut:], panel.seed)
            for rname in ('joint', 'two_hit'):
                pred, gate = mem_preds[rname]
                record('memory_' + rname, pred, gate)
        else:
            first_z = z
            if len(times) == 1:
                for rname in ('joint', 'two_hit'):
                    pred, gate = head_preds[rname]
                    record('memory_' + rname, pred, gate)

    peak_bytes = int(torch.cuda.max_memory_allocated()) if device.type == 'cuda' else None
    elapsed = time.monotonic() - start
    for r in rows:
        r['wall_s'] = float(elapsed)
        r['peak_mb'] = float(peak_bytes / (2 ** 20)) if peak_bytes is not None else None

    save_npz(path / 'truth.npz', clean=clean, delta=delta, counts=counts, y=y, vy=vy)
    panel.save(path / 'panel.npz')
    save_npz(path / 'exposure.npz', counts=counts, **panel.groups)
    dump(path / 'feedback_trace.json', fb_trace)
    dump(path / 'training.json', dict(
        arm=arm,
        spec=spec,
        feedback_config=dataclasses.asdict(fb_cfg),
        info=info,
        elapsed=elapsed,
        peak_bytes=peak_bytes,
    ))
    dump(path / 'rows.json', rows)
    # Remove active resume checkpoint only after rows.json is atomically committed.
    (path / 'checkpoint.pt').unlink(missing_ok=True)


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = sorted(set().union(*(r.keys() for r in rows)))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=keys, delimiter='\t')
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, lambda p: p.write_text(buf.getvalue()))


def summarize(root: Path, grid: list[tuple[int, int, int, str]]) -> None:
    all_rows: list[dict] = []
    primary_rows: list[dict] = []
    for seed, n, perm, arm in grid:
        p = root / f'{seed}_{n}_{perm}_{arm}' / 'rows.json'
        if not p.exists():
            continue
        rows = json.loads(p.read_text())
        all_rows.extend(rows)
        primary_rows.extend([r for r in rows if r.get('is_primary')])

    write_tsv(root / 'summary.tsv', all_rows)
    write_tsv(root / 'primary.tsv', primary_rows)

    # Paired within-seed comparison table prioritizing rare strong recovery at matched specificity.
    key_metrics = [
        'rare_strong_rate_spec95',
        'rare_strong_sens_spec95',
        'rare_strong_found_spec95',
        'rare_strong_ap',
        'rare_strong_sensitivity',
        'rare_strong_capped30_sens',
        'rare_strong_active_mse',
        'rare_strong_wild_rate',
        'rare_strong_kept',
        'held_spec95',
        'specificity',
        'false',
        'null_power',
        'common_strong_rate_spec95',
        'rare_weak_rate_spec95',
        'common_weak_rate_spec95',
        'mse',
        'clean_r2',
        'p99',
        'wild',
        'fit_s',
        'feedback_s',
        'peak_mb',
    ]
    by_key = {(r['seed'], r['n'], r['perm'], r['arm']): r for r in primary_rows}
    ns = sorted({r['n'] for r in primary_rows})
    perms = sorted({r['perm'] for r in primary_rows})
    seeds = sorted({r['seed'] for r in primary_rows})

    comp_rows: list[dict] = []
    for n in ns:
        for perm in perms:
            for arm in ARM_ORDER:
                grp = [by_key[(s, n, perm, arm)] for s in seeds if (s, n, perm, arm) in by_key]
                if not grp:
                    continue
                entry: dict[str, object] = dict(n=n, perm=perm, arm=arm, seeds=len(grp))
                for m in key_metrics:
                    vals = [float(r[m]) for r in grp if r.get(m) is not None]
                    entry[m + '_mean'] = float(np.mean(vals)) if vals else None
                    entry[m + '_sd'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                for ref_arm in ('baseline', 'two_hit'):
                    for m in ('rare_strong_rate_spec95', 'rare_strong_sens_spec95',
                              'rare_strong_ap', 'rare_strong_sensitivity',
                              'held_spec95', 'false', 'mse'):
                        diffs = [
                            float(by_key[(s, n, perm, arm)][m]) - float(by_key[(s, n, perm, ref_arm)][m])
                            for s in seeds
                            if (s, n, perm, arm) in by_key and (s, n, perm, ref_arm) in by_key
                            and by_key[(s, n, perm, arm)].get(m) is not None
                            and by_key[(s, n, perm, ref_arm)].get(m) is not None
                        ]
                        entry[f'delta_vs_{ref_arm}_{m}'] = float(np.mean(diffs)) if diffs else None
                comp_rows.append(entry)
    write_tsv(root / 'comparison.tsv', comp_rows)


def build_archives(root: Path, grid: list[tuple[int, int, int, str]],
                   source_files: list[Path], manifest: Path) -> None:
    for full in (False, True):
        dest = root / ('raw.zip' if full else 'compact.zip')
        tmp = dest.with_suffix('.tmp')
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            for f in source_files:
                if f.exists():
                    z.write(f, 'source/' + str(f.relative_to(PWM500_DIR)))
            z.write(manifest, 'config.json')
            for tsv_name in ('summary.tsv', 'primary.tsv', 'comparison.tsv'):
                tsv = root / tsv_name
                if tsv.exists():
                    z.write(tsv, tsv_name)
            for job in grid:
                folder = root / '_'.join(map(str, job))
                if not folder.exists():
                    continue
                for f in sorted(folder.iterdir()):
                    keep_compact = f.suffix == '.json' or f.name in ('panel.npz', 'exposure.npz')
                    keep_raw = f.suffix in ('.json', '.npz', '.pt')
                    if keep_compact or (full and keep_raw):
                        z.write(f, str(f.relative_to(root)))
        tmp.replace(dest)
        print('Archive', dest, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='PWM500 v2 six-arm detector-gradient feedback runner')
    parser.add_argument('stage', choices=['smoke', 'pilot', 'full'])
    parser.add_argument('--source', type=Path, required=True, help='Path to verified JASPAR 2024 PFM file')
    parser.add_argument('--out', type=Path, required=True, help='Output root directory (outside checkout)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--mode', choices=['independent', 'aligned', 'opposed'], default='independent')
    parser.add_argument('--batch', type=int, default=None, help='Override batch size')
    parser.add_argument('--grid-cell', type=int, default=None,
                        help='Active motifs per grid cell (grid panel only)')
    parser.add_argument('--grid-decoys', type=int, default=None,
                        help='Zero-weight decoys per insertion rung (grid panel only)')
    parser.add_argument('--sizes', default=None,
                        help='Comma-separated subset of the stage training-set sizes')
    parser.add_argument('--panel', choices=['power', 'grid'], default='power',
                        help='Panel construction: power-law (default) or factorial grid')
    parser.add_argument('--epochs', type=int, default=None, help='Override epoch budget')
    parser.add_argument('--arms', default=None, help='Comma-separated subset of arms to run')
    parser.add_argument('--wiring-lambda', type=float, default=0.0, help='L1 weight on head.weight, wiring_cost arm only')
    parser.add_argument('--lam', type=float, default=0.75, help='Max reversible suppression strength in [0, 1)')
    parser.add_argument('--rho', type=float, default=0.80, help='Historical feedback EMA retention in [0, 1)')
    parser.add_argument('--beta', type=float, default=0.50, help='Combined feedback direct blend weight in [0, 1]')
    args = parser.parse_args()

    cfg, sizes, seeds = stage_plan(args.stage)
    if args.batch is not None:
        cfg['batch'] = args.batch
    if args.epochs is not None:
        cfg['epochs'] = args.epochs

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check NVIDIA driver and PyTorch CUDA installation.')

    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    arms = ARM_ORDER if args.arms is None else [a for a in ARM_SPECS if a in set(args.arms.split(','))]
    if args.sizes is not None:
        wanted = {int(v) for v in args.sizes.split(',')}
        sizes = [v for v in sizes if v in wanted]
        if not sizes:
            parser.error(f'--sizes {args.sizes} matches none of this stage\'s sizes')
    grid = [(s, n, k, arm) for s in seeds for n in sizes for k in (0, 1) for arm in arms]
    root = args.out.resolve() / args.mode / args.stage
    root.mkdir(parents=True, exist_ok=True)

    lock = (root / 'lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    source_files = [
        HERE / 'feedback_op.py',
        HERE / 'trainer.py',
        HERE / 'readout.py',
        HERE / 'runner.py',
        HERE / 'audit.py',
        HERE / 'test_feedback.py',
        HERE / 'launch.sh',
        V2_DIR / 'power.py',
        V2_DIR / 'grid.py',
        V2_DIR / 'sequence.py',
        PWM500_DIR / 'data.py',
        PWM500_DIR / 'fit.py',
        PWM500_DIR / 'models.py',
        PWM500_DIR / 'run.py',
        PWM500_DIR / 'metrics.py',
    ]

    if args.grid_cell is not None:
        grid_defaults.PER_CELL = args.grid_cell
    if args.grid_decoys is not None:
        grid_defaults.DECOYS_PER_COUNT = args.grid_decoys
    config = dict(
        stage=args.stage,
        mode=args.mode,
        panel=args.panel,
        grid_cell=args.grid_cell,
        grid_decoys=args.grid_decoys,
        cfg=cfg,
        hyperparams=dict(lam=args.lam, rho=args.rho, beta=args.beta, wiring_lambda=args.wiring_lambda),
        arms=arms,
        grid=[list(j) for j in grid],
        source=DIGEST,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        device=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu',
        teacher=motifteach.__version__,
        files={
            str(f.relative_to(PWM500_DIR)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in source_files if f.exists()
        },
    )
    manifest = root / 'config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
        raise SystemExit('Existing output directory has different code or settings. Choose a new --out.')
    dump(manifest, config)

    todo = [j for j in grid if not (root / '_'.join(map(str, j)) / 'rows.json').exists()]
    print(
        f'PWM500 v2 feedback [{args.mode}/{args.stage}] remaining {len(todo)}/{len(grid)} '
        f'on {config["device"]} cfg={cfg} hp={config["hyperparams"]}',
        flush=True,
    )

    t0 = time.monotonic()
    panel = None
    for idx, (seed, n, perm, arm) in enumerate(todo, 1):
        if panel is None or panel.seed != seed:
            panel_class = GridPanel if args.panel == 'grid' else PowerPanel
            panel = panel_class(args.source, seed, args.mode)
        fb_cfg = make_feedback_config(arm, lam=args.lam, rho=args.rho, beta=args.beta)
        print(f'[{len(grid) - len(todo) + idx}/{len(grid)}] seed={seed} n={n} perm={perm} arm={arm}', flush=True)
        run_job(root, panel, cfg, n, perm, arm, fb_cfg, device, args.wiring_lambda)
        elapsed = time.monotonic() - t0
        eta = elapsed * (len(todo) - idx) / idx
        print(f'  done | elapsed {elapsed:.0f}s | rough ETA {eta:.0f}s', flush=True)

    summarize(root, grid)
    build_archives(root, grid, source_files, manifest)
    print(f'Completed {len(grid)}/{len(grid)} fits in {root}', flush=True)


if __name__ == '__main__':
    main()
