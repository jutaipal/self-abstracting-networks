"""Track 2 runner: Evaluate overlap rules on Feature-Kept (Sahu/DREAM), PWM500-VEP, and Raw DREAM.

Tests whether the filter-overlap / steric-competition findings from Track 1 (PFMC2-3D-VEP) hold on
standard benchmarks whose ground truth does NOT enforce 3D steric exclusion:
  - feature_kept_dream (80-bp real yeast DREAM backgrounds, 32 active + 16 null exact words)
  - feature_kept_sahu  (80-bp real human Sahu backgrounds, 32 active + 16 null exact words)
  - exp_dream_demo     (real measured yeast expression on DREAM 2022 demo_train.txt)
  - pwm500_vep_indep   (256-bp JASPAR 2024 628 PWMs, C=8 contexts, independent backgrounds)
  - pwm500_vep_collin  (256-bp JASPAR 2024 628 PWMs, C=8 contexts, collinear decoy clusters)

Saves incremental JSON/TSV after every (task, model) pair and supports `--resume`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
BUILDERS_DIR = VEP_DIR / 'builders'
for d in (str(VEP_DIR), str(HERE), str(BUILDERS_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_experimental import build_dream_demo  # noqa: E402
from build_feature_kept import build_feature_kept  # noqa: E402
from build_pwm500_vep import build_pwm500_vep  # noqa: E402
from evaluator import evaluate_native  # noqa: E402
from models_overlap import (  # noqa: E402
    MotifOccupancyNet,
    SanMatrixNet,
    ShortKmerCNN,
    predict_batched,
    resolve_device,
    seqs_to_onehot,
)
from run_track1 import compute_overlap_clutter_corr, train_one  # noqa: E402
from schema import load_bundle, parse_vector  # noqa: E402
from vep_metrics import evaluate_ensemble_stability  # noqa: E402


def _load_split(bundle, split: str, max_n: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [r for r in bundle.sequences if r['split'] == split]
    if max_n is not None:
        rows = rows[:max_n]
    seqs = [r['sequence'] for r in rows]
    y = np.vstack([parse_vector(r, 'label', bundle.output_dim) for r in rows])
    return seqs_to_onehot(seqs), torch.as_tensor(y, dtype=torch.float32)


def make_track2_model(name: str, out_dim: int, anchor: torch.Tensor, n_motifs: int, width: int) -> tuple[nn.Module, str]:
    max_dp = min(8, max(4, width - 2))
    fp_half = max(3, width // 2 - 1)
    if name == 'short_kmer_cnn':
        return ShortKmerCNN(out_dim=out_dim, channels=48, kernel_size=5), 'none'
    if name == 'motif_unconstrained':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='unconstrained'), 'none'
    if name == 'motif_within_max':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='within_max'), 'none'
    if name == 'motif_1d_steric_maxwarm':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='1d_steric',
                                 max_dp=max_dp, footprint_1d_half=fp_half, n_iters=2), 'maxwarm'
    if name == 'motif_3d_learned_maxwarm':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='3d_learned',
                                 max_dp=max_dp, n_iters=2), 'maxwarm'
    if name == 'san_net_matrix':
        return SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width, use_3d_steric=False), 'none'
    if name == 'san_net_matrix_3d_maxwarm':
        return SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width, use_3d_steric=True,
                            max_dp=max_dp, n_iters=2), 'maxwarm'
    raise ValueError(f'Unknown model: {name}')


def _summarize_task(task: str, name: str, per_seed: list[dict], ens: dict, n_params: int) -> dict:
    def avg(fn):
        vals = [fn(s) for s in per_seed]
        vals = [v for v in vals if v is not None and math.isfinite(v)]
        return round(float(np.mean(vals)), 4) if vals else None

    def get_rd_rms(s):
        rds = s['scores']['seq_total'].get('redraws', {})
        for k in ('uniform_keep_sites', 'markov_keep_sites', 'dinuc_keep_sites', 'dinuc_full'):
            if k in rds:
                return rds[k].get('pred_rms_diff')
        return None

    def get_clt(s):
        cc = s['scores'].get('clt_cancellation', {})
        if not cc.get('available'):
            return None
        byk = cc.get('by_redraw_kind', {})
        for k in ('uniform_keep_sites', 'markov_keep_sites', 'dinuc_keep_sites'):
            if k in byk:
                return byk[k].get('clt_cancellation_ratio')
        return None

    return dict(
        task=task,
        model=name,
        n_params=n_params,
        train_s=avg(lambda s: s['train']['train_s']),
        seq_r=avg(lambda s: s['scores']['seq_total'].get('pearson_r')),
        seq_clean_r=avg(lambda s: s['scores']['seq_total'].get('clean_r')),
        redraw_rms=avg(get_rd_rms),
        snv_r=avg(lambda s: s['scores']['var_total'].get('snv_r') if s['scores']['var_total'].get('available') else None),
        snv_slope=avg(lambda s: s['scores']['var_total'].get('snv_slope') if s['scores']['var_total'].get('available') else None),
        all_causal_spec95=avg(lambda s: s['scores']['var_feature'].get('causal_strata', {}).get('all_causal', {}).get('rate_spec95')
                              if s['scores']['var_feature'].get('available') else None),
        neut_rms=avg(lambda s: s['scores']['var_feature'].get('neutral_clutter', {}).get('rms')
                     if s['scores']['var_feature'].get('available') else None),
        flank_rms=avg(lambda s: s['scores']['var_feature'].get('neutral_clutter', {}).get('by_stratum', {}).get('flank', {}).get('rms')
                      if s['scores']['var_feature'].get('available') else None),
        distant_rms=avg(lambda s: s['scores']['var_feature'].get('neutral_clutter', {}).get('by_stratum', {}).get('distant', {}).get('rms')
                        if s['scores']['var_feature'].get('available') else None),
        null_causal_e=avg(lambda s: s['scores']['var_feature'].get('null_to_causal_snv_energy_per_snv')
                          if s['scores']['var_feature'].get('available') else None),
        clt_ratio=avg(get_clt),
        base_mult=avg(lambda s: s['overlap']['mean_base_multiplicity']),
        corr_mult_clut=avg(lambda s: s['overlap']['corr_local_mult_vs_neutral_clutter']),
        ens_seq_lift=round(ens['ensemble_lift_seq'], 4) if ens.get('ensemble_lift_seq') is not None else None,
        ens_snv_lift=round(ens['ensemble_lift_snv_r'], 4) if ens.get('ensemble_lift_snv_r') is not None else None,
        sign_flip_rate=round(ens['cross_seed_snv_sign_flip_rate'], 4) if ens.get('cross_seed_snv_sign_flip_rate') is not None else None,
    )


def _save_state(out_dir: Path, epochs: int, seeds: list[int], all_details: dict[str, dict]) -> None:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    all_rows = []
    for tname, tdict in all_details.items():
        for mname, mdict in tdict.items():
            all_rows.append(mdict['summary'])
    out_json = out_dir / 'track2_results.json'
    out_tsv = out_dir / 'track2_results.tsv'
    out_json.write_text(json.dumps(dict(
        epochs=epochs,
        seeds=seeds,
        peak_rss_mb=round(peak_mb, 1),
        summary_table=all_rows,
        tasks=all_details,
    ), indent=2))
    if all_rows:
        with out_tsv.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()), delimiter='\t')
            w.writeheader()
            w.writerows(all_rows)


def main() -> None:
    p = argparse.ArgumentParser(description='Run Track 2 overlap-rule evaluation across VEP tiers')
    p.add_argument('--data-dir', type=Path, required=True, help='Dir with jaspar2024.txt, a_signal.seq, demo_train.txt')
    p.add_argument('--work-dir', type=Path, required=True, help='Scratch dir for generated bundles')
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--lr', type=float, default=1.2e-2)
    p.add_argument('--seeds', type=int, nargs='+', default=[201, 202])
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--tasks', nargs='+', default=[
        'feature_kept_dream',
        'feature_kept_sahu',
        'exp_dream_demo',
        'pwm500_vep_indep',
        'pwm500_vep_collin',
    ])
    p.add_argument('--models', nargs='+', default=[
        'short_kmer_cnn',
        'motif_unconstrained',
        'motif_within_max',
        'motif_1d_steric_maxwarm',
        'motif_3d_learned_maxwarm',
        'san_net_matrix',
        'san_net_matrix_3d_maxwarm',
    ])
    args = p.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    print(f'[run_track2] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    task_specs = {
        'feature_kept_dream': dict(
            builder=lambda d: build_feature_kept(args.data_dir / 'demo_train.txt', 'dream', d,
                                                 max_seqs=2500, n_redraw_test=80, n_train_snv_loci=60, n_test_snv_loci=100),
            n_motifs=24, width=9, epochs=args.epochs,
        ),
        'feature_kept_sahu': dict(
            builder=lambda d: build_feature_kept(args.data_dir / 'a_signal.seq', 'sahu', d,
                                                 max_seqs=2500, n_redraw_test=80, n_train_snv_loci=60, n_test_snv_loci=100),
            n_motifs=24, width=9, epochs=args.epochs,
        ),
        'exp_dream_demo': dict(
            builder=lambda d: build_dream_demo(args.data_dir / 'demo_train.txt', d, n_redraw_test=100),
            n_motifs=24, width=11, epochs=args.epochs,
        ),
        'pwm500_vep_indep': dict(
            builder=lambda d: build_pwm500_vep(args.data_dir / 'jaspar2024.txt', d, seed=67001,
                                               power_mode='independent', bg_mode='independent',
                                               n_train=1024, n_val=256, n_test=256, n_redraw_loci=48,
                                               n_train_snv_loci=48, n_test_snv_loci=96),
            n_motifs=24, width=16, epochs=max(25, args.epochs - 5),
        ),
        'pwm500_vep_collin': dict(
            builder=lambda d: build_pwm500_vep(args.data_dir / 'jaspar2024.txt', d, seed=67002,
                                               power_mode='independent', bg_mode='collinear',
                                               n_train=1024, n_val=256, n_test=256, n_redraw_loci=48,
                                               n_train_snv_loci=48, n_test_snv_loci=96),
            n_motifs=24, width=16, epochs=max(25, args.epochs - 5),
        ),
    }

    all_details: dict[str, dict] = {}
    out_json = args.out_dir / 'track2_results.json'
    if args.resume and out_json.exists():
        all_details = json.loads(out_json.read_text()).get('tasks', {})

    for tname in args.tasks:
        spec = task_specs[tname]
        bdir = args.work_dir / tname
        if not (bdir / 'manifest.json').exists():
            spec['builder'](bdir)
        bundle = load_bundle(bdir)
        x_tr, y_tr = _load_split(bundle, 'train')
        x_va, y_va = _load_split(bundle, 'val')
        y_mean = y_tr.mean(dim=0, keepdim=True)
        y_std = y_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
        y_tr_n = (y_tr - y_mean) / y_std
        y_va_n = (y_va - y_mean) / y_std
        ym_np = y_mean.numpy().astype(np.float64)
        ys_np = y_std.numpy().astype(np.float64)
        anchor = x_tr[:96]

        tdict = all_details.setdefault(tname, {})
        for mname in args.models:
            if args.resume and mname in tdict:
                print(f'[{tname:18s} | {mname:25s}] skipped (cached)', flush=True)
                continue
            per_seed = []
            s_seq, s_var, s_ins = [], [], []
            n_params = 0
            for sd in args.seeds:
                torch.manual_seed(sd)
                model, staged = make_track2_model(mname, bundle.output_dim, anchor,
                                                  n_motifs=spec['n_motifs'], width=spec['width'])
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                tr_info = train_one(model, x_tr, y_tr_n, x_va, y_va_n, seed=sd,
                                    epochs=spec['epochs'], lr=args.lr, staged_steric=staged,
                                    device=dev, eval_batch_size=args.eval_batch_size)

                def predict_fn(seqs: list[str], _m=model) -> np.ndarray:
                    raw = predict_batched(_m, seqs, batch_size=args.eval_batch_size)
                    return raw * ys_np + ym_np

                ev = evaluate_native(bundle, predict_fn, predictor_name=f'{tname}_{mname}_s{sd}')
                ov = compute_overlap_clutter_corr(model, bundle, ev['raw']['var_deltas'])
                per_seed.append(dict(seed=sd, train=tr_info, eval_s=round(ev['runtime_s'], 3),
                                     scores=ev['scores'], overlap=ov))
                s_seq.append(ev['raw']['seq_preds'])
                s_var.append(ev['raw']['var_deltas'])
                s_ins.append(ev['raw']['ins_deltas'])

            ens = evaluate_ensemble_stability(bundle, s_seq, s_var, s_ins)
            row = _summarize_task(tname, mname, per_seed, ens, n_params)
            tdict[mname] = dict(
                n_params=n_params,
                summary=row,
                ensemble={k: v for k, v in ens.items() if k != 'ensemble_scores'},
                per_seed=per_seed,
            )
            _save_state(args.out_dir, args.epochs, args.seeds, all_details)
            print(
                f"[{tname:18s} | {mname:25s}] seq_r={row['seq_r']} snv_r={row['snv_r']} "
                f"slope={row['snv_slope']} neut={row['neut_rms']} (flk={row['flank_rms']} dst={row['distant_rms']}) "
                f"clt={row['clt_ratio']} mult={row['base_mult']} flip={row['sign_flip_rate']} t={row['train_s']}s",
                flush=True,
            )

    print(f'Completed requested Track 2 tasks. Saved {args.out_dir / "track2_results.tsv"}', flush=True)


if __name__ == '__main__':
    main()
