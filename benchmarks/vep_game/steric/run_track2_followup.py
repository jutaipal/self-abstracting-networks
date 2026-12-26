"""Track 2 follow-up: Capacity-matched (M=48) + Composition-decomposed (+comp) & Real-Yeast ISM stability.

Tests three targeted hypotheses arising from the Track 2 CPU pilot:
  1. Real experimental yeast (exp_dream_demo): Does decomposing the predictor into a low-capacity
     RC-dinucleotide baseline (+comp, O(1/L) 1-bp sensitivity) + sparse 3D-steric motif occupancy
     close the whole-sequence gap to short_kmer_cnn while improving cross-seed 1-bp SNV stability
     (512 real-promoter 1-bp ISM perturbations)?
  2. Feature-kept Sahu/DREAM (M=48, W=7): Once motif bank capacity covers all 32 active + 16 null
     features at matched width, how do 1D/3D steric occupancy and +comp compare against short_kmer_cnn
     on both SNV accuracy and CLT-hidden neutral clutter?
  3. Collinear PWM500-VEP counterexample (M=48, W=16): When GC bias is a non-causal confounder,
     does +comp compress causal SNVs or reduce flank clutter?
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
    DinucCompWrapper,
    MotifOccupancyNet,
    SanMatrixNet,
    ShortKmerCNN,
    predict_batched,
    resolve_device,
    seqs_to_onehot,
)
from run_track1 import compute_overlap_clutter_corr, train_one  # noqa: E402
from run_track2 import _load_split, _summarize_task  # noqa: E402
from schema import load_bundle  # noqa: E402
from vep_metrics import _pearson, evaluate_ensemble_stability  # noqa: E402

ALPHABET = 'ACGT'


def make_followup_model(
    name: str,
    out_dim: int,
    anchor: torch.Tensor,
    n_motifs: int,
    width: int,
) -> tuple[nn.Module, str]:
    use_comp = name.endswith('+comp')
    base_name = name[:-5] if use_comp else name
    max_dp = min(6, max(4, width - 2))
    fp_half = max(3, width // 2)
    if base_name == 'short_kmer_cnn':
        m, st = ShortKmerCNN(out_dim=out_dim, channels=48, kernel_size=5), 'none'
    elif base_name == 'motif_unconstrained':
        m, st = MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='unconstrained'), 'none'
    elif base_name == 'motif_within_max':
        m, st = MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='within_max'), 'none'
    elif base_name == 'motif_1d_steric_maxwarm':
        m, st = MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='1d_steric',
                                  max_dp=max_dp, footprint_1d_half=fp_half, n_iters=1), 'maxwarm'
    elif base_name == 'motif_3d_learned_maxwarm':
        m, st = MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='3d_learned',
                                  max_dp=max_dp, n_iters=1), 'maxwarm'
    elif base_name == 'san_net_matrix':
        m, st = SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width, use_3d_steric=False), 'none'
    elif base_name == 'san_net_matrix_3d_maxwarm':
        m, st = SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width,
                             use_3d_steric=True, max_dp=max_dp, n_iters=1), 'maxwarm'
    else:
        raise ValueError(f'Unknown model: {name}')
    if use_comp:
        m = DinucCompWrapper(m, out_dim)
    return m, st


def _build_real_ism_panel(bundle, n_loci: int = 64, snvs_per_locus: int = 8, seed: int = 9901) -> tuple[list[str], list[str]]:
    """Deterministic 1-bp SNV panel on held-out experimental test sequences for cross-seed stability."""
    rng = np.random.default_rng(seed)
    test_seqs = [r['sequence'] for r in bundle.sequences if r['split'] == 'test'][:n_loci]
    refs, alts = [], []
    for s in test_seqs:
        L = len(s)
        positions = rng.choice(L, size=min(snvs_per_locus, L), replace=False)
        for pos in positions:
            p_i = int(pos)
            rb = s[p_i]
            ab = ALPHABET[(ALPHABET.index(rb) + 1 + int(rng.integers(3))) % 4]
            refs.append(s)
            alts.append(s[:p_i] + ab + s[p_i + 1:])
    return refs, alts


def _compute_ism_stability(seed_deltas: list[np.ndarray]) -> dict:
    """Measure cross-seed 1-bp ISM correlation, sign-flip rate, and effect RMS on real sequences."""
    # seed_deltas: list of (N_snv, C) arrays across seeds.
    rms = float(np.mean([np.sqrt(np.mean(d ** 2)) for d in seed_deltas]))
    p95 = float(np.mean([np.percentile(np.abs(d), 95) for d in seed_deltas]))
    pair_r = []
    for i in range(len(seed_deltas)):
        for j in range(i + 1, len(seed_deltas)):
            r = _pearson(seed_deltas[i], seed_deltas[j])
            if r is not None:
                pair_r.append(r)
    # Cross-seed sign flip rate across all SNVs and top-20% prominence SNVs.
    ens = np.mean(seed_deltas, axis=0)
    dom = np.argmax(np.abs(ens), axis=1)
    idx = np.arange(ens.shape[0])
    flips = 0
    for k in range(ens.shape[0]):
        signs = {int(np.sign(d[k, dom[k]])) for d in seed_deltas if abs(d[k, dom[k]]) > 1e-12}
        if len(signs) > 1:
            flips += 1
    top_n = max(1, ens.shape[0] // 5)
    top_idx = np.argsort(-np.abs(ens[idx, dom]))[:top_n]
    top_flips = 0
    for k in top_idx:
        signs = {int(np.sign(d[k, dom[k]])) for d in seed_deltas if abs(d[k, dom[k]]) > 1e-12}
        if len(signs) > 1:
            top_flips += 1
    return dict(
        ism_n_snvs=int(ens.shape[0]),
        ism_snv_rms=round(rms, 4),
        ism_snv_p95=round(p95, 4),
        ism_cross_seed_r=round(float(np.mean(pair_r)), 4) if pair_r else None,
        ism_sign_flip_all=round(float(flips / ens.shape[0]), 4),
        ism_sign_flip_top20=round(float(top_flips / top_n), 4),
    )


def _save_state(out_dir: Path, epochs: int, seeds: list[int], all_details: dict[str, dict]) -> None:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    all_rows = []
    for tname, tdict in all_details.items():
        for mname, mdict in tdict.items():
            all_rows.append(mdict['summary'])
    out_json = out_dir / 'track2_followup_results.json'
    out_tsv = out_dir / 'track2_followup_results.tsv'
    out_json.write_text(json.dumps(dict(
        epochs=epochs,
        seeds=seeds,
        peak_rss_mb=round(peak_mb, 1),
        summary_table=all_rows,
        tasks=all_details,
    ), indent=2))
    if all_rows:
        # Union of fieldnames preserving order
        fnames = []
        for r in all_rows:
            for k in r.keys():
                if k not in fnames:
                    fnames.append(k)
        with out_tsv.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(all_rows)


def main() -> None:
    p = argparse.ArgumentParser(description='Track 2 capacity-matched + composition-decomposed follow-up')
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr', type=float, default=1.2e-2)
    p.add_argument('--seeds', type=int, nargs='+', default=[201, 202])
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--tasks', nargs='+', default=[
        'exp_dream_demo_m48',
        'feature_kept_dream_m48',
        'feature_kept_sahu_m48',
        'pwm500_vep_collin_m48',
    ])
    p.add_argument('--models', nargs='+', default=[
        'short_kmer_cnn',
        'motif_within_max',
        'motif_1d_steric_maxwarm',
        'motif_3d_learned_maxwarm',
        'motif_3d_learned_maxwarm+comp',
        'san_net_matrix_3d_maxwarm',
        'san_net_matrix_3d_maxwarm+comp',
    ])
    args = p.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    print(f'[run_track2_followup] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    task_specs = {
        'exp_dream_demo_m48': dict(
            bundle_dir=args.work_dir / 'exp_dream_demo',
            builder=lambda d: build_dream_demo(args.data_dir / 'demo_train.txt', d, n_redraw_test=100),
            n_motifs=48, width=11, epochs=args.epochs, run_ism=True,
        ),
        'feature_kept_dream_m48': dict(
            bundle_dir=args.work_dir / 'feature_kept_dream',
            builder=lambda d: build_feature_kept(args.data_dir / 'demo_train.txt', 'dream', d,
                                                 max_seqs=2500, n_redraw_test=80, n_train_snv_loci=60, n_test_snv_loci=100),
            n_motifs=48, width=7, epochs=args.epochs, run_ism=False,
        ),
        'feature_kept_sahu_m48': dict(
            bundle_dir=args.work_dir / 'feature_kept_sahu',
            builder=lambda d: build_feature_kept(args.data_dir / 'a_signal.seq', 'sahu', d,
                                                 max_seqs=2500, n_redraw_test=80, n_train_snv_loci=60, n_test_snv_loci=100),
            n_motifs=48, width=7, epochs=args.epochs, run_ism=False,
        ),
        'pwm500_vep_collin_m48': dict(
            bundle_dir=args.work_dir / 'pwm500_vep_collin',
            builder=lambda d: build_pwm500_vep(args.data_dir / 'jaspar2024.txt', d, seed=67002,
                                               power_mode='independent', bg_mode='collinear',
                                               n_train=1024, n_val=256, n_test=256, n_redraw_loci=48,
                                               n_train_snv_loci=48, n_test_snv_loci=96),
            n_motifs=48, width=16, epochs=max(25, args.epochs - 10), run_ism=False,
        ),
    }

    all_details: dict[str, dict] = {}
    out_json = args.out_dir / 'track2_followup_results.json'
    if args.resume and out_json.exists():
        all_details = json.loads(out_json.read_text()).get('tasks', {})

    for tname in args.tasks:
        spec = task_specs[tname]
        bdir = spec['bundle_dir']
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
        ism_refs, ism_alts = _build_real_ism_panel(bundle) if spec['run_ism'] else ([], [])

        tdict = all_details.setdefault(tname, {})
        for mname in args.models:
            if args.resume and mname in tdict:
                print(f'[{tname:22s} | {mname:30s}] skipped (cached)', flush=True)
                continue
            per_seed = []
            s_seq, s_var, s_ins = [], [], []
            ism_deltas = []
            n_params = 0
            for sd in args.seeds:
                torch.manual_seed(sd)
                model, staged = make_followup_model(mname, bundle.output_dim, anchor,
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
                if spec['run_ism']:
                    uniq_r = list(set(ism_refs))
                    r_map = dict(zip(uniq_r, predict_fn(uniq_r)))
                    alt_p = predict_fn(ism_alts)
                    ref_p = np.vstack([r_map[s] for s in ism_refs])
                    ism_deltas.append(alt_p - ref_p)

            ens = evaluate_ensemble_stability(bundle, s_seq, s_var, s_ins)
            row = _summarize_task(tname, mname, per_seed, ens, n_params)
            if spec['run_ism']:
                ism_stats = _compute_ism_stability(ism_deltas)
                row.update(ism_stats)
                # Also record dinuc_full_delta_r cleanly for experimental yeast.
                d_rs = [s['scores']['seq_total']['redraws'].get('dinuc_full', {}).get('delta_r') for s in per_seed]
                d_rs = [v for v in d_rs if v is not None]
                row['dinuc_full_delta_r'] = round(float(np.mean(d_rs)), 4) if d_rs else None
            tdict[mname] = dict(
                n_params=n_params,
                summary=row,
                ensemble={k: v for k, v in ens.items() if k != 'ensemble_scores'},
                per_seed=per_seed,
            )
            _save_state(args.out_dir, args.epochs, args.seeds, all_details)
            extra = ''
            if spec['run_ism']:
                extra = (f" dinuc_dr={row.get('dinuc_full_delta_r')} ism_r={row.get('ism_cross_seed_r')} "
                         f"ism_flip={row.get('ism_sign_flip_all')} top20_flip={row.get('ism_sign_flip_top20')} "
                         f"ism_rms={row.get('ism_snv_rms')}")
            print(
                f"[{tname:22s} | {mname:30s}] seq_r={row['seq_r']} snv_r={row['snv_r']} "
                f"slope={row['snv_slope']} neut={row['neut_rms']} (flk={row['flank_rms']} dst={row['distant_rms']}) "
                f"clt={row['clt_ratio']} mult={row['base_mult']} t={row['train_s']}s{extra}",
                flush=True,
            )

    print(f'Completed follow-up tasks. Saved {args.out_dir / "track2_followup_results.tsv"}', flush=True)


if __name__ == '__main__':
    main()
