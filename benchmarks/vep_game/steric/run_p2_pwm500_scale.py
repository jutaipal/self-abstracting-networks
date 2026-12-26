"""Priority 2A: Capacity-matched PWM500-VEP scale-up (M=128-256, n_train=16k, indep & collinear).

Tests whether 3D steric occupancy, sparse `.admc2` dinucleotides, and SAN-3D scale cleanly to
hundreds of motifs (628 JASPAR 2024 PWMs, L=256, C=8) against capacity-matched `short_kmer_cnn`
on both independent and collinear decoy-GC backgrounds.

Saves incremental JSON/TSV after every model and supports `--resume`.
"""
from __future__ import annotations

import argparse
import csv
import json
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

from build_pwm500_vep import build_pwm500_vep  # noqa: E402
from evaluator import evaluate_native  # noqa: E402
from models_overlap import (  # noqa: E402
    MotifOccupancyNet,
    SanMatrixNet,
    ShortKmerCNN,
    predict_batched,
    resolve_device,
)
from run_track1 import compute_overlap_clutter_corr, train_one  # noqa: E402
from run_track2 import _load_split, _summarize_task  # noqa: E402
from schema import load_bundle  # noqa: E402
from vep_metrics import evaluate_ensemble_stability  # noqa: E402


def make_p2_pwm500_model(
    name: str,
    out_dim: int,
    anchor: torch.Tensor,
    width: int = 16,
) -> tuple[nn.Module, str]:
    if name == 'short_kmer_cnn_c48':
        return ShortKmerCNN(out_dim=out_dim, channels=48, kernel_size=5), 'none'
    if name == 'short_kmer_cnn_c128':
        return ShortKmerCNN(out_dim=out_dim, channels=128, kernel_size=5), 'none'
    if name == 'motif_within_max_m128':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=128, width=width, mode='within_max'), 'none'
    if name == 'motif_1d_steric_m128':
        return MotifOccupancyNet(
            out_dim=out_dim, n_motifs=128, width=width, mode='1d_steric',
            max_dp=6, footprint_1d_half=6, n_iters=1,
        ), 'maxwarm'
    if name == 'motif_3d_learned_m128':
        return MotifOccupancyNet(
            out_dim=out_dim, n_motifs=128, width=width, mode='3d_learned',
            max_dp=6, n_iters=1,
        ), 'maxwarm'
    if name == 'motif_3d_admc2_sparse_m128':
        return MotifOccupancyNet(
            out_dim=out_dim, n_motifs=128, width=width, mode='3d_learned',
            max_dp=6, n_iters=1, use_admc2_dinuc=True, dinuc_sparse=True,
            dinuc_l1=3e-3, dinuc_l2=3e-3,
        ), 'maxwarm'
    if name == 'san_net_matrix_3d_m128':
        return SanMatrixNet(
            out_dim=out_dim, anchor=anchor, n_motifs=128, width=width,
            use_3d_steric=True, max_dp=6, n_iters=1,
        ), 'maxwarm'
    if name == 'motif_within_max_m256':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=256, width=width, mode='within_max'), 'none'
    if name == 'motif_3d_learned_m256':
        return MotifOccupancyNet(
            out_dim=out_dim, n_motifs=256, width=width, mode='3d_learned',
            max_dp=6, n_iters=1,
        ), 'maxwarm'
    if name == 'motif_3d_steric_syntax_m128':
        return MotifOccupancyNet(
            out_dim=out_dim, n_motifs=128, width=width, mode='3d_learned',
            max_dp=6, n_iters=1, use_steric_syntax=True, syntax_channels=48, syntax_kernel=11,
        ), 'maxwarm'
    raise ValueError(f'Unknown PWM500 scale model: {name}')


def _save_state(out_dir: Path, meta: dict, all_details: dict[str, dict]) -> None:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rows = []
    for tdict in all_details.values():
        for mdict in tdict.values():
            rows.append(mdict['summary'])
    out_json = out_dir / 'p2_pwm500_scale_results.json'
    out_tsv = out_dir / 'p2_pwm500_scale_results.tsv'
    out_json.write_text(json.dumps(dict(
        **meta,
        peak_rss_mb=round(peak_mb, 1),
        summary_table=rows,
        tasks=all_details,
    ), indent=2))
    if rows:
        fnames: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fnames:
                    fnames.append(k)
        with out_tsv.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description='Priority 2A: Capacity-matched PWM500-VEP scale-up')
    p.add_argument('--jaspar', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--n-train', type=int, default=16384)
    p.add_argument('--n-val', type=int, default=2048)
    p.add_argument('--n-test', type=int, default=2048)
    p.add_argument('--epochs', type=int, default=35)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1.0e-2)
    p.add_argument('--seeds', type=int, nargs='+', default=[401, 402, 403])
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--tasks', nargs='+', default=['pwm500_vep_indep_16k', 'pwm500_vep_collin_16k'])
    p.add_argument('--models', nargs='+', default=[
        'short_kmer_cnn_c48',
        'short_kmer_cnn_c128',
        'motif_within_max_m128',
        'motif_1d_steric_m128',
        'motif_3d_learned_m128',
        'motif_3d_admc2_sparse_m128',
        'san_net_matrix_3d_m128',
        'motif_within_max_m256',
        'motif_3d_learned_m256',
    ])
    args = p.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    print(f'[run_p2_pwm500_scale] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    task_specs = {
        'pwm500_vep_indep_16k': dict(seed=67101, bg_mode='independent'),
        'pwm500_vep_collin_16k': dict(seed=67102, bg_mode='collinear'),
    }

    meta = dict(
        n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        seeds=args.seeds, device=str(dev),
    )

    all_details: dict[str, dict] = {}
    out_json = args.out_dir / 'p2_pwm500_scale_results.json'
    if args.resume and out_json.exists():
        all_details = json.loads(out_json.read_text()).get('tasks', {})

    for tname in args.tasks:
        spec = task_specs[tname]
        bdir = args.work_dir / tname
        if not (bdir / 'manifest.json').exists():
            print(f'Building {tname} (n_train={args.n_train}, bg={spec["bg_mode"]})...', flush=True)
            build_pwm500_vep(
                args.jaspar, bdir, seed=spec['seed'], power_mode='independent',
                bg_mode=spec['bg_mode'], n_train=args.n_train, n_val=args.n_val, n_test=args.n_test,
                n_redraw_loci=128, n_train_snv_loci=128, n_test_snv_loci=256,
            )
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
                print(f'[{tname:22s} | {mname:28s}] skipped (cached)', flush=True)
                continue
            per_seed = []
            s_seq, s_var, s_ins = [], [], []
            n_params = 0
            for sd in args.seeds:
                torch.manual_seed(sd)
                model, staged = make_p2_pwm500_model(mname, bundle.output_dim, anchor, width=16)
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                tr_info = train_one(
                    model, x_tr, y_tr_n, x_va, y_va_n, seed=sd,
                    epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                    staged_steric=staged, device=dev, eval_batch_size=args.eval_batch_size,
                )

                def predict_fn(seqs: list[str], _m=model) -> np.ndarray:
                    raw = predict_batched(_m, seqs, batch_size=args.eval_batch_size)
                    return raw * ys_np + ym_np

                ev = evaluate_native(bundle, predict_fn, predictor_name=f'{tname}_{mname}_s{sd}')
                ov = compute_overlap_clutter_corr(model, bundle, ev['raw']['var_deltas'], batch_size=args.eval_batch_size)
                per_seed.append(dict(
                    seed=sd, train=tr_info, eval_s=round(ev['runtime_s'], 3),
                    scores=ev['scores'], overlap=ov,
                ))
                s_seq.append(ev['raw']['seq_preds'])
                s_var.append(ev['raw']['var_deltas'])
                s_ins.append(ev['raw']['ins_deltas'])
                if dev.type == 'cuda':
                    del model
                    torch.cuda.empty_cache()

            ens = evaluate_ensemble_stability(bundle, s_seq, s_var, s_ins)
            row = _summarize_task(tname, mname, per_seed, ens, n_params)
            tdict[mname] = dict(
                n_params=n_params,
                summary=row,
                ensemble={k: v for k, v in ens.items() if k != 'ensemble_scores'},
                per_seed=per_seed,
            )
            _save_state(args.out_dir, meta, all_details)
            print(
                f"[{tname:22s} | {mname:28s}] (p={n_params:6d}) seq_r={row['seq_r']} snv_r={row['snv_r']} "
                f"slope={row['snv_slope']} neut={row['neut_rms']} (flk={row['flank_rms']} dst={row['distant_rms']}) "
                f"clt={row['clt_ratio']} mult={row['base_mult']} flip={row.get('sign_flip_rate')} t={row['train_s']}s",
                flush=True,
            )

    print(f'Completed Priority 2A PWM500-VEP scale-up. Saved {args.out_dir / "p2_pwm500_scale_results.tsv"}', flush=True)


if __name__ == '__main__':
    main()
