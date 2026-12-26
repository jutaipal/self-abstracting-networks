"""Option B2: Real yeast `exp_dream_demo_m48` gap & clutter check — Two-stage ADMC2 + 2nd steric-syntax layer.

Tests two targeted hypotheses on the exact same cached bundles and seeds `[201, 202]` / `[101, 102]`:
  - B2a (Two-stage mono -> sparse ADMC2): Does training mono + 3D sterics first (with dinucleotide
    weights frozen OFF) and only unlocking strongly L1-penalized sparse `.admc2` (`dinuc_l1=0.02`)
    in Stage 2 cure the noisy low-N (`~1.8k` yeast promoters) overfitting seen in Section 7B?
  - B2b (2nd local steric-syntax layer on sparse 3D-steric occupancy): Does adding a lightweight
    RC-symmetric 2nd conv layer strictly ON TOP of sparse 3D-steric occupancy (`use_steric_syntax=True`
    or `use_dimer_coop=True`) close the `0.516 vs 0.570` / `ism_r 0.677 vs 0.797` gap to `short_kmer_cnn`
    on real yeast `exp_dream_demo_m48` WITHOUT re-introducing neutral-SNV clutter on `feature_kept_dream_m48`
    and `pfmc2_3d_vep`?
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
for d in (str(VEP_DIR), str(HERE)):
    if d not in sys.path:
        sys.path.insert(0, d)

from evaluator import evaluate_native  # noqa: E402
from models_overlap import (  # noqa: E402
    DinucCompWrapper,
    MotifOccupancyNet,
    predict_batched,
    resolve_device,
    seqs_to_onehot,
)
from run_track1 import _eval_mse_batched, compute_overlap_clutter_corr, train_one  # noqa: E402
from run_track2 import _load_split, _summarize_task  # noqa: E402
from run_track2_followup import _build_real_ism_panel, _compute_ism_stability  # noqa: E402
from schema import load_bundle  # noqa: E402
from vep_metrics import evaluate_ensemble_stability  # noqa: E402


def _set_dinuc_enabled(model: nn.Module, flag: bool) -> None:
    tgt = model.backbone if isinstance(model, DinucCompWrapper) else model
    if hasattr(tgt, 'dinuc_enabled'):
        tgt.dinuc_enabled = flag


def train_two_stage_admc2(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    seed: int,
    epochs_s1: int = 35,
    epochs_s2: int = 20,
    lr_s1: float = 1.2e-2,
    lr_s2: float = 4e-3,
    batch_size: int = 128,
    device: torch.device | str = 'auto',
    eval_batch_size: int = 512,
) -> dict:
    """Stage 1: pure mono + 3D steric maxwarm. Stage 2: unlock strongly regularized sparse ADMC2."""
    dev = resolve_device(device)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _set_dinuc_enabled(model, False)
    s1 = train_one(
        model, x_tr, y_tr, x_va, y_va, seed=seed, epochs=epochs_s1, lr=lr_s1,
        staged_steric='maxwarm', device=dev, eval_batch_size=eval_batch_size,
    )

    # Save Stage 1 state on CPU so Stage 2 only wins if validation MSE improves!
    best_val = float(s1['best_val_mse'])
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_stage = 1

    # Stage 2: enable sparse ADMC2, freeze mono conv filters so dinucleotides only learn true residuals!
    _set_dinuc_enabled(model, True)
    tgt = model.backbone if isinstance(model, DinucCompWrapper) else model
    if hasattr(tgt, 'conv'):
        tgt.conv.weight.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr_s2, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_s2)
    n = x_tr.shape[0]
    torch.manual_seed(seed + 1000)

    for ep in range(1, epochs_s2 + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = x_tr[idx].to(dev, non_blocking=True)
            yb = y_tr[idx].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(xb), yb) + model.regularization_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()
        if ep % 2 == 0 or ep == epochs_s2:
            model.eval()
            v_loss = _eval_mse_batched(model, x_va, y_va, dev, batch_size=eval_batch_size)
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_stage = 2

    if hasattr(tgt, 'conv'):
        tgt.conv.weight.requires_grad_(True)
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    _set_dinuc_enabled(model, best_stage == 2)
    model.eval()
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    return dict(
        train_s=round(time.perf_counter() - t0, 3),
        best_val_mse=round(best_val, 5),
        best_epoch=epochs_s1 if best_stage == 1 else (epochs_s1 + epochs_s2),
        best_stage=best_stage,
        device=str(dev),
    )


def make_b2_model(name: str, out_dim: int, n_motifs: int, width: int) -> tuple[nn.Module, str]:
    use_comp = name.endswith('+comp')
    base = name[:-5] if use_comp else name
    max_dp = min(6, max(4, width - 2)) if width <= 11 else 8

    if base == 'motif_3d_2stage_admc2':
        m = MotifOccupancyNet(
            out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=1,
            use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=2e-2, dinuc_l2=2e-2,
        )
        mode = 'two_stage'
    elif base == 'motif_3d_dimer_coop':
        m = MotifOccupancyNet(
            out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=1,
            use_dimer_coop=True,
        )
        mode = 'maxwarm'
    elif base == 'motif_3d_steric_syntax':
        m = MotifOccupancyNet(
            out_dim, n_motifs, width, mode='3d_learned', max_dp=max_dp, n_iters=1,
            use_steric_syntax=True, syntax_channels=24, syntax_kernel=11,
        )
        mode = 'maxwarm'
    elif base == 'motif_3d_w7_steric_syntax':
        m = MotifOccupancyNet(
            out_dim, n_motifs, 7, mode='3d_learned', max_dp=5, n_iters=1,
            use_steric_syntax=True, syntax_channels=32, syntax_kernel=9,
        )
        mode = 'maxwarm'
    elif base == 'motif_3d_w7_admc2_syntax':
        m = MotifOccupancyNet(
            out_dim, n_motifs, 7, mode='3d_learned', max_dp=5, n_iters=1,
            use_admc2_dinuc=True, dinuc_sparse=True, dinuc_l1=2e-2, dinuc_l2=2e-2,
            use_steric_syntax=True, syntax_channels=32, syntax_kernel=9,
        )
        mode = 'two_stage'
    else:
        raise ValueError(f'Unknown B2 model: {name}')
    if use_comp:
        m = DinucCompWrapper(m, out_dim)
    return m, mode


def main() -> None:
    p = argparse.ArgumentParser(description='B2: Yeast two-stage ADMC2 & 2nd steric-syntax layer evaluation')
    p.add_argument('--work-dir', type=Path, default=HERE / 'work' / 'track2_bundles')
    p.add_argument('--pfmc2-dir', type=Path, default=HERE / 'work' / 'pfmc2_3d_vep')
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--seeds', type=int, nargs='+', default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--max-new-models', type=int, default=0)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = resolve_device(args.device)
    print(f'[run_b2_yeast] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    specs = [
        dict(
            name='exp_dream_demo_m48',
            bundle_dir=args.work_dir / 'exp_dream_demo',
            n_motifs=48, width=11, epochs=args.epochs or 40, seeds=args.seeds or [201, 202], run_ism=True,
            models=[
                'motif_3d_2stage_admc2+comp',
                'motif_3d_dimer_coop+comp',
                'motif_3d_steric_syntax+comp',
                'motif_3d_w7_steric_syntax+comp',
            ],
        ),
        dict(
            name='feature_kept_dream_m48',
            bundle_dir=args.work_dir / 'feature_kept_dream',
            n_motifs=48, width=7, epochs=args.epochs or 40, seeds=args.seeds or [201, 202], run_ism=False,
            models=['motif_3d_steric_syntax+comp', 'motif_3d_2stage_admc2+comp'],
        ),
        dict(
            name='pfmc2_3d_vep',
            bundle_dir=args.pfmc2_dir,
            n_motifs=24, width=14, epochs=args.epochs or 45, seeds=args.seeds or [101, 102], run_ism=False,
            models=['motif_3d_steric_syntax'],
        ),
    ]

    out_json = args.out_dir / 'b2_yeast_syntax_results.json'
    out_tsv = args.out_dir / 'b2_yeast_syntax_results.tsv'
    all_rows = json.loads(out_json.read_text()).get('rows', []) if out_json.exists() else []
    done = {(r['task'], r['model']) for r in all_rows}
    n_ran = 0

    for sp in specs:
        if args.max_new_models > 0 and n_ran >= args.max_new_models:
            break
        tname = sp['name']
        print(f'\n=== B2: {tname} ===', flush=True)
        bundle = load_bundle(sp['bundle_dir'])
        x_tr, y_tr = _load_split(bundle, 'train')
        x_va, y_va = _load_split(bundle, 'val')
        y_mean = y_tr.mean(dim=0, keepdim=True)
        y_std = y_tr.std(dim=0, keepdim=True).clamp(min=1e-4)
        y_tr_n = (y_tr - y_mean) / y_std
        y_va_n = (y_va - y_mean) / y_std
        ym_np = y_mean.numpy().astype(np.float64)
        ys_np = y_std.numpy().astype(np.float64)
        ism_refs, ism_alts = _build_real_ism_panel(bundle) if sp['run_ism'] else ([], [])

        for mname in sp['models']:
            if args.max_new_models > 0 and n_ran >= args.max_new_models:
                break
            if (tname, mname) in done:
                print(f'  {mname:34s} | skipped (cached)', flush=True)
                continue
            per_seed = []
            s_seq, s_var, s_ins, ism_deltas = [], [], [], []
            n_params = 0
            for sd in sp['seeds']:
                torch.manual_seed(sd)
                model, mode = make_b2_model(mname, bundle.output_dim, sp['n_motifs'], sp['width'])
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                if mode == 'two_stage':
                    tr = train_two_stage_admc2(
                        model, x_tr, y_tr_n, x_va, y_va_n, seed=sd, epochs_s1=sp['epochs'], epochs_s2=20,
                        device=dev, eval_batch_size=args.eval_batch_size,
                    )
                else:
                    tr = train_one(
                        model, x_tr, y_tr_n, x_va, y_va_n, seed=sd, epochs=sp['epochs'], lr=1.2e-2,
                        staged_steric=mode, device=dev, eval_batch_size=args.eval_batch_size,
                    )

                def predict_fn(seqs: list[str], _m=model) -> np.ndarray:
                    raw = predict_batched(_m, seqs, batch_size=args.eval_batch_size)
                    return raw * ys_np + ym_np

                ev = evaluate_native(bundle, predict_fn, predictor_name=f'{tname}_{mname}_s{sd}')
                ov = compute_overlap_clutter_corr(model, bundle, ev['raw']['var_deltas'])
                per_seed.append(dict(seed=sd, train=tr, eval_s=round(ev['runtime_s'], 3), scores=ev['scores'], overlap=ov))
                s_seq.append(ev['raw']['seq_preds'])
                s_var.append(ev['raw']['var_deltas'])
                s_ins.append(ev['raw']['ins_deltas'])
                if sp['run_ism']:
                    uniq_r = list(set(ism_refs))
                    r_map = dict(zip(uniq_r, predict_fn(uniq_r)))
                    alt_p = predict_fn(ism_alts)
                    ref_p = np.vstack([r_map[s] for s in ism_refs])
                    ism_deltas.append(alt_p - ref_p)

            ens = evaluate_ensemble_stability(bundle, s_seq, s_var, s_ins)
            row = _summarize_task(tname, mname, per_seed, ens, n_params)
            if sp['run_ism']:
                row.update(_compute_ism_stability(ism_deltas))
                d_rs = [s['scores']['seq_total']['redraws'].get('dinuc_full', {}).get('delta_r') for s in per_seed]
                d_rs = [v for v in d_rs if v is not None]
                row['dinuc_full_delta_r'] = round(float(np.mean(d_rs)), 4) if d_rs else None
            all_rows.append(row)
            n_ran += 1

            peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
            out_json.write_text(json.dumps(dict(peak_rss_mb=round(peak_mb, 1), rows=all_rows), indent=2))
            fnames = []
            for r in all_rows:
                for k in r.keys():
                    if k not in fnames:
                        fnames.append(k)
            with out_tsv.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
                w.writeheader()
                w.writerows(all_rows)

            extra = (
                f" dinuc_dr={row.get('dinuc_full_delta_r')} ism_r={row.get('ism_cross_seed_r')} "
                f"ism_flip={row.get('ism_sign_flip_all')} top20_flip={row.get('ism_sign_flip_top20')}"
                if sp['run_ism']
                else ''
            )
            print(
                f"  {mname:34s} (p={n_params:5d}) | seq_r={row['seq_r']} snv_r={row['snv_r']} "
                f"slope={row['snv_slope']} neut={row['neut_rms']} clt={row['clt_ratio']} "
                f"mult={row['base_mult']} t={row['train_s']}s{extra}",
                flush=True,
            )


if __name__ == '__main__':
    main()
