"""Track 1 runner: Evaluate overlap rules, 3D steric competition, and clutter on PFMC2-3D-VEP.

Supports two clean experiments on the exact same PFMC2-3D-VEP bundle:
  - Experiment 1A (overlap-rule isolation with calibrated PFMC2 PWMs, zero de novo confound):
      pfmc2_unconstrained, pfmc2_within_max, pfmc2_1d_steric, pfmc2_3d_steric, pfmc2_3d_steric_coop
  - Experiment 1B (de novo discovery from random filters):
      short_kmer_cnn, motif_unconstrained, motif_within_max, motif_1d_steric_cold,
      motif_1d_steric_staged, motif_3d_learned_staged, motif_3d_pfmc2_prior_staged,
      san_net_matrix, san_net_matrix_3d_staged

Saves incremental JSON/TSV after every model and supports `--resume`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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
BUILDERS_DIR = VEP_DIR / 'builders'
for d in (str(VEP_DIR), str(HERE), str(BUILDERS_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_pfmc2_3d_vep import build_pfmc2_3d_vep  # noqa: E402
from evaluator import evaluate_native, verify_native_game_equivalence  # noqa: E402
from models_overlap import (  # noqa: E402
    MotifOccupancyNet,
    SanMatrixNet,
    ShortKmerCNN,
    model_device,
    predict_batched,
    resolve_device,
    seqs_to_onehot,
)
from pfmc2_geometry import Pfmc2Motif, build_3d_clash_kernel  # noqa: E402
from schema import load_bundle, parse_vector  # noqa: E402
from vep_metrics import _pearson, evaluate_ensemble_stability  # noqa: E402


def _load_split_tensors(bundle, split: str) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    rows = [r for r in bundle.sequences if r['split'] == split]
    seqs = [r['sequence'] for r in rows]
    y = np.vstack([parse_vector(r, 'label', bundle.output_dim) for r in rows])
    return seqs_to_onehot(seqs), torch.as_tensor(y, dtype=torch.float32), seqs


def _load_pfmc2_panel(bundle_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    panel = json.loads((bundle_dir / 'pfmc2_panel.json').read_text())
    motifs = []
    pwms = []
    for m in panel['motifs']:
        pwm = np.asarray(m['pwm'], dtype=np.float64)
        pwms.append(pwm)
        motifs.append(Pfmc2Motif(
            tf=m['tf'],
            motif_id=m['motif_id'],
            family=m['family'],
            tier_category=m['tier_category'],
            evidence_flag=int(m['evidence_flag']),
            source_path=m['source_path'],
            counts=np.ones_like(pwm),
            pwm=pwm,
            width=int(panel['width']),
            ic_bits=float(m['ic_bits']),
            pfm_position=float(m['pfm_position']),
            phi_deg=float(m['phi_deg']),
            r_A=float(m['r_A']),
            z_A=(float(m['pfm_position']) - 1.0) * 3.4,
            major_base_hb=np.asarray(m['major_base_hb'], dtype=np.float64),
            minor_base_hb=np.asarray(m['minor_base_hb'], dtype=np.float64),
            radius_A=float(m['radius_A']),
        ))
    clash_kernel, _ = build_3d_clash_kernel(
        motifs,
        max_dp=int(panel['max_dp']),
        radius_scale=float(panel['radius_scale']),
        soft_temp_A=float(panel['soft_temp_A']),
        use_groove_hb=True,
    )
    tau = np.asarray(panel['tau'], dtype=np.float32)
    return np.stack(pwms, axis=0).astype(np.float32), clash_kernel, tau, panel['dimers']


def make_model(
    name: str,
    out_dim: int,
    anchor: torch.Tensor,
    pfmc2_pwms: np.ndarray,
    pfmc2_clash: np.ndarray,
    pfmc2_tau: np.ndarray,
    pfmc2_dimers: list[dict],
    n_motifs: int = 24,
    width: int = 14,
) -> tuple[nn.Module, bool]:
    """Return (model, use_staged_steric)."""
    # --- Experiment 1A: Supplied calibrated PFMC2 PWMs (isolates overlap rule cleanly) ---
    if name == 'pfmc2_unconstrained':
        return MotifOccupancyNet(out_dim, len(pfmc2_pwms), width, mode='unconstrained',
                                 init_pwms=pfmc2_pwms, freeze_pwms=True, init_tau=pfmc2_tau), False
    if name == 'pfmc2_within_max':
        return MotifOccupancyNet(out_dim, len(pfmc2_pwms), width, mode='within_max',
                                 init_pwms=pfmc2_pwms, freeze_pwms=True, init_tau=pfmc2_tau), False
    if name == 'pfmc2_1d_steric':
        return MotifOccupancyNet(out_dim, len(pfmc2_pwms), width, mode='1d_steric',
                                 max_dp=8, n_iters=4, footprint_1d_half=6,
                                 init_pwms=pfmc2_pwms, freeze_pwms=True, init_tau=pfmc2_tau), False
    if name == 'pfmc2_3d_steric':
        return MotifOccupancyNet(out_dim, len(pfmc2_pwms), width, mode='3d_pfmc2',
                                 max_dp=8, n_iters=2, fixed_clash_kernel=pfmc2_clash,
                                 init_pwms=pfmc2_pwms, freeze_pwms=True, init_tau=pfmc2_tau), False
    if name == 'pfmc2_3d_steric_coop':
        return MotifOccupancyNet(out_dim, len(pfmc2_pwms), width, mode='3d_pfmc2',
                                 max_dp=8, n_iters=2, fixed_clash_kernel=pfmc2_clash,
                                 init_pwms=pfmc2_pwms, freeze_pwms=True, init_tau=pfmc2_tau,
                                 use_dimer_coop=True, dimer_specs=pfmc2_dimers), False

    # --- Experiment 1B: De novo discovery (random filter initialization) ---
    if name == 'short_kmer_cnn':
        return ShortKmerCNN(out_dim=out_dim, channels=48, kernel_size=5), False
    if name == 'motif_unconstrained':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='unconstrained'), False
    if name == 'motif_within_max':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='within_max'), False
    if name == 'motif_1d_steric_cold':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='1d_steric',
                                 max_dp=8, n_iters=2, footprint_1d_half=6), False
    if name == 'motif_1d_steric_staged':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='1d_steric',
                                 max_dp=8, n_iters=2, footprint_1d_half=6), 'unconstrained_warm'
    if name == 'motif_1d_steric_maxwarm':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='1d_steric',
                                 max_dp=8, n_iters=2, footprint_1d_half=6), 'maxwarm'
    if name in ('motif_3d_learned_maxwarm', 'motif_3d_learned_staged'):
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='3d_learned',
                                 max_dp=8, n_iters=2), 'maxwarm'
    if name in ('motif_3d_pfmc2_prior_maxwarm', 'motif_3d_pfmc2_prior_staged'):
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=len(pfmc2_pwms), width=width, mode='3d_pfmc2',
                                 max_dp=8, n_iters=2, fixed_clash_kernel=pfmc2_clash), 'maxwarm'
    if name == 'san_net_matrix':
        return SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width, use_3d_steric=False), 'none'
    if name in ('san_net_matrix_3d_maxwarm', 'san_net_matrix_3d_staged'):
        return SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width,
                            use_3d_steric=True, max_dp=8, n_iters=2), 'maxwarm'
    raise ValueError(f'Unknown model: {name}')


def _eval_mse_batched(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    dev: torch.device,
    batch_size: int = 512,
) -> float:
    total_se = 0.0
    total_el = 0
    with torch.no_grad():
        for i in range(0, x.shape[0], batch_size):
            xb = x[i:i + batch_size].to(dev, non_blocking=True)
            yb = y[i:i + batch_size].to(dev, non_blocking=True)
            diff = model(xb) - yb
            total_se += float((diff * diff).sum().item())
            total_el += int(diff.numel())
    return total_se / max(1, total_el)


def train_one(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    seed: int,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 1.2e-2,
    weight_decay: float = 1e-4,
    staged_steric: str | bool = 'none',
    device: torch.device | str = 'auto',
    eval_batch_size: int = 512,
) -> dict:
    if staged_steric is True:
        staged_steric = 'unconstrained_warm'
    elif staged_steric is False:
        staged_steric = 'none'
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = resolve_device(device)
    model.to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = x_tr.shape[0]
    best_val = float('inf')
    best_state = None
    best_epoch = 0
    warm_end = max(1, (2 * epochs) // 5)
    ramp_end = max(warm_end + 1, (3 * epochs) // 5)
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        if staged_steric == 'maxwarm':
            if ep <= warm_end:
                model.warmup_within_max = True
                model.clash_scale = 0.0
            else:
                model.warmup_within_max = False
                model.clash_scale = 1.0
        elif staged_steric == 'unconstrained_warm' and hasattr(model, 'clash_scale'):
            model.warmup_within_max = False
            if ep <= warm_end:
                model.clash_scale = 0.0
            elif ep < ramp_end:
                model.clash_scale = float(ep - warm_end) / float(ramp_end - warm_end)
            else:
                model.clash_scale = 1.0
        else:
            if hasattr(model, 'warmup_within_max'):
                model.warmup_within_max = False
            if hasattr(model, 'clash_scale'):
                model.clash_scale = 1.0

        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = x_tr[idx].to(dev, non_blocking=True)
            yb = y_tr[idx].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            if hasattr(model, 'regularization_loss'):
                loss = loss + model.regularization_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        # Select checkpoint only once full steric competition is active.
        can_select = (staged_steric == 'none') or (staged_steric == 'maxwarm' and ep > warm_end) or (ep >= ramp_end)
        if can_select and (ep % 2 == 0 or ep == epochs):
            model.eval()
            v_loss = _eval_mse_batched(model, x_va, y_va, dev, batch_size=eval_batch_size)
            if v_loss < best_val:
                best_val = v_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if dev.type == 'cuda':
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    if hasattr(model, 'warmup_within_max'):
        model.warmup_within_max = False
    if hasattr(model, 'clash_scale'):
        model.clash_scale = 1.0
    model.eval()
    return dict(train_s=round(train_s, 3), best_val_mse=round(best_val, 5), best_epoch=best_epoch, device=str(dev))


def compute_overlap_clutter_corr(
    model: nn.Module,
    bundle,
    var_deltas: dict[str, np.ndarray],
    batch_size: int = 256,
) -> dict:
    """Measure local overlap multiplicity on test sequences and its correlation with neutral SNV |delta|."""
    dev = model_device(model)
    test_seqs = [r['sequence'] for r in bundle.sequences if r['split'] == 'test'][:256]
    te_mult_chunks = []
    te_ev_weighted = 0.0
    for i in range(0, len(test_seqs), batch_size):
        chunk = test_seqs[i:i + batch_size]
        x_ch = seqs_to_onehot(chunk, device=dev)
        d_ch = model.overlap_diagnostics(x_ch)
        te_mult_chunks.append(d_ch['per_pos_multiplicity'].detach().cpu().numpy())
        te_ev_weighted += float(d_ch['active_events_per_seq']) * len(chunk)
    te_mult = np.concatenate(te_mult_chunks, axis=0)
    diag = dict(
        mean_base_multiplicity=float(te_mult.mean()),
        p99_base_multiplicity=float(np.quantile(te_mult.reshape(-1), 0.99)),
        active_events_per_seq=float(te_ev_weighted / max(1, len(test_seqs))),
    )

    neutral_rows = [r for r in bundle.variants if r['split'] == 'test_locus' and r['kind'] == 'neutral_bg' and r['variant_id'] in var_deltas]
    corr_mult_clutter = None
    flank_clash_mult = None
    distant_mult = None
    if neutral_rows:
        uniq_refs = list({r['ref_seq'] for r in neutral_rows})
        ref_idx = {s: i for i, s in enumerate(uniq_refs)}
        mult_chunks = []
        for i in range(0, len(uniq_refs), batch_size):
            x_ch = seqs_to_onehot(uniq_refs[i:i + batch_size], device=dev)
            mult_chunks.append(model.overlap_diagnostics(x_ch)['per_pos_multiplicity'].detach().cpu().numpy())
        ref_mult = np.concatenate(mult_chunks, axis=0)
        mult_vals, abs_deltas = [], []
        fc_m, dist_m = [], []
        for r in neutral_rows:
            pos = int(r['pos'])
            m_val = float(ref_mult[ref_idx[r['ref_seq']], pos])
            d_val = float(np.sqrt(np.mean(var_deltas[r['variant_id']] ** 2)))
            mult_vals.append(m_val)
            abs_deltas.append(d_val)
            if r.get('stratum') == 'flank_clash':
                fc_m.append(m_val)
            elif r.get('stratum') == 'distant':
                dist_m.append(m_val)
        corr_mult_clutter = _pearson(np.asarray(mult_vals), np.asarray(abs_deltas))
        if fc_m:
            flank_clash_mult = float(np.mean(fc_m))
        if dist_m:
            distant_mult = float(np.mean(dist_m))

    return dict(
        mean_base_multiplicity=round(diag['mean_base_multiplicity'], 4),
        p99_base_multiplicity=round(diag['p99_base_multiplicity'], 4),
        active_events_per_seq=round(diag['active_events_per_seq'], 3),
        flank_clash_pos_multiplicity=round(flank_clash_mult, 4) if flank_clash_mult is not None else None,
        distant_pos_multiplicity=round(distant_mult, 4) if distant_mult is not None else None,
        corr_local_mult_vs_neutral_clutter=round(corr_mult_clutter, 4) if corr_mult_clutter is not None else None,
    )


def _extract_row(name: str, per_seed: list[dict], ens: dict, n_params: int) -> dict:
    def avg(fn):
        vals = [fn(s) for s in per_seed]
        vals = [v for v in vals if v is not None and math.isfinite(v)]
        return round(float(np.mean(vals)), 4) if vals else None

    return dict(
        model=name,
        n_params=n_params,
        train_s=avg(lambda s: s['train']['train_s']),
        seq_r=avg(lambda s: s['scores']['seq_total'].get('pearson_r')),
        seq_clean_r=avg(lambda s: s['scores']['seq_total'].get('clean_r')),
        redraw_uni_rms=avg(lambda s: s['scores']['seq_total']['redraws'].get('uniform_keep_sites', {}).get('pred_rms_diff')),
        snv_r=avg(lambda s: s['scores']['var_total'].get('snv_r')),
        snv_within_r=avg(lambda s: s['scores']['var_total']['within_locus'].get('mean_r')),
        snv_slope=avg(lambda s: s['scores']['var_total'].get('snv_slope')),
        snv_comp=avg(lambda s: s['scores']['var_total'].get('snv_compression')),
        compat3d_snv_r=avg(lambda s: s['scores']['var_feature']['causal_strata'].get('compat_3d', {}).get('snv_r')),
        dimer_snv_r=avg(lambda s: s['scores']['var_feature']['causal_strata'].get('dimer_coop', {}).get('snv_r')),
        rare_strong_spec95=avg(lambda s: s['scores']['var_feature']['causal_strata'].get('rare_strong', {}).get('rate_spec95')),
        all_causal_spec95=avg(lambda s: s['scores']['var_feature']['causal_strata'].get('all_causal', {}).get('rate_spec95')),
        neut_rms=avg(lambda s: s['scores']['var_feature']['neutral_clutter'].get('rms')),
        flank_clash_rms=avg(lambda s: s['scores']['var_feature']['neutral_clutter']['by_stratum'].get('flank_clash', {}).get('rms')),
        flank_compat_rms=avg(lambda s: s['scores']['var_feature']['neutral_clutter']['by_stratum'].get('flank_compatible', {}).get('rms')),
        distant_rms=avg(lambda s: s['scores']['var_feature']['neutral_clutter']['by_stratum'].get('distant', {}).get('rms')),
        flank_to_dist=avg(lambda s: s['scores']['var_feature']['neutral_clutter'].get('flank_to_distant_rms_ratio')),
        null_causal_e=avg(lambda s: s['scores']['var_feature'].get('null_to_causal_snv_energy_per_snv')),
        clt_ratio_uni=avg(lambda s: s['scores']['clt_cancellation']['by_redraw_kind'].get('uniform_keep_sites', {}).get('clt_cancellation_ratio')),
        base_mult=avg(lambda s: s['overlap']['mean_base_multiplicity']),
        corr_mult_clut=avg(lambda s: s['overlap']['corr_local_mult_vs_neutral_clutter']),
        ens_seq_lift=round(ens['ensemble_lift_seq'], 4) if ens.get('ensemble_lift_seq') is not None else None,
        ens_snv_lift=round(ens['ensemble_lift_snv_r'], 4) if ens.get('ensemble_lift_snv_r') is not None else None,
        sign_flip_rate=round(ens['cross_seed_snv_sign_flip_rate'], 4) if ens.get('cross_seed_snv_sign_flip_rate') is not None else None,
    )


def _save_state(out_dir: Path, bundle_manifest: dict, epochs: int, seeds: list[int],
                game_check: dict | None, all_results: dict[str, dict]) -> None:
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary_rows = [v['summary'] for v in all_results.values()]
    out_json = out_dir / 'track1_results.json'
    out_tsv = out_dir / 'track1_results.tsv'
    out_json.write_text(json.dumps(dict(
        bundle_manifest=bundle_manifest,
        epochs=epochs,
        seeds=seeds,
        peak_rss_mb=round(peak_mb, 1),
        game_equivalence_check=game_check,
        summary_table=summary_rows,
        models=all_results,
    ), indent=2))
    if summary_rows:
        with out_tsv.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), delimiter='\t')
            w.writeheader()
            w.writerows(summary_rows)


def main() -> None:
    p = argparse.ArgumentParser(description='Run Track 1 PFMC2-3D-VEP overlap-rule comparison')
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--epochs', type=int, default=45)
    p.add_argument('--lr', type=float, default=1.2e-2)
    p.add_argument('--seeds', type=int, nargs='+', default=[101, 102, 103])
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--eval-batch-size', type=int, default=512)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-new-seeds', type=int, default=0,
                   help='If >0, stop cleanly after training this many new (model, seed) runs (cached for --resume)')
    p.add_argument('--models', nargs='+', default=[
        'pfmc2_unconstrained',
        'pfmc2_within_max',
        'pfmc2_1d_steric',
        'pfmc2_3d_steric',
        'pfmc2_3d_steric_coop',
        'short_kmer_cnn',
        'motif_unconstrained',
        'motif_within_max',
        'motif_1d_steric_cold',
        'motif_1d_steric_staged',
        'motif_1d_steric_maxwarm',
        'motif_3d_learned_maxwarm',
        'motif_3d_pfmc2_prior_maxwarm',
        'san_net_matrix',
        'san_net_matrix_3d_maxwarm',
    ])
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_cache_dir = args.out_dir / '_seed_cache'
    dev = resolve_device(args.device)
    print(f'[run_track1] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    if not (args.bundle / 'manifest.json').exists():
        build_pfmc2_3d_vep(args.bundle)

    bundle = load_bundle(args.bundle)
    x_tr, y_tr, _ = _load_split_tensors(bundle, 'train')
    x_va, y_va, _ = _load_split_tensors(bundle, 'val')
    anchor = x_tr[:128]
    pfmc2_pwms, pfmc2_clash, pfmc2_tau, pfmc2_dimers = _load_pfmc2_panel(args.bundle)

    all_results: dict[str, dict] = {}
    game_check: dict | None = None
    out_json = args.out_dir / 'track1_results.json'
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text())
        all_results = prev.get('models', {})
        game_check = prev.get('game_equivalence_check')

    n_new_seeds = 0
    stop_early = False
    for mname in args.models:
        if args.resume and mname in all_results:
            print(f'[{mname:27s}] skipped (already in track1_results.json)', flush=True)
            continue
        per_seed = []
        seed_seq_preds, seed_var_deltas, seed_ins_deltas = [], [], []
        n_params = 0
        for sd in args.seeds:
            sc_json = seed_cache_dir / f'{mname}_s{sd}.json'
            sc_npz = seed_cache_dir / f'{mname}_s{sd}.npz'
            if args.resume and sc_json.exists() and sc_npz.exists():
                cached = json.loads(sc_json.read_text())
                arrs = np.load(sc_npz, allow_pickle=True)
                n_params = int(cached['n_params'])
                per_seed.append(cached['entry'])
                def _unwrap(a):
                    return a.item() if (isinstance(a, np.ndarray) and a.dtype == object and a.ndim == 0) else a
                seed_seq_preds.append(_unwrap(arrs['seq_preds']))
                seed_var_deltas.append(_unwrap(arrs['var_deltas']))
                seed_ins_deltas.append(_unwrap(arrs['ins_deltas']))
                print(f'  [{mname:27s} s{sd}] loaded from seed cache', flush=True)
                continue

            if args.max_new_seeds > 0 and n_new_seeds >= args.max_new_seeds:
                stop_early = True
                break

            torch.manual_seed(sd)
            model, staged = make_model(mname, bundle.output_dim, anchor, pfmc2_pwms, pfmc2_clash, pfmc2_tau, pfmc2_dimers)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            tr_info = train_one(model, x_tr, y_tr, x_va, y_va, seed=sd, epochs=args.epochs,
                                lr=args.lr, staged_steric=staged, device=dev,
                                eval_batch_size=args.eval_batch_size)

            def predict_fn(seqs: list[str], _m=model) -> np.ndarray:
                return predict_batched(_m, seqs, batch_size=args.eval_batch_size)

            ev = evaluate_native(bundle, predict_fn, predictor_name=f'{mname}_s{sd}')
            ov = compute_overlap_clutter_corr(model, bundle, ev['raw']['var_deltas'])
            entry = dict(seed=sd, train=tr_info, eval_s=round(ev['runtime_s'], 3),
                         scores=ev['scores'], overlap=ov)
            per_seed.append(entry)
            seed_seq_preds.append(ev['raw']['seq_preds'])
            seed_var_deltas.append(ev['raw']['var_deltas'])
            seed_ins_deltas.append(ev['raw']['ins_deltas'])

            if args.resume:
                seed_cache_dir.mkdir(parents=True, exist_ok=True)
                sc_json.write_text(json.dumps(dict(n_params=n_params, entry=entry)))
                np.savez_compressed(
                    sc_npz,
                    seq_preds=ev['raw']['seq_preds'],
                    var_deltas=ev['raw']['var_deltas'],
                    ins_deltas=ev['raw']['ins_deltas'],
                )
            n_new_seeds += 1
            print(
                f"  [{mname:27s} s{sd}] seq_r={entry['scores']['seq_total']['pearson_r']:.3f} "
                f"snv_r={entry['scores']['var_total']['snv_r']:.3f} "
                f"neut={entry['scores']['var_feature']['neutral_clutter']['rms']:.3f} t={tr_info['train_s']:.1f}s",
                flush=True,
            )

            if game_check is None and mname in ('pfmc2_3d_steric_coop', 'motif_3d_learned_maxwarm', 'motif_3d_learned_staged'):
                eq = verify_native_game_equivalence(args.bundle, predict_fn)
                game_check = dict(
                    model=f'{mname}_s{sd}',
                    max_pred_diff=eq['max_pred_diff'],
                    max_metric_diff=eq['max_metric_diff'],
                    native_s=round(eq['native_s'], 4),
                    game_http_s=round(eq['game_http_s'], 4),
                )

        if stop_early:
            print(f'Reached --max-new-seeds={args.max_new_seeds}; partial seeds cached for --resume.', flush=True)
            break

        ens = evaluate_ensemble_stability(bundle, seed_seq_preds, seed_var_deltas, seed_ins_deltas)
        row = _extract_row(mname, per_seed, ens, n_params)
        all_results[mname] = dict(
            n_params=n_params,
            summary=row,
            ensemble={k: v for k, v in ens.items() if k != 'ensemble_scores'},
            per_seed=per_seed,
        )
        _save_state(args.out_dir, bundle.manifest, args.epochs, args.seeds, game_check, all_results)
        print(
            f"[{mname:27s}] seq_r={row['seq_r']:.3f} snv_r={row['snv_r']:.3f} slope={row['snv_slope']:.3f} "
            f"compat3d_r={row['compat3d_snv_r']:.3f} dimer_r={row['dimer_snv_r']:.3f} "
            f"neut={row['neut_rms']:.3f} (clash={row['flank_clash_rms']:.3f} dist={row['distant_rms']:.3f}) "
            f"clt={row['clt_ratio_uni']:.2f} mult={row['base_mult']:.2f} flip={row['sign_flip_rate']:.3f} t={row['train_s']:.1f}s",
            flush=True,
        )

    print(f'Completed requested models. Saved {args.out_dir / "track1_results.tsv"}', flush=True)


if __name__ == '__main__':
    main()
