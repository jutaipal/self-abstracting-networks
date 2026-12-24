"""Track 1 runner: Evaluate overlap rules, 3D steric competition, and clutter on PFMC2-3D-VEP.

Trains all model variants across multiple seeds on identical splits, evaluates all four VEP cells
via the unified evaluator (`evaluate_native` + `evaluate_ensemble_stability`), verifies native vs.
GAME HTTP equivalence on a trained checkpoint, measures local filter-overlap multiplicity and its
correlation with neutral-SNV clutter, and records wall-clock time, parameter count, and peak memory.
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
) -> nn.Module:
    if name == 'short_kmer_cnn':
        return ShortKmerCNN(out_dim=out_dim, channels=48, kernel_size=5)
    if name == 'motif_unconstrained':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='unconstrained')
    if name == 'motif_within_max':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='within_max')
    if name == 'motif_1d_steric':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='1d_steric',
                                 max_dp=8, n_iters=2, footprint_1d_half=6)
    if name == 'motif_3d_learned':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='3d_learned',
                                 max_dp=8, n_iters=2)
    if name == 'motif_3d_learned_coop':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode='3d_learned',
                                 max_dp=8, n_iters=2, use_dimer_coop=True)
    if name == 'motif_3d_pfmc2_prior':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=len(pfmc2_pwms), width=width, mode='3d_pfmc2',
                                 max_dp=8, n_iters=2, fixed_clash_kernel=pfmc2_clash)
    if name == 'motif_3d_pfmc2_full':
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=len(pfmc2_pwms), width=width, mode='3d_pfmc2',
                                 max_dp=8, n_iters=2, fixed_clash_kernel=pfmc2_clash,
                                 init_pwms=pfmc2_pwms, freeze_pwms=False,
                                 init_tau=pfmc2_tau, use_dimer_coop=True, dimer_specs=pfmc2_dimers)
    if name == 'san_net_matrix':
        return SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width, use_3d_steric=False)
    if name == 'san_net_matrix_3d':
        return SanMatrixNet(out_dim=out_dim, anchor=anchor, n_motifs=n_motifs, width=width,
                            use_3d_steric=True, max_dp=8, n_iters=2)
    raise ValueError(f'Unknown model: {name}')


def train_one(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    seed: int,
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 8e-3,
    weight_decay: float = 1e-4,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = x_tr.shape[0]
    best_val = float('inf')
    best_state = None
    best_epoch = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(x_tr[idx])
            loss = F.mse_loss(pred, y_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep % 2 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                v_loss = float(F.mse_loss(model(x_va), y_va).item())
            if v_loss < best_val:
                best_val = v_loss
                best_epoch = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return dict(train_s=round(train_s, 3), best_val_mse=round(best_val, 5), best_epoch=best_epoch)


def compute_overlap_clutter_corr(model: nn.Module, bundle, var_deltas: dict[str, np.ndarray]) -> dict:
    """Measure local overlap multiplicity on test sequences and its correlation with neutral SNV |delta|."""
    test_seqs = [r['sequence'] for r in bundle.sequences if r['split'] == 'test'][:256]
    x_te = seqs_to_onehot(test_seqs)
    diag = model.overlap_diagnostics(x_te)

    # Correlate local filter-overlap multiplicity at variant pos with |delta_y_hat| on test neutral SNVs.
    neutral_rows = [r for r in bundle.variants if r['split'] == 'test_locus' and r['kind'] == 'neutral_bg' and r['variant_id'] in var_deltas]
    corr_mult_clutter = None
    flank_clash_mult = None
    distant_mult = None
    if neutral_rows:
        uniq_refs = list({r['ref_seq'] for r in neutral_rows})
        ref_idx = {s: i for i, s in enumerate(uniq_refs)}
        ref_mult = model.overlap_diagnostics(seqs_to_onehot(uniq_refs))['per_pos_multiplicity'].numpy()  # (U, L)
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


def main() -> None:
    p = argparse.ArgumentParser(description='Run Track 1 PFMC2-3D-VEP overlap-rule comparison')
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--epochs', type=int, default=45)
    p.add_argument('--lr', type=float, default=1.2e-2)
    p.add_argument('--seeds', type=int, nargs='+', default=[101, 102, 103])
    p.add_argument('--models', nargs='+', default=[
        'short_kmer_cnn',
        'motif_unconstrained',
        'motif_within_max',
        'motif_1d_steric',
        'motif_3d_learned',
        'motif_3d_learned_coop',
        'motif_3d_pfmc2_prior',
        'motif_3d_pfmc2_full',
        'san_net_matrix',
        'san_net_matrix_3d',
    ])
    args = p.parse_args()

    if not (args.bundle / 'manifest.json').exists():
        build_pfmc2_3d_vep(args.bundle)

    bundle = load_bundle(args.bundle)
    x_tr, y_tr, _ = _load_split_tensors(bundle, 'train')
    x_va, y_va, _ = _load_split_tensors(bundle, 'val')
    anchor = x_tr[:128]
    pfmc2_pwms, pfmc2_clash, pfmc2_tau, pfmc2_dimers = _load_pfmc2_panel(args.bundle)

    all_results: dict[str, dict] = {}
    summary_rows: list[dict] = []
    game_check: dict | None = None

    for mname in args.models:
        per_seed = []
        seed_seq_preds, seed_var_deltas, seed_ins_deltas = [], [], []
        n_params = 0
        for sd in args.seeds:
            torch.manual_seed(sd)
            model = make_model(mname, bundle.output_dim, anchor, pfmc2_pwms, pfmc2_clash, pfmc2_tau, pfmc2_dimers)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            tr_info = train_one(model, x_tr, y_tr, x_va, y_va, seed=sd, epochs=args.epochs, lr=args.lr)

            def predict_fn(seqs: list[str], _m=model) -> np.ndarray:
                with torch.no_grad():
                    return _m(seqs_to_onehot(seqs)).numpy().astype(np.float64)

            ev = evaluate_native(bundle, predict_fn, predictor_name=f'{mname}_s{sd}')
            ov = compute_overlap_clutter_corr(model, bundle, ev['raw']['var_deltas'])
            per_seed.append(dict(seed=sd, train=tr_info, eval_s=round(ev['runtime_s'], 3),
                                 scores=ev['scores'], overlap=ov))
            seed_seq_preds.append(ev['raw']['seq_preds'])
            seed_var_deltas.append(ev['raw']['var_deltas'])
            seed_ins_deltas.append(ev['raw']['ins_deltas'])

            if game_check is None and mname == 'motif_3d_learned':
                eq = verify_native_game_equivalence(args.bundle, predict_fn)
                game_check = dict(
                    model=f'{mname}_s{sd}',
                    max_pred_diff=eq['max_pred_diff'],
                    max_metric_diff=eq['max_metric_diff'],
                    native_s=round(eq['native_s'], 4),
                    game_http_s=round(eq['game_http_s'], 4),
                )

        ens = evaluate_ensemble_stability(bundle, seed_seq_preds, seed_var_deltas, seed_ins_deltas)
        row = _extract_row(mname, per_seed, ens, n_params)
        summary_rows.append(row)
        all_results[mname] = dict(
            n_params=n_params,
            summary=row,
            ensemble={k: v for k, v in ens.items() if k != 'ensemble_scores'},
            per_seed=per_seed,
        )
        print(
            f"[{mname:22s}] seq_r={row['seq_r']:.3f} snv_r={row['snv_r']:.3f} slope={row['snv_slope']:.3f} "
            f"compat3d_r={row['compat3d_snv_r']:.3f} neut_rms={row['neut_rms']:.3f} "
            f"(clash={row['flank_clash_rms']:.3f} dist={row['distant_rms']:.3f}) "
            f"clt={row['clt_ratio_uni']:.2f} mult={row['base_mult']:.2f} "
            f"flip={row['sign_flip_rate']:.3f} t={row['train_s']:.1f}s",
            flush=True,
        )

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    out_json = args.out_dir / 'track1_results.json'
    out_tsv = args.out_dir / 'track1_results.tsv'
    out_json.write_text(json.dumps(dict(
        bundle_manifest=bundle.manifest,
        epochs=args.epochs,
        seeds=args.seeds,
        peak_rss_mb=round(peak_mb, 1),
        game_equivalence_check=game_check,
        summary_table=summary_rows,
        models=all_results,
    ), indent=2))
    with out_tsv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), delimiter='\t')
        w.writeheader()
        w.writerows(summary_rows)
    print(f'Wrote {out_tsv} and {out_json} (peak RSS {peak_mb:.1f} MB)', flush=True)


if __name__ == '__main__':
    main()
