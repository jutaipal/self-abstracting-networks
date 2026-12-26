"""Audit de novo PWM recovery and learned 3D helical clash structure on Track 1 (PFMC2-3D-VEP).

Trains one clean multi-seed check (saving trained filters & 3D poses) for:
  - motif_unconstrained
  - motif_within_max
  - motif_1d_steric_maxwarm
  - motif_3d_learned_maxwarm
  - san_net_matrix
  - san_net_matrix_3d_maxwarm

Measures:
  1. True active motif recovery (Hungarian-free greedy best match by max shift/RC PWM cosine > 0.70),
     broken down by rare_strong / common_strong / rare_weak / common_weak / null.
  2. Filter redundancy / duplicate-motif fraction (how many learned filters collapse onto the same motif).
  3. Learned 3D helical clash kernel correlation against true TFin3D PFMC2 3D clash matrix on
     recovered active motif pairs (separating self-flank exclusion vs cross-TF 3D clash/compatibility).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
BUILDERS_DIR = VEP_DIR / 'builders'
for d in (str(VEP_DIR), str(HERE), str(BUILDERS_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_pfmc2_3d_vep import build_pfmc2_3d_vep  # noqa: E402
from models_overlap import seqs_to_onehot  # noqa: E402
from run_track1 import _load_pfmc2_panel, _load_split_tensors, make_model, train_one  # noqa: E402
from schema import load_bundle  # noqa: E402
from vep_metrics import _pearson  # noqa: E402


def _best_pwm_match(filt: np.ndarray, true_pwm: np.ndarray, max_shift: int = 4) -> tuple[float, int, int]:
    """Return (best_cosine, best_strand, best_shift) between (4, W) learned filter and true PWM."""
    f = filt - filt.mean(axis=0, keepdims=True)
    t = true_pwm - true_pwm.mean(axis=0, keepdims=True)
    nf = float(np.linalg.norm(f)) + 1e-9
    nt = float(np.linalg.norm(t)) + 1e-9
    W = f.shape[1]
    best = (-1.0, 0, 0)
    for strand, tt in ((0, t), (1, t[::-1, ::-1])):
        for sh in range(-max_shift, max_shift + 1):
            if sh >= 0:
                sf, st = f[:, sh:], tt[:, :W - sh]
            else:
                sf, st = f[:, :W + sh], tt[:, -sh:]
            c = float(np.sum(sf * st) / (nf * nt))
            if c > best[0]:
                best = (c, strand, sh)
    return best


def audit_model(
    model: torch.nn.Module,
    panel_meta: dict,
    true_pwms: np.ndarray,
    true_clash: np.ndarray,
) -> dict:
    """Compare learned filter bank and 3D clash kernel against ground-truth PFMC2 panel."""
    with torch.no_grad():
        w_raw = model.conv.weight.detach().cpu().numpy()  # (M_filt, 4, W)
        w = w_raw - w_raw.mean(axis=1, keepdims=True)
        learned_clash = None
        if hasattr(model, '_get_clash_kernel') and getattr(model, 'mode', '') == '3d_learned':
            learned_clash = model._get_clash_kernel().detach().cpu().numpy()
        elif getattr(model, 'use_3d_steric', False):
            from pfmc2_geometry import build_differentiable_3d_clash_kernel
            learned_clash = build_differentiable_3d_clash_kernel(
                model.pose_pos.clamp(1.0, float(model.width)),
                model.pose_phi,
                model.pose_log_r.exp().clamp(4.0, 25.0),
                model.pose_log_rad.exp().clamp(4.0, 14.0),
                width=model.width,
                max_dp=model.max_dp,
                soft_temp_A=2.0,
            ).detach().cpu().numpy()

    M_true = len(true_pwms)
    M_filt = w.shape[0]
    cos_mat = np.zeros((M_true, M_filt), dtype=np.float64)
    strand_mat = np.zeros((M_true, M_filt), dtype=np.int64)
    shift_mat = np.zeros((M_true, M_filt), dtype=np.int64)
    for tm in range(M_true):
        for fm in range(M_filt):
            c, st, sh = _best_pwm_match(w[fm], true_pwms[tm])
            cos_mat[tm, fm] = c
            strand_mat[tm, fm] = st
            shift_mat[tm, fm] = sh

    strata = [m['stratum'] for m in panel_meta['motifs']]
    best_per_true = cos_mat.max(axis=1)
    best_filt_per_true = cos_mat.argmax(axis=1)

    rec_by_stratum: dict[str, dict] = {}
    for st_name in ('rare_strong', 'common_strong', 'rare_weak', 'common_weak', 'null'):
        idxs = [i for i, s in enumerate(strata) if s == st_name]
        vals = best_per_true[idxs]
        rec_by_stratum[st_name] = dict(
            n=len(idxs),
            mean_cos=round(float(vals.mean()), 4),
            recovered_065=int((vals >= 0.65).sum()),
            recovered_075=int((vals >= 0.75).sum()),
        )

    active_idx = [i for i, s in enumerate(strata) if s != 'null']
    null_idx = [i for i, s in enumerate(strata) if s == 'null']
    # How many filters best-match an active motif with cosine >= 0.65 vs duplicate assignments.
    matched_active = [i for i in active_idx if best_per_true[i] >= 0.65]
    unique_filters_used = len({int(best_filt_per_true[i]) for i in matched_active})

    # Inspect learned 3D clash structure on matched active motifs.
    geo_diag: dict = {}
    if learned_clash is not None:
        max_dp_l = learned_clash.shape[-1] // 2
        max_dp_t = true_clash.shape[-1] // 2
        # 1. Self-flank exclusion (|dp| = 1..3 on same filter & strand).
        self_vals = [float(learned_clash[f, f, max_dp_l + dp]) for f in range(M_filt) for dp in (-3, -2, -1, 1, 2, 3)]
        # 2. Cross-filter 1D-overlap (|dp| <= 5) distribution: how selective (non-1D) is the learned 3D kernel?
        cross_vals = [float(learned_clash[f1, f2, max_dp_l + dp])
                      for f1 in range(M_filt) for f2 in range(M_filt) if f1 != f2 for dp in range(-5, 6)]
        geo_diag['learned_self_flank_mean'] = round(float(np.mean(self_vals)), 4)
        geo_diag['learned_cross_overlap_mean'] = round(float(np.mean(cross_vals)), 4)
        geo_diag['learned_cross_clash_gt07_frac'] = round(float(np.mean(np.array(cross_vals) > 0.7)), 4)
        geo_diag['learned_cross_compat_lt02_frac'] = round(float(np.mean(np.array(cross_vals) < 0.2)), 4)

        # 3. Direct alignment between learned 3D clash and true PFMC2 3D clash across recovered active motif pairs.
        if len(matched_active) >= 4:
            l_pairs, t_pairs = [], []
            for a_i in matched_active:
                fa = int(best_filt_per_true[a_i])
                sa = int(strand_mat[a_i, fa])
                sha = int(shift_mat[a_i, fa])
                for b_i in matched_active:
                    if a_i == b_i:
                        continue
                    fb = int(best_filt_per_true[b_i])
                    if fa == fb:
                        continue
                    sb = int(strand_mat[b_i, fb])
                    shb = int(shift_mat[b_i, fb])
                    for dp in range(-5, 6):
                        dp_l = dp + (shb - sha)
                        if abs(dp_l) > max_dp_l or abs(dp) > max_dp_t:
                            continue
                        t_val = float(true_clash[a_i, b_i, max_dp_t + dp])
                        l_val = float(learned_clash[sa * M_filt + fa, sb * M_filt + fb, max_dp_l + dp_l])
                        t_pairs.append(t_val)
                        l_pairs.append(l_val)
            if len(t_pairs) >= 10:
                geo_diag['n_aligned_pairs'] = len(t_pairs)
                geo_diag['corr_learned_vs_true_3d_clash'] = round(float(_pearson(np.array(t_pairs), np.array(l_pairs)) or 0.0), 4)
                # Also mean learned clash on truly clashing (t > 0.7) vs truly compatible (t < 0.2) pairs.
                ta, la = np.array(t_pairs), np.array(l_pairs)
                if (ta > 0.7).any():
                    geo_diag['learned_clash_on_true_clash'] = round(float(la[ta > 0.7].mean()), 4)
                if (ta < 0.2).any():
                    geo_diag['learned_clash_on_true_compat'] = round(float(la[ta < 0.2].mean()), 4)

    return dict(
        active_mean_cos=round(float(best_per_true[active_idx].mean()), 4),
        active_recovered_065=int((best_per_true[active_idx] >= 0.65).sum()),
        active_recovered_075=int((best_per_true[active_idx] >= 0.75).sum()),
        null_mean_cos=round(float(best_per_true[null_idx].mean()), 4),
        null_false_065=int((best_per_true[null_idx] >= 0.65).sum()),
        unique_filters_for_matched_active=unique_filters_used,
        by_stratum=rec_by_stratum,
        geometry_3d=geo_diag,
    )


def main() -> None:
    p = argparse.ArgumentParser(description='Audit de novo motif & 3D-pose recovery on Track 1')
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--epochs', type=int, default=45)
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--models', nargs='+', default=[
        'motif_unconstrained',
        'motif_within_max',
        'motif_1d_steric_maxwarm',
        'motif_3d_learned_maxwarm',
        'san_net_matrix',
        'san_net_matrix_3d_maxwarm',
    ])
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from models_overlap import resolve_device
    dev = resolve_device(args.device)
    print(f'[audit_track1] device={dev}' + (f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''), flush=True)

    if not (args.bundle / 'manifest.json').exists():
        build_pfmc2_3d_vep(args.bundle)

    bundle = load_bundle(args.bundle)
    x_tr, y_tr, _ = _load_split_tensors(bundle, 'train')
    x_va, y_va, _ = _load_split_tensors(bundle, 'val')
    anchor = x_tr[:128]
    pfmc2_pwms, pfmc2_clash, pfmc2_tau, pfmc2_dimers = _load_pfmc2_panel(args.bundle)
    panel_meta = json.loads((args.bundle / 'pfmc2_panel.json').read_text())

    out_models = {}
    rows = []
    for mname in args.models:
        torch.manual_seed(args.seed)
        model, staged = make_model(mname, bundle.output_dim, anchor, pfmc2_pwms, pfmc2_clash, pfmc2_tau, pfmc2_dimers)
        tr_info = train_one(model, x_tr, y_tr, x_va, y_va, seed=args.seed, epochs=args.epochs, lr=0.012,
                            staged_steric=staged, device=dev)
        aud = audit_model(model, panel_meta, pfmc2_pwms, pfmc2_clash)
        out_models[mname] = dict(train=tr_info, audit=aud)
        geo = aud['geometry_3d']
        row = dict(
            model=mname,
            active_mean_cos=aud['active_mean_cos'],
            active_rec_065=f"{aud['active_recovered_065']}/16",
            active_rec_075=f"{aud['active_recovered_075']}/16",
            rare_strong_065=f"{aud['by_stratum']['rare_strong']['recovered_065']}/4",
            common_strong_065=f"{aud['by_stratum']['common_strong']['recovered_065']}/4",
            rare_weak_065=f"{aud['by_stratum']['rare_weak']['recovered_065']}/4",
            common_weak_065=f"{aud['by_stratum']['common_weak']['recovered_065']}/4",
            null_false_065=f"{aud['null_false_065']}/8",
            self_flank_clash=geo.get('learned_self_flank_mean'),
            cross_clash_gt07=geo.get('learned_cross_clash_gt07_frac'),
            cross_compat_lt02=geo.get('learned_cross_compat_lt02_frac'),
            corr_3d_clash=geo.get('corr_learned_vs_true_3d_clash'),
            clash_on_true_clash=geo.get('learned_clash_on_true_clash'),
            clash_on_true_compat=geo.get('learned_clash_on_true_compat'),
        )
        rows.append(row)
        print(
            f"[{mname:26s}] active_cos={row['active_mean_cos']:.3f} rec65={row['active_rec_065']:5s} "
            f"rec75={row['active_rec_075']:5s} rare_str={row['rare_strong_065']} "
            f"null_fp={row['null_false_065']} | 3d_self={row['self_flank_clash']} "
            f"3d_corr={row['corr_3d_clash']} (on_clash={row['clash_on_true_clash']} on_compat={row['clash_on_true_compat']})",
            flush=True,
        )

    (args.out_dir / 'track1_mechanism_audit.json').write_text(json.dumps(dict(seed=args.seed, epochs=args.epochs, rows=rows, models=out_models), indent=2))
    with (args.out_dir / 'track1_mechanism_audit.tsv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter='\t')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
