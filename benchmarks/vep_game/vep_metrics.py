"""Pure-NumPy four-cell evaluation engine separating total-sequence and variant scoring.

Four explicitly separated scorecards:
  1. seq_total   - Total sequence scoring, aggregate level (+ background-redraw invariance)
  2. seq_feature - Total sequence scoring, feature level (motif insertions + carrier strata)
  3. var_total   - Sequence variant (SNV) scoring, aggregate level (+ within-locus & train-vs-test)
  4. var_feature - Sequence variant (SNV) scoring, feature level (causal strata, compression slope,
                   prominence-tail sign accuracy, neutral background clutter, null/causal energy)

Plus multi-seed ensemble / sign-flip diagnostics (Borzoi / Bajwa) and keep-vs-KAR summary
aligned with variant_effects.pdf.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from schema import Bundle, parse_vector


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2:
        return None
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if denom <= 1e-12:
        return None
    return float((xc * yc).sum() / denom)


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average-tie rank transformation in pure NumPy."""
    a = np.asarray(a, dtype=np.float64).ravel()
    n = a.size
    order = np.argsort(a, kind='mergesort')
    sa = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg
        i = j
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if np.asarray(x).size < 2:
        return None
    return _pearson(_rankdata(x), _rankdata(y))


def _auroc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _auprc(y_true: np.ndarray, score: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        return None
    order = np.argsort(-s, kind='mergesort')
    end = np.r_[np.diff(s[order]) != 0, True]
    tp = y[order].cumsum()[end]
    k = np.flatnonzero(end) + 1
    prec = tp / k
    d_tp = np.diff(np.r_[0, tp])
    return float((d_tp * prec).sum() / n_pos)


def _calibration_slope(truth: np.ndarray, pred: np.ndarray) -> tuple[float | None, float | None]:
    """Through-origin calibration slope beta = (truth . pred) / ||truth||^2 and compression 1/beta."""
    t = np.asarray(truth, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.float64).ravel()
    denom = float((t * t).sum())
    if denom <= 1e-12:
        return None, None
    beta = float((t * p).sum() / denom)
    comp = float(1.0 / beta) if abs(beta) > 1e-9 else None
    return beta, comp


def _regression_block(truth: np.ndarray, pred: np.ndarray, noise_sd: float = 1.0) -> dict:
    err = np.abs(pred - truth).ravel()
    mse = float(np.mean((pred - truth) ** 2))
    var = float(np.mean((truth - truth.mean(axis=0, keepdims=True)) ** 2))
    r2 = float(1.0 - mse / (var + 1e-12)) if var > 1e-12 else None
    k1 = max(1, int(np.ceil(0.01 * err.size)))
    return dict(
        n=int(truth.shape[0]),
        pearson_r=_pearson(truth, pred),
        spearman_rho=_spearman(truth, pred),
        r2=r2,
        mse=mse,
        p99_abs_err=float(np.quantile(err, 0.99)),
        worst1_abs_err=float(np.sort(err)[-k1:].mean()),
        wild_rate_3sd=float(np.mean(err > 3.0 * noise_sd)),
    )


def evaluate_seq_total(bundle: Bundle, seq_preds: dict[str, np.ndarray]) -> dict:
    """Cell 1: Total sequence scoring at the aggregate level (+ background-redraw invariance)."""
    dim = bundle.output_dim
    test_rows = [r for r in bundle.sequences if r['split'] == 'test']
    if not test_rows:
        return dict(available=False)

    preds = np.vstack([seq_preds[r['id']] for r in test_rows])
    labels = np.vstack([parse_vector(r, 'label', dim) for r in test_rows])
    out: dict[str, object] = dict(available=True, prediction_type=bundle.prediction_type, n_test=len(test_rows))

    if bundle.prediction_type == 'classification':
        y_bin = (labels[:, 0] > 0.5).astype(int)
        p_score = preds[:, 0]
        p_prob = 1.0 / (1.0 + np.exp(-np.clip(p_score, -30, 30)))
        out.update(
            auroc=_auroc(y_bin, p_score),
            auprc=_auprc(y_bin, p_score),
            positive_fraction=float(y_bin.mean()),
            brier_sigmoid=float(np.mean((p_prob - y_bin) ** 2)),
        )
        orig_metric = out['auroc']
    else:
        out.update(_regression_block(labels, preds))
        clean_vecs = [parse_vector(r, 'clean', dim) for r in test_rows]
        if all(v is not None for v in clean_vecs):
            clean = np.vstack(clean_vecs)
            clean_stats = _regression_block(clean, preds)
            out['clean_r'] = clean_stats['pearson_r']
            out['clean_r2'] = clean_stats['r2']
            out['clean_mse'] = clean_stats['mse']
            out['clean_p99_abs_err'] = clean_stats['p99_abs_err']
            out['clean_wild_rate_3sd'] = clean_stats['wild_rate_3sd']
        orig_metric = out['pearson_r']

    # Background-redraw invariance diagnostics (tests cancelling wiggle vs variance-adding noise
    # vs real distributed signal on the exact same test parents).
    by_parent = {r['id']: r for r in test_rows}
    redraws_by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in bundle.redraws:
        if r.get('split') == 'test' and r['parent_id'] in by_parent:
            redraws_by_kind[r['redraw_kind']].append(r)

    redraw_out: dict[str, dict] = {}
    for kind, rrows in sorted(redraws_by_kind.items()):
        r_preds = np.vstack([seq_preds[r['id']] for r in rrows])
        p_preds = np.vstack([seq_preds[r['parent_id']] for r in rrows])
        p_labels = np.vstack([parse_vector(by_parent[r['parent_id']], 'label', dim) for r in rrows])
        entry: dict[str, object] = dict(
            n=len(rrows),
            pred_corr_with_orig=_pearson(p_preds, r_preds),
            pred_rms_diff=float(np.sqrt(np.mean((r_preds - p_preds) ** 2))),
        )
        if bundle.prediction_type == 'classification':
            y_b = (p_labels[:, 0] > 0.5).astype(int)
            rd_auc = _auroc(y_b, r_preds[:, 0])
            entry['auroc'] = rd_auc
            entry['delta_auroc'] = (rd_auc - orig_metric) if (rd_auc is not None and orig_metric is not None) else None
        else:
            rd_stats = _regression_block(p_labels, r_preds)
            entry['pearson_r'] = rd_stats['pearson_r']
            entry['mse'] = rd_stats['mse']
            entry['delta_r'] = (
                rd_stats['pearson_r'] - orig_metric
                if (rd_stats['pearson_r'] is not None and orig_metric is not None)
                else None
            )
            if entry['delta_r'] is not None:
                dr = float(entry['delta_r'])
                entry['diagnostic_regime'] = (
                    'cancelling_wiggle' if abs(dr) <= 0.02 else
                    ('variance_adding_noise' if dr > 0.02 else 'real_distributed_signal')
                )
        redraw_out[kind] = entry
    out['redraws'] = redraw_out
    return out


def evaluate_seq_feature(bundle: Bundle, seq_preds: dict[str, np.ndarray],
                         ins_deltas: dict[str, np.ndarray]) -> dict:
    """Cell 2: Total sequence scoring at the feature level (insertions + predictive carrier strata)."""
    dim = bundle.output_dim
    out: dict[str, object] = dict(available=False)

    # A. Equal-weight motif/feature insertion probes (when mechanistic ground truth exists).
    if bundle.insertions and ins_deltas:
        out['available'] = True
        by_feat: dict[str, list[tuple[np.ndarray, np.ndarray, str]]] = defaultdict(list)
        for r in bundle.insertions:
            pid = r['probe_id']
            if pid not in ins_deltas:
                continue
            dt = parse_vector(r, 'delta_true', dim)
            if dt is None:
                continue
            by_feat[r['feature_id']].append((dt, ins_deltas[pid], r['stratum']))

        feat_ids = sorted(by_feat.keys())
        truth_mat = np.vstack([np.mean([x[0] for x in by_feat[fid]], axis=0) for fid in feat_ids])
        pred_mat = np.vstack([np.mean([x[1] for x in by_feat[fid]], axis=0) for fid in feat_ids])
        strata = np.array([by_feat[fid][0][2] for fid in feat_ids])

        is_null = strata == 'null'
        active_ctx = np.abs(truth_mat) > 1e-3
        hit = ((pred_mat * np.sign(truth_mat) >= 0.5 * np.abs(truth_mat)) & active_ctx).sum(axis=1) / np.clip(active_ctx.sum(axis=1), 1, None)
        detected = (hit >= 0.75) & (~is_null)
        max_abs = np.abs(pred_mat).max(axis=1)

        null_idx = np.flatnonzero(is_null)
        screen = null_idx[::2]
        hold = null_idx[1::2]
        cut95 = float(np.percentile(max_abs[screen], 95)) if screen.size else None
        held_spec95 = float((max_abs[hold] <= cut95).mean()) if (hold.size and cut95 is not None) else None

        causal_energy = float(np.sum(pred_mat[~is_null] ** 2))
        null_energy = float(np.sum(pred_mat[is_null] ** 2)) if is_null.any() else 0.0

        ins_summary: dict[str, object] = dict(
            n_features=len(feat_ids),
            n_null=int(is_null.sum()),
            n_causal=int((~is_null).sum()),
            null_to_causal_energy=float(null_energy / (causal_energy + 1e-12)) if is_null.any() else None,
            null_rms=float(np.sqrt(np.mean(pred_mat[is_null] ** 2))) if is_null.any() else None,
            decoy_cut95=cut95,
            held_spec95=held_spec95,
            strata={},
        )

        # Evaluate each stratum + aggregate causal / strong / weak.
        group_masks: dict[str, np.ndarray] = {'all_causal': ~is_null}
        for sname in sorted(set(strata)):
            if sname != 'null':
                group_masks[sname] = strata == sname
        strong_m = np.isin(strata, ['rare_strong', 'common_strong', 'strong'])
        weak_m = np.isin(strata, ['rare_weak', 'common_weak', 'weak'])
        if strong_m.any():
            group_masks['strong'] = strong_m
        if weak_m.any():
            group_masks['weak'] = weak_m

        for gname, gmask in group_masks.items():
            if not gmask.any():
                continue
            slope, comp = _calibration_slope(truth_mat[gmask], pred_mat[gmask])
            g_out: dict[str, object] = dict(
                n=int(gmask.sum()),
                slope=slope,
                compression=comp,
                pearson_r=_pearson(truth_mat[gmask], pred_mat[gmask]),
                effect_mse=float(np.mean((pred_mat[gmask] - truth_mat[gmask]) ** 2)),
                signed_sensitivity=float(hit[gmask].mean()),
                found=int(detected[gmask].sum()),
            )
            if cut95 is not None:
                passed = max_abs > cut95
                g_out['found_spec95'] = int((detected & passed & gmask).sum())
                g_out['rate_spec95'] = float((detected & passed & gmask).sum() / gmask.sum())
            if is_null.any():
                sel = gmask | is_null
                g_out['ap_vs_null'] = _auprc(gmask[sel], max_abs[sel])
            ins_summary['strata'][gname] = g_out

        out['insertions'] = ins_summary

    # B. Carrier-stratified total-sequence errors (works on experimental tasks too;
    #    explicitly tagged as predictive strata, not mechanistic truth).
    test_rows = [r for r in bundle.sequences if r['split'] == 'test' and r.get('carrier_group', '') != '']
    if test_rows:
        out['available'] = True
        by_grp: dict[str, list[dict]] = defaultdict(list)
        for r in test_rows:
            by_grp[r['carrier_group']].append(r)
        carrier_out: dict[str, dict] = {}
        for gname, grows in sorted(by_grp.items()):
            p = np.vstack([seq_preds[r['id']] for r in grows])
            y = np.vstack([parse_vector(r, 'label', dim) for r in grows])
            if bundle.prediction_type == 'classification':
                yb = (y[:, 0] > 0.5).astype(int)
                carrier_out[gname] = dict(n=len(grows), positive_fraction=float(yb.mean()), auroc=_auroc(yb, p[:, 0]))
            else:
                carrier_out[gname] = _regression_block(y, p)
        out['carrier_strata'] = carrier_out
        out['carrier_strata_note'] = 'Predictive strata on test sequences (not mechanistic ground truth).'

    return out


def _variant_metrics_block(truth: np.ndarray, pred: np.ndarray, noise_sd: float = 1.0) -> dict:
    slope, comp = _calibration_slope(truth, pred)
    err = np.abs(pred - truth).ravel()
    nz = np.abs(truth).ravel() > 1e-6
    t_nz = truth.ravel()[nz]
    p_nz = pred.ravel()[nz]
    sign_acc = float(np.mean(np.sign(p_nz) == np.sign(t_nz))) if t_nz.size else None
    sign_auroc = _auroc(t_nz > 0, p_nz) if t_nz.size else None
    k1 = max(1, int(np.ceil(0.01 * err.size)))
    return dict(
        n=int(truth.shape[0]),
        snv_r=_pearson(truth, pred),
        snv_rho=_spearman(truth, pred),
        snv_mse=float(np.mean((pred - truth) ** 2)),
        snv_slope=slope,
        snv_compression=comp,
        snv_sign_acc=sign_acc,
        snv_sign_auroc=sign_auroc,
        snv_p99_abs_err=float(np.quantile(err, 0.99)),
        snv_worst1_abs_err=float(np.sort(err)[-k1:].mean()),
        snv_wild_rate_3sd=float(np.mean(err > 3.0 * noise_sd)),
    )


def evaluate_var_total(bundle: Bundle, var_deltas: dict[str, np.ndarray]) -> dict:
    """Cell 3: Sequence variant scoring at the aggregate level (pooled, within-locus, train vs test)."""
    dim = bundle.output_dim
    if not bundle.variants or not var_deltas:
        return dict(available=False)

    def collect(split_name: str):
        rows, tr, pr = [], [], []
        for r in bundle.variants:
            if r['split'] != split_name or r['variant_id'] not in var_deltas:
                continue
            dt = parse_vector(r, 'delta_true', dim)
            if dt is None:
                continue
            rows.append(r)
            tr.append(dt)
            pr.append(var_deltas[r['variant_id']])
        if not rows:
            return [], None, None
        return rows, np.vstack(tr), np.vstack(pr)

    test_rows, test_t, test_p = collect('test_locus')
    if not test_rows:
        return dict(available=False)

    out: dict[str, object] = dict(available=True)
    out.update(_variant_metrics_block(test_t, test_p))

    # Within-locus SNV metrics (removes cross-locus variance-ratio metric artefact).
    by_locus: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for r, t, p in zip(test_rows, test_t, test_p):
        by_locus[r['locus_id']].append((t, p))
    wl_r, wl_rho, wl_slope = [], [], []
    for lid, items in by_locus.items():
        if len(items) < 4:
            continue
        lt = np.vstack([x[0] for x in items])
        lp = np.vstack([x[1] for x in items])
        rr = _pearson(lt, lp)
        rh = _spearman(lt, lp)
        sl, _ = _calibration_slope(lt, lp)
        if rr is not None:
            wl_r.append(rr)
        if rh is not None:
            wl_rho.append(rh)
        if sl is not None:
            wl_slope.append(sl)
    out['within_locus'] = dict(
        n_loci=len(wl_r),
        mean_r=float(np.mean(wl_r)) if wl_r else None,
        median_r=float(np.median(wl_r)) if wl_r else None,
        mean_rho=float(np.mean(wl_rho)) if wl_rho else None,
        mean_slope=float(np.mean(wl_slope)) if wl_slope else None,
    )

    # Train-locus vs held-out-locus leakage / exact-memorization control (Borzoi diagnostic).
    tr_rows, tr_t, tr_p = collect('train_locus')
    if tr_rows:
        tr_stats = _variant_metrics_block(tr_t, tr_p)
        out['train_locus'] = tr_stats
        out['train_minus_test_r'] = (
            tr_stats['snv_r'] - out['snv_r']
            if (tr_stats['snv_r'] is not None and out['snv_r'] is not None)
            else None
        )
        out['train_minus_test_slope'] = (
            tr_stats['snv_slope'] - out['snv_slope']
            if (tr_stats['snv_slope'] is not None and out['snv_slope'] is not None)
            else None
        )

    return out


def evaluate_var_feature(bundle: Bundle, var_deltas: dict[str, np.ndarray]) -> dict:
    """Cell 4: Sequence variant scoring at the feature level (causal strata + neutral background clutter)."""
    dim = bundle.output_dim
    if not bundle.variants or not var_deltas:
        return dict(available=False)

    test_rows = [r for r in bundle.variants if r['split'] == 'test_locus' and r['variant_id'] in var_deltas]
    if not test_rows:
        return dict(available=False)

    neutral_rows = [r for r in test_rows if r['kind'] == 'neutral_bg']
    causal_rows = [r for r in test_rows if r['kind'] != 'neutral_bg']
    if not neutral_rows and not causal_rows:
        return dict(available=False)

    out: dict[str, object] = dict(available=True)

    # Neutral background clutter SNVs (chance-gain filtered).
    cut95 = None
    held_neutral_spec95 = None
    neutral_energy = 0.0
    neutral_mean_sq = None
    if neutral_rows:
        np_mat = np.vstack([var_deltas[r['variant_id']] for r in neutral_rows])
        n_max = np.abs(np_mat).max(axis=1)
        screen = n_max[::2]
        hold = n_max[1::2]
        if screen.size:
            cut95 = float(np.percentile(screen, 95))
            if hold.size:
                held_neutral_spec95 = float((hold <= cut95).mean())
        neutral_energy = float(np.sum(np_mat ** 2))
        neutral_mean_sq = float(np.mean(np_mat ** 2))
        by_n_stratum: dict[str, dict] = {}
        n_strata = sorted({r.get('stratum', 'null') or 'null' for r in neutral_rows})
        for ns in n_strata:
            sub = [var_deltas[r['variant_id']] for r in neutral_rows if (r.get('stratum', 'null') or 'null') == ns]
            if not sub:
                continue
            sub_mat = np.vstack(sub)
            sub_max = np.abs(sub_mat).max(axis=1)
            sub_msq = float(np.mean(sub_mat ** 2))
            by_n_stratum[ns] = dict(
                n=len(sub),
                rms=float(np.sqrt(sub_msq)),
                mean_abs=float(np.mean(np.abs(sub_mat))),
                p95_max_abs=float(np.percentile(sub_max, 95)),
                p99_max_abs=float(np.percentile(sub_max, 99)),
                max_abs=float(sub_max.max()),
            )
        flank_ratio = None
        if 'distant' in by_n_stratum:
            d_rms = by_n_stratum['distant']['rms']
            for fkey in ('flank_clash', 'flank'):
                if fkey in by_n_stratum:
                    flank_ratio = float(by_n_stratum[fkey]['rms'] / (d_rms + 1e-12))
                    break
        out['neutral_clutter'] = dict(
            n=len(neutral_rows),
            all_chance_gain_checked=all(r.get('chance_gain_checked') == '1' for r in neutral_rows),
            rms=float(np.sqrt(neutral_mean_sq)),
            mean_abs=float(np.mean(np.abs(np_mat))),
            p95_max_abs=float(np.percentile(n_max, 95)),
            p99_max_abs=float(np.percentile(n_max, 99)),
            max_abs=float(n_max.max()),
            wild_rate_3sd=float(np.mean(np.abs(np_mat) > 3.0)),
            cut95=cut95,
            held_neutral_spec95=held_neutral_spec95,
            by_stratum=by_n_stratum,
            flank_to_distant_rms_ratio=flank_ratio,
        )

    # Causal SNVs stratified by frequency/effect class and prominence percentile.
    valid_causal = []
    for r in causal_rows:
        dt = parse_vector(r, 'delta_true', dim)
        if dt is not None:
            valid_causal.append((r, dt, var_deltas[r['variant_id']]))

    if valid_causal:
        ct = np.vstack([x[1] for x in valid_causal])
        cp = np.vstack([x[2] for x in valid_causal])
        c_strata = np.array([x[0]['stratum'] for x in valid_causal])
        c_kinds = np.array([x[0]['kind'] for x in valid_causal])
        c_max = np.abs(cp).max(axis=1)

        causal_energy = float(np.sum(cp ** 2))
        causal_mean_sq = float(np.mean(cp ** 2))
        if neutral_rows:
            out['null_to_causal_snv_energy_total'] = float(neutral_energy / (causal_energy + 1e-12))
            out['null_to_causal_snv_energy_per_snv'] = float(neutral_mean_sq / (causal_mean_sq + 1e-12))
            for ns, ninfo in out['neutral_clutter']['by_stratum'].items():
                ninfo['null_to_causal_snv_energy_per_snv'] = float((ninfo['rms'] ** 2) / (causal_mean_sq + 1e-12))

        # Prominence-percentile sign accuracy (tests whether signs stabilize only in top tail).
        nz_mask = np.abs(ct).max(axis=1) > 1e-6
        prom_out: dict[str, dict] = {}
        if nz_mask.any():
            ct_nz = ct[nz_mask]
            cp_nz = cp[nz_mask]
            # Per-variant dominant true context sign agreement.
            dom_ctx = np.argmax(np.abs(ct_nz), axis=1)
            row_idx = np.arange(ct_nz.shape[0])
            t_dom = ct_nz[row_idx, dom_ctx]
            p_dom = cp_nz[row_idx, dom_ctx]
            prom = np.abs(cp_nz).max(axis=1)
            order = np.argsort(-prom)
            m = order.size
            for tag, lo_f, hi_f in [('top_1pct', 0.0, 0.01), ('top_10pct', 0.0, 0.10),
                                    ('mid_40pct', 0.10, 0.50), ('bot_50pct', 0.50, 1.0)]:
                lo = int(np.floor(lo_f * m))
                hi = max(lo + 1, int(np.ceil(hi_f * m)))
                idx = order[lo:min(hi, m)]
                sl, _ = _calibration_slope(t_dom[idx], p_dom[idx])
                prom_out[tag] = dict(
                    n=int(idx.size),
                    sign_acc=float(np.mean(np.sign(p_dom[idx]) == np.sign(t_dom[idx]))),
                    slope=sl,
                )
        out['prominence_sign_stability'] = prom_out

        # Stratified causal SNV scorecards.
        groups: dict[str, np.ndarray] = {'all_causal': np.ones(len(valid_causal), dtype=bool)}
        for sname in sorted(set(c_strata)):
            groups[sname] = c_strata == sname
        for kname in sorted(set(c_kinds)):
            if kname not in groups:
                groups[f'kind_{kname}'] = c_kinds == kname
        strong_m = np.isin(c_strata, ['rare_strong', 'common_strong', 'strong'])
        weak_m = np.isin(c_strata, ['rare_weak', 'common_weak', 'weak'])
        if strong_m.any():
            groups['strong'] = strong_m
        if weak_m.any():
            groups['weak'] = weak_m

        n_max_all = np.abs(np.vstack([var_deltas[r['variant_id']] for r in neutral_rows])).max(axis=1) if neutral_rows else None
        strata_out: dict[str, dict] = {}
        for gname, gmask in groups.items():
            if not gmask.any():
                continue
            gt = ct[gmask]
            gp = cp[gmask]
            entry = _variant_metrics_block(gt, gp)
            if cut95 is not None:
                passed = c_max[gmask] > cut95
                # Signed recovery at matched 95% neutral specificity.
                dom = np.argmax(np.abs(gt), axis=1)
                idx = np.arange(gt.shape[0])
                correct_sign = np.sign(gp[idx, dom]) == np.sign(gt[idx, dom])
                entry['rate_spec95'] = float(np.mean(passed & correct_sign))
                entry['found_spec95'] = int(np.sum(passed & correct_sign))
            if n_max_all is not None:
                y_ap = np.r_[np.ones(int(gmask.sum()), dtype=bool), np.zeros(n_max_all.size, dtype=bool)]
                s_ap = np.r_[c_max[gmask], n_max_all]
                entry['ap_vs_neutral'] = _auprc(y_ap, s_ap)
            strata_out[gname] = entry
        out['causal_strata'] = strata_out

    return out


def evaluate_clt_cancellation(bundle: Bundle, seq_total: dict, var_feature: dict) -> dict:
    """Compare per-base neutral SNV clutter energy against whole-sequence keep-sites redraw variance.

    Under independent additive local base effects across L_bg background bases, redrawing the full
    background yields variance ~= 0.75 * L_bg * E[delta_1bp^2]. Values >> 1 indicate local
    overlapping-filter clutter whose errors cancel across the sequence length (CLT suppression).
    """
    nc = var_feature.get('neutral_clutter') if var_feature.get('available') else None
    redraws = seq_total.get('redraws') if seq_total.get('available') else None
    if not nc or not redraws:
        return dict(available=False)

    seq_lens = [len(r['sequence']) for r in bundle.sequences if r['split'] == 'test']
    mean_len = float(np.mean(seq_lens)) if seq_lens else 0.0
    approx_bg_len = float(bundle.manifest.get('approx_bg_length', mean_len))
    snv_rms = float(nc['rms'])
    snv_msq = snv_rms ** 2

    by_kind: dict[str, dict] = {}
    for kind, rd in redraws.items():
        if not kind.endswith('_keep_sites'):
            continue
        rd_rms = float(rd['pred_rms_diff'])
        rd_msq = rd_rms ** 2
        by_kind[kind] = dict(
            neutral_snv_rms=snv_rms,
            redraw_pred_rms=rd_rms,
            approx_bg_len=approx_bg_len,
            snv_to_redraw_rms_ratio=float(snv_rms / (rd_rms + 1e-12)),
            clt_cancellation_ratio=float((0.75 * approx_bg_len * snv_msq) / (rd_msq + 1e-12)),
        )
    if not by_kind:
        return dict(available=False)
    return dict(available=True, by_redraw_kind=by_kind)


def evaluate_all_four_cells(
    bundle: Bundle,
    seq_preds: dict[str, np.ndarray],
    var_deltas: dict[str, np.ndarray],
    ins_deltas: dict[str, np.ndarray],
) -> dict:
    """Assemble the complete 4-cell scorecard from raw predictions."""
    seq_total = evaluate_seq_total(bundle, seq_preds)
    seq_feature = evaluate_seq_feature(bundle, seq_preds, ins_deltas)
    var_total = evaluate_var_total(bundle, var_deltas)
    var_feature = evaluate_var_feature(bundle, var_deltas)
    return dict(
        task_name=bundle.manifest['task_name'],
        tier=bundle.manifest['tier'],
        has_mechanistic_truth=bool(bundle.manifest['has_mechanistic_truth']),
        seq_total=seq_total,
        seq_feature=seq_feature,
        var_total=var_total,
        var_feature=var_feature,
        clt_cancellation=evaluate_clt_cancellation(bundle, seq_total, var_feature),
    )


def evaluate_ensemble_stability(
    bundle: Bundle,
    seed_seq_preds: list[dict[str, np.ndarray]],
    seed_var_deltas: list[dict[str, np.ndarray]],
    seed_ins_deltas: list[dict[str, np.ndarray]],
) -> dict:
    """Measure Borzoi-style ensemble lift (seq vs SNV) and Bajwa-style cross-seed sign-flip rate."""
    k = len(seed_seq_preds)
    if k < 2:
        raise ValueError('Ensemble stability requires at least 2 seeds')

    individual = [
        evaluate_all_four_cells(bundle, sp, vd, idl)
        for sp, vd, idl in zip(seed_seq_preds, seed_var_deltas, seed_ins_deltas)
    ]
    ens_seq = {sid: np.mean([sp[sid] for sp in seed_seq_preds], axis=0) for sid in seed_seq_preds[0]}
    ens_var = {vid: np.mean([vd[vid] for vd in seed_var_deltas], axis=0) for vid in seed_var_deltas[0]}
    ens_ins = {pid: np.mean([idl[pid] for idl in seed_ins_deltas], axis=0) for pid in seed_ins_deltas[0]}
    ens_scores = evaluate_all_four_cells(bundle, ens_seq, ens_var, ens_ins)

    # Cross-seed SNV sign-flip rate (fraction of test variants whose dominant-context sign
    # disagrees across seeds).
    test_vids = [r['variant_id'] for r in bundle.variants if r['split'] == 'test_locus' and r['variant_id'] in ens_var]
    sign_flip_rate = None
    if test_vids:
        flips = 0
        for vid in test_vids:
            dom = int(np.argmax(np.abs(ens_var[vid])))
            signs = {int(np.sign(vd[vid][dom])) for vd in seed_var_deltas if abs(vd[vid][dom]) > 1e-12}
            if len(signs) > 1:
                flips += 1
        sign_flip_rate = float(flips / len(test_vids))

    def _mean_field(cell: str, field: str) -> float | None:
        vals = [run[cell].get(field) for run in individual if run[cell].get('available') and run[cell].get(field) is not None]
        return float(np.mean(vals)) if vals else None

    seq_field = 'auroc' if bundle.prediction_type == 'classification' else 'pearson_r'
    mean_seq = _mean_field('seq_total', seq_field)
    ens_seq_val = ens_scores['seq_total'].get(seq_field)
    mean_var_r = _mean_field('var_total', 'snv_r')
    ens_var_r = ens_scores['var_total'].get('snv_r')
    mean_var_slope = _mean_field('var_total', 'snv_slope')
    ens_var_slope = ens_scores['var_total'].get('snv_slope')

    return dict(
        n_seeds=k,
        mean_single_seq=mean_seq,
        ensemble_seq=ens_seq_val,
        ensemble_lift_seq=(ens_seq_val - mean_seq) if (ens_seq_val is not None and mean_seq is not None) else None,
        mean_single_snv_r=mean_var_r,
        ensemble_snv_r=ens_var_r,
        ensemble_lift_snv_r=(ens_var_r - mean_var_r) if (ens_var_r is not None and mean_var_r is not None) else None,
        mean_single_snv_slope=mean_var_slope,
        ensemble_snv_slope=ens_var_slope,
        cross_seed_snv_sign_flip_rate=sign_flip_rate,
        ensemble_scores=ens_scores,
    )
