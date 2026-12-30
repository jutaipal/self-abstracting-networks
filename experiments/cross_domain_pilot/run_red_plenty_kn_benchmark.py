"""Cross-Domain Evaluation of the New Red Plenty & Kantorovich-Novozhilov Modules (`f08de11`).

Tests:
  1. `fit_scoped_feature_abstractor` / `apply_scoped_feature_abstractor` (Scoped Red Plenty
     'no 8.888=9' abstraction ceiling stop + bad-prior rejection)
  2. `KantorovichNovozhilovAbstractor` (Dudkin-Ershov IAD + Novozhilov feedback-cost partition +
     two-sided Kraft + Kantorovich rental swaps + `revise_on_new_batch` OOD adaptation)
  3. Direct comparison against Logistic/Ridge (`H0`), `SANSession` (before & after BUG-001..003 fixes!),
     and permuted-label null controls across 4 multi-context real/structured cross-domain tasks:
       - RP1: Real SPARC 153 Galaxies (Dark-Matter-Dominated `g_obs > 2*g_bar`, galaxy-disjoint)
       - RP2: Real UCI Chess KRK (Draw vs. Forced Win, White-King file contexts `a/b/c -> d OOD`)
       - RP3: Real SDSS DR17 Galaxies (High-z `z > 0.16` from raw magnitudes, brightness contexts)
       - RP4: 5x5 Mini-Go Midgame Win (early/mid -> late OOD density contexts)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.cross_domain_pilot.go_task import build_go_tasks
from experiments.gravity_galaxies.run_gravity_galaxies import load_sparc_data
from san.core.types import Prediction
from san.eval.metrics import evaluate_predictor_f45
from san.hasa import (
    KantorovichNovozhilovAbstractor,
    apply_scoped_feature_abstractor,
    fit_scoped_feature_abstractor,
)
from san.session import SANSession, SessionBudget

DATA_PILOT = ROOT / "data" / "cross_domain_pilot"
OUT_DIR = ROOT / "results" / "red_plenty_cross_domain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _oof_lr_logits(X: np.ndarray, y: np.ndarray, *, C: float = 1.0, seed: int = 42) -> np.ndarray:
    y_i = (y > 0.5).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y_i):
        clf = LogisticRegression(C=C, max_iter=400).fit(X[tr], y_i[tr])
        p = np.clip(clf.predict_proba(X[va])[:, 1], 1e-6, 1.0 - 1e-6)
        oof[va] = np.log(p / (1.0 - p))
    return oof


def _fit_lr_logits(X_tr: np.ndarray, y_tr: np.ndarray, X_new: np.ndarray, *, C: float = 1.0) -> np.ndarray:
    clf = LogisticRegression(C=C, max_iter=400).fit(X_tr, (y_tr > 0.5).astype(int))
    p = np.clip(clf.predict_proba(X_new)[:, 1], 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _eval_probs(probs: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    m = evaluate_predictor_f45(lambda _: Prediction(mean=p, probs=p), np.zeros((len(y), 1)), y, task="binary")
    return {
        "auroc": round(float(m["auroc"]), 4),
        "bce_bits": round(float(m["bce_bits"]), 4),
        "brier": round(float(m["brier"]), 4),
        "accuracy": round(float(m["accuracy"]), 4),
    }


def _eval_multicontext_task(
    name: str,
    ctx_train: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ctx_test_id: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ood_ctx_name: str,
    X_ood: np.ndarray,
    y_ood: np.ndarray,
    *,
    prior_levels_builder,  # callable(X_tr, y_tr, X_te) -> (prior_oof_dict, prior_te_dict, level_names)
    feature_names: List[str],
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    X_tr_all = np.vstack([v[0] for v in ctx_train.values()])
    y_tr_all = np.concatenate([v[1] for v in ctx_train.values()])
    X_te_all = np.vstack([v[0] for v in ctx_test_id.values()])
    y_te_all = np.concatenate([v[1] for v in ctx_test_id.values()])

    # Train-only standardization
    mu, sd = X_tr_all.mean(0), np.maximum(X_tr_all.std(0), 1e-8)
    s_fn = lambda X: (X - mu) / sd
    ctx_tr_s = {k: (s_fn(v[0]), v[1]) for k, v in ctx_train.items()}
    ctx_te_s = {k: (s_fn(v[0]), v[1]) for k, v in ctx_test_id.items()}
    X_tr_s, X_te_s, X_ood_s = s_fn(X_tr_all), s_fn(X_te_all), s_fn(X_ood)

    # 1. Baseline H0 Logistic Regression
    h0_id_p = _sigmoid(_fit_lr_logits(X_tr_s, y_tr_all, X_te_s))
    h0_ood_p = _sigmoid(_fit_lr_logits(X_tr_s, y_tr_all, X_ood_s))

    # 2. KantorovichNovozhilovAbstractor (New f08de11 General Reversible Self-Abstractor!)
    kn = KantorovichNovozhilovAbstractor(max_capacity=6, alpha_fwer=0.05, seed=seed)
    kn_rep = kn.fit(ctx_tr_s)
    kn_id_preds, kn_id_ys = [], []
    for k, (Xk, yk) in ctx_te_s.items():
        kn_id_preds.append(kn.predict_proba(k, Xk))
        kn_id_ys.append(yk)
    kn_id_m = _eval_probs(np.concatenate(kn_id_preds), np.concatenate(kn_id_ys))

    # Zero-shot OOD (using existing context) vs. Reversible `revise_on_new_batch` on UNSEEN OOD context_id (BUG-004 fixed!)
    first_ctx = next(iter(ctx_tr_s.keys()))
    kn_ood_zero_m = _eval_probs(kn.predict_proba(first_ctx, X_ood_s), y_ood)
    n_adapt = len(y_ood) // 2
    revised_flag, stale_nll, rev_nll = kn.revise_on_new_batch(ood_ctx_name, X_ood_s[:n_adapt], y_ood[:n_adapt])
    kn_ood_rev_m = _eval_probs(kn.predict_proba(ood_ctx_name, X_ood_s[n_adapt:]), y_ood[n_adapt:])

    # Permuted-label null check for KantorovichNovozhilovAbstractor!
    rng_n = np.random.default_rng(seed + 777)
    ctx_null = {k: (v[0], rng_n.permutation(v[1])) for k, v in ctx_tr_s.items()}
    kn_null = KantorovichNovozhilovAbstractor(max_capacity=6, alpha_fwer=0.05, seed=seed + 1)
    kn_null_rep = kn_null.fit(ctx_null)
    kn_null_selected = sum(len(v) for v in kn_null_rep.per_context_active_features.values())

    # 3. Scoped 'Red Plenty' Feature Abstractor ('no 8.888=9' ceiling stop!)
    #    Build a local 20%-subsampled few-shot model + hierarchical abstraction levels (including 1 deliberately corrupted/bad level!)
    rng_fs = np.random.default_rng(seed + 55)
    idx_fs = rng_fs.choice(len(y_tr_all), size=min(250, len(y_tr_all) // 2), replace=False)
    X_fs, y_fs = X_tr_s[idx_fs], y_tr_all[idx_fs]
    lg_local_oof = _oof_lr_logits(X_fs, y_fs, seed=seed)
    lg_local_id = _fit_lr_logits(X_fs, y_fs, X_te_s)
    lg_local_ood = _fit_lr_logits(X_fs, y_fs, X_ood_s)

    prior_oof, prior_id, prior_ood, lvl_names = prior_levels_builder(X_tr_s, y_tr_all, X_fs, X_te_s, X_ood_s, seed)
    ceiling = fit_scoped_feature_abstractor(
        lg_local_oof, prior_oof, y_fs,
        level_names=lvl_names, alpha_fwer=0.05, min_climb_bits=1.0,
    )
    rp_id_p = _sigmoid(apply_scoped_feature_abstractor(ceiling, lg_local_id, prior_id))
    rp_ood_p = _sigmoid(apply_scoped_feature_abstractor(ceiling, lg_local_ood, prior_ood))
    local_only_id_m = _eval_probs(_sigmoid(lg_local_id), y_te_all)
    local_only_ood_m = _eval_probs(_sigmoid(lg_local_ood), y_ood)

    # 4. Native SANSession directly on binary {0, 1} targets (tests BUG-001 directly!)
    n_va = max(120, len(y_tr_all) // 4)
    san_native: Dict[str, Any] = {}
    try:
        sess = SANSession(
            X_tr_s[:-n_va], y_tr_all[:-n_va], X_tr_s[-n_va:], y_tr_all[-n_va:],
            prior=None,
            strategy={"interaction_order": 2, "enable_hinge_pairs": True, "max_candidates": 48, "max_stall_rounds": 4, "pair_corr_floor": 0.05},
            budget=SessionBudget(max_rounds=12, max_wall_seconds=20.0),
            kraft_alpha=0.05, feature_names=feature_names, seed=seed,
        )
        sess.run()
        p_id = sess.predict(X_te_s)
        p_ood = sess.predict(X_ood_s)
        p_id_v = p_id.probs if p_id.probs is not None else p_id.mean
        p_ood_v = p_ood.probs if p_ood.probs is not None else p_ood.mean
        san_native = {
            "status": "OK",
            "id": _eval_probs(p_id_v, y_te_all),
            "ood": _eval_probs(p_ood_v, y_ood),
            "n_active_rules": len(sess.active_features),
            "rules": [f"{w:+.2f}*{sp.feature_id}" for sp, w in zip(sess.active_features, sess.weights_)][:6],
        }
    except Exception as exc:
        san_native = {"status": "CRASHED", "error": f"{type(exc).__name__}: {exc}"}

    return {
        "task": name,
        "n_train": int(len(y_tr_all)),
        "n_test_id": int(len(y_te_all)),
        "n_test_ood": int(len(y_ood)),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "H0_Logistic": {"id": _eval_probs(h0_id_p, y_te_all), "ood": _eval_probs(h0_ood_p, y_ood)},
        "KantorovichNovozhilov": {
            "id": kn_id_m,
            "ood_zeroshot": kn_ood_zero_m,
            "ood_revised": kn_ood_rev_m,
            "ood_drift_triggered_revision": bool(revised_flag),
            "n_clusters": len(kn_rep.clusters),
            "iad_iters": int(kn_rep.n_iad_iterations),
            "n_splits": int(kn_rep.n_reversible_splits),
            "n_rental_swaps": int(kn_rep.n_rental_swaps),
            "selected_per_ctx": {k: list(v) for k, v in kn_rep.per_context_active_features.items()},
            "null_false_discoveries": int(kn_null_selected),
        },
        "RedPlenty_ScopedAbstractor": {
            "fewshot_local_only_id": local_only_id_m,
            "fewshot_local_only_ood": local_only_ood_m,
            "red_plenty_id": _eval_probs(rp_id_p, y_te_all),
            "red_plenty_ood": _eval_probs(rp_ood_p, y_ood),
            "chosen_level": int(ceiling.selected_level),
            "chosen_level_name": str(ceiling.level_name),
            "hard_stopped_ceiling": bool(ceiling.hard_stopped),
            "alpha_star": round(float(ceiling.mix_result.alpha_star), 3) if ceiling.mix_result is not None else 0.0,
            "gain_bits": round(float(ceiling.gain_bits), 2),
            "kraft_tax_bits": round(float(ceiling.kraft_bits_tax), 2),
        },
        "SANSession_Native_Binary": san_native,
    }


def _generic_prior_levels(X_tr_all, y_tr_all, X_fs, X_te, X_ood, seed):
    """3-level abstraction hierarchy for Red Plenty ceiling stop test:
      Level 1: Sparse top-2 feature linear prior (concrete)
      Level 2: Full-feature linear prior (intermediate general)
      Level 3: Over-abstracted / corrupted noisy prior (should be REJECTED by 'no 8.888=9'!)"""
    rng = np.random.default_rng(seed + 123)
    # Level 1: top-2 correlated features
    corrs = np.abs([np.corrcoef(X_tr_all[:, j], y_tr_all)[0, 1] if np.std(X_tr_all[:, j]) > 1e-8 else 0.0 for j in range(X_tr_all.shape[1])])
    top2 = np.argsort(corrs)[-2:]
    l1_oof = _fit_lr_logits(X_tr_all[:, top2], y_tr_all, X_fs[:, top2])
    l1_id = _fit_lr_logits(X_tr_all[:, top2], y_tr_all, X_te[:, top2])
    l1_ood = _fit_lr_logits(X_tr_all[:, top2], y_tr_all, X_ood[:, top2])

    # Level 2: full linear prior (pooled across contexts)
    l2_oof = _fit_lr_logits(X_tr_all, y_tr_all, X_fs)
    l2_id = _fit_lr_logits(X_tr_all, y_tr_all, X_te)
    l2_ood = _fit_lr_logits(X_tr_all, y_tr_all, X_ood)

    # Level 3: over-abstracted/corrupted prior (like 8.888=9 over-compression!)
    l3_oof = rng.normal(0.0, 2.0, len(X_fs))
    l3_id = rng.normal(0.0, 2.0, len(X_te))
    l3_ood = rng.normal(0.0, 2.0, len(X_ood))

    return (
        {1: l1_oof, 2: l2_oof, 3: l3_oof},
        {1: l1_id, 2: l2_id, 3: l3_id},
        {1: l1_ood, 2: l2_ood, 3: l3_ood},
        {1: "L1_top2_concrete", 2: "L2_pooled_linear", 3: "L3_overabstracted_noise"},
    )


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pre_fix_f08de11")
    args = ap.parse_args()

    t_all = time.perf_counter()
    results = []

    # --- RP1: Real SPARC 153 Galaxies (Dark-Matter-Dominated g_obs > 2*g_bar, galaxy-disjoint!) ---
    df_sp, _ = load_sparc_data()
    fcols_sp = ["log10_gbar", "log10_R_kpc", "log10_SBdisk", "f_gas", "f_bul", "log10_L36", "log10_Reff", "Hubble_T"]
    df_sp["is_dm_dom"] = (df_sp["log10_gobs"] - df_sp["log10_gbar"] > np.log10(2.0)).astype(float)
    gal_sb = df_sp.groupby("galaxy")["SBdisk0"].first()
    q30, q65 = np.quantile(gal_sb.values, [0.30, 0.65])
    rng = np.random.default_rng(2026)

    def _split_gal_ctx(sub_gals):
        arr = np.array(sorted(sub_gals))
        rng.shuffle(arr)
        cut = int(0.70 * len(arr))
        g_tr, g_te = set(arr[:cut]), set(arr[cut:])
        d_tr = df_sp[df_sp["galaxy"].isin(g_tr)]
        d_te = df_sp[df_sp["galaxy"].isin(g_te)]
        return (d_tr[fcols_sp].to_numpy(float), d_tr["is_dm_dom"].to_numpy(float)), (d_te[fcols_sp].to_numpy(float), d_te["is_dm_dom"].to_numpy(float))

    hsb_tr, hsb_te = _split_gal_ctx(gal_sb[gal_sb >= q65].index.tolist())
    mid_tr, mid_te = _split_gal_ctx(gal_sb[(gal_sb >= q30) & (gal_sb < q65)].index.tolist())
    d_lsb = df_sp[df_sp["galaxy"].isin(set(gal_sb[gal_sb < q30].index.tolist()))]
    r1 = _eval_multicontext_task(
        "RP1_SPARC_DM_Dominated",
        {"HSB_spirals": hsb_tr, "Mid_spirals": mid_tr},
        {"HSB_spirals": hsb_te, "Mid_spirals": mid_te},
        "OOD_LSB_dwarfs",
        d_lsb[fcols_sp].to_numpy(float), d_lsb["is_dm_dom"].to_numpy(float),
        prior_levels_builder=_generic_prior_levels, feature_names=fcols_sp, seed=42,
    )
    results.append(r1)

    # --- RP2: Real UCI Chess KRK (Draw vs. Forced Win across White-King files a,b,c -> d OOD) ---
    fmap = {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0, "e": 5.0, "f": 6.0, "g": 7.0, "h": 8.0}
    df_k = pd.read_csv(DATA_PILOT / "uci_krkopt.data", header=None, names=["wk_f", "wk_r", "wr_f", "wr_r", "bk_f", "bk_r", "depth"])
    for c in ("wk_f", "wr_f", "bk_f"):
        df_k[c] = df_k[c].map(fmap)
    df_k["is_draw"] = (df_k["depth"] == "draw").astype(float)
    fcols_k = ["wk_f", "wk_r", "wr_f", "wr_r", "bk_f", "bk_r"]
    ctx_k_tr, ctx_k_te = {}, {}
    for fi, cname in ((1.0, "file_a"), (2.0, "file_b"), (3.0, "file_c")):
        sub = df_k[df_k["wk_f"] == fi].sample(n=min(1200, int((df_k["wk_f"] == fi).sum())), random_state=42)
        Xsub, ysub = sub[fcols_k].to_numpy(float), sub["is_draw"].to_numpy(float)
        cut = int(0.70 * len(ysub))
        ctx_k_tr[cname] = (Xsub[:cut], ysub[:cut])
        ctx_k_te[cname] = (Xsub[cut:], ysub[cut:])
    sub_d = df_k[df_k["wk_f"] == 4.0].sample(n=1000, random_state=42)
    r2 = _eval_multicontext_task(
        "RP2_UCI_Chess_KRK_Draw",
        ctx_k_tr, ctx_k_te, "OOD_file_d",
        sub_d[fcols_k].to_numpy(float), sub_d["is_draw"].to_numpy(float),
        prior_levels_builder=_generic_prior_levels, feature_names=fcols_k, seed=42,
    )
    results.append(r2)

    # --- RP3: Real SDSS DR17 High-Redshift (z > 0.16) across brightness contexts ---
    df_s = pd.read_csv(DATA_PILOT / "sdss_dr17_specphoto.csv", comment="#")
    fcols_s = ["u", "g", "r", "i", "z_mag", "psfMag_r", "petroR50_r", "extinction_r"]
    df_s = df_s.dropna(subset=fcols_s + ["redshift"]).copy()
    df_s["hi_z"] = (df_s["redshift"] > 0.16).astype(float)
    r_q1, r_q2 = np.quantile(df_s["r"].values, [0.40, 0.80])
    ctx_s_tr, ctx_s_te = {}, {}
    for mask, cname in ((df_s["r"] < r_q1, "bright_r"), ((df_s["r"] >= r_q1) & (df_s["r"] < r_q2), "mid_r")):
        sub = df_s[mask].sample(frac=1.0, random_state=42)
        Xs, ys = sub[fcols_s].to_numpy(float), sub["hi_z"].to_numpy(float)
        cut = int(0.70 * len(ys))
        ctx_s_tr[cname] = (Xs[:cut], ys[:cut])
        ctx_s_te[cname] = (Xs[cut:], ys[cut:])
    sub_faint = df_s[df_s["r"] >= r_q2].sample(frac=1.0, random_state=42)
    r3 = _eval_multicontext_task(
        "RP3_SDSS_HighZ_Galaxies",
        ctx_s_tr, ctx_s_te, "OOD_faint_r",
        sub_faint[fcols_s].to_numpy(float), sub_faint["hi_z"].to_numpy(float),
        prior_levels_builder=_generic_prior_levels, feature_names=fcols_s, seed=42,
    )
    results.append(r3)

    # --- RP4: 5x5 Mini-Go Midgame Win across stone-density contexts ---
    go_win = build_go_tasks(seed=2026)[1]
    X_g = np.vstack([go_win.X_train, go_win.X_val])
    y_g = np.concatenate([go_win.y_train, go_win.y_val])
    stones = np.sum(X_g != 0, axis=1)
    med_st = np.median(stones)
    ctx_g_tr, ctx_g_te = {}, {}
    for m, cname in ((stones <= med_st, "early_sparse"), (stones > med_st, "mid_dense")):
        Xm, ym = X_g[m], y_g[m]
        cut = int(0.70 * len(ym))
        ctx_g_tr[cname] = (Xm[:cut], ym[:cut])
        ctx_g_te[cname] = (Xm[cut:], ym[cut:])
    r4 = _eval_multicontext_task(
        "RP4_Go5x5_Midgame_Win",
        ctx_g_tr, ctx_g_te, "OOD_late_dense",
        go_win.X_test_ood, go_win.y_test_ood,
        prior_levels_builder=_generic_prior_levels, feature_names=go_win.feature_names, seed=42,
    )
    results.append(r4)

    for r in results:
        kn = r["KantorovichNovozhilov"]
        rp = r["RedPlenty_ScopedAbstractor"]
        sn = r["SANSession_Native_Binary"]
        sn_str = f"OK(AUC={sn['id']['auroc']:.3f}, OOD={sn['ood']['auroc']:.3f}, {sn['n_active_rules']}r)" if sn["status"] == "OK" else f"CRASH({sn['error'][:45]}...)"
        print(
            f"[{r['task']}]\n"
            f"  H0={r['H0_Logistic']['id']['auroc']:.3f} (OOD {r['H0_Logistic']['ood']['auroc']:.3f}) | "
            f"KN={kn['id']['auroc']:.3f} (OOD zero={kn['ood_zeroshot']['auroc']:.3f} -> rev={kn['ood_revised']['auroc']:.3f}, clusters={kn['n_clusters']}, NullFD={kn['null_false_discoveries']})\n"
            f"  RedPlenty(few-shot): local={rp['fewshot_local_only_id']['auroc']:.3f} -> RP={rp['red_plenty_id']['auroc']:.3f} "
            f"(OOD {rp['fewshot_local_only_ood']['auroc']:.3f}->{rp['red_plenty_ood']['auroc']:.3f}, lvl={rp['chosen_level_name']}, alpha*={rp['alpha_star']}, stop={rp['hard_stopped_ceiling']}, gain={rp['gain_bits']}b)\n"
            f"  SANSession native {{0,1}}: {sn_str}",
            flush=True,
        )

    out_path = OUT_DIR / f"red_plenty_kn_{args.tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "wall_seconds": round(time.perf_counter() - t_all, 2), "tasks": results}, f, indent=2)
    print(f"\nSaved {out_path} in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
