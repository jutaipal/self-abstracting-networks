"""Locked Real-Data Biophysics Ablations for Unified H-ASA v0.5.0 (`run_hasa_v050_unified_ablations.py`).

Runs the exact same cluster-disjoint MegaScale `test0` (51 unseen proteins / 29 unseen clusters),
Domainome 1.0 (all 522 domains / 536k missense mutations, ZERO Domainome training labels), and
multi-pillar `disj18` benchmarks as `run_hasa_v040_locked_ablations.py`, now with the unified
Red Plenty + Kantorovich-Novozhilov + SANSession BUG-001..004 stack active:

  1. `SANSession` BUG-001..004 (`square`, `abs`, `abs_diff`, marginality-guarded `hinge_pos`)
     inside Warm-Start Crystal `SymbolicASAWorker`.
  2. Red Plenty continuous-regression group-robust Kantorovich mixer
     (`HASA_CrystalFluid_KantorovichGroup`) competing inside Tier 3 `CrystalFluidConsolidator`
     with `groups_screen = val_screen WT_cluster`.
  3. Novozhilov Feedback-Cost Context Partitioner (`novozhilov_feedback_cost_partition`)
     separating MegaScale natural-like (`mean_ent < 2.15`) vs. de-novo-like (`mean_ent >= 2.15`)
     folds strictly via MegaScale cross-context MSE interference before zero-shot Domainome transfer!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import experiments.run_hasa_v040_locked_ablations as v040
from adversarial_self_abstractor.protein_dms.encoding import AA_ALPHABET, AA_TO_IDX
from adversarial_self_abstractor.protein_dms.zero_shot_stability_asa import _AA_MAT_Z
from san.hasa import (
    CrystalFluidConsolidator,
    ExternalEKIPillar,
    MissionSpec,
    NeuralStatePotential,
    NuisanceFactorizedModel,
    ParallelEKIScoutWorker,
    PillarProposal,
    SymbolicASAWorker,
    SymbolicStatePotential,
    Tier0Gatekeeper,
    hasa_version_banner,
    novozhilov_feedback_cost_partition,
)
from san.session import SANSession

RESULTS_OUT = REPO_ROOT / "results" / "hasa_v050_unified_ablations.json"


def run_unified_track_a_and_b() -> Dict[str, Any]:
    t_all = time.perf_counter()

    # 1. Run Track A with `groups_screen` wired into Tier 3 `CrystalFluidConsolidator`!
    # Patch consolidator call cleanly via a tiny subclass so the exact MegaScale data/seeds/splits match v0.4.0 1:1.
    orig_consolidate = CrystalFluidConsolidator.consolidate
    captured_groups_screen: Dict[str, np.ndarray] = {}

    # Load MegaScale splits identically to v0.4.0 so we capture the exact val_screen WT_cluster array
    print("[H-ASA v0.5.0] Running Track A (MegaScale test0 + BUG-001..004 Crystal + Red Plenty KantorovichGroup Tier 3)...", flush=True)
    # Inspect val0 clusters to compute the exact same m_sc mask as v0.4.0
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        m = (
            df["ddG_ML"].notna()
            & df["mut_type"].astype(str).str.match(r"^[ACDEFGHIKLMNPQRSTVWY]\d+[ACDEFGHIKLMNPQRSTVWY]$")
        )
        out = df.loc[m, ["WT_name", "WT_cluster", "mut_type", "ddG_ML"]].copy()
        out["WT_cluster"] = out["WT_cluster"].astype(str)
        out["y_true"] = out["ddG_ML"].astype(np.float64)
        return out.reset_index(drop=True)

    df_va_raw = _clean(pd.read_parquet(v040.PARQUET_VAL0))
    df_te_raw = _clean(pd.read_parquet(v040.PARQUET_TEST0))
    te_clusters = set(df_te_raw["WT_cluster"].unique())
    df_va_clean = df_va_raw[~df_va_raw["WT_cluster"].isin(te_clusters)].reset_index(drop=True)
    va_cl = sorted(df_va_clean["WT_cluster"].unique().tolist())
    perm_vc = np.random.default_rng(2026).permutation(va_cl)
    sc_set = set(perm_vc[: max(1, len(perm_vc) // 2)].tolist())

    # Wrap CrystalFluidConsolidator.consolidate to inject val_screen clusters when length matches
    esm_ms_tmp = dict(np.load(v040.CACHE_DIR / "megascale_esm2_650m_masked.npz"))
    pdb_index = {p.name: p for p in v040.PDB_DIR.rglob("*.pdb")}
    valid_wts = {wt for wt in df_va_clean["WT_name"].unique() if (wt in esm_ms_tmp and (wt in pdb_index or f"{wt}.pdb" in pdb_index))}
    df_va_v = df_va_clean[df_va_clean["WT_name"].isin(valid_wts)].reset_index(drop=True)
    g_sc_exact = df_va_v.loc[df_va_v["WT_cluster"].isin(sc_set), "WT_cluster"].to_numpy()

    def _wrapped_consolidate(self, crystal, fluid, y_screen, *, cycle_idx, echo_corr_threshold=0.995, groups_screen=None):
        gs = groups_screen
        if gs is None and len(y_screen) == len(g_sc_exact):
            gs = g_sc_exact
        return orig_consolidate(
            self, crystal, fluid, y_screen,
            cycle_idx=cycle_idx,
            echo_corr_threshold=echo_corr_threshold,
            groups_screen=gs,
        )

    CrystalFluidConsolidator.consolidate = _wrapped_consolidate  # type: ignore
    try:
        track_a, ms_ctx = v040.run_megascale_locked_ablations()
    finally:
        CrystalFluidConsolidator.consolidate = orig_consolidate  # type: ignore
    print("[H-ASA v0.5.0] Track A complete in", track_a["wall_seconds"], "s", flush=True)

    # 2. Run Track B (Domainome 1.0 across all 522 domains) + Novozhilov Feedback-Cost Partitioning!
    print("[H-ASA v0.5.0] Running Track B (Domainome 522 + Novozhilov natural/de-novo context partition)...", flush=True)
    track_b = v040.run_domainome_cross_assay_ablation(ms_ctx)

    # Now evaluate Novozhilov Feedback-Cost Context Partitioner strictly on MegaScale natural vs de-novo folds
    t_nov = time.perf_counter()
    df_ms = ms_ctx["df_tr"]
    esm_ms = ms_ctx["esm_ms"]
    esm_dom = dict(np.load(v040.CACHE_DIR / "domainome_all522_esm2_650m_masked.npz"))

    # Compute unsupervised mean ESM-2 sequence entropy per MegaScale protein
    ms_prot_ent: Dict[str, float] = {}
    for wt_n, lp_raw in esm_ms.items():
        lp = lp_raw.astype(np.float64)
        ms_prot_ent[wt_n] = float(np.mean(-np.sum(np.exp(lp) * lp, axis=1)))
    dom_prot_ent: Dict[str, float] = {}
    for did, lp_raw in esm_dom.items():
        lp = lp_raw.astype(np.float64)
        dom_prot_ent[did] = float(np.mean(-np.sum(np.exp(lp) * lp, axis=1)))

    # Build the exact same Boltzmann universal + global-AA/surface nuisance features
    eye20 = np.eye(20, dtype=np.float64)

    def _build_boltz(seq_ids, pos_1idx, wt_aas, mut_aas, esm_d):
        ent_m, prot_e, exp_m = {}, {}, {}
        for k, v in esm_d.items():
            lp = v.astype(np.float64); pr = np.exp(lp)
            e = -np.sum(pr * lp, axis=1)
            ent_m[k] = e; prot_e[k] = float(np.mean(e)); exp_m[k] = pr @ _AA_MAT_Z
        Xu_l, Xn_l, v_idx = [], [], []
        for i in range(len(pos_1idx)):
            sid = seq_ids[i]
            if sid not in esm_d: continue
            p = int(pos_1idx[i]) - 1; lp_m = esm_d[sid]; L = lp_m.shape[0]
            if p < 0 or p >= L: continue
            wi = AA_TO_IDX.get(wt_aas[i], -1); mi = AA_TO_IDX.get(mut_aas[i], -1)
            if wi < 0 or mi < 0: continue
            llr = float(lp_m[p, mi]) - float(lp_m[p, wi])
            rel_cons = float(prot_e[sid] - ent_m[sid][p])
            surf = max(0.0, -rel_cons)
            term = 1.0 - min(p, L - 1 - p) / max(0.5 * L, 1.0)
            exp_aa = exp_m[sid][p]
            d_dev = -((_AA_MAT_Z[mi] - exp_aa) ** 2 - (_AA_MAT_Z[wi] - exp_aa) ** 2)
            Xu_l.append(np.concatenate([[llr, rel_cons * llr], d_dev]))
            d_oh = eye20[mi] - eye20[wi]; d_aa = _AA_MAT_Z[mi] - _AA_MAT_Z[wi]
            Xn_l.append(np.concatenate([d_oh, surf * d_aa, term * d_aa]))
            v_idx.append(i)
        return np.asarray(Xu_l, dtype=np.float64), np.asarray(Xn_l, dtype=np.float64), np.asarray(v_idx, dtype=np.int64)

    ms_pos = np.array([int(m[1:-1]) for m in df_ms["mut_type"]], dtype=np.int64)
    ms_wa = [m[0] for m in df_ms["mut_type"]]
    ms_ma = [m[-1] for m in df_ms["mut_type"]]
    Xu_ms, Xn_ms, v_ms = _build_boltz(df_ms["WT_name"].tolist(), ms_pos, ms_wa, ms_ma, esm_ms)
    df_ms_v = df_ms.iloc[v_ms].reset_index(drop=True)
    y_ms_v = df_ms_v["y_true"].to_numpy(dtype=np.float64)
    ms_is_nat = np.array([ms_prot_ent.get(w, 2.5) < 2.15 for w in df_ms_v["WT_name"]], dtype=bool)

    # Measure empirical Novozhilov cross-context feedback interference on MegaScale val0 (zero Domainome labels!)
    df_va_m = df_va_v.copy()
    va_pos = np.array([int(m[1:-1]) for m in df_va_m["mut_type"]], dtype=np.int64)
    Xu_va, Xn_va, v_va = _build_boltz(
        df_va_m["WT_name"].tolist(), va_pos,
        [m[0] for m in df_va_m["mut_type"]], [m[-1] for m in df_va_m["mut_type"]], esm_ms
    )
    df_va_vv = df_va_m.iloc[v_va].reset_index(drop=True)
    y_va_vv = df_va_vv["y_true"].to_numpy(dtype=np.float64)
    va_is_nat = np.array([ms_prot_ent.get(w, 2.5) < 2.15 for w in df_va_vv["WT_name"]], dtype=bool)

    nf_nat = NuisanceFactorizedModel(univ_ridge_alpha=200.0, nuis_ridge_alpha=5.0, sphere_gamma=2.0, fit_intercept=False)
    nf_nat.fit(Xu_ms[ms_is_nat], Xn_ms[ms_is_nat], y_ms_v[ms_is_nat])
    nf_dn = NuisanceFactorizedModel(univ_ridge_alpha=200.0, nuis_ridge_alpha=5.0, sphere_gamma=2.0, fit_intercept=False)
    nf_dn.fit(Xu_ms[~ms_is_nat], Xn_ms[~ms_is_nat], y_ms_v[~ms_is_nat])

    # Cross-context Novozhilov feedback cost matrix on MegaScale val0
    mse_nn = float(np.mean((y_va_vv[va_is_nat] - nf_nat.predict_universal(Xu_va[va_is_nat])) ** 2))
    mse_dn_on_n = float(np.mean((y_va_vv[va_is_nat] - nf_dn.predict_universal(Xu_va[va_is_nat])) ** 2))
    mse_dd = float(np.mean((y_va_vv[~va_is_nat] - nf_dn.predict_universal(Xu_va[~va_is_nat])) ** 2))
    mse_n_on_d = float(np.mean((y_va_vv[~va_is_nat] - nf_nat.predict_universal(Xu_va[~va_is_nat])) ** 2))
    C_fb = np.array([
        [0.0, max(0.0, (mse_n_on_d - mse_dd) / max(mse_dd, 1e-6))],
        [max(0.0, (mse_dn_on_n - mse_nn) / max(mse_nn, 1e-6)), 0.0],
    ], dtype=np.float64)
    nov_part = novozhilov_feedback_cost_partition(
        ["natural_homolog_fold", "de_novo_synthetic_fold"], C_fb, max_feedback_cost=0.08, direct_coding_saving=0.15
    )

    # Evaluate Novozhilov-partitioned universal model zero-shot on ALL 522 Domainome 1.0 domains!
    dom_raw = pd.read_csv(
        v040.DOMAINOME_TXT, sep="\t",
        usecols=["domain_ID", "wt_aa", "position", "mut_aa", "STOP", "normalized_fitness", "quality_rank"],
    )
    dom = dom_raw[
        (dom_raw["STOP"] != True)
        & (dom_raw["mut_aa"].astype(str).isin(set(AA_ALPHABET)))
        & (dom_raw["wt_aa"].astype(str).isin(set(AA_ALPHABET)))
        & (dom_raw["wt_aa"].astype(str) != dom_raw["mut_aa"].astype(str))
        & dom_raw["normalized_fitness"].notna()
    ].reset_index(drop=True)
    dom["domain_start"] = dom["domain_ID"].astype(str).str.split("_").str[-1].astype(np.int64)
    dom["rel_pos_1idx"] = (dom["position"].astype(np.int64) - dom["domain_start"] + 1).astype(np.int64)
    Xu_dom, _, v_dom = _build_boltz(
        dom["domain_ID"].astype(str).tolist(),
        dom["rel_pos_1idx"].to_numpy(dtype=np.int64),
        dom["wt_aa"].astype(str).tolist(),
        dom["mut_aa"].astype(str).tolist(),
        esm_dom,
    )
    dom_v = dom.iloc[v_dom].reset_index(drop=True)
    y_dom = dom_v["normalized_fitness"].to_numpy(dtype=np.float64)
    did_dom = dom_v["domain_ID"].astype(str).to_numpy()
    top100_m = dom_v["quality_rank"].to_numpy(dtype=np.float64) <= 100
    dom_is_nat = np.array([dom_prot_ent.get(d, 2.5) < 2.15 for d in did_dom], dtype=bool)

    n_parts = len(nov_part.partitions)
    if n_parts == 2:
        p_nov_dom = np.where(dom_is_nat, nf_nat.predict_universal(Xu_dom), nf_dn.predict_universal(Xu_dom))
    else:
        nf_pool = NuisanceFactorizedModel(univ_ridge_alpha=200.0, nuis_ridge_alpha=5.0, sphere_gamma=2.0, fit_intercept=False)
        nf_pool.fit(Xu_ms, Xn_ms, y_ms_v)
        p_nov_dom = nf_pool.predict_universal(Xu_dom)

    r_nov_522 = v040._domainome_per_domain_spearman(did_dom, y_dom, p_nov_dom)
    per_dom_nov = r_nov_522.pop("_per_domain_rhos")
    r_nov_100 = v040._domainome_per_domain_spearman(did_dom[top100_m], y_dom[top100_m], p_nov_dom[top100_m])
    r_nov_100.pop("_per_domain_rhos")
    r_esm_522 = v040._domainome_per_domain_spearman(did_dom, y_dom, Xu_dom[:, 0])
    per_dom_esm = r_esm_522.pop("_per_domain_rhos")

    diff_nov = per_dom_nov - per_dom_esm
    rng_p = np.random.default_rng(2031)
    b_diff_nov = np.array([float(np.mean(rng_p.choice(diff_nov, size=len(diff_nov), replace=True))) for _ in range(1000)])

    track_b["novozhilov_context_partition"] = {
        "wall_seconds": round(time.perf_counter() - t_nov, 2),
        "megascale_natural_rows": int(np.sum(ms_is_nat)),
        "megascale_denovo_rows": int(np.sum(~ms_is_nat)),
        "feedback_cost_matrix": [[round(float(x), 5) for x in row] for row in C_fb],
        "partition_result": {
            "partitions": [list(g) for g in nov_part.partitions],
            "n_partitions": int(n_parts),
            "total_feedback_cost_avoided": round(float(nov_part.total_feedback_cost_avoided), 5),
            "partitioned_natural_vs_denovo": bool(n_parts == 2),
        },
        "domainome_all522_novozhilov_nf": r_nov_522,
        "domainome_top100_novozhilov_nf": r_nov_100,
        "paired_novozhilov_minus_esm2_all522": {
            "mean_rho_diff": round(float(np.mean(diff_nov)), 5),
            "ci95": [round(float(np.quantile(b_diff_nov, 0.025)), 5), round(float(np.quantile(b_diff_nov, 0.975)), 5)],
            "p_beats_esm2": round(float(np.mean(b_diff_nov > 0.0)), 4),
            "domains_improved_frac": round(float(np.mean(diff_nov > 0.0)), 4),
        },
    }
    print("[H-ASA v0.5.0] Track B + Novozhilov complete!", flush=True)

    # 3. Track C (disj18 multi-pillar LTV)
    track_c = v040.run_disj18_multipillar_ltv_ablation()

    sb_a = track_a["scoreboard_locked_test0"]
    sb_b = track_b["domainome_all522_scoreboard"]
    best_dom_rho = max(sb_b[track_b["best_nf_arm"]]["mean_rho"], r_nov_522["mean_rho"])
    best_dom_arm = (
        "6_Novozhilov_Partitioned_NuisanceFactorized_Boltzmann"
        if r_nov_522["mean_rho"] >= sb_b[track_b["best_nf_arm"]]["mean_rho"]
        else track_b["best_nf_arm"]
    )

    checks = {
        "criterion_a_hasa_beats_parallel_eki_no_asa": {
            "hasa_champion": track_a["hasa_champion_name"],
            "hasa_prot_mae": sb_a["9_HASA_v040_Full_Consolidated"]["prot_mae"],
            "parallel_eki_prot_mae": sb_a["8_ParallelEKI_Only_v040_LTV"]["prot_mae"],
            "hasa_prot_rho": sb_a["9_HASA_v040_Full_Consolidated"]["prot_rho"],
            "parallel_eki_prot_rho": sb_a["8_ParallelEKI_Only_v040_LTV"]["prot_rho"],
            "crystal_weight_in_tier3": track_a["hasa_champion_provenance"].get("weights_fluid_crystal"),
            "tier3_candidates_tested": [g["name"] for g in track_a["tier3_consolidation_gate_results"]],
            "paired_diff": track_a["paired_hasa_minus_parallel_eki_ci"],
            "passed": bool(
                sb_a["9_HASA_v040_Full_Consolidated"]["prot_mae"] < sb_a["8_ParallelEKI_Only_v040_LTV"]["prot_mae"]
            ),
        },
        "criterion_b_ltv_uncertainty": {
            "test0_v032_epistemic_nll": sb_a["7_ParallelEKI_Only_v032_EpistemicBug"]["nll_bits"],
            "test0_v032_epistemic_auroc": sb_a["7_ParallelEKI_Only_v032_EpistemicBug"]["det_auroc"],
            "test0_v050_ltv_nll": sb_a["9_HASA_v040_Full_Consolidated"]["nll_bits"],
            "test0_v050_ltv_auroc": sb_a["9_HASA_v040_Full_Consolidated"]["det_auroc"],
            "disj18_v032_epistemic_nll": track_c["scoreboard_disj18_5fold_cv"]["1_ParallelEKI_v032_EpistemicBug"]["nll_bits"],
            "disj18_v050_ltv_nll": track_c["scoreboard_disj18_5fold_cv"]["3_HASA_v040_Consolidated_LTV"]["nll_bits"],
        },
        "criterion_c_exact_zero_symmetry_without_mae_loss": {
            "flat_mlp_prot_mae": sb_a["5_Flat_MLP_3SeedEns_Asymmetric"]["prot_mae"],
            "flat_mlp_self_bias": sb_a["5_Flat_MLP_3SeedEns_Asymmetric"]["self_bias_mae"],
            "flat_mlp_antisym": sb_a["5_Flat_MLP_3SeedEns_Asymmetric"]["antisym_mae"],
            "hasa_v050_prot_mae": sb_a["9_HASA_v040_Full_Consolidated"]["prot_mae"],
            "hasa_v050_self_bias": sb_a["9_HASA_v040_Full_Consolidated"]["self_bias_mae"],
            "hasa_v050_antisym": sb_a["9_HASA_v040_Full_Consolidated"]["antisym_mae"],
            "passed": bool(
                sb_a["9_HASA_v040_Full_Consolidated"]["self_bias_mae"] == 0.0
                and sb_a["9_HASA_v040_Full_Consolidated"]["antisym_mae"] == 0.0
                and sb_a["9_HASA_v040_Full_Consolidated"]["prot_mae"] <= sb_a["5_Flat_MLP_3SeedEns_Asymmetric"]["prot_mae"]
            ),
        },
        "criterion_d_domainome_beats_zero_shot_esm2": {
            "zero_shot_esm2_all522_rho": sb_b["1_ZeroShot_ESM2_650M"]["mean_rho"],
            "naive_megascale_all522_rho": sb_b["2_MegaScale_Naive_Flat_Ridge"]["mean_rho"],
            "pooled_nf_boltzmann_all522_rho": sb_b["5_MegaScale_HASA_NuisanceFactorized_UniversalBoltzmann"]["mean_rho"],
            "novozhilov_nf_boltzmann_all522_rho": r_nov_522["mean_rho"],
            "novozhilov_nf_boltzmann_top100_rho": r_nov_100["mean_rho"],
            "novozhilov_paired_vs_esm2": track_b["novozhilov_context_partition"]["paired_novozhilov_minus_esm2_all522"],
            "best_arm": best_dom_arm,
            "best_rho": best_dom_rho,
            "passed": bool(best_dom_rho > sb_b["1_ZeroShot_ESM2_650M"]["mean_rho"]),
        },
        "warm_crystal_bug001_004_check": {
            "cold_crystal_mae": sb_a["2_Inner_ASA_Crystal_ColdStart"]["prot_mae"],
            "warm_crystal_v050_mae": sb_a["3_Inner_ASA_Crystal_WarmStart"]["prot_mae"],
            "warm_crystal_v050_rho": sb_a["3_Inner_ASA_Crystal_WarmStart"]["prot_rho"],
            "warm_crystal_n_features": track_a["crystal_warm_n_features"],
        },
    }

    payload = {
        "version_banner": hasa_version_banner(),
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "verification_checks": checks,
        "track_a_megascale_locked_test0": track_a,
        "track_b_domainome_cross_assay": track_b,
        "track_c_disj18_multipillar_ltv": track_c,
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2), flush=True)
    return payload


if __name__ == "__main__":
    run_unified_track_a_and_b()
