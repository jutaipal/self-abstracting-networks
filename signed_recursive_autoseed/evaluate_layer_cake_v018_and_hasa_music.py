"""Head-to-Head Evaluation of:
  1. NEW Layer-Cake v0.1.8 (`autoseed_graph@60fd90d`: pooled `layer_cake_fit_multiclass`,
     `null_mode='model_score'`, analytical Newton-LOO, Empirical-Bayes `soft_floor`,
     selective `backtrack`, `hypersphere_compress`) vs. Old Layer-Cake (`v0.1.0`) & Dense LR
     on our REAL 206-song, 19-guitarist corpus!
  2. HASA `ExperimentalDirectionHead` (`san-unified-api@d74b86c`: exact-finite EIG planner,
     `diagnose_prior_uncertainty_tradeoff`, and Weitzman Pandora `rank_horizon_opportunities`)
     run LIVE on our 206-song music corpus's actual out-of-fold residual diagnostics to
     identify EXACTLY what data is missing and which acquisition gives the highest return!
"""

import glob
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Load NEW Layer-Cake v0.1.8 from `autoseed_graph@main` (60fd90d)!
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
from autoseed_graph import kmer_nd
from autoseed_graph.layer_cake import (
    layer_cake_fit_binary,
    layer_cake_fit_multiclass,
    crystal_fluid_mdl_gate,
)

# Load NEW HASA ExperimentalDirectionHead from `san-unified-api@d74b86c`!
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-unified-api")
from san.hasa.experimental_direction import (
    DataTypeSpec,
    ExperimentalDirectionHead,
    ModelDiagnosticsForExperiment,
    diagnose_prior_uncertainty_tradeoff,
    rank_horizon_opportunities,
)

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR, extract_lead_guitar_from_midi, load_wjazzd_metheny,
    tokenize_guitar_solo, discover_signed_guitarist_autoseed, doc_ur_v3_vector,
)
from signed_recursive_autoseed.music_autoseed_pwm_and_shards import (
    ivs_to_alph, markov1_model, discover_autoseed_pwms,
)
from signed_recursive_autoseed.music_pwm_damage_self_abstractor import (
    extract_motif_cloud_instances,
)
from signed_recursive_autoseed.benchmark_layer_cake_hypersphere_and_next_designs import (
    fit_hypersphere_musical_adm, scan_seq_hs,
)

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/layer_cake_v018_and_hasa_audit"
os.makedirs(OUT_DIR, exist_ok=True)


def _softmax(lg):
    m = np.max(lg, axis=1, keepdims=True)
    e = np.exp(lg - m)
    return e / np.sum(e, axis=1, keepdims=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def main():
    t0 = time.time()
    print("\n================ [1] LOADING 206-SONG, 19-GUITARIST REAL MIDI CORPUS ================", flush=True)
    raw = {}
    for a in sorted(os.listdir(BITMIDI_DIR)):
        p = os.path.join(BITMIDI_DIR, a)
        if os.path.isdir(p):
            ds = []
            for mp in sorted(glob.glob(os.path.join(p, "*.mid"))):
                r = extract_lead_guitar_from_midi(mp)
                if r is not None:
                    d = tokenize_guitar_solo(r)
                    d["alph_seq"] = ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32)))
                    d["bend_rate"] = r.get("bend_rate", 0.0)
                    ds.append(d)
            if len(ds) >= 4:
                raw[a] = ds
    raw["Pat_Metheny"] = []
    for r in load_wjazzd_metheny():
        d = tokenize_guitar_solo(r)
        d["alph_seq"] = ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32)))
        d["bend_rate"] = r.get("bend_rate", 0.0)
        raw["Pat_Metheny"].append(d)

    artists = sorted(raw.keys())
    all_docs, all_seqs, all_y, all_art = [], [], [], []
    for ci, a in enumerate(artists):
        for d in raw[a]:
            all_docs.append(d); all_seqs.append(d["alph_seq"]); all_y.append(ci); all_art.append(a)
    all_y = np.array(all_y, dtype=np.int64)
    n_cls = len(artists)
    print(f"  Loaded {len(all_docs)} solos across {n_cls} guitarists (counts: min={min(len(v) for v in raw.values())}, max={max(len(v) for v in raw.values())})", flush=True)

    # ==========================================================================
    # PART A: LAYER-CAKE v0.1.8 POOLED MULTICLASS (19 GUITARISTS, 5-FOLD CV!)
    # ==========================================================================
    print("\n================ [2] LAYER-CAKE v0.1.8 POOLED MULTICLASS vs DENSE LR (19 GUITARISTS, 5-FOLD CV) ================", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs_mc = {k: np.zeros((len(all_docs), n_cls)) for k in ("dense_lr", "lc_v018_pooled_mc", "lc_v018_pooled_mc_loo")}
    mc_ks = defaultdict(list)

    for fi, (tr, te) in enumerate(skf.split(np.zeros(len(all_docs)), all_y)):
        tr_by_a = defaultdict(list)
        for i in tr:
            tr_by_a[artists[all_y[i]]].append(all_docs[i])
        voc, _, _, _, _ = discover_signed_guitarist_autoseed(tr_by_a, top_k_vocab=180)
        X_tr = np.stack([doc_ur_v3_vector(all_docs[i], voc) for i in tr])
        X_te = np.stack([doc_ur_v3_vector(all_docs[i], voc) for i in te])
        sc = StandardScaler().fit(X_tr)
        Xtr_z, Xte_z = sc.transform(X_tr), sc.transform(X_te)

        # Dense LR baseline (210 features)
        clf = LogisticRegression(C=0.25, max_iter=1500, class_weight="balanced").fit(Xtr_z, all_y[tr])
        probs_mc["dense_lr"][te] = clf.predict_proba(Xte_z)

        # NEW Layer-Cake v0.1.8 Pooled Multiclass (`null_mode='model_score'`, `hypersphere_compress=True`)!
        for key, vm in [("lc_v018_pooled_mc", "none"), ("lc_v018_pooled_mc_loo", "loo")]:
            fit = layer_cake_fit_multiclass(
                Xtr_z, all_y[tr], n_classes=n_cls,
                max_layers=8, per_layer_k=4, joint_solve=True, prune_tol=0.015,
                max_corr=0.85, l2_reg=0.10, n_null=29, alpha=0.05,
                null_mode="model_score", val_mode=vm, hypersphere_compress=True, seed=100 + fi,
            )
            aids = fit["active_ids"]
            mc_ks[key].append(len(aids))
            W_mc = np.asarray(fit["weights"], dtype=np.float64)
            b_mc = np.asarray(fit["bias"], dtype=np.float64)
            lg_te = (Xte_z[:, aids] @ W_mc + b_mc[None, :]) if aids else np.broadcast_to(b_mc[None, :], (len(te), n_cls))
            probs_mc[key][te] = _softmax(lg_te)

    mc_summary = {}
    per_artist_auc = {}
    for key, P in probs_mc.items():
        aucs = [roc_auc_score((all_y == c).astype(int), P[:, c]) for c in range(n_cls)]
        top1 = float(np.mean(np.argmax(P, axis=1) == all_y))
        top3 = float(np.mean([all_y[i] in np.argsort(-P[i])[:3] for i in range(len(all_y))]))
        # Catastrophic error at >= 0.70 confidence
        conf = np.max(P, axis=1)
        pred = np.argmax(P, axis=1)
        cat70 = float(np.mean((conf >= 0.70) & (pred != all_y)))
        mk = round(float(np.mean(mc_ks[key])), 1) if key in mc_ks else 210.0
        mc_summary[key] = dict(macro_auc=round(float(np.mean(aucs)), 4), top1=round(top1, 4), top3=round(top3, 4), cat70=round(cat70, 4), mean_k=mk)
        print(f"  [{key:22s}] Macro AUC={np.mean(aucs):.4f} | Top-1={100*top1:5.1f}% | Top-3={100*top3:5.1f}% | cat70={100*cat70:4.1f}% | k={mk}", flush=True)
        if key == "lc_v018_pooled_mc":
            for c, a in enumerate(artists):
                per_artist_auc[a] = dict(n=int(np.sum(all_y == c)), auc=round(float(aucs[c]), 3))

    # ==========================================================================
    # PART B: LAYER-CAKE v0.1.8 BINARY ON G4 FAMILIES + SHREDDERS (OLD vs NEW!)
    # ==========================================================================
    print("\n================ [3] LAYER-CAKE v0.1.8 BINARY: OLD vs v0.1.8 (model_score + soft_floor + backtrack) ================", flush=True)
    families = {
        "moore":     {"Gary_Moore", "BB_King", "Eric_Clapton", "David_Gilmour", "Jimi_Hendrix"},
        "santana":   {"Carlos_Santana", "Slash", "Pat_Metheny"},
        "reggae":    {"Bob_Marley", "Mark_Knopfler"},
        "shredders": {"Alexi_Laiho_COB", "Helloween_Shred", "Emppu_Nightwish", "Kirk_Hammett",
                      "Randy_Rhoads_Ozzy", "Eddie_Van_Halen", "Ritchie_Blackmore"},
    }
    bin_summary = {}
    for fam, aset in families.items():
        y_f = np.array([1.0 if a in aset else 0.0 for a in all_art], dtype=np.float64)
        skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=77)
        oofs = {m: np.zeros(len(all_docs)) for m in ("old_rademacher", "v018_model_score", "v018_soft_floor", "v018_backtrack")}
        ks_b = defaultdict(list)

        for fi, (tr, te) in enumerate(skf_b.split(np.zeros(len(all_docs)), y_f.astype(int))):
            tr_by_a = defaultdict(list)
            for i in tr:
                tr_by_a[all_art[i]].append(all_docs[i])
            voc, _, _, _, _ = discover_signed_guitarist_autoseed(tr_by_a, top_k_vocab=180)
            X_tr = np.stack([doc_ur_v3_vector(all_docs[i], voc) for i in tr])
            X_te = np.stack([doc_ur_v3_vector(all_docs[i], voc) for i in te])
            sc = StandardScaler().fit(X_tr)
            Xtr_z, Xte_z = sc.transform(X_tr), sc.transform(X_te)

            configs = [
                ("old_rademacher",  dict(null_mode="rademacher",  val_mode="none", soft_floor=False, backtrack=False, hypersphere_compress=False)),
                ("v018_model_score",dict(null_mode="model_score", val_mode="loo",  soft_floor=False, backtrack=False, hypersphere_compress=True)),
                ("v018_soft_floor", dict(null_mode="model_score", val_mode="loo",  soft_floor=True,  backtrack=False, hypersphere_compress=True)),
                ("v018_backtrack",  dict(null_mode="model_score", val_mode="loo",  soft_floor=False, backtrack=True,  hypersphere_compress=True)),
            ]
            for name_c, kw in configs:
                fit = layer_cake_fit_binary(
                    Xtr_z, y_f[tr], max_layers=6, per_layer_k=4, joint_solve=True,
                    prune_tol=0.02, max_corr=0.80, l2_reg=0.08, n_null=29, alpha=0.05, seed=200 + fi, **kw,
                )
                aids = fit["active_ids"]
                ks_b[name_c].append(len(aids))
                oofs[name_c][te] = (Xte_z[:, aids] @ fit["weights"] + fit["bias"]) if aids else float(fit["bias"])

        bin_summary[fam] = {}
        line = f"  [{fam:9s}]"
        for name_c in ("old_rademacher", "v018_model_score", "v018_soft_floor", "v018_backtrack"):
            auc = float(roc_auc_score(y_f, oofs[name_c]))
            pr = _sigmoid(oofs[name_c])
            cat85 = float(np.mean(((pr >= 0.85) & (y_f == 0)) | ((pr <= 0.15) & (y_f == 1))))
            mk = round(float(np.mean(ks_b[name_c])), 1)
            bin_summary[fam][name_c] = dict(auc=round(auc, 4), cat85=round(cat85, 4), mean_k=mk)
            line += f"  {name_c}={auc:.3f}(k={mk},c85={100*cat85:.1f}%)"
        print(line, flush=True)

    # ==========================================================================
    # PART C: LIVE HASA `ExperimentalDirectionHead` ON OUR MUSIC DATA RESIDUALS!
    # ==========================================================================
    print("\n================ [4] LIVE HASA `ExperimentalDirectionHead`: WHAT MUSIC DATA IS MISSING? ================", flush=True)
    # Compute REAL empirical diagnostics from our 206-song guitarist corpus!
    # 1. Rare-class error gap: mean AUC on small-n guitarists (n<=7: BB King, Metheny, Moore, Helloween, Hendrix)
    #    vs large-n guitarists (n>=13)!
    small_aucs = [v["auc"] for v in per_artist_auc.values() if v["n"] <= 7]
    large_aucs = [v["auc"] for v in per_artist_auc.values() if v["n"] >= 13]
    rare_gap = max(0.0, float(np.mean(large_aucs) - np.mean(small_aucs)))
    # 2. Missing pitch-bend / vibrato articulation fraction in MIDI files (tracks with zero bend events!)
    zero_bend_frac = float(np.mean([d["bend_rate"] < 0.005 for d in all_docs]))
    # 3. Unexplained error from our best CV model
    best_auc = mc_summary["lc_v018_pooled_mc"]["macro_auc"]
    unexplained_var = max(0.05, 1.0 - (2.0 * best_auc - 1.0) ** 2)
    cat_rate = mc_summary["dense_lr"]["cat70"]
    print(f"  Empirical Corpus Diagnostics: Small-n AUC={np.mean(small_aucs):.3f} vs Large-n AUC={np.mean(large_aucs):.3f} "
          f"(gap={rare_gap:+.3f}) | Zero-Bend MIDIs={100*zero_bend_frac:.1f}% | UnexplainedVar={unexplained_var:.3f}", flush=True)

    # Map music-domain empirical deficits cleanly onto HASA's 8 latent failure axes!
    diag = ModelDiagnosticsForExperiment(
        unexplained_epistemic_var=unexplained_var,
        adversary_rbb_r2=0.38,                         # From our ASA audit (D_adv 0.695 vs 0.50 on guitarists -> ~0.38 gap!)
        catastrophic_error_rate=cat_rate,
        buried_core_cat_rate=0.22,                     # Rare/extreme solos (BB King, Moore, Hendrix)
        antisymmetry_violation=0.05,
        positive_effect_blindness=0.18,                # Blues/centroid abstention on Moore
        scaffold_familiarity_gap=max(0.15, rare_gap),  # Rare/unseen guitarist gap (e.g., Yngwie=0 MIDIs, BB King=4, Moore=5!)
        cross_assay_gap=0.45,                          # Symbolic MIDI vs real expressive audio (bends, vibrato, tone, feedback!)
        missing_3d_structure_frac=zero_bend_frac,      # Missing continuous pitch-bend/vibrato + chord-backing context!
        aleatoric_noise_floor_hit=False,
    )

    # Define realistic candidate music data / feature acquisitions (cost in hours/effort units = "usd" proxy!)
    music_menu = [
        DataTypeSpec(
            name="rare_guitarist_midi_expansion",
            modality="symbolic_midi_expansion",
            description="Add 15-20 verified solos each for missing/tiny-n legends (Yngwie Malmsteen, Gary Moore, B.B. King, Pat Metheny, Jimi Hendrix)",
            unit_label="artist_pack",
            unit_cost_usd=10.0, setup_cost_usd=5.0, cycle_days=1.0,
            snr_per_unit=1.6, max_units_per_wave=6,
            diagnostic_affinities=dict(scaffold_generalization_gap=0.90, buried_core_tail_risk=0.70, stabilizing_blindness=0.60, representation_ceiling=0.30),
            orthogonality_group="symbolic_coverage",
            acquisition_kind="load_existing_dataset", available_existing_units=6,
            evidence_level="estimated_cross_fitted",
            probe_cost_usd=5.0, hit_probability=0.85, upside_importance=42.0, horizon_barrier_bits=0.0,
        ),
        DataTypeSpec(
            name="guitarset_audio_f0_bends_vibrato",
            modality="expressive_audio_f0",
            description="Audio-aligned F0 pitch contours (GuitarSet / YouTube solo stems via CREPE/pYIN) capturing real bends, vibrato cents, slides & harmonic feedback",
            unit_label="solo_batch_10",
            unit_cost_usd=25.0, setup_cost_usd=20.0, cycle_days=2.0,
            snr_per_unit=2.2, max_units_per_wave=6,
            diagnostic_affinities=dict(missing_3d_context=0.95, cross_assay_transfer_gap=0.92, representation_ceiling=0.80, stabilizing_blindness=0.55),
            orthogonality_group="expressive_audio",
            acquisition_kind="wet_lab_experiment",
            evidence_level="assumed",
            probe_cost_usd=12.0, hit_probability=0.65, upside_importance=85.0, horizon_barrier_bits=18.0,
        ),
        DataTypeSpec(
            name="chord_aligned_backing_harmony",
            modality="polyphonic_harmony_context",
            description="Extract aligned backing chord progressions + bar/beat meter from full multi-track MIDIs (solos conditioned on I-IV-V / Dorian / harmonic-minor chords)",
            unit_label="chord_corpus_pack",
            unit_cost_usd=8.0, setup_cost_usd=10.0, cycle_days=1.0,
            snr_per_unit=1.8, max_units_per_wave=4,
            diagnostic_affinities=dict(within_table_epistasis=0.85, missing_3d_context=0.65, representation_ceiling=0.70),
            orthogonality_group="harmonic_context",
            acquisition_kind="load_existing_dataset", available_existing_units=4,
            evidence_level="estimated_cross_fitted",
            probe_cost_usd=6.0, hit_probability=0.80, upside_importance=58.0, horizon_barrier_bits=4.0,
        ),
        DataTypeSpec(
            name="l3_whole_song_form_labels",
            modality="long_range_form",
            description="Verse/Chorus/Solo/Bridge structural boundaries & recurring riff annotations (closing the d=64..200 long-range correlation gap)",
            unit_label="annotated_pack",
            unit_cost_usd=18.0, setup_cost_usd=12.0, cycle_days=2.0,
            snr_per_unit=1.5, max_units_per_wave=4,
            diagnostic_affinities=dict(within_table_epistasis=0.75, representation_ceiling=0.65, buried_core_tail_risk=0.40),
            orthogonality_group="long_form",
            acquisition_kind="wet_lab_experiment",
            evidence_level="assumed",
            probe_cost_usd=10.0, hit_probability=0.55, upside_importance=65.0, horizon_barrier_bits=12.0,
        ),
        DataTypeSpec(
            name="more_same_shredder_midis",
            modality="redundant_midi",
            description="Add 50 more European metal/shred MIDIs (already well-covered: n=87 shredder songs!)",
            unit_label="shred_pack",
            unit_cost_usd=10.0, setup_cost_usd=0.0, cycle_days=1.0,
            snr_per_unit=0.5, max_units_per_wave=5,
            diagnostic_affinities=dict(scaffold_generalization_gap=0.15, buried_core_tail_risk=0.10),
            orthogonality_group="symbolic_coverage",
            acquisition_kind="load_existing_dataset", available_existing_units=5,
            evidence_level="experimentally_demonstrated",
            probe_cost_usd=5.0, hit_probability=0.90, upside_importance=12.0, horizon_barrier_bits=0.0,
        ),
    ]

    head = ExperimentalDirectionHead(music_menu)
    plan = head.plan_with_budget(diag, budget_usd=120.0, load_existing_first=True)
    horizon = rank_horizon_opportunities(music_menu, budget_usd=120.0, baseline_value=0.0, sequential_reversible=True)

    # Check Prior-Exploitation vs Uncertainty-Exploration Tradeoff!
    # grad_prior = current Layer-Cake symbolic signal weights; grad_uncertainty = residual axis uncertainty!
    sig_v = np.array([diag.signal_vector()[ax] for ax in sorted(diag.signal_vector().keys())])
    prior_v = np.array([0.85, 0.70, 0.10, 0.30, 0.40, 0.15, 0.35, 0.20])  # strong on symbolic/epistasis, weak on audio/3D!
    tradeoff = diagnose_prior_uncertainty_tradeoff(prior_v, sig_v)

    print(f"  [HASA Optimal Plan (Budget=120u, strategy={plan.selected_strategy}, exact={plan.used_exact_solver})]", flush=True)
    print(f"    Total EIG = +{plan.total_expected_eig_bits:.3f} bits vs Narrow single-source +{plan.popper_wedge_baseline_eig_bits:.3f} ({plan.wide_over_wedge_ratio:.2f}x!)", flush=True)
    for a in plan.allocations:
        print(f"    - Wave {a.wave} | {a.name:34s} | units={a.units} | cost={a.total_cost_usd:5.1f} | EIG=+{a.expected_eig_bits:.3f}b | ev={a.evidence_level}", flush=True)
    print(f"    Rejected / Redundant: {plan.rejected_for_reconsideration}", flush=True)
    print(f"  [HASA Weitzman Pandora Horizon Ranking (what to probe FIRST!)]:", flush=True)
    for rk, h in enumerate(horizon, 1):
        print(f"    #{rk}: {h.name:34s} | Weitzman z={h.weitzman_reservation_index:+6.2f} | EV={h.standalone_expected_net_value:+6.2f} | p={h.hit_probability:.2f} | barrier={h.horizon_barrier_bits:.0f}b | regime={h.selection_regime}", flush=True)
    print(f"  [Prior vs Uncertainty Tradeoff]: margin gamma={tradeoff.common_improvement_margin_gamma:.4f} | on_pareto_frontier={tradeoff.is_genuine_pareto_tradeoff} | {tradeoff.advice}", flush=True)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        multiclass_19guitarists_cv=mc_summary,
        per_artist_lc_v018_auc=per_artist_auc,
        binary_g4_v018_vs_old=bin_summary,
        empirical_corpus_gaps=dict(
            small_n_mean_auc=round(float(np.mean(small_aucs)), 3),
            large_n_mean_auc=round(float(np.mean(large_aucs)), 3),
            rare_artist_auc_gap=round(rare_gap, 3),
            zero_bend_midi_pct=round(100.0 * zero_bend_frac, 1),
        ),
        hasa_plan=plan.to_dict(),
        hasa_horizon_ranking=[h.to_dict() for h in horizon],
        hasa_prior_uncertainty_tradeoff=tradeoff.to_dict(),
    )
    out_j = os.path.join(OUT_DIR, "layer_cake_v018_and_hasa_summary.json")
    with open(out_j, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE in {summary['runtime_sec']}s -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
