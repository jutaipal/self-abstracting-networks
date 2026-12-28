"""Track 2: Real Sahu STARR-seq Benchmark for Adversarial Self-Abstractor & genint-syntax.

Uses real 80-bp Sahu et al. (2022) STARR-seq enhancer sequences (`/workspace/steric_gpu/data/a_signal.seq`,
15,000 sequences) with strict canonical-hash homology-clean splits (train 60%, val 20%, test 20%,
zero data leakage: motif discovery, G_E2E, and G_bio are fitted on TRAIN split only!).

Evaluates:
  1. 5-way adversarial critic audit (Dilated CNN + 6-mer logistic critic) comparing:
       - Real vs keep_features(Real)  [Gap 1: missing motifs / flanks / background]
       - G_bio v1 (independent placement, raw PFM)
       - G_bio v2 (genint-syntax: spacing + orientation + Ising co-occurrence + weak smoothing + Fermi-Dirac)
       - G_E2E (GPU causal dilated DNA LM trained on real Sahu train split)
  2. Autonomous E2E-fed Adversarial Self-Abstractor step(s) on Sahu: extracts any missing motif
     or adjacent-dinucleotide ADM coupling from G_E2E feed vs G_bio and verifies on locked test split!
  3. Concrete ranked follow-up experiment recommendations (spacing/orientation MPRA/CAP-SELEX
     pairs and affinity titrations) driven by genint-syntax posterior uncertainty!
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

_MOTIFSCAN_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/motifscan")
if _MOTIFSCAN_ROOT.is_dir() and str(_MOTIFSCAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOTIFSCAN_ROOT))
_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

import tss_motif as tm

from adversarial_self_abstractor.constructor import (
    advise_optimal_experiments,
    audit_generative_gaps,
    diagnose_and_upgrade_step,
)
from adversarial_self_abstractor.genint_syntax_ext import compare_syntax_sequences, deduplicate_motifs
from adversarial_self_abstractor.models_biophys import BiophysicalModel
from adversarial_self_abstractor.models_e2e import train_e2e_generator


def _rc(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _canon(s):
    return min(s, _rc(s))


def load_sahu_splits(path="/workspace/steric_gpu/data/a_signal.seq"):
    """Load 80-bp ACGT Sahu STARR-seq sequences with deterministic canonical-hash 60/20/20 split."""
    p = Path(path)
    raw = [ln.strip().upper() for ln in p.read_text().splitlines() if ln.strip()]
    seqs = [s for s in raw if len(s) == 80 and set(s) <= set("ACGT")]
    # Deduplicate by canonical RC sequence so no exact/RC duplicates cross splits
    seen = set()
    uniq = []
    for s in seqs:
        c = _canon(s)
        if c not in seen:
            seen.add(c)
            uniq.append(s)
    train, val, test = [], [], []
    for s in uniq:
        bucket = int(hashlib.sha256(_canon(s).encode()).hexdigest(), 16) % 10
        if bucket < 6:
            train.append(s)
        elif bucket < 8:
            val.append(s)
        else:
            test.append(s)
    return train, val, test, hashlib.sha256(p.read_bytes()).hexdigest()


def run_sahu_campaign(out_dir: Path, data_path="/workspace/steric_gpu/data/a_signal.seq"):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Track 2 Real Sahu STARR-seq] Running on {dev}")

    tr_seqs, va_seqs, te_seqs, sha256 = load_sahu_splits(data_path)
    print(f"Loaded Sahu: train={len(tr_seqs)}, val={len(va_seqs)}, test={len(te_seqs)}, sha256={sha256[:12]}...")

    # 1. Discover motifs strictly on TRAIN split only (dinucleotide-shuffled background),
    #    then deduplicate sibling motifs to prevent self-family overlap double-counting!
    t0 = time.perf_counter()
    train_seq_file = out_dir / "sahu_train_only.seq"
    train_seq_file.write_text("\n".join(tr_seqs) + "\n")
    auto = tm.autoseed(str(train_seq_file), "dinucleotide_shuffle", top_n=100, fast=True)
    train_seq_file.unlink(missing_ok=True)
    raw_motifs = []
    for i, m in enumerate(auto["motifs"][:25]):
        nm = m.get("best_match", {}).get("tf") or m.get("refined_seed") or f"M{i+1}"
        raw_motifs.append({"name": nm, "counts": m["counts"]})
    motifs, dropped_dups = deduplicate_motifs(raw_motifs, sim_threshold=0.65)
    motifs = motifs[:12]
    # Ensure unique names
    seen_n = {}
    for m in motifs:
        nm = m["name"]
        if nm in seen_n:
            seen_n[nm] += 1
            m["name"] = f"{nm}_{seen_n[nm]}"
        else:
            seen_n[nm] = 1
    print(f"Autoseed on train split ({time.perf_counter()-t0:.1f}s): {len(raw_motifs)} raw -> {len(motifs)} deduped (dropped {len(dropped_dups)} siblings): {[m['name'] for m in motifs]}")

    # 2. Train E2E Neural DNA Generator G_E2E strictly on TRAIN split
    t0 = time.perf_counter()
    e2e_gen, e2e_stats = train_e2e_generator(tr_seqs, va_seqs, hidden=64, epochs=16, seed=42, device=dev)
    print(f"G_E2E trained in {time.perf_counter()-t0:.1f}s | val_bits/bp={e2e_stats['val_bits_per_bp']:.4f}")

    # 3. Compare G_bio v1 (independent placement, raw PFM, stationary bg) vs G_bio v2 (genint-syntax)
    #    Note: a_signal.seq is TSS-aligned at pos 40 (Inr Y_39 R_40); we start with position_specific_bg=False
    #    so the E2E-fed adversarial constructor must AUTONOMOUSLY discover the position-specific promoter profile!
    bio_v1 = BiophysicalModel(
        motifs, stranded=True, anchor=40.0, markov_order=2, position_specific_bg=False,
        use_syntax=False, use_weak_smoothing=False, use_anchor=False,
        affinity_mode="pfm", cooccurrence="empirical", use_struct3d=False,
        strong_pvalue=3.5, weak_pvalue=3.5,
    ).fit_generative(tr_seqs)

    bio_v2 = BiophysicalModel(
        motifs, stranded=True, anchor=40.0, markov_order=2, position_specific_bg=False,
        use_syntax=True, use_weak_smoothing=True, use_anchor=True,
        affinity_mode="fermi_dirac", cooccurrence="parametric", use_struct3d=False,
        strong_pvalue=3.5, weak_pvalue=2.0, min_pair_counts=60.0,
    ).fit_generative(tr_seqs)

    # Audit both v1 and v2 against Real, keep_features, and G_E2E on locked test split
    n_ev_tr, n_ev_va, n_ev_te = min(3500, len(tr_seqs)), min(1500, len(va_seqs)), min(1500, len(te_seqs))
    audit_v1, _, _ = audit_generative_gaps(
        tr_seqs[:n_ev_tr], va_seqs[:n_ev_va], te_seqs[:n_ev_te],
        bio_v1, e2e_gen, stranded=True, seed=10, critic_epochs=10, device=dev,
    )
    audit_v2, feed_critic_v2, feeds_v2 = audit_generative_gaps(
        tr_seqs[:n_ev_tr], va_seqs[:n_ev_va], te_seqs[:n_ev_te],
        bio_v2, e2e_gen, stranded=True, seed=10, critic_epochs=10, device=dev,
    )

    print("\n--- Sahu Locked Test Critic AUROCs (CNN / 6-mer) ---")
    for label, aud in (("v1_indep", audit_v1), ("v2_syntax", audit_v2)):
        print(
            f"{label:<10} | Real_vs_Bio={aud['total_real_vs_bio']['cnn_test_auroc']:.4f}/{aud['total_real_vs_bio']['kmer6_test_auroc']:.4f} "
            f"| Gap1(kf)={aud['gap1_real_vs_keepfeat']['cnn_test_auroc']:.4f} "
            f"| Gap2(kf_vs_bio)={aud['gap2_keepfeat_vs_bio']['cnn_test_auroc']:.4f} "
            f"| E2E_ceil={aud['ceiling_real_vs_e2e']['cnn_test_auroc']:.4f} "
            f"| E2E_vs_Bio={aud['feed_e2e_vs_bio']['cnn_test_auroc']:.4f}"
        )

    # 4. Run up to 5 autonomous E2E-fed Adversarial Self-Abstractor rounds on Sahu
    #    (expected to autonomously trigger GC-mixture background + extract missing rare motifs!)
    bio_cur = bio_v2
    feed_critic = feed_critic_v2
    feeds = feeds_v2
    constructor_steps = []
    for step in range(5):
        bio_next, info = diagnose_and_upgrade_step(
            bio_cur, feeds["e2e_feed"], feeds["e2e_val"], feed_critic,
            tr_seqs, va_seqs, stranded=True, seed=50 + step, device=dev,
        )
        print(f"[Sahu Constructor Step {step+1}] {info['action']} | accepted={info['accepted']} | {info['description']}")
        if info["accepted"]:
            bio_cur = bio_next
            aud_next, feed_critic, feeds = audit_generative_gaps(
                tr_seqs[:n_ev_tr], va_seqs[:n_ev_va], te_seqs[:n_ev_te],
                bio_cur, e2e_gen, stranded=True, seed=20 + step, critic_epochs=10, device=dev,
            )
            info["locked_test_real_vs_bio_cnn"] = aud_next["total_real_vs_bio"]["cnn_test_auroc"]
            info["locked_test_real_vs_bio_kmer6"] = aud_next["total_real_vs_bio"]["kmer6_test_auroc"]
            info["locked_test_gap1_kf_cnn"] = aud_next["gap1_real_vs_keepfeat"]["cnn_test_auroc"]
            info["locked_test_gap2_kf_vs_bio_cnn"] = aud_next["gap2_keepfeat_vs_bio"]["cnn_test_auroc"]
            info["locked_test_e2e_vs_bio_cnn"] = aud_next["feed_e2e_vs_bio"]["cnn_test_auroc"]
            print(
                f"   -> Locked test after Step {step+1}: Real_vs_Bio={info['locked_test_real_vs_bio_cnn']:.4f}/{info['locked_test_real_vs_bio_kmer6']:.4f} "
                f"| Gap1={info['locked_test_gap1_kf_cnn']:.4f} | Gap2={info['locked_test_gap2_kf_vs_bio_cnn']:.4f} "
                f"| E2E_vs_Bio={info['locked_test_e2e_vs_bio_cnn']:.4f}"
            )
            constructor_steps.append(info)
        else:
            constructor_steps.append(info)
            break

    # 5. Syntax comparison metrics (v1 vs v2 vs final) + top learned Ising J_AB & Experiment Advice
    gen_v1_te = bio_v1.generate(len(te_seqs), seed=99, length=80)
    gen_v2_te = bio_v2.generate(len(te_seqs), seed=99, length=80)
    gen_fin_te = bio_cur.generate(len(te_seqs), seed=99, length=80)
    cmp_v1 = compare_syntax_sequences(te_seqs, gen_v1_te, bio_v2.gen_model)
    cmp_v2 = compare_syntax_sequences(te_seqs, gen_v2_te, bio_v2.gen_model)
    cmp_fin = compare_syntax_sequences(te_seqs, gen_fin_te, bio_cur.gen_model)

    # Extract top learned Ising co-occurrence weights J_AB
    J = bio_v2.gen_model["cooccurrence_J"]
    m_names = bio_v2.gen_model["names"]
    top_J = []
    for i in range(len(m_names)):
        for j in range(i + 1, len(m_names)):
            top_J.append((abs(float(J[i, j])), m_names[i], m_names[j], round(float(J[i, j]), 3)))
    top_J.sort(reverse=True)

    advice = advise_optimal_experiments(bio_cur, e2e_gen, seq_length=80, seed=17, device=dev)

    summary = {
        "dataset": {"path": data_path, "sha256": sha256, "n_train": len(tr_seqs), "n_val": len(va_seqs), "n_test": len(te_seqs)},
        "discovered_motifs_train_only": [m["name"] for m in motifs],
        "e2e_gen_stats": e2e_stats,
        "audit_v1": audit_v1,
        "audit_v2_syntax": audit_v2,
        "dropped_sibling_motifs": dropped_dups,
        "final_motifs": [m["name"] for m in bio_cur.motifs],
        "final_bg_components": bio_cur.bg_components,
        "syntax_compare_test": {
            "v1": {
                "kmer6_r": round(cmp_v1["kmers"][6]["r"], 4),
                "gc_ks": round(cmp_v1["gc"]["gc_ks"], 4),
                "gc_std_real": round(cmp_v1["gc"]["real_std"], 4),
                "gc_std_gen": round(cmp_v1["gc"]["generated_std"], 4),
                "cooc_mae": round(cmp_v1["cooccurrence"]["corr_mae"], 4),
                "mean_spacing_ori_js": round(cmp_v1["syntax"]["mean_spacing_ori_js"], 4),
                "mean_aff_ks": round(float(np.nanmean([v["affinity_ks"] for v in cmp_v1["sites"].values()])), 4),
            },
            "v2_syntax": {
                "kmer6_r": round(cmp_v2["kmers"][6]["r"], 4),
                "gc_ks": round(cmp_v2["gc"]["gc_ks"], 4),
                "gc_std_real": round(cmp_v2["gc"]["real_std"], 4),
                "gc_std_gen": round(cmp_v2["gc"]["generated_std"], 4),
                "cooc_mae": round(cmp_v2["cooccurrence"]["corr_mae"], 4),
                "mean_spacing_ori_js": round(cmp_v2["syntax"]["mean_spacing_ori_js"], 4),
                "mean_aff_ks": round(float(np.nanmean([v["affinity_ks"] for v in cmp_v2["sites"].values()])), 4),
            },
            "v2_final_after_constructor": {
                "kmer6_r": round(cmp_fin["kmers"][6]["r"], 4),
                "gc_ks": round(cmp_fin["gc"]["gc_ks"], 4),
                "gc_std_real": round(cmp_fin["gc"]["real_std"], 4),
                "gc_std_gen": round(cmp_fin["gc"]["generated_std"], 4),
                "cooc_mae": round(cmp_fin["cooccurrence"]["corr_mae"], 4),
                "mean_spacing_ori_js": round(cmp_fin["syntax"]["mean_spacing_ori_js"], 4),
                "mean_aff_ks": round(float(np.nanmean([v["affinity_ks"] for v in cmp_fin["sites"].values()])), 4),
            },
        },
        "top_ising_cooccurrence_J": [(a, b, v) for (_, a, b, v) in top_J[:10]],
        "constructor_steps": constructor_steps,
        "experiment_recommendations": advice["recommendations"][:10],
    }
    (out_dir / "sahu_benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {out_dir / 'sahu_benchmark_summary.json'}")
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("adversarial_self_abstractor/runs/sahu_track2")
    run_sahu_campaign(out)
