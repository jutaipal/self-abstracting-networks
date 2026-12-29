"""Follow-Up 6A: Targeted Stress-Test Ablations for Compression, Escalation, and Merge.

Tests three specific theoretical claims from `THEORY_OPTIMALITY_AND_IRREDUCIBILITY.md`:
  1. COMPRESSION ABLATION (`interacting_dynamics`, 3 seeds):
       D_full vs D_no_compression -> measures exact bloat (extra false rules, higher L(M),
       lower precision/F1) when `disappear` and `merge` downward refactoring are disabled.
  2. DISCRIMINATOR ESCALATION ABLATION (`long_range_lag8_world`, 3 seeds):
       Constructs a synthetic world with uniform unigrams and bigrams (so D0_MLP is blind
       at AUC ~ 0.50!), driven ONLY by distal lag-7 / lag-8 rules and period-8 recurrence.
       Tests D_no_escalation (locked at D0_MLP) vs D_full (escalates D0 -> D2/D3/D4).
  3. WILDCARD MERGE VERIFICATION (`merge_sibling_world`, 3 seeds):
       Binary/ternary world where two Huddinge-1 sibling contexts `(0, 2) -> 3` and
       `(1, 2) -> 3` share identical true weight `+2.6`. Verifies ASE discovers both
       and then MERGEs them into one shorter generalized rule, strictly lowering L(M) & MDL.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Sequence
import numpy as np

from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
from adversarial_self_extraction.core.interfaces import Rule
from adversarial_self_extraction.core.rule_ebm import CausalRuleGenerativeModel
from adversarial_self_extraction.domains.synthetic import (
    SyntheticWorldAdapter,
    SyntheticWorldSpec,
    build_synthetic_world,
    sample_synthetic_dataset,
)

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "followups",
)
os.makedirs(OUT_DIR, exist_ok=True)


def _save(name: str, obj: Any):
    p = os.path.join(OUT_DIR, name)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(p + ".tmp", p)


def run_compression_stress_test(seeds: Sequence[int] = (701, 702, 703)) -> Dict[str, Any]:
    print("\n=== 6A-1: COMPRESSION (DISAPPEAR/MERGE) ABLATION ON INTERACTING DYNAMICS ===", flush=True)
    res: Dict[str, List[Dict[str, Any]]] = {"D_full": [], "D_no_compression": []}
    for seed in seeds:
        spec = build_synthetic_world("interacting_dynamics", noise=0.05, complexity=4, seed=seed)
        tr, va, te = sample_synthetic_dataset(spec, 900, 300, 400, seed=seed)
        adapter = SyntheticWorldAdapter(spec)
        for tag, comp in [("D_full", True), ("D_no_compression", False)]:
            cfg = ASEConfig(max_cycles=8, disc_epochs=18, enable_compression=comp, seed=seed, verbose=False)
            ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
            ev = evaluate_model_common(tag, adapter, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=16)
            row = {
                "seed": seed,
                "n_rules": ev["n_rules"],
                "model_bits": ev["model_bits"],
                "total_mdl": ev["test_total_mdl_bits"],
                "excess_nll": ev["ground_truth"]["excess_nll_over_oracle_bits"],
                "precision": ev["ground_truth"]["mechanism_precision"],
                "recall": ev["ground_truth"]["mechanism_recall"],
                "f1": ev["ground_truth"]["mechanism_f1"],
                "max_auc": ev["independent_discriminators"]["summary"]["max_auc"],
                "n_disappear": ase.lifecycle_counts.get("disappear", 0),
                "n_merge": ase.lifecycle_counts.get("merge", 0),
            }
            res[tag].append(row)
            print(f"  [seed={seed}] {tag:17s}: rules={row['n_rules']} L(M)={row['model_bits']:.0f}b MDL={row['total_mdl']:.0f}b "
                  f"P={row['precision']:.2f} R={row['recall']:.2f} F1={row['f1']:.2f} pruned={row['n_disappear']}", flush=True)

    summary = {
        tag: {
            k: float(np.mean([r[k] for r in rows]))
            for k in ["n_rules", "model_bits", "total_mdl", "excess_nll", "precision", "recall", "f1", "max_auc", "n_disappear", "n_merge"]
        }
        for tag, rows in res.items()
    }
    return {"per_seed": res, "summary": summary}


def run_escalation_stress_test(seeds: Sequence[int] = (711, 712, 713)) -> Dict[str, Any]:
    print("\n=== 6A-2: DISCRIMINATOR ESCALATION ABLATION (DISTAL PERIOD-8 & LAG-7 WORLD) ===", flush=True)
    # Build a world with uniform unigrams & bigrams, driven purely by period-8 copy & lag-7 coupling!
    V, L = 4, 32
    base = np.zeros(V, dtype=np.float64)
    gt_rules = [
        Rule("period_copy_8", "period_copy", "RECURRENCE x[t]==x[t-8]",
             {"type": "period_copy", "period": 8, "shift": 0}, polarity=+1, weight=2.4),
        Rule("lag7_0_to_3", "lag_pair", "DISTAL x[t-7]=0 -> 3",
             {"type": "lag_pair", "lag": 7, "src": 0, "dst": 3}, polarity=+1, weight=2.8),
        Rule("lag6_1_to_2", "lag_pair", "DISTAL FORBID x[t-6]=1 -> 2",
             {"type": "lag_pair", "lag": 6, "src": 1, "dst": 2}, polarity=-1, weight=-3.0),
    ]
    gt_model = CausalRuleGenerativeModel(V, L, base, gt_rules, np.array([2.4, 2.8, -3.0]))
    spec = SyntheticWorldSpec(
        world_type="distal_escalation_test", vocab_size=V, seq_len=L, grid_shape=None, n_agents=None,
        noise=0.05, complexity=3, gt_rules=gt_rules, rare_rule_ids=[], negative_rule_ids=["lag6_1_to_2"],
        gt_model=gt_model, oracle_sampler=None,
    )

    res: Dict[str, List[Dict[str, Any]]] = {"D_full_escalate": [], "D_locked_D0_MLP": []}
    for seed in seeds:
        tr, va, te = sample_synthetic_dataset(spec, 900, 300, 400, seed=seed)
        adapter = SyntheticWorldAdapter(spec)
        for tag, esc, start_l, max_l in [
            ("D_full_escalate", True, 0, 4),
            ("D_locked_D0_MLP", False, 0, 0),
        ]:
            cfg = ASEConfig(
                max_cycles=7, start_disc_level=start_l, max_disc_level=max_l,
                enable_escalation=esc, disc_epochs=20, seed=seed, verbose=False,
            )
            ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
            ev = evaluate_model_common(tag, adapter, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=16)
            max_disc_reached = max((h.disc_level for h in ase.history), default=0)
            init_disc_auc = ase.history[0].disc_val_auc if ase.history else 0.5
            row = {
                "seed": seed,
                "init_loop_disc_auc": init_disc_auc,
                "max_disc_level_reached": max_disc_reached,
                "fresh_max_auc": ev["independent_discriminators"]["summary"]["max_auc"],
                "excess_nll": ev["ground_truth"]["excess_nll_over_oracle_bits"],
                "f1": ev["ground_truth"]["mechanism_f1"],
                "recall": ev["ground_truth"]["mechanism_recall"],
                "n_rules": ev["n_rules"],
            }
            res[tag].append(row)
            print(f"  [seed={seed}] {tag:17s}: init_D0_AUC={init_disc_auc:.3f} max_lvl={max_disc_reached} "
                  f"fresh_maxAUC={row['fresh_max_auc']:.3f} excessNLL={row['excess_nll']:.3f} F1={row['f1']:.2f}", flush=True)

    summary = {
        tag: {
            k: float(np.mean([r[k] for r in rows]))
            for k in ["init_loop_disc_auc", "max_disc_level_reached", "fresh_max_auc", "excess_nll", "f1", "recall", "n_rules"]
        }
        for tag, rows in res.items()
    }
    return {"per_seed": res, "summary": summary}


def run_merge_generalisation_test(seeds: Sequence[int] = (721, 722, 723)) -> Dict[str, Any]:
    print("\n=== 6A-3: WILDCARD MERGE GENERALISATION VERIFICATION ===", flush=True)
    # Binary/4-vocab world where two Huddinge-1 sibling ngrams (0,2)->3 and (1,2)->3 share identical weight +2.8!
    V, L = 4, 28
    base = np.zeros(V, dtype=np.float64)
    gt_rules = [
        Rule("merged_0_1_then_2_to_3", "merged_ngram", "IF (0|1, 2) -> 3",
             {"type": "merged_ngram", "ctx_list": [[0, 2], [1, 2]], "nxt_list": [3]},
             polarity=+1, code_bits=10.0, weight=2.8),
        Rule("ngram_3_3_to_3", "ngram", "FORBID (3,3)->3",
             {"type": "ngram", "ctx": [3, 3], "nxt": 3}, polarity=-1, weight=-3.2),
    ]
    gt_model = CausalRuleGenerativeModel(V, L, base, gt_rules, np.array([2.8, -3.2]))
    spec = SyntheticWorldSpec(
        world_type="merge_sibling_world", vocab_size=V, seq_len=L, grid_shape=None, n_agents=None,
        noise=0.04, complexity=2, gt_rules=gt_rules, rare_rule_ids=[], negative_rule_ids=["ngram_3_3_to_3"],
        gt_model=gt_model, oracle_sampler=None,
    )

    res: Dict[str, List[Dict[str, Any]]] = {"D_with_merge": [], "D_no_compression": []}
    for seed in seeds:
        tr, va, te = sample_synthetic_dataset(spec, 900, 300, 400, seed=seed)
        adapter = SyntheticWorldAdapter(spec)
        for tag, comp in [("D_with_merge", True), ("D_no_compression", False)]:
            cfg = ASEConfig(max_cycles=6, disc_epochs=18, enable_compression=comp, seed=seed, verbose=False)
            ase = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
            ev = evaluate_model_common(tag, adapter, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=16)
            has_merged = any(r.spec["type"] == "merged_ngram" for r in ase.final_model.get_rules())
            row = {
                "seed": seed,
                "n_rules": ev["n_rules"],
                "model_bits": ev["model_bits"],
                "total_mdl": ev["test_total_mdl_bits"],
                "excess_nll": ev["ground_truth"]["excess_nll_over_oracle_bits"],
                "max_auc": ev["independent_discriminators"]["summary"]["max_auc"],
                "did_merge": bool(has_merged or ase.lifecycle_counts.get("merge", 0) > 0),
                "n_merge": ase.lifecycle_counts.get("merge", 0),
                "rules": [r.rule_id for r in ase.final_model.get_rules()],
            }
            res[tag].append(row)
            print(f"  [seed={seed}] {tag:17s}: rules={row['n_rules']} L(M)={row['model_bits']:.1f}b MDL={row['total_mdl']:.0f}b "
                  f"did_merge={row['did_merge']} rules={row['rules']}", flush=True)

    summary = {
        tag: {
            k: float(np.mean([r[k] for r in rows]))
            for k in ["n_rules", "model_bits", "total_mdl", "excess_nll", "max_auc", "did_merge", "n_merge"]
        }
        for tag, rows in res.items()
    }
    return {"per_seed": res, "summary": summary}


if __name__ == "__main__":
    t0 = time.perf_counter()
    out = {
        "compression_ablation": run_compression_stress_test(),
        "escalation_ablation": run_escalation_stress_test(),
        "merge_verification": run_merge_generalisation_test(),
        "wall_seconds": time.perf_counter() - t0,
    }
    _save("exp6a_stress_test_ablations.json", out)
    print(f"\n=== FOLLOW-UP 6A COMPLETE in {out['wall_seconds']:.1f}s ===", flush=True)
