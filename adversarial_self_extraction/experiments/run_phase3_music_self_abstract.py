"""Phase 3A: Recursive Self-Abstraction of Our Best Music Models (`D_v2` -> `D_v3_SelfAbstracted`)
on Mozart & Haydn Public-Domain String Quartets (>= 95-year editions, seeds 601, 602, 603).

Directly loads the exact converged Phase 2B `D_v2_GraphHier` rules for each seed & composer
(`results/phase2/exp2b_music_v2_graph_hier.json`), reconstructs the exact fitted `D_v2` model
as `initial_model`, and runs a Stage-2 Recursive Self-Abstraction pass (`6` cycles) adding:
  1. Level-2 Macro-Motif Chains (`macro_chain`: discovered Level-1 motifs promoted to named
     non-terminals M_0..M_5 linked across bar gaps 1..4 to downstream targets)
  2. Universal & token-specific Persistence/Run-Length Regulation (`run_cap`)
  3. Metrical Phrase-Position Rules (`phase_token` at periods 4, 8, 16)
  4. Functional Meta-Class Rule Merging (`propose_meta_class_merges`: compressing sibling
     Level-1 rules with similar weights into compact shared Meta-Class rules to reduce L(M)!)

Evaluates `D_v2` (warm-start baseline) vs `D_v3_SelfAbstracted` apples-to-apples on:
  - Held-out Quartet Test NLL & Total Two-Part MDL (model + data)
  - Fresh Independent Critic Battery (`maxAUC` and `neuralAUC`)
  - 8-Phrase Mozart-vs-Haydn Composer Identity Persistence under frozen real judges!
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Sequence
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from adversarial_self_extraction.core.discriminators import train_neural_discriminator
from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
from adversarial_self_extraction.core.interfaces import CandidateProposal, Rule
from adversarial_self_extraction.core.rule_ebm import (
    mine_sequence_and_grid_candidates,
    propose_sequence_merges,
)
from adversarial_self_extraction.core.self_abstraction import (
    propose_meta_class_merges,
    propose_stage2_sequence_self_abstractions,
)
from adversarial_self_extraction.domains.music import (
    MUSIC_VOCAB_NAMES,
    MUSIC_VOCAB_SIZE,
    PHRASE_LEN,
    MusicDomainAdapter,
    load_mozart_haydn_quartets_grouped,
)
from adversarial_self_extraction.experiments.run_phase2_music_polyphonic import _passage_auc

MUSIC_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P2_MUSIC_PATH = os.path.join(ROOT_DIR, "results", "phase2", "exp2b_music_v2_graph_hier.json")
OUT_DIR = os.path.join(ROOT_DIR, "results", "phase3")
os.makedirs(OUT_DIR, exist_ok=True)


def _deserialize_rules(rule_dicts: Sequence[Dict[str, Any]]) -> List[Rule]:
    out = []
    for d in rule_dicts:
        out.append(Rule(
            rule_id=d["rule_id"],
            kind=d["kind"],
            description=d["description"],
            spec=d["spec"],
            polarity=int(d.get("polarity", 1)),
            code_bits=float(d.get("code_bits", 12.0)),
            weight=float(d.get("weight", 0.0)),
            param_bits=float(d.get("param_bits", 6.0)),
            parent_ids=list(d.get("parent_ids", [])),
            birth_cycle=int(d.get("birth_cycle", 0)),
            lifecycle_op=str(d.get("lifecycle_op", "emerge")),
        ))
    return out


class MusicSelfAbstractStage2Adapter(MusicDomainAdapter):
    """Stage-2 Recursive Self-Abstraction Adapter over a converged Level-1 Music ASE model."""

    def __init__(self, composer_name: str):
        super().__init__(composer_name)
        self.name = f"music_v3_selfabs_{composer_name.lower()}"

    def propose_emerge_candidates(
        self, real_samples, gen_samples, w_pos, w_neg, site_attr_pos, site_attr_neg, current_rules, cycle, rng
    ) -> List[Rule]:
        # 1. Stage-2 Self-Abstracted Meta-Rules (macro_chain, run_cap, metrical phase_token)
        cands = propose_stage2_sequence_self_abstractions(
            real_samples=real_samples, gen_samples=gen_samples,
            w_pos=w_pos, w_neg=w_neg,
            vocab_size=self.vocab_size, seq_len=PHRASE_LEN,
            current_rules=current_rules, cycle=cycle,
            vocab_names=MUSIC_VOCAB_NAMES, phase_periods=(4, 8, 16),
        )
        # 2. Plus targeted residual sequence/lag candidates so Stage-2 can fill any remaining local gaps
        seq_cands = mine_sequence_and_grid_candidates(
            real_samples=real_samples, gen_samples=gen_samples,
            w_pos=w_pos, w_neg=w_neg, site_attr_pos=site_attr_pos, site_attr_neg=site_attr_neg,
            vocab_size=self.vocab_size, current_rules=current_rules, cycle=cycle,
            max_ngram=4, max_lag=16, enable_balance_rules=False, enable_period_rules=True,
        )
        seen = {r.rule_id for r in current_rules} | {r.rule_id for r in cands}
        for r in seq_cands[:12]:
            if r.rule_id not in seen:
                sp = r.spec
                if sp["type"] == "ngram":
                    c_str = "->".join(MUSIC_VOCAB_NAMES[c] for c in sp["ctx"] if 0 <= c < MUSIC_VOCAB_SIZE)
                    r.description = f"MOTIF [{c_str}] => {MUSIC_VOCAB_NAMES[sp['nxt']]} ({'+' if r.polarity > 0 else '-'})"
                cands.append(r)
                seen.add(r.rule_id)
        return cands

    def propose_merges(self, current_rules: Sequence[Rule], cycle: int) -> List[CandidateProposal]:
        # Combine Huddinge-1 sibling merges + Stage-2 functional meta-class merges!
        m1 = propose_sequence_merges(current_rules, self.vocab_size, cycle)
        m2 = propose_meta_class_merges(current_rules, self.vocab_size, cycle, vocab_names=MUSIC_VOCAB_NAMES)
        return m2 + m1


def run_phase3a_music_self_abstract(seeds: Sequence[int] = (601, 602, 603)) -> Dict[str, Any]:
    print("\n=== PHASE 3A: RECURSIVE SELF-ABSTRACTION OF BEST MUSIC MODELS (D_v2 -> D_v3_SelfAbs) ===", flush=True)
    p2_data = json.load(open(P2_MUSIC_PATH))
    p2_by_seed = {int(item["seed"]): item for item in p2_data["per_seed"]}

    per_seed = []
    for seed in seeds:
        corpus = load_mozart_haydn_quartets_grouped(MUSIC_ROOT, max_phrases_per_movement=14, seed=seed)
        shared = MusicDomainAdapter("Classical")

        # Frozen real Mozart-vs-Haydn judges on real train quartets
        X_m_tr, X_h_tr = shared.to_tensor(corpus["Mozart"]["train"]), shared.to_tensor(corpus["Haydn"]["train"])
        X_m_va, X_h_va = shared.to_tensor(corpus["Mozart"]["val"]), shared.to_tensor(corpus["Haydn"]["val"])
        nn_judge = train_neural_discriminator(X_m_tr, X_h_tr, X_m_va, X_h_va, level=2, epochs=24, seed=seed + 3000, check_neg_control=False)
        F_tr = np.concatenate([shared.summary_features(corpus["Mozart"]["train"]), shared.summary_features(corpus["Haydn"]["train"])])
        y_tr = np.concatenate([np.ones(len(corpus["Mozart"]["train"])), np.zeros(len(corpus["Haydn"]["train"]))])
        scaler = StandardScaler().fit(F_tr)
        lr_judge = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(scaler.transform(F_tr), y_tr)

        real_pass8_nn = _passage_auc(
            nn_judge.predict_proba(shared.to_tensor(corpus["Mozart"]["test"])),
            nn_judge.predict_proba(shared.to_tensor(corpus["Haydn"]["test"])),
            k=8, seed=seed,
        )
        real_pass8_lr = _passage_auc(
            lr_judge.predict_proba(scaler.transform(shared.summary_features(corpus["Mozart"]["test"])))[:, 1],
            lr_judge.predict_proba(scaler.transform(shared.summary_features(corpus["Haydn"]["test"])))[:, 1],
            k=8, seed=seed + 1,
        )

        comp_evals: Dict[str, Dict[str, Any]] = {"Mozart": {}, "Haydn": {}}
        models_v3: Dict[str, Any] = {}

        for comp in ["Mozart", "Haydn"]:
            tr, va, te = corpus[comp]["train"], corpus[comp]["val"], corpus[comp]["test"]
            ad = MusicSelfAbstractStage2Adapter(comp)
            rng = np.random.default_rng(seed)

            # Reconstruct exact converged Phase 2B D_v2 model as warm-start!
            v2_ev_saved = p2_by_seed[seed]["evals"][comp]["D_v2"]
            v2_rules = _deserialize_rules(v2_ev_saved["rules"])
            m_v2 = ad.fit_model(v2_rules, tr, rng)
            ev_v2 = evaluate_model_common("D_v2_WarmStart", ad, m_v2, tr, te, 0.0, seed=seed, disc_epochs=18)

            # Stage-2 Self-Abstraction ASE starting directly from converged `m_v2`!
            cfg = ASEConfig(
                max_cycles=6, start_disc_level=2, max_disc_level=4,
                disc_epochs=20, top_k_emerge_test=8, max_rules_added_per_cycle=3,
                selection_margin_bits=1.0, seed=seed + 100, verbose=True,
            )
            ase = AdversarialSelfExtractor(ad, cfg).run(tr, va, initial_model=m_v2)
            m_v3 = ase.final_model
            new_kinds = [r.kind for r in m_v3.get_rules() if r.kind in ("macro_chain", "run_cap", "phase_token", "merged_ngram")]
            ev_v3 = evaluate_model_common(
                "D_v3_SelfAbstracted", ad, m_v3, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=18,
                extra_metrics={
                    "lifecycle_counts": ase.lifecycle_counts,
                    "self_abstract_rules_count": len(new_kinds),
                },
            )
            comp_evals[comp] = {"D_v2": ev_v2, "D_v3": ev_v3}
            models_v3[comp] = m_v3

            for tag, ev in [("D_v2", ev_v2), ("D_v3", ev_v3)]:
                ds = ev["independent_discriminators"]["summary"]
                print(
                    f"  [seed={seed} {comp:6s}] {tag:4s} | maxAUC={ds['max_auc']:.3f} neuralAUC={ds['max_neural_auc']:.3f} | "
                    f"testNLL={ev['test_mean_nll_bits']:.2f}b MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b, rules={ev['n_rules']})",
                    flush=True,
                )

        # 8-phrase passage composer persistence for D_v3_SelfAbstracted
        rng_g = np.random.default_rng(seed + 777)
        gm, gh = models_v3["Mozart"].sample(320, rng_g), models_v3["Haydn"].sample(320, rng_g)
        gen_pass8_nn = _passage_auc(nn_judge.predict_proba(shared.to_tensor(gm)), nn_judge.predict_proba(shared.to_tensor(gh)), k=8, seed=seed)
        gen_pass8_lr = _passage_auc(
            lr_judge.predict_proba(scaler.transform(shared.summary_features(gm)))[:, 1],
            lr_judge.predict_proba(scaler.transform(shared.summary_features(gh)))[:, 1],
            k=8, seed=seed + 1,
        )
        print(
            f"  [seed={seed}] 8-Phrase Composer Persistence: REAL(NN={real_pass8_nn:.3f}, LR={real_pass8_lr:.3f}) "
            f"| D_v3_SelfAbs(NN={gen_pass8_nn:.3f}, LR={gen_pass8_lr:.3f})",
            flush=True,
        )
        per_seed.append({
            "seed": seed,
            "real_pass8": {"nn": real_pass8_nn, "lr": real_pass8_lr},
            "gen_d_v3_pass8": {"nn": gen_pass8_nn, "lr": gen_pass8_lr},
            "evals": comp_evals,
        })
        p = os.path.join(OUT_DIR, "exp3a_music_v3_self_abstracted.json")
        with open(p + ".tmp", "w") as f:
            json.dump({"per_seed": per_seed}, f, indent=2)
        os.replace(p + ".tmp", p)

    agg = {}
    for comp in ["Mozart", "Haydn"]:
        agg[comp] = {}
        for k in ["D_v2", "D_v3"]:
            ms = [p["evals"][comp][k] for p in per_seed]
            agg[comp][k] = {
                "max_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_auc"] for m in ms])),
                "max_neural_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_neural_auc"] for m in ms])),
                "test_nll_mean": float(np.mean([m["test_mean_nll_bits"] for m in ms])),
                "model_bits_mean": float(np.mean([m["model_bits"] for m in ms])),
                "total_mdl_mean": float(np.mean([m["test_total_mdl_bits"] for m in ms])),
                "n_rules_mean": float(np.mean([m["n_rules"] for m in ms])),
            }
    agg["pass8_composer_persistence"] = {
        "real_nn_mean": float(np.mean([p["real_pass8"]["nn"] for p in per_seed])),
        "real_lr_mean": float(np.mean([p["real_pass8"]["lr"] for p in per_seed])),
        "d_v3_nn_mean": float(np.mean([p["gen_d_v3_pass8"]["nn"] for p in per_seed])),
        "d_v3_lr_mean": float(np.mean([p["gen_d_v3_pass8"]["lr"] for p in per_seed])),
    }
    p = os.path.join(OUT_DIR, "exp3a_music_v3_self_abstracted.json")
    with open(p + ".tmp", "w") as f:
        json.dump({"per_seed": per_seed, "aggregate": agg}, f, indent=2)
    os.replace(p + ".tmp", p)
    print("\n=== PHASE 3A AGGREGATE ===", json.dumps(agg, indent=2), flush=True)
    return {"per_seed": per_seed, "aggregate": agg}


if __name__ == "__main__":
    run_phase3a_music_self_abstract()
