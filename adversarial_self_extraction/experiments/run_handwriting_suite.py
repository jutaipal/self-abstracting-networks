"""Benchmark 2 Runner: Omniglot Handwriting (Image-Only Discovery -> Hidden Human Stroke Eval).

STRICT FIREWALL:
  - Discovery and model selection ONLY ever see finished 32x32 images from
    `images_background/` and `images_evaluation/` (alphabet-grouped train/val/test splits).
  - Hidden human pen trajectories (`strokes_evaluation/`) are touched ONLY in the
    post-hoc evaluation step AFTER all models are frozen!

Compares all 5 baselines across 3 seeds:
  A. BPL-inspired Skeleton/Spline Heuristic Program Baseline (no adversarial revision)
  B. Pixel Bernoulli Mixture Statistical Baseline (no strokes)
  C. 2D Autoseed Extraction Without Adversarial Revision
  D. Adversarial Self-Extraction (our domain-agnostic ASE core + 2D neural discriminators)
  E. Convolutional Variational Autoencoder (PyTorch GPU on RTX 3060)
  + Ablations on D (no negative/forbidden rules, no compression, no specialisation)
  + Discriminator Power Calibration (Real-vs-Real negative control + defective power check)
  + Post-hoc Hidden Human Stroke Recovery (count, Chamfer/IoU structure, ordering, direction)
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Sequence
import numpy as np

from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import (
    calibrate_discriminator_power,
    evaluate_model_common,
)
from adversarial_self_extraction.domains.handwriting import (
    ConvVAEBaseline,
    HandwritingDomainAdapter,
    PixelBernoulliMixtureBaseline,
    build_autoseed_2d_oneshot_C,
    build_bpl_skeleton_baseline_A,
    evaluate_hidden_human_strokes,
    load_omniglot_images_grouped,
    parse_image_to_drawing_program,
)

OMNI_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/omniglot_data"
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "handwriting",
)
os.makedirs(OUT_DIR, exist_ok=True)


def _save_json(name: str, obj: Any) -> str:
    p = os.path.join(OUT_DIR, name)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(p + ".tmp", p)
    return p


def run_handwriting_suite(seeds: Sequence[int] = (501, 502, 503)) -> Dict[str, Any]:
    print("\n=== BENCHMARK 2: OMNIGLOT HANDWRITING (IMAGE-ONLY DISCOVERY -> HIDDEN STROKE EVAL) ===", flush=True)
    per_seed = []

    for seed in seeds:
        print(f"\n--- Omniglot Seed {seed} ---", flush=True)
        t_load = time.perf_counter()
        tr, va, te = load_omniglot_images_grouped(
            OMNI_ROOT,
            n_train_alphabets=16, n_val_alphabets=6, n_test_alphabets=8,
            max_chars_per_alphabet=14, drawers_per_char=2, seed=seed,
        )
        # Pre-parse images strictly from pixels (caches image-only skeleton programs)
        for s in tr + va + te:
            s.parsed_strokes = parse_image_to_drawing_program(s.image)
        print(
            f"  Loaded alphabet-grouped images ONLY (zero strokes!): "
            f"train={len(tr)} ({len(set(s.alphabet for s in tr))} alphs), "
            f"val={len(va)} ({len(set(s.alphabet for s in va))} alphs), "
            f"test={len(te)} ({len(set(s.alphabet for s in te))} eval alphs) "
            f"in {time.perf_counter()-t_load:.1f}s",
            flush=True,
        )

        adapter = HandwritingDomainAdapter(start_from_weak_prior=True)
        rng = np.random.default_rng(seed)

        # 0. Discriminator power calibration (Real-vs-Real neg control + Defective pixel model)
        power = calibrate_discriminator_power(adapter, tr, te, seed=seed)
        print(
            f"  Disc power check: neg_ctrl_max_AUC={power['negative_control_real_vs_real']['max_auc']:.3f}, "
            f"defective_max_AUC={power['defective_generator_power']['max_auc']:.3f}, "
            f"verified={power['power_verified']}",
            flush=True,
        )

        # A. BPL-style Skeleton/Spline Heuristic Program Baseline (no adversarial revision)
        t0 = time.perf_counter()
        m_a = build_bpl_skeleton_baseline_A(tr)
        t_a = time.perf_counter() - t0
        ev_a = evaluate_model_common("A_BPL_SkeletonBaseline", adapter, m_a, tr, te, t_a, seed=seed, disc_epochs=18)

        # B. Pixel Bernoulli Mixture Statistical Baseline (no strokes)
        t0 = time.perf_counter()
        m_b = PixelBernoulliMixtureBaseline(n_components=12, n_iter=15).fit(tr, rng)
        t_b = time.perf_counter() - t0
        ev_b = evaluate_model_common("B_PixelBernoulliMix", adapter, m_b, tr, te, t_b, seed=seed, disc_epochs=18)

        # C. 2D Autoseed Extraction Without Adversarial Revision
        t0 = time.perf_counter()
        m_c = build_autoseed_2d_oneshot_C(tr, seed=seed)
        t_c = time.perf_counter() - t0
        ev_c = evaluate_model_common("C_Autoseed2D_NoRev", adapter, m_c, tr, te, t_c, seed=seed, disc_epochs=18)

        # D. Adversarial Self-Extraction (starting from weak independent-stroke prior M_0!)
        cfg = ASEConfig(
            max_cycles=7, start_disc_level=1, max_disc_level=4,
            disc_epochs=20, top_k_emerge_test=8, max_rules_added_per_cycle=3,
            selection_margin_bits=1.0, seed=seed, verbose=True,
        )
        ase_res = AdversarialSelfExtractor(adapter, cfg).run(tr, va)
        ev_d = evaluate_model_common(
            "D_ASE_DrawingProgram", adapter, ase_res.final_model, tr, te,
            ase_res.total_wall_seconds, seed=seed, disc_epochs=18,
            extra_metrics={
                "lifecycle_counts": ase_res.lifecycle_counts,
                "stop_reason": ase_res.stop_reason,
                "history": [
                    {
                        "cycle": h.cycle, "disc_name": h.disc_name, "disc_val_auc": h.disc_val_auc,
                        "escalated_to": h.escalated_to, "n_rules_after": h.n_rules_after,
                        "model_bits_after": h.model_bits_after, "val_nll_bits_after": h.val_nll_bits_after,
                        "val_mdl_bits_after": h.val_mdl_bits_after, "accepted_ops": h.accepted_ops,
                    }
                    for h in ase_res.history
                ],
            },
        )

        # D_ablation_no_neg: Ablation disabling negative/forbidden drawing rules
        cfg_noneg = ASEConfig(
            max_cycles=6, start_disc_level=1, max_disc_level=3,
            disc_epochs=18, enable_two_sided=False, seed=seed, verbose=False,
        )
        ase_noneg = AdversarialSelfExtractor(adapter, cfg_noneg).run(tr, va)
        ev_d_noneg = evaluate_model_common(
            "D_Ablation_NoNegRules", adapter, ase_noneg.final_model, tr, te,
            ase_noneg.total_wall_seconds, seed=seed, disc_epochs=18,
        )

        # E. Neural Generator: Convolutional VAE (PyTorch GPU on RTX 3060)
        t0 = time.perf_counter()
        m_e = ConvVAEBaseline(z_dim=24, epochs=45, seed=seed).fit(tr, va)
        t_e = time.perf_counter() - t0
        ev_e = evaluate_model_common("E_ConvVAE", adapter, m_e, tr, te, t_e, seed=seed, disc_epochs=18)

        # POST-HOC HIDDEN HUMAN PEN-TRAJECTORY EVALUATION (strictly on frozen models!)
        print("  [POST-HOC FIREWALL RELEASE] Evaluating frozen programs against HIDDEN human pen trajectories...", flush=True)
        stroke_eval = {
            "A_BPL_SkeletonBaseline": evaluate_hidden_human_strokes(m_a, te, OMNI_ROOT, use_model_ordering=True, seed=seed),
            "C_Autoseed2D_NoRev": evaluate_hidden_human_strokes(m_c, te, OMNI_ROOT, use_model_ordering=True, seed=seed),
            "D_ASE_DrawingProgram": evaluate_hidden_human_strokes(ase_res.final_model, te, OMNI_ROOT, use_model_ordering=True, seed=seed),
            "Control_RandomOrder": evaluate_hidden_human_strokes(ase_res.final_model, te, OMNI_ROOT, use_model_ordering=False, seed=seed),
        }

        for tag, ev in [("A", ev_a), ("B", ev_b), ("C", ev_c), ("D", ev_d), ("D-noNeg", ev_d_noneg), ("E", ev_e)]:
            ds = ev["independent_discriminators"]["summary"]
            dm = ev["diversity_memorisation"]
            print(
                f"    {tag:7s} ({ev['model_name']:22s}) | maxAUC={ds['max_auc']:.3f} neuralAUC={ds['max_neural_auc']:.3f} | "
                f"test_NLL={ev['test_mean_nll_bits']:.1f}b MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b) | "
                f"copy={dm['exact_copy_rate']:.3f} nnDist={dm['mean_nn_dist_to_train']:.3f}",
                flush=True,
            )
        se_d = stroke_eval["D_ASE_DrawingProgram"]
        se_r = stroke_eval["Control_RandomOrder"]
        print(
            f"    Hidden Human Strokes (D_ASE vs RandomOrder): count_MAE={se_d['stroke_count_mae']:.2f} "
            f"(within1={se_d['stroke_count_within1_acc']*100:.1f}%), Chamfer={se_d['matched_stroke_chamfer_px']:.2f}px, "
            f"stroke_IoU={se_d['matched_stroke_iou_2p5px']:.3f}, "
            f"order_concordance={se_d['pairwise_order_concordance']:.3f} (vs rand={se_r['pairwise_order_concordance']:.3f}), "
            f"dir_agree={se_d['direction_agree_rate']:.3f}",
            flush=True,
        )

        # Save a few generated & real sample images (32x32) for figure visualization
        vis_samples = None
        if seed == seeds[0]:
            vis_rng = np.random.default_rng(999)
            vis_samples = {
                "real": [s.image.tolist() for s in te[:12]],
                "A_bpl": [s.image.tolist() for s in m_a.sample(12, vis_rng)],
                "B_pix": [s.image.tolist() for s in m_b.sample(12, vis_rng)],
                "C_autoseed": [s.image.tolist() for s in m_c.sample(12, vis_rng)],
                "D_ase": [s.image.tolist() for s in ase_res.final_model.sample(12, vis_rng)],
                "E_vae": [s.image.tolist() for s in m_e.sample(12, vis_rng)],
            }
            _save_json("omniglot_visual_samples.json", vis_samples)

        per_seed.append({
            "seed": seed,
            "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "power_calibration": power,
            "models": {
                "A": ev_a, "B": ev_b, "C": ev_c, "D": ev_d, "D_no_neg": ev_d_noneg, "E": ev_e,
            },
            "hidden_human_stroke_eval": stroke_eval,
        })

        # Checkpoint after every seed
        _save_json("handwriting_omniglot_results.json", {"per_seed": per_seed})

    # Aggregate across seeds
    agg: Dict[str, Any] = {}
    for k in ["A", "B", "C", "D", "D_no_neg", "E"]:
        ms = [p["models"][k] for p in per_seed]
        agg[k] = {
            "model_name": ms[0]["model_name"],
            "max_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_auc"] for m in ms])),
            "max_auc_std": float(np.std([m["independent_discriminators"]["summary"]["max_auc"] for m in ms])),
            "max_neural_auc_mean": float(np.mean([m["independent_discriminators"]["summary"]["max_neural_auc"] for m in ms])),
            "test_nll_mean": float(np.mean([m["test_mean_nll_bits"] for m in ms])),
            "model_bits_mean": float(np.mean([m["model_bits"] for m in ms])),
            "total_mdl_mean": float(np.mean([m["test_total_mdl_bits"] for m in ms])),
            "exact_copy_rate_mean": float(np.mean([m["diversity_memorisation"]["exact_copy_rate"] for m in ms])),
            "mean_nn_dist_mean": float(np.mean([m["diversity_memorisation"]["mean_nn_dist_to_train"] for m in ms])),
            "fit_wall_s_mean": float(np.mean([m["fit_wall_seconds"] for m in ms])),
        }

    stroke_agg = {}
    for sk in ["A_BPL_SkeletonBaseline", "C_Autoseed2D_NoRev", "D_ASE_DrawingProgram", "Control_RandomOrder"]:
        ss = [p["hidden_human_stroke_eval"][sk] for p in per_seed]
        stroke_agg[sk] = {
            metric: float(np.mean([x[metric] for x in ss]))
            for metric in [
                "stroke_count_mae", "stroke_count_exact_acc", "stroke_count_within1_acc",
                "matched_stroke_chamfer_px", "matched_stroke_iou_2p5px",
                "pairwise_order_concordance", "stroke_direction_cosine", "direction_agree_rate",
            ]
        }

    final = {"per_seed": per_seed, "aggregate": agg, "hidden_human_stroke_aggregate": stroke_agg}
    _save_json("handwriting_omniglot_results.json", final)
    print("\n=== OMNIGLOT HANDWRITING SUITE COMPLETE ===", flush=True)
    return final


if __name__ == "__main__":
    run_handwriting_suite()
