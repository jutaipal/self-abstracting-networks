"""Experiment 8: Music Canonical Layer-Cake Ur-Autoseed — Peeling All the Way to the Exact
Conformal Rademacher Sampling-Error Floor + 1-Bit Crystal/Fluid Val-MDL Gate!

Uses the newly merged `autoseed_graph.layer_cake` (`cmi_screen_multiclass` with exact conformal
finite-sample FWER + `crystal_fluid_mdl_gate`) on Mozart (17 Test mvts) & Haydn (45 Test mvts):
  1. Removes the artificial `max_layers=6` cap from Exp 7A (peels up to `max_layers=35`) to
     discover the TRUE sampling-error / Val-MDL exhaustion point `(L*, K*, m*)` of classical music!
  2. Compares **Full-Floor CMI + Joint Back-Solve** against **Exp 7A (6 layers)** and **Exp 6 (1 layer)**.
  3. Applies the **1-bit Crystal + Fluid Val-MDL gate** (`ag.crystal_fluid_mdl_gate`), blending
     the compact Crystal Layer-Cake with the dense Fluid Markov tables (`F0_harm1, F4_iv1, F8_motif_copy`)
     ONLY when Val MDL beats the 5-bit gate overhead!
  4. Plugs the Full-Floor Crystal Layer-Cake directly into the Exp 1 2^10 -> 2^11 causal lattice
     to measure final wormhole barrier collapse and all-time global untouched Test MDL!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

AUTOSEED_GRAPH_DIR = "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"
if AUTOSEED_GRAPH_DIR not in sys.path:
    sys.path.insert(0, AUTOSEED_GRAPH_DIR)
import autoseed_graph as ag  # noqa: E402

from common import (
    find_local_minima,
    load_curated_pd_corpus,
)
from exp1_feature_lattice import (
    N_FACTORS,
    QUANT_STEP,
    FactorLibrary,
    _stream_nll_bits,
    assemble_full_lattice,
    concat_split,
    fit_stream_subsets,
    quantize_table,
)
from exp5a_lattice_wormholes import eval_11th_bridge_fast
from exp7a_music_layer_cake import (
    build_candidate_pool_features,
    compute_layer_cake_model_bits,
    fit_joint_layer_weights,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 20261229


def run_full_floor_layer_cake(
    specs: List[dict],
    tr_base_h: np.ndarray, tr_base_v: np.ndarray,
    va_base_h: np.ndarray, va_base_v: np.ndarray,
    te_base_h: np.ndarray, te_base_v: np.ndarray,
    Fh_tr: np.ndarray, Fv_tr: np.ndarray,
    Fh_va: np.ndarray, Fv_va: np.ndarray,
    Fh_te: np.ndarray, Fv_te: np.ndarray,
    tr: dict, va: dict, te: dict,
    max_layers: int = 35,
    per_layer_k: int = 4,
) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Peels CMI Layer-Cake using `autoseed_graph.cmi_screen_multiclass` (exact conformal FWER)
    all the way until remaining CMI hits the sampling-error / Val-MDL floor!"""
    M = len(specs)
    rule_costs = np.array([sp["rule_bits"] + 8.0 for sp in specs], dtype=np.float64)

    active_ids: List[int] = []
    wh = np.zeros(0, dtype=np.float64)
    wv = np.zeros(0, dtype=np.float64)

    lg_h_tr, lg_v_tr = tr_base_h.copy(), tr_base_v.copy()
    lg_h_va, lg_v_va = va_base_h.copy(), va_base_v.copy()
    lg_h_te, lg_v_te = te_base_h.copy(), te_base_v.copy()

    base_va_bits = _stream_nll_bits(va_base_h, va["harm"]) + _stream_nll_bits(va_base_v, va["iv"])
    base_te_bits = _stream_nll_bits(te_base_h, te["harm"]) + _stream_nll_bits(te_base_v, te["iv"])
    best_va_mdl = base_va_bits

    history = []
    stop_reason = "max_layers_reached"

    for layer in range(1, max_layers + 1):
        # Exact conformal multiclass CMI screening via `autoseed_graph.cmi_screen_multiclass`!
        scr_h = ag.cmi_screen_multiclass(
            lg_h_tr, Fh_tr, tr["harm"], set(active_ids),
            n_null=19, alpha=0.05, seed=SEED + 101 * layer,
        )
        scr_v = ag.cmi_screen_multiclass(
            lg_v_tr, Fv_tr, tr["iv"], set(active_ids),
            n_null=19, alpha=0.05, seed=SEED + 101 * layer + 50,
        )
        cmi_tot = scr_h["cmi_bits"] + scr_v["cmi_bits"]
        floor_tot = float(scr_h["floor_bits"] + scr_v["floor_bits"])
        net_scores = cmi_tot - np.maximum(rule_costs, floor_tot)
        for m in active_ids:
            net_scores[m] = -1e18

        order = np.argsort(-net_scores)
        picked = []
        for idx in order:
            idx = int(idx)
            if idx in active_ids or net_scores[idx] <= 0.0:
                break
            picked.append(idx)
            if len(picked) >= per_layer_k:
                break

        if not picked:
            stop_reason = f"cmi_conformal_sampling_floor_at_layer_{layer}"
            break

        cand_ids = active_ids + picked
        cand_wh, cand_wv = fit_joint_layer_weights(
            tr_base_h, tr_base_v, Fh_tr, Fv_tr, tr["harm"], tr["iv"],
            cand_ids, frozen_prefix_n=0,
        )

        # Explaining-away pruning
        keep = [j for j in range(len(cand_ids)) if abs(cand_wh[j]) > 1e-9 or abs(cand_wv[j]) > 1e-9]
        n_pruned = len(cand_ids) - len(keep)
        if n_pruned > 0 and keep:
            cand_ids = [cand_ids[j] for j in keep]
            cand_wh, cand_wv = fit_joint_layer_weights(
                tr_base_h, tr_base_v, Fh_tr, Fv_tr, tr["harm"], tr["iv"],
                cand_ids, frozen_prefix_n=0,
            )

        m_bits = compute_layer_cake_model_bits(cand_ids, cand_wh, cand_wv, specs)
        dh_va = np.tensordot(Fh_va[:, cand_ids, :], cand_wh, axes=([1], [0]))
        dv_va = np.tensordot(Fv_va[:, cand_ids, :], cand_wv, axes=([1], [0]))
        va_mdl = _stream_nll_bits(va_base_h + dh_va, va["harm"]) + _stream_nll_bits(va_base_v + dv_va, va["iv"]) + m_bits

        if va_mdl >= best_va_mdl - 1.0:
            stop_reason = f"val_mdl_exhaustion_at_layer_{layer}"
            break

        active_ids, wh, wv = cand_ids, cand_wh, cand_wv
        best_va_mdl = va_mdl
        dh_tr = np.tensordot(Fh_tr[:, active_ids, :], wh, axes=([1], [0]))
        dv_tr = np.tensordot(Fv_tr[:, active_ids, :], wv, axes=([1], [0]))
        dh_te = np.tensordot(Fh_te[:, active_ids, :], wh, axes=([1], [0]))
        dv_te = np.tensordot(Fv_te[:, active_ids, :], wv, axes=([1], [0]))
        lg_h_tr, lg_v_tr = tr_base_h + dh_tr, tr_base_v + dv_tr
        lg_h_va, lg_v_va = va_base_h + dh_va, va_base_v + dv_va
        lg_h_te, lg_v_te = te_base_h + dh_te, te_base_v + dv_te

        te_mdl = _stream_nll_bits(lg_h_te, te["harm"]) + _stream_nll_bits(lg_v_te, te["iv"]) + m_bits
        history.append(dict(
            layer=layer,
            n_active=len(active_ids),
            n_pruned=n_pruned,
            model_bits=round(m_bits, 1),
            conformal_floor_bits=round(floor_tot, 1),
            top_cmi_bits=round(float(cmi_tot[picked[0]]), 1),
            val_mdl_gain=round(base_va_bits - va_mdl, 1),
            test_mdl_gain=round(base_te_bits - te_mdl, 1),
            added=[specs[i]["name"] for i in picked],
        ))
        print(
            f"    L{layer:02d}: rules={len(active_ids):2d} (pruned={n_pruned}) m={m_bits:6.1f}b | "
            f"topCMI={cmi_tot[picked[0]]:7.1f}b vs floor={floor_tot:4.1f}b | "
            f"ValGain={base_va_bits - va_mdl:+8.1f}b | TestGain={base_te_bits - te_mdl:+8.1f}b",
            flush=True,
        )

    final_m = compute_layer_cake_model_bits(active_ids, wh, wv, specs) if active_ids else 0.0
    dh_tr = lg_h_tr - tr_base_h
    dv_tr = lg_v_tr - tr_base_v
    dh_va = lg_h_va - va_base_h
    dv_va = lg_v_va - va_base_v
    dh_te = lg_h_te - te_base_h
    dv_te = lg_v_te - te_base_v

    te_mdl_final = _stream_nll_bits(lg_h_te, te["harm"]) + _stream_nll_bits(lg_v_te, te["iv"]) + final_m
    va_mdl_final = _stream_nll_bits(lg_h_va, va["harm"]) + _stream_nll_bits(lg_v_va, va["iv"]) + final_m

    summ = dict(
        n_layers_built=len(history),
        stop_reason=stop_reason,
        n_active_rules=len(active_ids),
        model_bits=round(final_m, 1),
        standalone_val_mdl_gain=round(base_va_bits - va_mdl_final, 1),
        standalone_test_mdl_gain=round(base_te_bits - te_mdl_final, 1),
        selected_rules=[specs[i]["name"] for i in active_ids],
        history=history,
    )
    return summ, dh_tr, dv_tr, dh_va, dv_va, dh_te, dv_te, final_m


def run_composer(composer: str) -> dict:
    t0 = time.time()
    print(f"\n================ EXPERIMENT 8 (FULL-FLOOR LAYER-CAKE + 1-BIT CRYSTAL/FLUID): {composer} ================", flush=True)
    splits, _ = load_curated_pd_corpus(composer)
    tr_mvs, va_mvs, te_mvs = splits["train"], splits["val"], splits["test"]
    tr, va, te = concat_split(tr_mvs), concat_split(va_mvs), concat_split(te_mvs)

    lib = FactorLibrary(tr, alpha=2.0)
    tr_lg, va_lg, te_lg = lib.eval_factor_logits(tr), lib.eval_factor_logits(va), lib.eval_factor_logits(te)

    # Exact baseline 1,024 lattice
    base_stream_res = {}
    for st, y_key in (("harm", "harm"), ("dur", "dur"), ("iv", "iv")):
        ev_map = {
            "val": (va_lg[st][0], va_lg[st][1], va[y_key]),
            "test": (te_lg[st][0], te_lg[st][1], te[y_key]),
        }
        base_stream_res[st], _ = fit_stream_subsets(tr_lg[st][0], tr_lg[st][1], tr[y_key], ev_map)
    base_m, base_r = assemble_full_lattice(lib, base_stream_res, ["train", "val", "test"])
    base_tot = base_m + base_r["test"]
    g_orig = int(np.argmin(base_tot))
    mins_orig = find_local_minima(base_tot, N_FACTORS, radius=1)
    trapped_orig = [m for m in mins_orig if float(base_tot[m]) > float(base_tot[g_orig]) + 1e-6]

    specs, Fh_tr, Fv_tr = build_candidate_pool_features(tr_mvs)
    _, Fh_va, Fv_va = build_candidate_pool_features(va_mvs)
    _, Fh_te, Fv_te = build_candidate_pool_features(te_mvs)

    summ, dh_tr, dv_tr, dh_va, dv_va, dh_te, dv_te, m_bits = run_full_floor_layer_cake(
        specs,
        tr_lg["harm"][0], tr_lg["iv"][0],
        va_lg["harm"][0], va_lg["iv"][0],
        te_lg["harm"][0], te_lg["iv"][0],
        Fh_tr, Fv_tr, Fh_va, Fv_va, Fh_te, Fv_te,
        tr, va, te,
        max_layers=35, per_layer_k=4,
    )

    # Test 1-bit Crystal + Fluid Val-MDL Gate (`autoseed_graph.crystal_fluid_mdl_gate`)!
    # Crystal = Full-Floor Layer-Cake; Fluid = compact dense local Markov + copy (F0_harm1 + F5_step_rev + F8_motif_copy)
    fluid_h_va = va_lg["harm"][0] + va_lg["harm"][1][0]  # F0_harm1
    fluid_h_te = te_lg["harm"][0] + te_lg["harm"][1][0]
    fluid_v_va = va_lg["iv"][0] + 0.7 * va_lg["iv"][1][1] + 0.7 * va_lg["iv"][1][4]  # F5_step_rev + F8_motif_copy
    fluid_v_te = te_lg["iv"][0] + 0.7 * te_lg["iv"][1][1] + 0.7 * te_lg["iv"][1][4]

    gate_h = ag.crystal_fluid_mdl_gate(va_lg["harm"][0] + dh_va, fluid_h_va, va["harm"], multiclass=True)
    gate_v = ag.crystal_fluid_mdl_gate(va_lg["iv"][0] + dv_va, fluid_v_va, va["iv"], multiclass=True)

    # Evaluate gated blend on untouched Test
    crys_h_te = te_lg["harm"][0] + dh_te
    crys_v_te = te_lg["iv"][0] + dv_te
    blend_h_te = (1.0 - gate_h["alpha"]) * crys_h_te + gate_h["alpha"] * fluid_h_te
    blend_v_te = (1.0 - gate_v["alpha"]) * crys_v_te + gate_v["alpha"] * fluid_v_te
    crys_te_resid = _stream_nll_bits(crys_h_te, te["harm"]) + _stream_nll_bits(crys_v_te, te["iv"])
    blend_te_resid = _stream_nll_bits(blend_h_te, te["harm"]) + _stream_nll_bits(blend_v_te, te["iv"])
    extra_fluid_bits = (lib.table_bits[0] + 5.0 if gate_h["use_fluid"] else 1.0) + (
        lib.table_bits[5] + lib.table_bits[8] + 5.0 if gate_v["use_fluid"] else 1.0
    )

    # Full 2^10 -> 2^11 wormhole & global MDL audit
    w_res = eval_11th_bridge_fast(
        lib, base_stream_res, base_m, base_r["val"], base_r["test"],
        tr_lg, va_lg, te_lg, tr, va, te,
        "FullFloor_CMI_LayerCake", m_bits,
        {"harm": dh_tr, "iv": dv_tr},
        {"harm": dh_va, "iv": dv_va},
        {"harm": dh_te, "iv": dv_te},
        trapped_orig, g_orig,
    )
    w_res.pop("_arrays", None)

    print(
        f"  [SUMMARY {composer}] Stopped at L={summ['n_layers_built']} ({summ['n_active_rules']} rules, m={m_bits:.1f}b, reason={summ['stop_reason']})\n"
        f"    Standalone Test Gain = {summ['standalone_test_mdl_gain']:+.1f}b | "
        f"Lattice Global Gain = {w_res['new_global_gain_bits']:+.1f}b (ValSel={w_res['val_selected_gain_bits']:+.1f}b, NewGlobal={w_res['new_global_bits']:.1f}b)\n"
        f"    H1 Barrier: {w_res['mean_barrier_before']:.1f}b -> {w_res['mean_barrier_after_to_new_global']:.1f}b "
        f"(-{w_res['mean_barrier_reduction_pct']:.1f}%, 0b={w_res['n_lms_zero_barrier']}/{w_res['n_lms_total']}) | Trapped={w_res['n_trapped_r1_after']}\n"
        f"    1-Bit Crystal/Fluid Gate: harm={gate_h['use_fluid']}(a={gate_h['alpha']}), iv={gate_v['use_fluid']}(a={gate_v['alpha']}) | "
        f"Test resid drop={crys_te_resid - blend_te_resid:+.1f}b (extra fluid m={extra_fluid_bits:.1f}b, net={(crys_te_resid - blend_te_resid) - extra_fluid_bits:+.1f}b)",
        flush=True,
    )

    return dict(
        composer=composer,
        baseline_global_bits=round(float(base_tot[g_orig]), 2),
        full_floor_layer_cake=summ,
        lattice_wormhole=w_res,
        crystal_fluid_gates=dict(
            harm=gate_h,
            iv=gate_v,
            test_resid_drop_bits=round(crys_te_resid - blend_te_resid, 2),
            extra_fluid_bits=round(extra_fluid_bits, 1),
            net_test_mdl_gain_bits=round((crys_te_resid - blend_te_resid) - extra_fluid_bits, 2),
        ),
        runtime_sec=round(time.time() - t0, 2),
    )


def main():
    out = {}
    for comp in ("Mozart", "Haydn"):
        out[comp] = run_composer(comp)
    path = os.path.join(OUT_DIR, "exp8_music_full_floor_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 8 results to {path}", flush=True)


if __name__ == "__main__":
    main()
