"""Direct Information-Theoretic Test of Low-Layer PWM Variant Masking:
Does Early PWM Matching Mask Exact k-mer Sub-Variants Needed by Later Layers?

Directly tests the user's exact hypothesis via the Mutual Information Chain Rule:
    I(Exact k-mer S_t ; Target Y) = I(PWM M_t ; Y)  +  I(Exact k-mer S_t ; Y | PWM M_t)
                                    [Retained]          [MASKED by early PWM!]

For every discovered non-homotypic Musical PWM M_t (k=4 core, <=1 mismatch cloud):
  1. Condition STRICTLY on all occurrences where PWM M_t fires (`M_t = m`).
  2. Measure Conditional Mutual Information `I(S_t ; Y | M_t)` — whether the SPECIFIC exact
     k-mer variant `S_t` inside PWM `M_t`'s match cloud STILL predicts:
       (a) Downstream note `X_{t+W+d}` (for d = 0, 1, 4, 8, 16, 32 notes after the PWM!)
       (b) Next downstream PWM `M_{t+8}` & `M_{t+16}` ("masking what was represented from
           other PWM features later" — literally the user's exact prediction!)
       (c) Style / Guitarist / Composer identity `C`
  3. Calibrate EVERY `I(S_t ; Y | M_t)` against a strict **Within-PWM Permutation Null**
     (permuting exact variant labels `S_t` ONLY inside each fixed PWM cloud `M_t = m`, so
     the null has exact finite-sample bias and zero leak!).
  4. Identify concrete musical examples of:
       - **High-Masking PWMs** (where early PWM merging destroys real causal sub-variants ->
         must NOT merge early; keep sparse k-mers / split via downstream CMI!)
       - **Low-Masking PWMs** (true exchangeable synonyms -> PWM pooling is nearly lossless!)
"""

import glob
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive")
from signed_recursive_autoseed.g3_guitarist_autoseed_map_and_duels import (
    BITMIDI_DIR, extract_lead_guitar_from_midi, load_wjazzd_metheny,
)
from signed_recursive_autoseed.music_autoseed_pwm_and_shards import (
    A, ALPH_LABELS, ivs_to_alph, markov1_model, discover_autoseed_pwms,
)
from signed_recursive_autoseed.g4_world_summit_v3_pwm_shards_layer_cake import (
    is_homotypic_zero_pwm,
)

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-music-kolmogorov/adversarial_self_abstractor/particular/music_demo")
from common import load_curated_pd_corpus

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/pwm_variant_masking_cmi"
os.makedirs(OUT_DIR, exist_ok=True)


def discrete_mi(xs: np.ndarray, ys: np.ndarray, nx: int, ny: int) -> float:
    """Raw plug-in Mutual Information I(X; Y) in bits."""
    if len(xs) < 2:
        return 0.0
    j = np.bincount(xs * ny + ys, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
    tot = j.sum()
    if tot <= 0:
        return 0.0
    p = j / tot
    pa = p.sum(axis=1, keepdims=True)
    pb = p.sum(axis=0, keepdims=True)
    nz = p > 0
    return float(max(0.0, np.sum(p[nz] * np.log2(p[nz] / np.maximum((pa @ pb)[nz], 1e-12)))))


def chain_rule_masking_audit(
    m_ids: np.ndarray,
    var_ids: np.ndarray,
    targets: np.ndarray,
    n_m: int,
    n_y: int,
    n_perm: int = 25,
    seed: int = 42,
) -> dict:
    """Computes exact bias-corrected (within-PWM permutation-subtracted!) Chain Rule decomposition:
         I_tot(S ; Y) = I(M ; Y) + I(S ; Y | M)
       where S = (M, var_in_M) is the exact k-mer variant inside PWM M!
       Returns retained bits, masked bits, % masked, permutation Z-score, and per-PWM masking!"""
    rng = np.random.default_rng(seed)
    N = len(m_ids)

    # 1. Retained by PWM alone: I(M ; Y) minus permutation null
    raw_i_my = discrete_mi(m_ids, targets, n_m, n_y)
    null_my = [discrete_mi(m_ids, rng.permutation(targets), n_m, n_y) for _ in range(n_perm)]
    i_my_corr = max(0.0, raw_i_my - float(np.mean(null_my)))

    # 2. Masked inside PWM clouds: I(S ; Y | M) = sum_m P(M=m) * I(var_in_m ; Y | M=m)
    #    Calibrate EACH cloud with exact within-PWM permutations of var_ids!
    raw_cmi = 0.0
    null_cmi_draws = np.zeros(n_perm, dtype=np.float64)
    per_pwm = []

    for m in range(n_m):
        idx = np.flatnonzero(m_ids == m)
        nm = len(idx)
        if nm < 20:
            continue
        vm = var_ids[idx]
        ym = targets[idx]
        # Remap observed variants in this cloud to compact 0..V-1
        uniq_v, vm_c = np.unique(vm, return_inverse=True)
        V = len(uniq_v)
        if V < 2:
            continue
        w_m = nm / float(N)
        mi_obs_m = discrete_mi(vm_c, ym, V, n_y)
        raw_cmi += w_m * mi_obs_m

        null_m = np.empty(n_perm, dtype=np.float64)
        for r in range(n_perm):
            null_m[r] = discrete_mi(rng.permutation(vm_c), ym, V, n_y)
        null_cmi_draws += w_m * null_m
        mu_m, sd_m = float(np.mean(null_m)), float(np.std(null_m)) + 1e-6
        per_pwm.append(dict(
            pwm_idx=m,
            n_hits=int(nm),
            n_variants=int(V),
            masked_bits_corr=round(max(0.0, mi_obs_m - mu_m), 4),
            z_mask=round((mi_obs_m - mu_m) / sd_m, 2),
        ))

    null_mu = float(np.mean(null_cmi_draws))
    null_sd = float(np.std(null_cmi_draws)) + 1e-6
    cmi_corr = max(0.0, raw_cmi - null_mu)
    z_tot = (raw_cmi - null_mu) / null_sd
    tot_corr = i_my_corr + cmi_corr
    pct_masked = (100.0 * cmi_corr / tot_corr) if tot_corr > 1e-6 else 0.0

    return dict(
        n_samples=int(N),
        pwm_retained_bits=round(i_my_corr, 4),
        pwm_masked_bits=round(cmi_corr, 4),
        total_kmer_bits=round(tot_corr, 4),
        pct_masked_by_early_pwm=round(pct_masked, 1),
        masking_z_score=round(float(z_tot), 2),
        per_pwm=per_pwm,
    )


def run_masking_experiment(name: str, seqs: List[np.ndarray], labels: np.ndarray, n_classes: int, k_core: int = 4) -> dict:
    print(f"\n================ PWM VARIANT-MASKING CMI TEST: {name} ================", flush=True)
    bg_u, bg_t = markov1_model(seqs)
    rng = np.random.default_rng(77)
    c_u = np.cumsum(bg_u); c_t = np.cumsum(bg_t, axis=1)
    null_seqs = []
    for s in seqs[:80]:
        syn = np.empty(len(s), dtype=np.uint8)
        cur = min(A - 1, int(np.searchsorted(c_u, rng.random())))
        syn[0] = cur
        for i in range(1, len(s)):
            cur = min(A - 1, int(np.searchsorted(c_t[cur], rng.random())))
            syn[i] = cur
        null_seqs.append(syn)

    # Discover top M=16 non-homotypic Huddinge-1 k=4 Autoseed PWMs (no shard over-widening so k=4 clouds are dense!)
    pwms_raw = discover_autoseed_pwms(seqs, null_seqs, k_core=k_core, max_pwms=40, extend_shards=False, min_pos_count=20)
    pwms = [m for m in pwms_raw if not is_homotypic_zero_pwm(m)][:16]
    M = len(pwms)
    cons_mat = np.array([[ALPH_LABELS.index(x) for x in m["seed"]] for m in pwms], dtype=np.uint8)  # (M, k)
    print(f"  Testing M={M} non-homotypic k={k_core} Autoseed PWMs (<=1 mismatch cloud per PWM!)", flush=True)

    # Scan every sequence: at every position t where a k-mer matches a PWM within <= 1 mismatch,
    # record:
    #   - pwm_id[t] in {0..M-1} (nearest matching PWM, or -1 if no PWM matches)
    #   - exact_kmer_id[t] = integer encoding of the exact k-mer S_t (base-A, 0..A^k-1)
    powers = (A ** np.arange(k_core - 1, -1, -1, dtype=np.int32))
    all_seq_mids = []
    all_seq_kids = []
    for s in seqs:
        if len(s) < k_core + 2:
            all_seq_mids.append(np.full(len(s), -1, dtype=np.int32))
            all_seq_kids.append(np.zeros(len(s), dtype=np.int32))
            continue
        w = np.lib.stride_tricks.sliding_window_view(s, k_core)  # (L-k+1, k)
        # Hamming distance to all M PWM seeds: (L-k+1, M)
        dists = np.sum(w[:, None, :] != cons_mat[None, :, :], axis=2)
        best_m = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(w)), best_m]
        mids = np.where(min_d <= 1, best_m, -1).astype(np.int32)
        kids = (w.astype(np.int32) @ powers).astype(np.int32)
        all_seq_mids.append(mids)
        all_seq_kids.append(kids)

    # Coverage check
    tot_pos = sum(len(x) for x in all_seq_mids)
    tot_hit = sum(int(np.sum(x >= 0)) for x in all_seq_mids)
    print(f"  PWM match coverage (<=1 mismatch): {tot_hit:,} / {tot_pos:,} positions ({100*tot_hit/max(1,tot_pos):.1f}%)", flush=True)

    # --- TEST A: Downstream Note Prediction (d = 0, 1, 4, 8, 16, 32 notes AFTER the k-mer!) ---
    downstream_notes = {}
    for d in (0, 1, 4, 8, 16, 32):
        ms, vs, ys = [], [], []
        for s, mids, kids in zip(seqs, all_seq_mids, all_seq_kids):
            max_t = min(len(mids), len(s) - k_core - d)
            if max_t <= 0:
                continue
            hit = np.flatnonzero(mids[:max_t] >= 0)
            if len(hit):
                ms.append(mids[hit])
                vs.append(kids[hit])
                ys.append(s[hit + k_core + d].astype(np.int32))
        res_d = chain_rule_masking_audit(np.concatenate(ms), np.concatenate(vs), np.concatenate(ys), M, A, n_perm=25, seed=100 + d)
        downstream_notes[f"after+{d}"] = res_d
        print(f"  [Downstream Note t+{k_core}+{d:2d}] PWM Retained={res_d['pwm_retained_bits']:.4f}b | "
              f"MASKED by PWM={res_d['pwm_masked_bits']:.4f}b ({res_d['pct_masked_by_early_pwm']:5.1f}% of k-mer signal! Z={res_d['masking_z_score']:+6.1f})", flush=True)

    # --- TEST B: Downstream PWM-to-PWM Prediction ("masking from OTHER PWM features later!") ---
    downstream_pwms = {}
    for gap in (4, 8, 16, 32):
        ms, vs, ys = [], [], []
        for mids, kids in zip(all_seq_mids, all_seq_kids):
            if len(mids) <= gap:
                continue
            # Both current position t AND later position t+gap match a PWM!
            ok = np.flatnonzero((mids[:-gap] >= 0) & (mids[gap:] >= 0))
            if len(ok):
                ms.append(mids[ok])
                vs.append(kids[ok])
                ys.append(mids[ok + gap])
        res_p = chain_rule_masking_audit(np.concatenate(ms), np.concatenate(vs), np.concatenate(ys), M, M, n_perm=25, seed=200 + gap)
        downstream_pwms[f"next_pwm+{gap}"] = res_p
        print(f"  [Later PWM M_{{t+{gap:2d}}}]     PWM Retained={res_p['pwm_retained_bits']:.4f}b | "
              f"MASKED by PWM={res_p['pwm_masked_bits']:.4f}b ({res_p['pct_masked_by_early_pwm']:5.1f}% of k-mer signal! Z={res_p['masking_z_score']:+6.1f})", flush=True)

    # --- TEST C: Guitarist / Composer Style Identity Masking ---
    ms_c, vs_c, ys_c = [], [], []
    for mids, kids, lbl in zip(all_seq_mids, all_seq_kids, labels):
        hit = np.flatnonzero(mids >= 0)
        if len(hit):
            ms_c.append(mids[hit]); vs_c.append(kids[hit])
            ys_c.append(np.full(len(hit), int(lbl), dtype=np.int32))
    res_cls = chain_rule_masking_audit(np.concatenate(ms_c), np.concatenate(vs_c), np.concatenate(ys_c), M, n_classes, n_perm=25, seed=300)
    print(f"  [Style/Artist Class C]   PWM Retained={res_cls['pwm_retained_bits']:.4f}b | "
          f"MASKED by PWM={res_cls['pwm_masked_bits']:.4f}b ({res_cls['pct_masked_by_early_pwm']:5.1f}% of k-mer signal! Z={res_cls['masking_z_score']:+6.1f})", flush=True)

    # Identify top HIGH-MASKING PWMs (where sub-variants strongly predict DIFFERENT next notes/PWMs!)
    # vs LOW-MASKING PWMs (true exchangeable synonyms!)
    per_next = downstream_notes["after+0"]["per_pwm"]
    per_next_sorted = sorted(per_next, key=lambda r: -r["masked_bits_corr"])
    examples = []
    for r in per_next_sorted[:3] + per_next_sorted[-2:]:
        mi = r["pwm_idx"]
        examples.append(dict(
            seed="".join(pwms[mi]["seed"]),
            n_hits=r["n_hits"],
            n_variants=r["n_variants"],
            masked_bits_on_next_note=r["masked_bits_corr"],
            z_mask=r["z_mask"],
            verdict="SPLIT (High Masking!)" if r["masked_bits_corr"] >= 0.12 else "SYNONYM (Low Masking)",
        ))
    print("  [Synonym vs High-Masking PWM Examples (next note)]:", flush=True)
    for ex in examples:
        print(f"    PWM({ex['seed']:12s}) hits={ex['n_hits']:4d} vars={ex['n_variants']:2d} | Masked={ex['masked_bits_on_next_note']:.4f}b (Z={ex['z_mask']:+5.1f}) -> {ex['verdict']}", flush=True)

    # Strip heavy per_pwm lists before saving JSON
    def _strip(d):
        return {k: v for k, v in d.items() if k != "per_pwm"}

    return dict(
        n_pwms=M,
        coverage_pct=round(100.0 * tot_hit / max(1, tot_pos), 1),
        downstream_notes={k: _strip(v) for k, v in downstream_notes.items()},
        downstream_pwms={k: _strip(v) for k, v in downstream_pwms.items()},
        style_class=_strip(res_cls),
        synonym_vs_masking_examples=examples,
        per_pwm_next_note=per_next_sorted,
    )


def plot_masking_figure(g_res: dict, c_res: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), facecolor="#0f172a")
    fig.subplots_adjust(hspace=0.40, wspace=0.22, top=0.90)

    def _st(ax, title):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color="#f8fafc", fontsize=10.0, fontweight="bold", pad=10)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    for row, (dom, res) in enumerate([("19 Guitarists (206 Solos)", g_res), ("Mozart & Haydn (249 Quartets)", c_res)]):
        # Left: Stacked Bar of Chain Rule: Retained by PWM vs MASKED by Early PWM across Downstream Note Lags!
        ax = axes[row, 0]
        keys = ["after+0", "after+1", "after+4", "after+8", "after+16", "after+32"]
        lbls = ["Next\n(+0)", "+1", "+4", "+8", "+16", "+32"]
        ret = [res["downstream_notes"][k]["pwm_retained_bits"] for k in keys]
        msk = [res["downstream_notes"][k]["pwm_masked_bits"] for k in keys]
        pct = [res["downstream_notes"][k]["pct_masked_by_early_pwm"] for k in keys]
        x = np.arange(len(keys))
        ax.bar(x, ret, 0.56, color="#34d399", label="Retained by PWM: I(M_t ; Y)")
        ax.bar(x, msk, 0.56, bottom=ret, color="#ef4444", label="MASKED by Early PWM: I(S_t ; Y | M_t)")
        for xi, r_v, m_v, p_v in zip(x, ret, msk, pct):
            ax.text(xi, r_v + m_v + 0.008, f"{p_v:.0f}%\nmasked", ha="center", color="#fca5a5", fontsize=7.8, fontweight="bold")
        ax.set_ylim(0, max(r + m for r, m in zip(ret, msk)) * 1.24)
        ax.set_xticks(x); ax.set_xticklabels(lbls)
        ax.set_xlabel("Downstream Note Offset After k=4 Motif", color="#cbd5e1", fontsize=8.8)
        ax.set_ylabel("Mutual Information [bits]", color="#cbd5e1", fontsize=8.8)
        ax.legend(fontsize=7.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
        _st(ax, f"{'A' if row==0 else 'C'}. {dom}: Downstream Note Info Masked by Early PWM")

        # Right: Later PWM Prediction (`M_{t+gap}`) & Artist/Composer Identity Masking!
        ax2 = axes[row, 1]
        pkeys = [("next_pwm+4", "Next PWM\n(+4)"), ("next_pwm+8", "Later PWM\n(+8)"),
                 ("next_pwm+16", "Later PWM\n(+16)"), ("next_pwm+32", "Later PWM\n(+32)"),
                 ("CLASS", "Artist /\nComposer")]
        ret2, msk2, pct2 = [], [], []
        for pk, _ in pkeys:
            d = res["style_class"] if pk == "CLASS" else res["downstream_pwms"][pk]
            ret2.append(d["pwm_retained_bits"]); msk2.append(d["pwm_masked_bits"]); pct2.append(d["pct_masked_by_early_pwm"])
        x2 = np.arange(len(pkeys))
        ax2.bar(x2, ret2, 0.56, color="#38bdf8", label="Retained by PWM: I(M_t ; Target)")
        ax2.bar(x2, msk2, 0.56, bottom=ret2, color="#ef4444", label="MASKED by Early PWM: I(S_t ; Target | M_t)")
        for xi, r_v, m_v, p_v in zip(x2, ret2, msk2, pct2):
            ax2.text(xi, r_v + m_v + 0.012, f"{p_v:.0f}%\nmasked", ha="center", color="#fca5a5", fontsize=7.8, fontweight="bold")
        ax2.set_ylim(0, max(r + m for r, m in zip(ret2, msk2)) * 1.24)
        ax2.set_xticks(x2); ax2.set_xticklabels([l for _, l in pkeys])
        ax2.set_xlabel("Higher-Level Target (Later PWM Feature or Class)", color="#cbd5e1", fontsize=8.8)
        ax2.set_ylabel("Mutual Information [bits]", color="#cbd5e1", fontsize=8.8)
        ax2.legend(fontsize=7.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
        _st(ax2, f"{'B' if row==0 else 'D'}. {dom}: Later-PWM & Style Info Masked by Early PWM")

    fig.suptitle("Information-Theoretic Proof of Low-Layer PWM Variant Masking:  I(k-mer ; Y) = I(PWM ; Y) + I(k-mer ; Y | PWM)",
                 color="#f59e0b", fontsize=12.4, fontweight="bold", y=0.99)
    out_p = os.path.join(OUT_DIR, "pwm_variant_masking_cmi.png")
    plt.savefig(out_p, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Saved figure -> {out_p}", flush=True)


def main():
    t0 = time.time()
    # 1. Load 206 Guitarist Solos (19 classes)
    raw = {}
    for a in sorted(os.listdir(BITMIDI_DIR)):
        p = os.path.join(BITMIDI_DIR, a)
        if os.path.isdir(p):
            ds = []
            for mp in sorted(glob.glob(os.path.join(p, "*.mid"))):
                r = extract_lead_guitar_from_midi(mp)
                if r is not None:
                    ds.append(ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32))))
            if len(ds) >= 4:
                raw[a] = ds
    raw["Pat_Metheny"] = [ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32))) for r in load_wjazzd_metheny()]
    artists = sorted(raw.keys())
    g_seqs, g_lbl = [], []
    for ci, a in enumerate(artists):
        for s in raw[a]:
            g_seqs.append(s); g_lbl.append(ci)

    # 2. Load 249 Mozart & Haydn Quartet Movements (2 classes)
    c_seqs, c_lbl = [], []
    for ci, comp in enumerate(("Mozart", "Haydn")):
        sp, _ = load_curated_pd_corpus(comp)
        for part in ("train", "val", "test"):
            for mv in sp[part]:
                s = ivs_to_alph(np.asarray(mv.iv, dtype=np.int32))
                if len(s) >= 40:
                    c_seqs.append(s); c_lbl.append(ci)

    g_res = run_masking_experiment("19 Guitarists (206 Solos)", g_seqs, np.array(g_lbl), len(artists), k_core=4)
    c_res = run_masking_experiment("Mozart & Haydn (249 Quartets)", c_seqs, np.array(c_lbl), 2, k_core=4)
    plot_masking_figure(g_res, c_res)

    out_j = os.path.join(OUT_DIR, "pwm_variant_masking_summary.json")
    with open(out_j, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), guitarists=g_res, classical=c_res), f, indent=2)
    print(f"\nDONE PWM Variant-Masking Audit in {time.time() - t0:.1f}s -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
