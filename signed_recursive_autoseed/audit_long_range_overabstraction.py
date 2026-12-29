"""Direct Audit of Long-Range Correlations (Lags d = 1..64 Notes):
Do PWM / ADM Features Retain Longer Correlations, or Do They Kill Them by Over-Abstracting Early?

Tests TWO distinct failure modes honestly on BOTH:
  (A) 206 Real Guitarist Solos (138,516 interval tokens)
  (B) 249 Real Mozart & Haydn Quartet Movements (133,071 interval tokens)

Test 1 — Generative Long-Range Correlation Survival (Lag Mutual Information I(X_t; X_{t+d})
         and Pitch-Contour Autocorrelation across lags d in {1, 2, 4, 8, 12, 16, 24, 32, 48, 64}):
  - [REAL]           Ground-truth solos / quartets (shows real phrase-echo peaks at d = 8, 16, 32!)
  - [PWM-Indep W=8]  Independent PWM chunks tiled without Level-2 memory
  - [ADM2-Tiled W=8] Track 4's ADM-2 + Exact Closure tiled without Level-2 memory
  - [ADM2 + L2]      ADM-2 + Exact Closure + Level-2 Recursive Motif-Transition & Varied Recall
                     (keeps lower-level anchor + motif-to-motif grammar + phrase return!)

Test 2 — Representational Over-Abstraction Test (Mutual Information & Out-of-Sample Predictability
         of future notes at lag d in {1, 4, 8, 16, 32}):
  - Does collapsing a piece EARLY into ONLY hard PWM/ADM motif IDs (throwing away exact lower-level
    notes/offsets) destroy long-range correlation, OR does the motif ID carry genuine long-range
    information that beats raw notes when combined without irreversible erasure?
"""

import glob
import json
import math
import os
import sys
import time
from typing import List, Tuple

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
from signed_recursive_autoseed.music_pwm_damage_self_abstractor import (
    ALPH_SEMI_VAL, extract_motif_cloud_instances, fit_musical_adm, sample_from_model,
)

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/san-music-kolmogorov/adversarial_self_abstractor/particular/music_demo")
from common import load_curated_pd_corpus

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive/signed_recursive_autoseed/results/long_range_overabstraction_audit"
os.makedirs(OUT_DIR, exist_ok=True)

LAGS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]


def lag_mi_curve(seqs: List[np.ndarray], lags: List[int] = LAGS, alph_size: int = A) -> dict:
    """Computes exact bias-corrected Mutual Information I(X_t ; X_{t+d}) (in bits) AND
    lag-d exact-4-gram-repeat rate (thematic echo / self-similarity at distance d!) across `seqs`."""
    mi_bits = {}
    echo4_rate = {}
    for d in lags:
        joint = np.zeros((alph_size, alph_size), dtype=np.float64)
        e4_hits, e4_tot = 0, 0
        for s in seqs:
            if len(s) <= d + 4:
                continue
            a = s[:-d]
            b = s[d:]
            idx = a.astype(np.int32) * alph_size + b.astype(np.int32)
            joint += np.bincount(idx, minlength=alph_size * alph_size).reshape(alph_size, alph_size)
            # Thematic 4-gram echo at distance d: does s[t:t+4] == s[t+d:t+d+4] (or <= 1 mismatch)?
            L_e = len(s) - d - 3
            mism = np.zeros(L_e, dtype=np.int32)
            for k in range(4):
                mism += (s[k:k + L_e] != s[d + k:d + k + L_e])
            e4_hits += int(np.sum(mism <= 1))
            e4_tot += L_e
        tot = max(1.0, joint.sum())
        p = joint / tot
        pa = p.sum(axis=1, keepdims=True)
        pb = p.sum(axis=0, keepdims=True)
        nz = p > 0
        raw_mi = float(np.sum(p[nz] * np.log2(p[nz] / np.maximum((pa @ pb)[nz], 1e-12))))
        # Miller-Madow finite-sample bias correction: (df) / (2 * N * ln 2)
        mm_bias = ((alph_size - 1) ** 2) / (2.0 * tot * math.log(2.0))
        mi_bits[d] = round(max(0.0, raw_mi - mm_bias), 5)
        echo4_rate[d] = round(float(e4_hits / max(1, e4_tot)), 5)
    return dict(mi_bits=mi_bits, echo4_rate=echo4_rate)


def tile_sequences_from_adms(
    adms: List[dict],
    ref_seqs: List[np.ndarray],
    mode: str,
    rng: np.random.Generator,
    l2_trans: np.ndarray = None,
    l2_recall_prob: float = 0.0,
) -> List[np.ndarray]:
    """Generates length-matched synthetic sequences by concatenating W-interval chunks from `adms`:
      - mode == 'pwm_indep'      : Independent PWM chunks, chosen independently (i.i.d. across chunks!)
      - mode == 'adm2_tiled'     : ADM-2 + Exact Closure chunks, chosen i.i.d. across chunks (Track 4!)
      - mode == 'adm2_plus_l2'   : ADM-2 + Exact Closure WITH Level-2 Markov motif-ID transitions
                                   AND varied thematic recall (re-invoking motif from 2 or 4 chunks ago
                                   with a fresh ADM-2 draw — same motif identity, varied tail!)"""
    M = len(adms)
    out = []
    for ref in ref_seqs:
        L = len(ref)
        chunks = []
        chosen_ids = []
        tot_len = 0
        cur_m = int(rng.integers(0, M))
        while tot_len < L:
            if mode == "adm2_plus_l2" and l2_trans is not None:
                # Level-2 varied thematic recall (exact 2-chunk = 16-note or 4-chunk = 32-note phrase echo!)
                if len(chosen_ids) >= 4 and rng.random() < l2_recall_prob:
                    back = 2 if rng.random() < 0.65 else 4
                    cur_m = chosen_ids[-back]
                    # Varied recall: keep first half of the recalled realization (same head!), redraw tail from ADM-2!
                    prev_chunk = chunks[-back]
                    fresh = sample_from_model(adms[cur_m], "adm2_matched", 1, rng, temp=0.92)[0]
                    half = len(prev_chunk) // 2
                    seg = np.concatenate([prev_chunk[:half], fresh[half:]]) if len(fresh) == len(prev_chunk) else fresh
                else:
                    cur_m = int(rng.choice(M, p=l2_trans[cur_m]))
                    seg = sample_from_model(adms[cur_m], "adm2_matched", 1, rng, temp=0.92)[0]
            else:
                cur_m = int(rng.integers(0, M))
                sm = "pwm_indep" if mode == "pwm_indep" else "adm2_matched"
                seg = sample_from_model(adms[cur_m], sm, 1, rng, temp=0.92)[0]
            chunks.append(seg)
            chosen_ids.append(cur_m)
            tot_len += len(seg)
        out.append(np.concatenate(chunks)[:L])
    return out


def parse_into_motif_ids(seqs: List[np.ndarray], adms: List[dict], stride: int = 8) -> Tuple[List[np.ndarray], np.ndarray]:
    """Parses each real sequence into non-overlapping `stride`-note blocks, assigning each block
    its best-matching ADM motif ID (0..M-1) -> measures Level-2 motif-ID transition matrix AND
    checks whether early hard-abstraction into motif IDs kills vs preserves long-range MI!"""
    M = len(adms)
    id_seqs = []
    trans = np.ones((M, M), dtype=np.float64) * 0.25
    for s in seqs:
        if len(s) < stride * 3:
            continue
        ids = []
        for pos in range(0, len(s) - stride + 1, stride):
            blk = s[pos:pos + stride]
            best_m, best_sc = 0, -1e9
            for mi, m in enumerate(adms):
                W = min(m["width"], stride)
                sc = float(m["lod_p0"][blk[0]])
                for j in range(W - 1):
                    sc += float(m["lod_adm"][j, blk[j], blk[j + 1]])
                if sc > best_sc:
                    best_sc, best_m = sc, mi
            ids.append(best_m)
        arr = np.array(ids, dtype=np.uint8)
        id_seqs.append(arr)
        for a, b in zip(arr[:-1], arr[1:]):
            trans[a, b] += 1.0
    trans /= trans.sum(axis=1, keepdims=True)
    return id_seqs, trans


def representational_overabstraction_test(seqs: List[np.ndarray], adms: List[dict], stride: int = 8) -> dict:
    """Directly tests Premature Early Over-Abstraction (Information Bottleneck):
    How much Mutual Information about a future note `X_{t+d}` (for d in {1, 4, 8, 16, 32})
    is carried by:
      (1) Raw single note `X_t` (lower-level note anchor)
      (2) Hard ADM Motif ID `M(block_t)` ONLY (early irreversible abstraction — throws away single notes!)
      (3) Joint `(X_t, M(block_t))` (residual-preserving hierarchy: keeps BOTH lower-level note AND motif!)
    AND compares Motif-ID-to-Motif-ID MI `I(M_b ; M_{b+k})` at block lags k = 1, 2, 4, 8 (8, 16, 32, 64 notes)!"""
    M = len(adms)
    # Assign every note position t its enclosing block's best ADM motif ID M(t)
    note_mids = []
    for s in seqs:
        L = len(s)
        mids = np.zeros(L, dtype=np.int32)
        for pos in range(0, L, stride):
            blk = s[pos:min(L, pos + stride)]
            if len(blk) < 4:
                mids[pos:] = mids[max(0, pos - 1)]
                continue
            best_m, best_sc = 0, -1e9
            for mi, m in enumerate(adms):
                W = min(m["width"], len(blk))
                sc = float(m["lod_p0"][blk[0]])
                for j in range(W - 1):
                    sc += float(m["lod_adm"][j, blk[j], blk[j + 1]])
                if sc > best_sc:
                    best_sc, best_m = sc, mi
            mids[pos:pos + len(blk)] = best_m
        note_mids.append(mids)

    def _mi_pair(xs, ys, nx, ny):
        j = np.bincount(xs * ny + ys, minlength=nx * ny).reshape(nx, ny).astype(np.float64)
        tot = max(1.0, j.sum())
        p = j / tot
        pa = p.sum(axis=1, keepdims=True); pb = p.sum(axis=0, keepdims=True)
        nz = p > 0
        raw = float(np.sum(p[nz] * np.log2(p[nz] / np.maximum((pa @ pb)[nz], 1e-12))))
        mm = ((nx - 1) * (ny - 1)) / (2.0 * tot * math.log(2.0))
        return round(max(0.0, raw - mm), 5)

    res_lags = {}
    for d in (1, 4, 8, 16, 32):
        xs_raw, xs_mid, xs_both, ys_fut = [], [], [], []
        for s, mids in zip(seqs, note_mids):
            if len(s) <= d + 4:
                continue
            xs_raw.append(s[:-d].astype(np.int32))
            xs_mid.append(mids[:-d])
            xs_both.append(s[:-d].astype(np.int32) * M + mids[:-d])
            ys_fut.append(s[d:].astype(np.int32))
        xr = np.concatenate(xs_raw); xm = np.concatenate(xs_mid)
        xb = np.concatenate(xs_both); yf = np.concatenate(ys_fut)
        mi_raw  = _mi_pair(xr, yf, A, A)
        mi_mid  = _mi_pair(xm, yf, M, A)
        mi_both = _mi_pair(xb, yf, A * M, A)
        res_lags[f"d={d}"] = dict(
            raw_note_only_mi=mi_raw,
            hard_adm_id_only_mi=mi_mid,
            joint_residual_preserving_mi=mi_both,
            adm_vs_raw_ratio=round(mi_mid / max(1e-5, mi_raw), 2),
            synergy_gain_over_best_single=round(mi_both - max(mi_raw, mi_mid), 5),
        )

    # Also measure Motif-ID -> Motif-ID long-range persistence at block lags k = 1, 2, 4, 8 (8, 16, 32, 64 notes!)
    id_seqs, trans = parse_into_motif_ids(seqs, adms, stride=stride)
    motif_to_motif = {}
    for bk in (1, 2, 4, 8):
        xs, ys = [], []
        for ids in id_seqs:
            if len(ids) <= bk:
                continue
            xs.append(ids[:-bk].astype(np.int32)); ys.append(ids[bk:].astype(np.int32))
        if xs:
            motif_to_motif[f"lag_{bk*stride}_notes"] = _mi_pair(np.concatenate(xs), np.concatenate(ys), M, M)

    return dict(note_prediction_mi=res_lags, motif_to_motif_mi=motif_to_motif), trans


def run_corpus_audit(name: str, seqs: List[np.ndarray]) -> dict:
    print(f"\n================ LONG-RANGE CORRELATION AUDIT: {name} ================", flush=True)
    bg_u, bg_t = markov1_model(seqs)
    rng = np.random.default_rng(2026)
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

    pwms = discover_autoseed_pwms(seqs, null_seqs, k_core=4, max_pwms=36, extend_shards=True,
                                  max_flank=2, shard_min_ic_gain=0.18, min_pos_count=12)
    adms = []
    for m in pwms:
        if m["width"] < 6 or is_homotypic_zero_pwm(m):
            continue
        inst = extract_motif_cloud_instances(seqs, m, max_mism=2, min_instances=20)
        if len(inst) >= 20:
            adms.append(fit_musical_adm(inst, bg_u, bg_t, pseudo=0.25))
        if len(adms) >= 12:
            break
    print(f"  Using M={len(adms)} non-homotypic ADM-2 motifs (widths={[a['width'] for a in adms]})", flush=True)

    # Test 2: Representational Over-Abstraction & Level-2 Transition Extraction
    rep_audit, l2_trans = representational_overabstraction_test(seqs, adms, stride=8)
    print("  [Representational Test] Future-note MI I(rep_t ; X_{t+d}) [bits]:", flush=True)
    for dk, v in rep_audit["note_prediction_mi"].items():
        print(f"    {dk:4s}: RawNote={v['raw_note_only_mi']:.4f}b | Hard-ADM-ID-Only={v['hard_adm_id_only_mi']:.4f}b ({v['adm_vs_raw_ratio']:.2f}x) | "
              f"Joint(Raw+ADM)={v['joint_residual_preserving_mi']:.4f}b (+{v['synergy_gain_over_best_single']:.4f}b)", flush=True)
    print(f"  [Level-2 Motif-to-Motif MI] {rep_audit['motif_to_motif_mi']}", flush=True)

    # Test 1: Generative Long-Range Correlation Survival (lags 1..64!)
    sub_ref = [s for s in seqs if len(s) >= 120][:120]
    real_c  = lag_mi_curve(sub_ref)
    pwm_c   = lag_mi_curve(tile_sequences_from_adms(adms, sub_ref, "pwm_indep", rng))
    adm2_c  = lag_mi_curve(tile_sequences_from_adms(adms, sub_ref, "adm2_tiled", rng))
    l2_c    = lag_mi_curve(tile_sequences_from_adms(adms, sub_ref, "adm2_plus_l2", rng, l2_trans=l2_trans, l2_recall_prob=0.35))

    print("  [Generative Lag-MI Curve (bits)]  d=1      d=4      d=8      d=16     d=32     d=64", flush=True)
    for lbl, cur in [("REAL", real_c), ("PWM-Indep (W=8)", pwm_c), ("ADM2-Tiled (W=8)", adm2_c), ("ADM2 + L2 Recall", l2_c)]:
        vals = "  ".join(f"{cur['mi_bits'][d]:.4f}" for d in (1, 4, 8, 16, 32, 64))
        echo = "  ".join(f"{100*cur['echo4_rate'][d]:4.1f}%" for d in (8, 16, 32, 64))
        print(f"    {lbl:18s}: MI=[{vals}] | 4g-Echo(8/16/32/64)=[{echo}]", flush=True)

    return dict(
        n_adms=len(adms),
        representational_audit=rep_audit,
        generative_curves=dict(real=real_c, pwm_indep=pwm_c, adm2_tiled=adm2_c, adm2_plus_l2=l2_c),
    )


def plot_long_range_figure(g_res: dict, c_res: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2), facecolor="#0f172a")

    def _st(ax, title):
        ax.set_facecolor("#1e293b")
        ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    for row, (title_dom, res) in enumerate([("19 Guitarists (206 Solos)", g_res), ("Mozart & Haydn (249 Quartets)", c_res)]):
        curves = res["generative_curves"]
        # Left: Generative Lag-MI survival across d=1..64 (log-x scale!)
        ax = axes[row, 0]
        styles = [
            ("real",         "Real Music (Ground Truth)", "#f8fafc", "-",  2.4, "o"),
            ("pwm_indep",    "Indep. PWM Tiled (W=8)",    "#ef4444", ":",  2.0, "s"),
            ("adm2_tiled",   "ADM-2 Tiled (W=8, No L2)",  "#f59e0b", "--", 2.1, "^"),
            ("adm2_plus_l2", "ADM-2 + Level-2 Recall",    "#34d399", "-",  2.3, "D"),
        ]
        for key, lbl, col, ls, lw, mk in styles:
            ys = [curves[key]["mi_bits"][d] for d in LAGS]
            ax.plot(LAGS, ys, color=col, ls=ls, lw=lw, marker=mk, markersize=4.5, label=lbl)
        ax.axvline(8, color="#38bdf8", ls="--", lw=1.0, alpha=0.6)
        ax.text(8.6, ax.get_ylim()[1] * 0.88, "Motif Wall\n(W=8)", color="#38bdf8", fontsize=7.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(LAGS); ax.set_xticklabels([str(d) for d in LAGS])
        ax.set_xlabel("Note Lag d (log2 scale)", color="#cbd5e1", fontsize=8.8)
        ax.set_ylabel("Lag Mutual Information I(X_t; X_{t+d}) [bits]", color="#cbd5e1", fontsize=8.8)
        ax.legend(fontsize=7.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
        _st(ax, f"{'A' if row==0 else 'C'}. {title_dom}: Generative Lag-MI (d=1..64)")

        # Right: Representational Over-Abstraction Test (Raw Note vs Hard ADM-ID-Only vs Residual-Preserving Joint)
        ax2 = axes[row, 1]
        rep = res["representational_audit"]["note_prediction_mi"]
        dlbls = ["d=1", "d=4", "d=8", "d=16", "d=32"]
        x = np.arange(len(dlbls)); w = 0.25
        v_raw  = [rep[k]["raw_note_only_mi"] for k in dlbls]
        v_adm  = [rep[k]["hard_adm_id_only_mi"] for k in dlbls]
        v_jnt  = [rep[k]["joint_residual_preserving_mi"] for k in dlbls]
        ax2.bar(x - w, v_raw, w, color="#64748b", label="Raw Note X_t Only")
        ax2.bar(x,     v_adm, w, color="#f59e0b", label="Hard ADM Motif-ID Only (Early Abst.)")
        ax2.bar(x + w, v_jnt, w, color="#34d399", label="Residual-Preserving (Raw + ADM)")
        ax2.set_xticks(x); ax2.set_xticklabels(dlbls)
        ax2.set_xlabel("Prediction Horizon Lag d (notes ahead)", color="#cbd5e1", fontsize=8.8)
        ax2.set_ylabel("Predictive MI About X_{t+d} [bits]", color="#cbd5e1", fontsize=8.8)
        ax2.legend(fontsize=7.8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
        _st(ax2, f"{'B' if row==0 else 'D'}. {title_dom}: Does Early Hard ADM Abstraction Kill Signal?")

    fig.suptitle("Long-Range Correlations (d = 1..64): Where PWM/ADM Stops & Why Level-2 + Residual-Preservation Is Required",
                 color="#f59e0b", fontsize=12.5, fontweight="bold", y=0.99)
    out_p = os.path.join(OUT_DIR, "long_range_overabstraction_audit.png")
    plt.savefig(out_p, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Saved figure -> {out_p}", flush=True)


def main():
    t0 = time.time()
    g_seqs = []
    for a in sorted(os.listdir(BITMIDI_DIR)):
        p = os.path.join(BITMIDI_DIR, a)
        if os.path.isdir(p):
            ds = []
            for mp in sorted(glob.glob(os.path.join(p, "*.mid"))):
                r = extract_lead_guitar_from_midi(mp)
                if r is not None:
                    ds.append(ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32))))
            if len(ds) >= 4:
                g_seqs.extend(ds)
    for r in load_wjazzd_metheny():
        g_seqs.append(ivs_to_alph(np.diff(np.array([n[2] for n in r["notes"]], dtype=np.int32))))

    c_seqs = []
    for comp in ("Mozart", "Haydn"):
        sp, _ = load_curated_pd_corpus(comp)
        for part in ("train", "val", "test"):
            for mv in sp[part]:
                s = ivs_to_alph(np.asarray(mv.iv, dtype=np.int32))
                if len(s) >= 40:
                    c_seqs.append(s)

    g_res = run_corpus_audit("19 Guitarists (206 Solos)", g_seqs)
    c_res = run_corpus_audit("Mozart & Haydn (249 Quartets)", c_seqs)
    plot_long_range_figure(g_res, c_res)

    out_j = os.path.join(OUT_DIR, "long_range_overabstraction_summary.json")
    with open(out_j, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 1), guitarists=g_res, classical=c_res), f, indent=2)
    print(f"\nDONE Long-Range Audit in {time.time() - t0:.1f}s -> {out_j}", flush=True)


if __name__ == "__main__":
    main()
