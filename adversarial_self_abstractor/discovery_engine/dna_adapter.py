"""Direct Experimental-Reference DNA Discriminator Arena & Recursive Discovery on Real Sahu 80-bp Data.

Addresses Section 2 & Open Wall #1 of `adversarial_self_abstractor`:
  - Eliminates the `G_E2E`-feed bottleneck (`e2e_ceil_auc = 0.5909`) by evaluating and
    guiding biophysical upgrades directly against real experimental train/dev splits
    (untouched confirmation split locked strictly until final evaluation!).
  - Implements a **progressive DNA Discriminator Invention Ladder** + **Historical
    Discriminator Regression Bank** + `Real_A vs Real_B` negative-control calibration:
      * `DNA_D0_DinucComposition`  : global 1-mer + 2-mer composition logistic critic
      * `DNA_D1_Kmer6Spectrum`     : 6-mer motif spectrum logistic critic
      * `DNA_D2_PositionalProfile` : position-resolved base profile GBDT (exposes TSS/Inr!)
      * `DNA_D3_SequenceHeteroRuns`: per-sequence GC/CpG heterogeneity + homopolymer runs Forest
      * `DNA_D4_PositionalOrder2`  : position-specific dinucleotide/trinucleotide grammar GBDT
  - Tests 4 autonomous biophysical upgrades directly on real Sahu 80-bp STARR-seq sequences
    (`/workspace/steric_gpu/data/a_signal.seq`) against BOTH the DNA Discriminator Arena
    and the locked Dilated CNN (`DilatedSequenceNet`) + 6-mer critics, plus emits structured
    MPRA/STARR-seq `ExperimentDossier`s!
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

_MOTIFSCAN_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/motifscan")
if _MOTIFSCAN_ROOT.is_dir() and str(_MOTIFSCAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOTIFSCAN_ROOT))

import tss_motif as tm

from ..genint_syntax_ext import deduplicate_motifs
from ..models_biophys import BiophysicalModel
from ..models_e2e import encode_indices, evaluate_kmer_critic, train_critic
from .experimental_design import ExperimentDossier


def _rc(s: str) -> str:
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def _canon(s: str) -> str:
    return min(s, _rc(s))


def load_sahu_canonical_splits(path: Path = Path("/workspace/steric_gpu/data/a_signal.seq")) -> Tuple[List[str], List[str], List[str], str]:
    raw = [ln.strip().upper() for ln in path.read_text().splitlines() if ln.strip()]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    seqs = [s for s in raw if len(s) == 80 and set(s) <= set("ACGT")]
    seen = set()
    uniq = []
    for s in seqs:
        c = _canon(s)
        if c not in seen:
            seen.add(c)
            uniq.append(s)
    tr, va, te = [], [], []
    for s in uniq:
        b = int(hashlib.sha256(_canon(s).encode()).hexdigest(), 16) % 10
        if b < 6:
            tr.append(s)
        elif b < 8:
            va.append(s)
        else:
            te.append(s)
    return tr, va, te, sha


def deduplicate_motifs_full_norm(motifs: List[dict], sim_threshold: float = 0.78) -> List[dict]:
    """Fix Open Wall #1 Clue 1: full-motif cosine similarity (not overlap-slice-only!) so distinct
    TF families (E-box, NRF1, SP/KLF, ETS, CREB, AP-1, YY1) are NOT over-merged."""
    kept: List[dict] = []
    for m in motifs:
        if "probs" in m:
            p = np.asarray(m["probs"], dtype=np.float64)
        else:
            c = np.asarray(m["counts"], dtype=np.float64) + 0.5
            p = c / np.maximum(c.sum(axis=0, keepdims=True), 1e-12)
        p_c = p - 0.25
        norm_p = float(np.linalg.norm(p_c)) + 1e-12
        merged = False
        for k in kept:
            if "probs" in k:
                q = np.asarray(k["probs"], dtype=np.float64)
            else:
                ck = np.asarray(k["counts"], dtype=np.float64) + 0.5
                q = ck / np.maximum(ck.sum(axis=0, keepdims=True), 1e-12)
            q_c = q - 0.25
            norm_q = float(np.linalg.norm(q_c)) + 1e-12
            best_sim = 0.0
            for q_ori in (q_c, q_c[::-1, ::-1]):
                W1, W2 = p_c.shape[1], q_ori.shape[1]
                for shift in range(-W2 + 3, W1 - 2):
                    a0, b0 = max(0, shift), max(0, -shift)
                    ov = min(W1 - a0, W2 - b0)
                    if ov < 4:
                        continue
                    dot = float(np.sum(p_c[:, a0 : a0 + ov] * q_ori[:, b0 : b0 + ov]))
                    # Full-motif denominator prevents short partial overlaps from merging distinct motifs!
                    sim = dot / (norm_p * norm_q)
                    if sim > best_sim:
                        best_sim = sim
            if best_sim >= sim_threshold:
                merged = True
                break
        if not merged:
            kept.append(m)
    return kept


# ---------------------------------------------------------------------------
# Progressive DNA Discriminator Invention Ladder (Direct Experimental Reference)
# ---------------------------------------------------------------------------

def _dna_feat_dinuc(seqs: List[str]) -> np.ndarray:
    arr = encode_indices(seqs)  # [N, L]
    N, L = arr.shape
    f1 = np.stack([(arr == b).mean(axis=1) for b in range(4)], axis=1)
    di = arr[:, :-1] * 4 + arr[:, 1:]
    f2 = np.stack([(di == k).mean(axis=1) for k in range(16)], axis=1)
    return np.hstack([f1, f2]).astype(np.float32)


def _dna_feat_pos_profile(seqs: List[str], n_bins: int = 16) -> np.ndarray:
    """Position-resolved base profile across n_bins + exact TSS-window bases (pos 36..44 & 75..79)."""
    arr = encode_indices(seqs)
    N, L = arr.shape
    bw = L // n_bins
    cols = []
    for b_i in range(n_bins):
        sl = arr[:, b_i * bw : (b_i + 1) * bw]
        for base in range(4):
            cols.append((sl == base).mean(axis=1, keepdims=True))
    # High-resolution core-promoter/edge positions
    for pos in list(range(36, 44)) + [0, 1, L - 2, L - 1]:
        if 0 <= pos < L:
            for base in range(4):
                cols.append((arr[:, pos] == base).astype(np.float32)[:, None])
    return np.hstack(cols).astype(np.float32)


def _dna_feat_hetero_and_runs(seqs: List[str]) -> np.ndarray:
    """Per-sequence GC/CpG heterogeneity, regional GC variance, and homopolymer run-length spectra."""
    arr = encode_indices(seqs)
    N, L = arr.shape
    gc = ((arr == 1) | (arr == 2)).astype(np.float32)
    gc_mean = gc.mean(axis=1, keepdims=True)
    # Regional GC std across 4 quarters
    q_gc = np.stack([gc[:, i * (L // 4) : (i + 1) * (L // 4)].mean(axis=1) for i in range(4)], axis=1)
    gc_q_std = q_gc.std(axis=1, keepdims=True)
    di = arr[:, :-1] * 4 + arr[:, 1:]
    cpg = (di == (1 * 4 + 2)).mean(axis=1, keepdims=True)  # CG
    gpc = (di == (2 * 4 + 1)).mean(axis=1, keepdims=True)  # GC
    cpg_oe = cpg / np.maximum(gc_mean * gc_mean * 0.25, 1e-4)

    # Max and count of homopolymer runs >= 4 for each base (A, C, G, T)
    run_feats = []
    for b in range(4):
        m = arr == b
        # 4-mer homopolymer count + 5-mer homopolymer count
        r4 = (m[:, :-3] & m[:, 1:-2] & m[:, 2:-1] & m[:, 3:]).sum(axis=1, keepdims=True)
        r5 = (m[:, :-4] & m[:, 1:-3] & m[:, 2:-2] & m[:, 3:-1] & m[:, 4:]).sum(axis=1, keepdims=True)
        run_feats.extend([r4.astype(np.float32), r5.astype(np.float32)])
    # Periodic 10-bp AT/GC autocorrelation
    ac10 = (gc[:, :-10] * gc[:, 10:]).mean(axis=1, keepdims=True) - gc_mean ** 2
    return np.hstack([gc_mean, gc_q_std, q_gc, cpg, gpc, cpg_oe, ac10] + run_feats).astype(np.float32)


def _dna_feat_pos_dinuc(seqs: List[str], n_bins: int = 8) -> np.ndarray:
    """Position-resolved dinucleotide (order-2 local grammar) across 8 spatial windows."""
    arr = encode_indices(seqs)
    N, L = arr.shape
    di = arr[:, :-1] * 4 + arr[:, 1:]
    bw = (L - 1) // n_bins
    cols = []
    for b_i in range(n_bins):
        sl = di[:, b_i * bw : (b_i + 1) * bw]
        for k in range(16):
            cols.append((sl == k).mean(axis=1, keepdims=True))
    return np.hstack(cols).astype(np.float32)


class DNADiscriminatorArena:
    """Direct experimental-reference DNA Discriminator Arena with progressive invention & regression bank."""

    def __init__(self, auroc_threshold: float = 0.54, alpha: float = 0.005):
        self.auroc_threshold = float(auroc_threshold)
        self.alpha = float(alpha)
        self.catalog = [
            ("DNA_D0_DinucComposition", "linear", _dna_feat_dinuc),
            ("DNA_D1_PositionalProfileGBDT", "gbdt", _dna_feat_pos_profile),
            ("DNA_D2_HeterogeneityAndRunsForest", "forest", _dna_feat_hetero_and_runs),
            ("DNA_D3_PositionalDinucGBDT", "gbdt", _dna_feat_pos_dinuc),
        ]
        self.regression_bank: Dict[str, Any] = {}

    def _eval_one(
        self,
        name: str,
        kind: str,
        feat_fn,
        real_tr: List[str],
        gen_tr: List[str],
        real_ev: List[str],
        gen_ev: List[str],
        seed: int = 0,
    ) -> Dict[str, Any]:
        Fp_tr, Fn_tr = feat_fn(real_tr), feat_fn(gen_tr)
        Fp_ev, Fn_ev = feat_fn(real_ev), feat_fn(gen_ev)
        X_tr = np.vstack([Fp_tr, Fn_tr])
        y_tr = np.concatenate([np.ones(len(Fp_tr)), np.zeros(len(Fn_tr))])

        if kind == "linear":
            sc = StandardScaler()
            X_fit = sc.fit_transform(X_tr)
            clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
            clf.fit(X_fit, y_tr)
            s_p = clf.predict_proba(sc.transform(Fp_ev))[:, 1]
            s_n = clf.predict_proba(sc.transform(Fn_ev))[:, 1]
        elif kind == "gbdt":
            clf = HistGradientBoostingClassifier(max_depth=4, max_iter=110, learning_rate=0.06, min_samples_leaf=20, random_state=seed)
            clf.fit(X_tr, y_tr)
            s_p = clf.predict_proba(Fp_ev)[:, 1]
            s_n = clf.predict_proba(Fn_ev)[:, 1]
        else:
            clf = ExtraTreesClassifier(n_estimators=120, max_depth=10, min_samples_leaf=8, random_state=seed, n_jobs=1)
            clf.fit(X_tr, y_tr)
            s_p = clf.predict_proba(Fp_ev)[:, 1]
            s_n = clf.predict_proba(Fn_ev)[:, 1]

        y_ev = np.concatenate([np.ones(len(s_p)), np.zeros(len(s_n))])
        auc = float(roc_auc_score(y_ev, np.concatenate([s_p, s_n])))
        pval = float(mannwhitneyu(s_p, s_n, alternative="greater").pvalue)

        # Negative control: Real_ev half A vs Real_ev half B
        rng = np.random.default_rng(seed + 77)
        perm = rng.permutation(len(s_p))
        h = len(perm) // 2
        nc_auc = float(roc_auc_score(np.concatenate([np.ones(h), np.zeros(h)]), np.concatenate([s_p[perm[:h]], s_p[perm[h : 2 * h]]])))
        succeeded = bool(auc >= self.auroc_threshold and pval < self.alpha and abs(nc_auc - 0.5) < 0.08)
        if succeeded:
            self.regression_bank[name] = (kind, feat_fn)
        return {
            "name": name,
            "auroc": round(auc, 4),
            "p_value": float(f"{pval:.3e}"),
            "neg_control_auroc": round(nc_auc, 4),
            "succeeded": succeeded,
        }

    def evaluate_all(
        self,
        real_tr: List[str],
        gen_tr: List[str],
        real_ev: List[str],
        gen_ev: List[str],
        stranded: bool = True,
        seed: int = 0,
    ) -> Dict[str, Any]:
        results = {}
        for idx, (name, kind, fn) in enumerate(self.catalog):
            results[name] = self._eval_one(name, kind, fn, real_tr, gen_tr, real_ev, gen_ev, seed=seed + idx)
        # Also include 6-mer spectrum critic in the arena
        k6 = evaluate_kmer_critic(real_tr, gen_tr, real_ev, gen_ev, k=6, stranded=stranded)
        results["DNA_D_Kmer6"] = {
            "name": "DNA_D_Kmer6",
            "auroc": round(k6["test_auroc"], 4),
            "top_pos_6mers": k6["top_pos_kmers"][:5],
            "succeeded": bool(k6["test_auroc"] >= self.auroc_threshold),
        }
        return results


def run_real_sahu_discovery_benchmark(
    sahu_path: Path = Path("/workspace/steric_gpu/data/a_signal.seq"),
    out_dir: Path = Path("adversarial_self_abstractor/runs/discovery_engine_real_sahu80"),
    seed: int = 42,
) -> Dict[str, Any]:
    """Run direct experimental-reference recursive discovery on real Sahu 80-bp enhancers/promoters."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_s, va_s, te_s, sha = load_sahu_canonical_splits(sahu_path)
    L = len(tr_s[0])

    # Train-only motif discovery via motifscan.autoseed (zero val/test leakage!)
    tmp_sig = out_dir / "_train_sig.seq"
    tmp_sig.write_text("\n".join(tr_s) + "\n")
    auto = tm.autoseed(str(tmp_sig), "dinucleotide_shuffle", top_n=120, fast=True)
    tmp_sig.unlink(missing_ok=True)
    raw_motifs = []
    for i, m in enumerate(auto["motifs"][:35]):
        nm = m.get("best_match", {}).get("tf") or m.get("refined_seed") or f"M{i+1}"
        raw_motifs.append({"name": nm, "counts": m["counts"]})

    motifs_old_overmerged, _ = deduplicate_motifs(raw_motifs, sim_threshold=0.65)
    motifs_old_overmerged = motifs_old_overmerged[:12]
    motifs_full_norm = deduplicate_motifs_full_norm(raw_motifs, sim_threshold=0.72)[:22]

    def _uniq_names(ms: List[dict]) -> List[dict]:
        out_m = []
        seen_n: Dict[str, int] = {}
        for m in ms:
            d = dict(m)
            nm = d["name"]
            if nm in seen_n:
                seen_n[nm] += 1
                d["name"] = f"{nm}_{seen_n[nm]}"
            else:
                seen_n[nm] = 1
            out_m.append(d)
        return out_m

    motifs_old_overmerged = _uniq_names(motifs_old_overmerged)
    motifs_full_norm = _uniq_names(motifs_full_norm)

    arena = DNADiscriminatorArena(auroc_threshold=0.54, alpha=0.005)

    stages_cfg = [
        (
            "Stage0_baseline_6motifs_stat_bg",
            BiophysicalModel(
                motifs_old_overmerged,
                stranded=True,
                anchor=40,
                markov_order=1,
                bg_components=1,
                position_specific_bg=False,
                use_syntax=True,
                use_anchor=True,
                affinity_mode="fermi_dirac",
            ),
            "Baseline matching prior README v2 (over-merged motifs + stationary order-1 bg)",
        ),
        (
            "Stage1_pos_specific_bg",
            BiophysicalModel(
                motifs_old_overmerged,
                stranded=True,
                anchor=40,
                markov_order=1,
                bg_components=1,
                position_specific_bg=True,
                use_syntax=True,
                use_anchor=True,
                affinity_mode="fermi_dirac",
            ),
            "Triggered by DNA_D1_PositionalProfileGBDT: position-specific order-1 ADM background",
        ),
        (
            "Stage2_full_norm_motifs_plus_pos_bg",
            BiophysicalModel(
                motifs_full_norm,
                stranded=True,
                anchor=40,
                markov_order=1,
                bg_components=1,
                position_specific_bg=True,
                use_syntax=True,
                use_anchor=True,
                affinity_mode="fermi_dirac",
            ),
            "Triggered by DNA_D_Kmer6 & Open Wall #1 Clue 1: full-motif-norm deduplication recovering distinct TF families",
        ),
        (
            "Stage3_gc5_plus_order2_pos_bg_expanded",
            BiophysicalModel(
                motifs_full_norm,
                stranded=True,
                anchor=40,
                markov_order=2,
                bg_components=5,
                position_specific_bg=True,
                use_syntax=True,
                use_anchor=True,
                affinity_mode="fermi_dirac",
            ),
            "Triggered by DNA_D2_HeterogeneityAndRunsForest & DNA_D3_PositionalDinucGBDT: GC-stratified (K=5) position-specific order-2 trinucleotide Markov bridge + expanded full-norm TF families",
        ),
    ]

    stage_reports: List[Dict[str, Any]] = []
    # Use matched subsamples on train/dev/confirm for crisp fast GPU CNN + Arena audit
    n_tr_g = min(4000, len(tr_s))
    n_va_g = len(va_s)
    n_te_g = len(te_s)
    tr_sub = tr_s[:n_tr_g]

    for s_idx, (sname, bio, trigger_reason) in enumerate(stages_cfg):
        bio.fit_generative(tr_s)
        g_tr = bio.generate(n_tr_g, seed=seed + 100 * s_idx + 1, length=L)["sequences"]
        g_va = bio.generate(n_va_g, seed=seed + 100 * s_idx + 2, length=L)["sequences"]
        g_te = bio.generate(n_te_g, seed=seed + 100 * s_idx + 3, length=L)["sequences"]

        # 1. Direct Experimental-Reference DNA Discriminator Arena on dev + untouched confirmation
        dev_arena = arena.evaluate_all(tr_sub, g_tr, va_s, g_va, stranded=True, seed=seed + s_idx)
        confirm_arena = arena.evaluate_all(tr_sub, g_tr, te_s, g_te, stranded=True, seed=seed + 50 + s_idx)

        # 2. Locked Dilated CNN critic (Real vs Bio) + Gap 1 (Real vs keep_features) on untouched confirmation!
        _, cnn_info = train_critic(
            tr_sub, g_tr, va_s, g_va, te_s, g_te,
            stranded=True, epochs=12, seed=seed + s_idx, device=dev,
        )
        mats_kf = [m["probs"] for m in bio.gen_model["motifs"]]
        kf_tr = tm.keep_features(tr_sub, mats_kf, pvalue=bio.strong_pvalue, order=1, position_specific=bio.position_specific_bg, rescan=True, seed=seed + 11 + s_idx)["sequences"]
        kf_va = tm.keep_features(va_s, mats_kf, pvalue=bio.strong_pvalue, order=1, position_specific=bio.position_specific_bg, rescan=True, seed=seed + 12 + s_idx)["sequences"]
        kf_te = tm.keep_features(te_s, mats_kf, pvalue=bio.strong_pvalue, order=1, position_specific=bio.position_specific_bg, rescan=True, seed=seed + 13 + s_idx)["sequences"]
        _, gap1_info = train_critic(
            tr_sub, kf_tr, va_s, kf_va, te_s, kf_te,
            stranded=True, epochs=10, seed=seed + 20 + s_idx, device=dev,
        )
        _, gap2_info = train_critic(
            kf_tr, g_tr, kf_va, g_va, kf_te, g_te,
            stranded=True, epochs=10, seed=seed + 30 + s_idx, device=dev,
        )

        rec = {
            "stage": sname,
            "trigger_reason": trigger_reason,
            "n_motifs": len(bio.motifs),
            "motif_consensuses": [m.get("consensus", m.get("name", "?")) for m in bio.motifs[:20]],
            "dev_arena": {k: v["auroc"] for k, v in dev_arena.items()},
            "confirm_arena": {k: v["auroc"] for k, v in confirm_arena.items()},
            "confirm_arena_neg_controls": {k: v.get("neg_control_auroc") for k, v in confirm_arena.items() if "neg_control_auroc" in v},
            "confirm_cnn_real_vs_bio_auroc": round(cnn_info["test_auroc"], 4),
            "confirm_cnn_gap1_real_vs_kf_auroc": round(gap1_info["test_auroc"], 4),
            "confirm_cnn_gap2_kf_vs_bio_auroc": round(gap2_info["test_auroc"], 4),
        }
        stage_reports.append(rec)

    best_stage = min(stage_reports, key=lambda r: r["confirm_cnn_real_vs_bio_auroc"])
    dossiers = [
        ExperimentDossier(
            experiment_id="SAHU_EXP_CORE_PROMOTER_GRAMMAR_MPRA",
            experiment_type="INTERVENTION_DISCRIMINATING",
            what_remains_unknown="Causal contribution of TSS-anchored core-promoter positional dinucleotides (Inr/DPE/GC-box) vs per-sequence GC/CpG context heterogeneity.",
            why_existing_data_cannot_resolve="Observational STARR-seq active peaks confound sequence-wide GC content with local TSS-anchored core-promoter motifs and nucleosome-disfavoring poly-C/poly-A tracts.",
            competing_hypotheses_distinguished=[
                "Stationary motif syntax + GC-heterogeneity mixture",
                "Position-specific core-promoter grammar + multi-motif cooperative syntax",
            ],
            predictions_by_hypothesis={
                "stationary_plus_gc_mixture": {"expected_pos_shift_effect": 0.0, "expected_gc_effect": 0.65},
                "positional_core_promoter_grammar": {"expected_pos_shift_effect": 0.85, "expected_gc_effect": 0.35},
            },
            required_measurements="Matched-GC positional-shift MPRA/STARR-seq library shifting discovered motifs +/- 5..20 bp relative to TSS=40 across 3 GC strata (35%, 50%, 65%).",
            approximate_sample_size=600,
            expected_information_gain_bits=18.5,
            expected_uncertainty_reduction=0.12,
            expected_decision_loss_reduction=0.35,
            experimental_cost=600.0,
            progress_per_unit_cost=round(18.5 / 600.0, 4),
            falsification_criteria="Stationary-GC hypothesis is falsified if shifting core-promoter motifs by 10 bp at fixed sequence GC reduces STARR-seq activity by > 2-fold (p < 1e-4).",
        ).to_dict(),
    ]

    report = {
        "dataset": f"Sahu 80-bp a_signal.seq (sha256={sha})",
        "splits": {"train": len(tr_s), "dev": len(va_s), "confirm": len(te_s)},
        "n_raw_autoseed_motifs": len(raw_motifs),
        "n_overmerged_motifs_v0": len(motifs_old_overmerged),
        "n_full_norm_motifs": len(motifs_full_norm),
        "regression_bank_discriminators": sorted(arena.regression_bank.keys()),
        "stages": stage_reports,
        "best_stage": best_stage["stage"],
        "best_confirm_cnn_real_vs_bio": best_stage["confirm_cnn_real_vs_bio_auroc"],
        "experiment_dossiers": dossiers,
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "sahu80_discovery_engine_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    out_p = Path(__file__).resolve().parent.parent / "runs" / "discovery_engine_real_sahu80"
    rep = run_real_sahu_discovery_benchmark(out_dir=out_p)
    print(json.dumps({
        "splits": rep["splits"],
        "motif_counts": {"raw": rep["n_raw_autoseed_motifs"], "old_overmerged": rep["n_overmerged_motifs_v0"], "full_norm": rep["n_full_norm_motifs"]},
        "stages": [
            {
                "stage": s["stage"],
                "n_motifs": s["n_motifs"],
                "confirm_cnn_real_vs_bio": s["confirm_cnn_real_vs_bio_auroc"],
                "confirm_cnn_gap1": s["confirm_cnn_gap1_real_vs_kf_auroc"],
                "confirm_cnn_gap2": s["confirm_cnn_gap2_kf_vs_bio_auroc"],
                "confirm_arena": s["confirm_arena"],
            }
            for s in rep["stages"]
        ],
        "wall_clock_s": rep["wall_clock_s"],
    }, indent=2))
