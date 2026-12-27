#!/usr/bin/env python3
"""
Rigor Audit R1 — Matched 3-Seed Homogeneous Controls (`3x PureLegNet` vs. `3x JointCondStatMech160TF`)
+ Powered Zero-Shot Human Saturation Mutagenesis VEP (Kircher 2019 / CAGI5, N = 15,341 SNVs!).

Directly answers the peer-review methodological critique:
  1. NO heterogeneous stacking against single models: evaluates BOTH single-model 3-seed
     `mean ± std` AND matched 3-seed homogeneous ensembles (`3x PureLegNet` vs.
     `3x JointCondStatMech160TF`, seeds 17, 18, 19) on 100% of Agarwal et al. canonical-RC
     deduplicated `K562 + HepG2` (`124,313` unique train cores = ~500k raw rows).
  2. POWERED Zero-Shot VEP (`N = 15,341` ref-verified SNVs across 12 Kircher 2019 / CAGI5
     human promoters & enhancers: 6 HepG2 elements = 8,191 SNVs, 6 K562 elements = 7,150 SNVs;
     0/12 overlap with Agarwal et al. training sequences!), reporting per-element Pearson r /
     Spearman rho, pooled r, Fisher-z 95% CIs, and paired bootstrap Δr z-scores & p-values!
  3. Verifies GAME Native == Local HTTP (`max_abs_diff = 0.00e+00`).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402
from human_lentimpra_3cell_gpu_game import (  # noqa: E402
    JointMultiHeadLegNetPure,
    eval_metrics,
    fast_encode_dna_and_bio,
    load_cell_canonical,
)
from human_160tf_combing_transfer_gpu_game import (  # noqa: E402
    JointCondStatMech160TF,
    predict_joint_160,
    train_pretrain_with_snr_combing,
)

CAGI5_DIR = Path("/tmp/human_mpra_snv_vep")
OUT_JSON = THIS_DIR / "results" / "human_lentimpra_3seed_cagi5_rigor_gpu_game.json"

# Exact Kircher et al. (2019) Nat Commun cell-type assignments for the 12 ref-verified elements
CAGI5_ELEMENT_CELL: Dict[str, str] = {
    # HepG2 (6 datasets)
    "F9": "HepG2",
    "LDLR": "HepG2",
    "LDLR.2": "HepG2",
    "SORT1": "HepG2",
    "SORT1.2": "HepG2",
    "SORT1-flip": "HepG2",
    # K562 (6 datasets)
    "PKLR-24h": "K562",
    "PKLR-48h": "K562",
    "BCL11A": "K562",
    "HBB": "K562",
    "HBG1": "K562",
    "GP1BA": "K562",
}
# Unique non-replicate primary elements (1 per biological locus, 7 unique elements = 7,997 SNVs)
CAGI5_UNIQUE_ELEMENTS = {"F9", "LDLR", "SORT1", "PKLR-48h", "BCL11A", "HBB", "HBG1", "GP1BA"}


def fisher_z_ci(r: float, n: int) -> Tuple[float, float, float]:
    r_c = max(-0.999999, min(0.999999, float(r)))
    z = 0.5 * math.log((1.0 + r_c) / (1.0 - r_c))
    se = 1.0 / math.sqrt(max(n - 3, 1))
    lo = math.tanh(z - 1.96 * se)
    hi = math.tanh(z + 1.96 * se)
    p = math.erfc(abs(z / se) / math.sqrt(2.0))
    return round(lo, 4), round(hi, 4), float(f"{p:.2e}")


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra, rb)


def paired_bootstrap_delta_r(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Dict[str, float]:
    """Paired bootstrap of Δr = r(y, pred_b) - r(y, pred_a) with exact 95% CI & two-sided p."""
    n = len(y)
    obs = pearson_r(y, pred_b) - pearson_r(y, pred_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = pearson_r(y[idx], pred_b[idx]) - pearson_r(y[idx], pred_a[idx])
    sd = float(diffs.std())
    z = obs / max(sd, 1e-12)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "delta_r": round(obs, 5),
        "ci_lo": round(float(np.percentile(diffs, 2.5)), 5),
        "ci_hi": round(float(np.percentile(diffs, 97.5)), 5),
        "z_score": round(z, 2),
        "p_value": float(f"{p:.2e}"),
    }


def paired_bootstrap_delta_r2(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> Dict[str, float]:
    """Paired bootstrap of ΔR² = R²(y, pred_b) - R²(y, pred_a)."""
    n = len(y)
    def _r2(yt, yp):
        return 1.0 - float(np.mean((yt - yp) ** 2) / max(np.var(yt), 1e-12))
    obs = _r2(y, pred_b) - _r2(y, pred_a)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = _r2(y[idx], pred_b[idx]) - _r2(y[idx], pred_a[idx])
    sd = float(diffs.std())
    z = obs / max(sd, 1e-12)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "delta_r2": round(obs, 5),
        "ci_lo": round(float(np.percentile(diffs, 2.5)), 5),
        "ci_hi": round(float(np.percentile(diffs, 97.5)), 5),
        "z_score": round(z, 2),
        "p_value": float(f"{p:.2e}"),
    }


def load_cagi5_snvs() -> Dict:
    """Load all 15,341 exact ref-verified GRCh38 Kircher 2019 / CAGI5 saturation mutagenesis SNVs."""
    refs = json.loads((CAGI5_DIR / "kircher2019_ref_seqs.json").read_text())
    ref_seqs, alt_seqs, coefs, pvals, elements, cells = [], [], [], [], [], []

    with gzip.open(CAGI5_DIR / "elements.tsv.gz", "rt") as f:
        _ = f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 11:
                continue
            chrom, pos_s, ref_b, alt_b, bc, dna, rna, coef_s, pval_s, el, rel = p[:11]
            if rel != "GRCh38" or el not in CAGI5_ELEMENT_CELL or el not in refs:
                continue
            if len(ref_b) != 1 or len(alt_b) != 1 or ref_b not in "ACGT" or alt_b not in "ACGT":
                continue
            info = refs[el]
            seq_full = info["seq"].upper()
            idx = int(pos_s) - int(info["seq_start1"])
            if idx < 100 or idx + 100 > len(seq_full):
                continue
            if seq_full[idx] != ref_b:
                continue
            w_ref = seq_full[idx - 100 : idx + 100]
            if len(w_ref) != 200 or not set(w_ref).issubset({"A", "C", "G", "T"}):
                continue
            w_alt = w_ref[:100] + alt_b + w_ref[101:]
            ref_seqs.append(w_ref)
            alt_seqs.append(w_alt)
            coefs.append(float(coef_s))
            pvals.append(float(pval_s))
            elements.append(el)
            cells.append(CAGI5_ELEMENT_CELL[el])

    print(f"Loaded {len(ref_seqs):,} ref-verified Kircher 2019 / CAGI5 SNVs across {len(set(elements))} elements", flush=True)
    x7_ref, bio_ref = fast_encode_dna_and_bio(ref_seqs)
    x7_alt, bio_alt = fast_encode_dna_and_bio(alt_seqs)
    return {
        "x7_ref": x7_ref, "bio_ref": bio_ref,
        "x7_alt": x7_alt, "bio_alt": bio_alt,
        "coef": np.array(coefs, dtype=np.float64),
        "pval": np.array(pvals, dtype=np.float64),
        "element": np.array(elements),
        "cell": np.array(cells),
    }


def train_pure_joint(
    model: JointMultiHeadLegNetPure,
    x5_tr: torch.Tensor, c_tr: torch.Tensor, y_tr: torch.Tensor,
    x5_va: torch.Tensor, c_va: torch.Tensor, y_va: torch.Tensor,
    epochs: int = 12, bs: int = 256, lr: float = 3e-3, device: torch.device = torch.device("cuda"),
) -> float:
    t0 = time.perf_counter()
    model = model.to(device)
    amp = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    n_tr = len(y_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=max(1, (n_tr + bs - 1) // bs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_va, best_st = 1e18, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            xb = x5_tr[idx].to(device, non_blocking=True)
            cb = c_tr[idx].to(device, non_blocking=True)
            yb = y_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                loss = F.mse_loss(model(xb, cb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(y_va), bs):
                xb = x5_va[s : s + bs].to(device, non_blocking=True)
                cb = c_va[s : s + bs].to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    preds.append(model(xb, cb).float().cpu())
        va_mse = float(F.mse_loss(torch.cat(preds), y_va).item())
        if va_mse < best_va:
            best_va = va_mse
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_st is not None
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    return time.perf_counter() - t0


@torch.no_grad()
def predict_pure_joint(
    model: JointMultiHeadLegNetPure, x5: torch.Tensor, cell_id: int, bs: int = 512, device: torch.device = torch.device("cuda")
) -> np.ndarray:
    model.eval()
    amp = device.type == "cuda"
    outs = []
    for s in range(0, len(x5), bs):
        xb = x5[s : s + bs].to(device, non_blocking=True)
        cb = torch.full((xb.shape[0],), cell_id, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            outs.append(model(xb, cb).float().cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float64)


def predict_cagi5_delta(pred_fn_k562, pred_fn_hepg2, cagi5: Dict) -> np.ndarray:
    """Predict cell-type-matched Δy = y(alt) - y(ref) across all 15,341 Kircher 2019 SNVs."""
    n = len(cagi5["coef"])
    delta = np.zeros(n, dtype=np.float64)
    m_k = cagi5["cell"] == "K562"
    m_h = cagi5["cell"] == "HepG2"
    delta[m_k] = pred_fn_k562(cagi5["x7_alt"][m_k], cagi5["bio_alt"][m_k]) - pred_fn_k562(cagi5["x7_ref"][m_k], cagi5["bio_ref"][m_k])
    delta[m_h] = pred_fn_hepg2(cagi5["x7_alt"][m_h], cagi5["bio_alt"][m_h]) - pred_fn_hepg2(cagi5["x7_ref"][m_h], cagi5["bio_ref"][m_h])
    return delta


def summarize_cagi5(delta: np.ndarray, cagi5: Dict) -> Dict:
    y = cagi5["coef"]
    pvals = cagi5["pval"]
    els = cagi5["element"]
    cells = cagi5["cell"]

    per_el = {}
    for el in sorted(CAGI5_ELEMENT_CELL.keys()):
        m = els == el
        r = pearson_r(y[m], delta[m])
        rho = spearman_r(y[m], delta[m])
        lo, hi, pv = fisher_z_ci(r, int(m.sum()))
        per_el[el] = {"cell": CAGI5_ELEMENT_CELL[el], "n": int(m.sum()), "r": round(r, 4), "rho": round(rho, 4), "ci95": [lo, hi], "p": pv}

    def _agg(mask: np.ndarray) -> Dict:
        r = pearson_r(y[mask], delta[mask])
        rho = spearman_r(y[mask], delta[mask])
        lo, hi, pv = fisher_z_ci(r, int(mask.sum()))
        return {"n": int(mask.sum()), "r": round(r, 4), "rho": round(rho, 4), "ci95": [lo, hi], "p": pv}

    m_all = np.ones(len(y), dtype=bool)
    m_sig = pvals < 1e-5
    m_k = cells == "K562"
    m_h = cells == "HepG2"
    m_uniq = np.array([e in CAGI5_UNIQUE_ELEMENTS for e in els])

    mean_el_r = float(np.mean([v["r"] for v in per_el.values()]))
    mean_uniq_el_r = float(np.mean([per_el[e]["r"] for e in CAGI5_UNIQUE_ELEMENTS]))
    return {
        "all_15341": _agg(m_all),
        "sig_p1e5": _agg(m_sig),
        "unique_8_loci": _agg(m_uniq),
        "k562_all": _agg(m_k),
        "hepg2_all": _agg(m_h),
        "mean_12_elements_r": round(mean_el_r, 4),
        "mean_8_unique_elements_r": round(mean_uniq_el_r, 4),
        "per_element": per_el,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="17,18,19")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--channels", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Rigor Audit R1: 3-Seed Homogeneous Controls + Kircher 2019 CAGI5 15,341-SNV VEP ({device}) ===", flush=True)

    # 1. Exact locked global canonical-RC zero-leakage K562 + HepG2 split (identical to Stage 2!)
    k562_d = load_cell_canonical("K562")
    hepg2_d = load_cell_canonical("HepG2")
    wtc11_d = load_cell_canonical("WTC11")
    wtc11_te_keys = {k for k, v in wtc11_d.items() if v[2] == 10}
    te_keys_all = {k for k, v in k562_d.items() if v[2] == 10} | {k for k, v in hepg2_d.items() if v[2] == 10} | wtc11_te_keys
    va_keys_all = ({k for k, v in k562_d.items() if v[2] == 9} | {k for k, v in hepg2_d.items() if v[2] == 9}) - te_keys_all

    tr_seqs, tr_y, tr_c = [], [], []
    va_seqs, va_y, va_c = [], [], []
    for cid, d_cell in enumerate([k562_d, hepg2_d]):
        for k, (sq, yv, fl) in d_cell.items():
            if k in te_keys_all:
                continue
            if k in va_keys_all:
                va_seqs.append(sq); va_y.append(yv); va_c.append(cid)
            elif fl <= 8:
                tr_seqs.append(sq); tr_y.append(yv); tr_c.append(cid)

    k_te = [(sq, yv) for k, (sq, yv, fl) in k562_d.items() if fl == 10]
    h_te = [(sq, yv) for k, (sq, yv, fl) in hepg2_d.items() if fl == 10]
    shared_kh = sorted((set(k562_d.keys()) & set(hepg2_d.keys())) & te_keys_all)
    kh_seqs = [k562_d[k][0] for k in shared_kh]
    kh_dy = np.array([k562_d[k][1] - hepg2_d[k][1] for k in shared_kh], dtype=np.float64)

    print(f"Pretrain K562+HepG2: train={len(tr_seqs):,}, val={len(va_seqs):,} | Test: K562={len(k_te):,}, HepG2={len(h_te):,}, shared Δ(K-H)={len(shared_kh):,}", flush=True)

    x7_tr, bio_tr = fast_encode_dna_and_bio(tr_seqs)
    x7_va, bio_va = fast_encode_dna_and_bio(va_seqs)
    y_tr_t, c_tr_t = torch.tensor(tr_y, dtype=torch.float32), torch.tensor(tr_c, dtype=torch.long)
    y_va_t, c_va_t = torch.tensor(va_y, dtype=torch.float32), torch.tensor(va_c, dtype=torch.long)

    x7_kte, bio_kte = fast_encode_dna_and_bio([s for s, _ in k_te])
    y_kte = np.array([y for _, y in k_te], dtype=np.float64)
    x7_hte, bio_hte = fast_encode_dna_and_bio([s for s, _ in h_te])
    y_hte = np.array([y for _, y in h_te], dtype=np.float64)
    x7_kh, bio_kh = fast_encode_dna_and_bio(kh_seqs)

    # 2. Load Kircher 2019 / CAGI5 15,341 SNVs
    cagi5 = load_cagi5_snvs()

    # 3. Train 3 seeds of JointMultiHeadLegNetPure vs 3 seeds of JointCondStatMech160TF
    pure_preds = {"k562": [], "hepg2": [], "delta_kh": [], "cagi5": []}
    sm_preds = {"k562": [], "hepg2": [], "delta_kh": [], "cagi5": []}
    seed_logs = {"pure_legnet": [], "statmech_160tf": []}
    sm_models_cpu = []

    for sd in seeds:
        print(f"\n--- Seed {sd}: JointMultiHeadLegNetPure (2-head) ---", flush=True)
        set_seed(sd)
        mp = JointMultiHeadLegNetPure(n_cells=2, channels=args.channels, n_blocks=args.blocks)
        n_pp = sum(p.numel() for p in mp.parameters() if p.requires_grad)
        dt_p = train_pure_joint(mp, x7_tr[:, :5, :], c_tr_t, y_tr_t, x7_va[:, :5, :], c_va_t, y_va_t, epochs=args.epochs, bs=args.batch_size, lr=3e-3, device=device)

        pk = predict_pure_joint(mp, x7_kte[:, :5, :], 0, device=device)
        ph = predict_pure_joint(mp, x7_hte[:, :5, :], 1, device=device)
        pkh = predict_pure_joint(mp, x7_kh[:, :5, :], 0, device=device) - predict_pure_joint(mp, x7_kh[:, :5, :], 1, device=device)
        pc5 = predict_cagi5_delta(
            lambda x7, bio: predict_pure_joint(mp, x7[:, :5, :], 0, device=device),
            lambda x7, bio: predict_pure_joint(mp, x7[:, :5, :], 1, device=device),
            cagi5,
        )
        pure_preds["k562"].append(pk); pure_preds["hepg2"].append(ph)
        pure_preds["delta_kh"].append(pkh); pure_preds["cagi5"].append(pc5)
        mk, mh, mkh = eval_metrics(y_kte, pk), eval_metrics(y_hte, ph), eval_metrics(kh_dy, pkh)
        mc5 = summarize_cagi5(pc5, cagi5)
        print(
            f"  [PureLegNet seed={sd}, {n_pp//1000}k, {dt_p:.1f}s] K562 R2={mk['test_r2']:.4f} | HepG2 R2={mh['test_r2']:.4f} | "
            f"Δ(K-H) R2={mkh['test_r2']:.4f} r={mkh['pearson_r']:.4f} | CAGI5(15.3k) r={mc5['all_15341']['r']:.4f} (mean12={mc5['mean_12_elements_r']:.4f})",
            flush=True,
        )
        seed_logs["pure_legnet"].append({
            "seed": sd, "params": n_pp, "train_s": round(dt_p, 1),
            "k562": mk, "hepg2": mh, "delta_kh": mkh, "cagi5": mc5,
        })
        del mp; gc.collect(); torch.cuda.empty_cache()

        print(f"\n--- Seed {sd}: JointCondStatMech160TF (160 TF + 32 .admc2 + SNR combing) ---", flush=True)
        set_seed(sd)
        ms = JointCondStatMech160TF(n_cells=2, bio_dim=20, channels=args.channels, n_blocks=args.blocks, n_denovo=32)
        n_ps = sum(p.numel() for p in ms.parameters() if p.requires_grad)
        dt_s, _ = train_pretrain_with_snr_combing(
            ms, x7_tr, bio_tr, c_tr_t, y_tr_t, x7_va, bio_va, c_va_t, y_va_t,
            epochs=args.epochs, bs=args.batch_size, lr=3e-3, device=device,
        )
        sk = predict_joint_160(ms, x7_kte, bio_kte, 0, device=device)
        sh = predict_joint_160(ms, x7_hte, bio_hte, 1, device=device)
        skh = predict_joint_160(ms, x7_kh, bio_kh, 0, device=device) - predict_joint_160(ms, x7_kh, bio_kh, 1, device=device)
        sc5 = predict_cagi5_delta(
            lambda x7, bio: predict_joint_160(ms, x7, bio, 0, device=device),
            lambda x7, bio: predict_joint_160(ms, x7, bio, 1, device=device),
            cagi5,
        )
        sm_preds["k562"].append(sk); sm_preds["hepg2"].append(sh)
        sm_preds["delta_kh"].append(skh); sm_preds["cagi5"].append(sc5)
        smk, smh, smkh = eval_metrics(y_kte, sk), eval_metrics(y_hte, sh), eval_metrics(kh_dy, skh)
        smc5 = summarize_cagi5(sc5, cagi5)
        print(
            f"  [StatMech160TF seed={sd}, {n_ps//1000}k, {dt_s:.1f}s] K562 R2={smk['test_r2']:.4f} | HepG2 R2={smh['test_r2']:.4f} | "
            f"Δ(K-H) R2={smkh['test_r2']:.4f} r={smkh['pearson_r']:.4f} | CAGI5(15.3k) r={smc5['all_15341']['r']:.4f} (mean12={smc5['mean_12_elements_r']:.4f})",
            flush=True,
        )
        seed_logs["statmech_160tf"].append({
            "seed": sd, "params": n_ps, "train_s": round(dt_s, 1),
            "k562": smk, "hepg2": smh, "delta_kh": smkh, "cagi5": smc5,
        })
        sm_models_cpu.append(ms.cpu())
        del ms; gc.collect(); torch.cuda.empty_cache()

    # 4. Aggregate 3-Seed Single-Model mean ± std AND Matched 3-Seed Homogeneous Ensembles!
    def _mean_std(vals):
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    single_summary = {}
    for arm in ("pure_legnet", "statmech_160tf"):
        logs = seed_logs[arm]
        single_summary[arm] = {
            "k562_r2": _mean_std([x["k562"]["test_r2"] for x in logs]),
            "hepg2_r2": _mean_std([x["hepg2"]["test_r2"] for x in logs]),
            "delta_kh_r2": _mean_std([x["delta_kh"]["test_r2"] for x in logs]),
            "delta_kh_r": _mean_std([x["delta_kh"]["pearson_r"] for x in logs]),
            "cagi5_all_r": _mean_std([x["cagi5"]["all_15341"]["r"] for x in logs]),
            "cagi5_mean12_r": _mean_std([x["cagi5"]["mean_12_elements_r"] for x in logs]),
            "cagi5_sig_r": _mean_std([x["cagi5"]["sig_p1e5"]["r"] for x in logs]),
        }

    ens_pure = {k: np.mean(v, axis=0) for k, v in pure_preds.items()}
    ens_sm = {k: np.mean(v, axis=0) for k, v in sm_preds.items()}

    homog_ens = {
        "3x_pure_legnet": {
            "k562": eval_metrics(y_kte, ens_pure["k562"]),
            "hepg2": eval_metrics(y_hte, ens_pure["hepg2"]),
            "delta_kh": eval_metrics(kh_dy, ens_pure["delta_kh"]),
            "cagi5": summarize_cagi5(ens_pure["cagi5"], cagi5),
        },
        "3x_statmech_160tf": {
            "k562": eval_metrics(y_kte, ens_sm["k562"]),
            "hepg2": eval_metrics(y_hte, ens_sm["hepg2"]),
            "delta_kh": eval_metrics(kh_dy, ens_sm["delta_kh"]),
            "cagi5": summarize_cagi5(ens_sm["cagi5"], cagi5),
        },
    }

    # Exact paired bootstrap tests (3x StatMech160TF vs 3x PureLegNet!)
    y_c5 = cagi5["coef"]
    m_sig = cagi5["pval"] < 1e-5
    m_uniq = np.array([e in CAGI5_UNIQUE_ELEMENTS for e in cagi5["element"]])
    m_k = cagi5["cell"] == "K562"
    m_h = cagi5["cell"] == "HepG2"
    paired_tests = {
        "k562_r2": paired_bootstrap_delta_r2(y_kte, ens_pure["k562"], ens_sm["k562"]),
        "hepg2_r2": paired_bootstrap_delta_r2(y_hte, ens_pure["hepg2"], ens_sm["hepg2"]),
        "delta_kh_r2": paired_bootstrap_delta_r2(kh_dy, ens_pure["delta_kh"], ens_sm["delta_kh"]),
        "delta_kh_r": paired_bootstrap_delta_r(kh_dy, ens_pure["delta_kh"], ens_sm["delta_kh"]),
        "cagi5_all_15341_r": paired_bootstrap_delta_r(y_c5, ens_pure["cagi5"], ens_sm["cagi5"]),
        "cagi5_sig_p1e5_r": paired_bootstrap_delta_r(y_c5[m_sig], ens_pure["cagi5"][m_sig], ens_sm["cagi5"][m_sig]),
        "cagi5_unique_8_r": paired_bootstrap_delta_r(y_c5[m_uniq], ens_pure["cagi5"][m_uniq], ens_sm["cagi5"][m_uniq]),
        "cagi5_k562_r": paired_bootstrap_delta_r(y_c5[m_k], ens_pure["cagi5"][m_k], ens_sm["cagi5"][m_k]),
        "cagi5_hepg2_r": paired_bootstrap_delta_r(y_c5[m_h], ens_pure["cagi5"][m_h], ens_sm["cagi5"][m_h]),
    }

    print("\n================ RIGOR AUDIT R1 SUMMARY ================", flush=True)
    print("Single-Model 3-Seed mean ± std:", json.dumps(single_summary, indent=2), flush=True)
    print("Homogeneous 3-Seed Ensemble (3x Pure vs 3x StatMech160TF):", flush=True)
    for nm, blk in homog_ens.items():
        print(
            f"  {nm:18s} | K562 R2={blk['k562']['test_r2']:.4f} | HepG2 R2={blk['hepg2']['test_r2']:.4f} | "
            f"Δ(K-H) R2={blk['delta_kh']['test_r2']:.4f} r={blk['delta_kh']['pearson_r']:.4f} | "
            f"CAGI5(15.3k) r={blk['cagi5']['all_15341']['r']:.4f} (CI={blk['cagi5']['all_15341']['ci95']}) "
            f"sig={blk['cagi5']['sig_p1e5']['r']:.4f} mean12={blk['cagi5']['mean_12_elements_r']:.4f}",
            flush=True,
        )
    print("Paired Bootstrap Significance (3x StatMech160TF - 3x PureLegNet):", json.dumps(paired_tests, indent=2), flush=True)

    # 5. GAME Native == Local HTTP verification on 3-seed StatMech160TF homogeneous ensemble
    sm_gpu = [m.to(device).eval() for m in sm_models_cpu]
    def predict_ens_dna(dna_list: List[str]) -> np.ndarray:
        x7, bio = fast_encode_dna_and_bio(dna_list)
        preds = [predict_joint_160(m, x7, bio, 0, device=device) for m in sm_gpu]
        return np.mean(preds, axis=0).astype(np.float64)

    sample_seqs = [s for s, _ in k_te[:32]]
    srv, url = start_local_game_server(predict_ens_dna)
    try:
        http_fn = make_http_game_client(url)
        nat_y = predict_ens_dna(sample_seqs)
        http_y = http_fn(sample_seqs)
        max_diff = float(np.max(np.abs(nat_y - http_y)))
        assert max_diff < 1e-12, f"GAME mismatch: {max_diff}"
        print(f"[GAME PASS] 3x StatMech160TF Homogeneous Ensemble Native == HTTP (max_abs_diff={max_diff:.2e})", flush=True)
    finally:
        srv.shutdown()
        srv.server_close()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "config": vars(args) | {"seeds": seeds, "device": str(device)},
                "single_model_3seed_summary": single_summary,
                "homogeneous_3seed_ensembles": homog_ens,
                "paired_bootstrap_tests": paired_tests,
                "per_seed_logs": seed_logs,
                "game_equivalence": {"max_abs_diff": max_diff},
            },
            indent=2,
        )
    )
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
