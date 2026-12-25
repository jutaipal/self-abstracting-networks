#!/usr/bin/env python3
"""Dual-system literature pilot for the two-zone 36-bp outer-wrap vs 73-bp tetrasome nucleosome model.

Pilot 1 — Agarwal et al. 2025 (Nature, Zenodo 10558183):
  200-bp chromosomally integrated human cis-regulatory elements (HepG2, K562, WTC11) with
  official chromosome-held-out folds (train: folds 1-7, val: fold 8, test: folds 9-10).
  Length 200 bp > 147 bp lets a full nucleosome move cleanly inside the variable element.
  Uses 48 fixed Tier-1 human TF PFMs + TFin3D C=10 footprints (exact cached precomputation
  with runtime parity check < 1e-5) comparing 4 matched arms:
    1. no_nuc        (naked DNA)
    2. flat_nuc      (147-bp flat boxcar, sequence-blind Mirny eviction)
    3. spec_nuc      (147-bp flat boxcar + GC / poly(dA:dT) / 10.5-bp phasing)
    4. two_zone_36bp (147-bp two-zone: inner 73-bp H3/H4 core vs peelable outer 36-bp H2A/H2B arms)

Pilot 2 — Rafi et al. 2025 (Nature Biotechnology, DREAM Zenodo 7395397):
  High-depth (~100 cells/promoter) random yeast promoters (N=6,349), evaluated on:
    - held-out high-depth random promoters (N=999),
    - zero-shot native yeast promoters (yeast_seqs.csv, N=964),
    - zero-shot causal 1-bp motif & polyA/polyT tiling deltas (motif_tiling_seqs.csv, N=2,653).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BUILDERS = HERE / "builders"
for d in (str(HERE), str(BUILDERS)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_experimental import DREAM_LEFT_FLANK, DREAM_RIGHT_FLANK  # noqa: E402
from footprint_layer import StrandTiedScanner, load_compact_atlas, seqs_to_onehot  # noqa: E402
from run_flanked_nucleosome_full import make_constant_flanks  # noqa: E402
from schema import rc  # noqa: E402
from search_floor_models import SearchFloorReservoirC10Net  # noqa: E402

LENTI_LEFT_ADAPTER = "AGGACCGGATCAACT"
LENTI_RIGHT_ADAPTER = "CATTGCGTGAACCGA"


def make_lenti_flanks(flank_len: int = 80, seed: int = 2026) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    base_l = "".join("ACGT"[int(i)] for i in rng.integers(4, size=flank_len))
    base_r = rc(base_l)
    fl_l = base_l[: flank_len - len(LENTI_LEFT_ADAPTER)] + LENTI_LEFT_ADAPTER
    fl_r = LENTI_RIGHT_ADAPTER + base_r[len(LENTI_RIGHT_ADAPTER) :]
    return fl_l, fl_r


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _forward_cached_200(m: SearchFloorReservoirC10Net, raw_c, f_gc, f_pa, f_rot, f_pa_arm):
    K = m.K
    thr2 = torch.cat([m.scanner.threshold, m.scanner.threshold])[None, :, None]
    a_raw = raw_c - thr2
    s2 = torch.cat([m.aff_scale, m.aff_scale])[None, :, None]
    b2 = torch.cat([m.aff_bias, m.aff_bias])[None, :, None]
    a = (s2 * a_raw + b2).clamp(-12.0, 12.0)

    F_kern = m.render_kernels()
    lam4 = F.softplus(m.raw_clash)
    lam_c = torch.stack([
        lam4[0], lam4[1], lam4[2], lam4[2],
        lam4[3], lam4[3], lam4[3], lam4[3], lam4[3], lam4[3],
    ])
    F_w = F_kern * torch.sqrt(lam_c + 1e-12)[None, :, None]
    F_clash = F_w / torch.sqrt(F_w.pow(2).sum(dim=(1, 2), keepdim=True).clamp_min(1e-6))

    if m.nucleosome is not None:
        a_nuc = 5.0 * (m.nucleosome.w_gc * f_gc - m.nucleosome.w_polyA * f_pa + m.nucleosome.w_rot * f_rot)
        if m.nucleosome.two_zone:
            a_nuc = a_nuc - 5.0 * m.nucleosome.w_polyA_arm * f_pa_arm
        log_w_nuc = (m.nucleosome.mu_nuc + a_nuc.clamp(-6.0, 6.0)).clamp(-12.0, 12.0)
    else:
        log_w_nuc = None
    p, cov_nuc = m._equilibrium(a, F_kern, F_clash, log_w_nuc=log_w_nuc)
    O_fin = F.conv_transpose1d(p, F_kern, padding=m.half_window)
    F01_self = (F_kern[:, 0, :] * F_kern[:, 1, :]).sum(dim=1)
    syn = (O_fin[:, 0, :] * O_fin[:, 1, :]).sum(dim=1) - torch.einsum("bul,u->b", p * p, F01_self)
    p_sum = p[:, :K, :].sum(dim=2) + p[:, K:, :].sum(dim=2)
    y = p_sum @ m.readout_w + m.readout_b[None, :] + syn[:, None] * m.w_syn_opp[None, :]
    if m.w_nuc_basal is not None and cov_nuc is not None and m.nucleosome is not None:
        y = y - m.nucleosome.alpha_nuc() * cov_nuc.mean(dim=1, keepdim=True) * m.w_nuc_basal[None, :]
    return y


def _paired_bootstrap_r(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, B: int = 1000) -> dict:
    """Paired bootstrap of mean-across-targets Pearson r(y, p_b) - r(y, p_a)."""
    rng = np.random.default_rng(42)
    n = len(y_true)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
        p_a = p_a[:, None]
        p_b = p_b[:, None]
    D = y_true.shape[1]
    def mean_r(yt, yp):
        return float(np.mean([_pearson(yt[:, d], yp[:, d]) for d in range(D)]))
    def mean_r2(yt, yp):
        return float(np.mean([_r2(yt[:, d], yp[:, d]) for d in range(D)]))
    obs_dr = mean_r(y_true, p_b) - mean_r(y_true, p_a)
    obs_dr2 = mean_r2(y_true, p_b) - mean_r2(y_true, p_a)
    drs, dr2s = [], []
    for _ in range(B):
        idx = rng.integers(0, n, size=n)
        drs.append(mean_r(y_true[idx], p_b[idx]) - mean_r(y_true[idx], p_a[idx]))
        dr2s.append(mean_r2(y_true[idx], p_b[idx]) - mean_r2(y_true[idx], p_a[idx]))
    drs, dr2s = np.array(drs), np.array(dr2s)
    return dict(
        dr=round(obs_dr, 5),
        dr_se=round(float(drs.std()), 5),
        dr_z=round(float(obs_dr / max(drs.std(), 1e-12)), 2),
        dr_ci95=[round(float(np.percentile(drs, 2.5)), 5), round(float(np.percentile(drs, 97.5)), 5)],
        dr2=round(obs_dr2, 5),
        dr2_se=round(float(dr2s.std()), 5),
        dr2_z=round(float(obs_dr2 / max(dr2s.std(), 1e-12)), 2),
    )


def run_pilot_agarwal(
    npz_path: Path,
    t1_pwms: np.ndarray,
    t1_entries: list[dict],
    *,
    arms: tuple[str, ...] = ("no_nuc", "flat_nuc", "spec_nuc", "two_zone_36bp"),
    n_train: int = 4000,
    n_val: int = 1500,
    n_test: int = 4000,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 0.03,
    init_alpha_nuc: float = 0.05,
    seed: int = 17,
    preds_npz: Path | None = None,
) -> dict:
    print(f"\n=== PILOT 1: AGARWAL 2025 HUMAN 200-BP CHROMOSOMAL LENTIMPRA (arms={list(arms)}) ===", flush=True)
    d = np.load(npz_path, allow_pickle=True)
    seqs = d["seqs"].tolist()
    folds = d["folds"]
    Y = np.stack([d["y_hep"], d["y_k562"], d["y_wtc"]], axis=1).astype(np.float32)

    rng_s = np.random.default_rng(seed)
    tr_idx = np.where((folds >= 1) & (folds <= 7))[0]
    va_idx = np.where(folds == 8)[0]
    te_idx = np.where((folds == 9) | (folds == 10))[0]
    tr_idx = rng_s.choice(tr_idx, size=min(n_train, len(tr_idx)), replace=False)
    va_idx = rng_s.choice(va_idx, size=min(n_val, len(va_idx)), replace=False)
    te_idx = rng_s.choice(te_idx, size=min(n_test, len(te_idx)), replace=False)

    tr_s = [seqs[i] for i in tr_idx]; y_tr = torch.tensor(Y[tr_idx], dtype=torch.float32)
    va_s = [seqs[i] for i in va_idx]; y_va = torch.tensor(Y[va_idx], dtype=torch.float32)
    te_s = [seqs[i] for i in te_idx]; y_te = Y[te_idx]
    print(f"  Chromosome-held-out split: train={len(tr_s)} (folds 1-7), val={len(va_s)} (fold 8), test={len(te_s)} (folds 9-10)", flush=True)

    fps = [e["footprint"] for e in t1_entries]
    fl_l, fl_r = make_lenti_flanks(flank_len=80)

    # Precompute fixed 48-PWM convs and 147-bp nucleosome feature maps (including outer-36bp arm polyA!)
    t0 = time.perf_counter()
    ref_sc = StrandTiedScanner(init_pwms=t1_pwms, trainable=False, seed=seed)
    ref_m = SearchFloorReservoirC10Net(
        ref_sc, footprints=fps, out_dim=3, n_steps=2, train_footprints=False,
        use_nucleosome=True, init_alpha_nuc=init_alpha_nuc, nuc_half_window=73,
        nuc_two_zone=True, nuc_core_half_window=36,
        left_flank=fl_l, right_flank=fl_r, seed=seed,
    )

    @torch.no_grad()
    def precomp(slist):
        w = ref_sc.weight
        f_pwm = torch.cat([w, w.flip((1, 2))], dim=0)
        nuc = ref_m.nucleosome
        pad = nuc.half_window
        rl, gcl, pal, rotl, paarml = [], [], [], [], []
        for i in range(0, len(slist), 512):
            xb = seqs_to_onehot(slist[i : i + 512])
            rl.append(F.conv1d(xb, f_pwm, padding=ref_sc.pad)[:, :, : xb.shape[2]])
            xext = ref_m._extend_with_flanks(xb)
            xa, xc, xg, xt = xext[:, 0], xext[:, 1], xext[:, 2], xext[:, 3]
            ww, ss = xa + xt, xc + xg
            def sym(p): return 0.5 * (F.pad(p, (0, 1)) + F.pad(p, (1, 0)))
            aa_tt = sym(xa[:, :-1] * xa[:, 1:] + xt[:, :-1] * xt[:, 1:]).unsqueeze(1) - 0.125
            gcl.append(F.conv1d((ss - ww).unsqueeze(1), nuc.h_env, padding=pad))
            pal.append(F.conv1d(aa_tt, nuc.h_env, padding=pad))
            rotl.append(F.conv1d((sym(ww[:, :-1] * ww[:, 1:]) - sym(ss[:, :-1] * ss[:, 1:])).unsqueeze(1), nuc.h_rot, padding=pad))
            paarml.append(F.conv1d(aa_tt, nuc.h_arm_norm, padding=pad))
        return torch.cat(rl), torch.cat(gcl), torch.cat(pal), torch.cat(rotl), torch.cat(paarml)

    tr_c = precomp(tr_s)
    va_c = precomp(va_s)
    te_c = precomp(te_s)

    with torch.no_grad():
        ref_m.readout_w.fill_(0.2)
        ref_m.w_nuc_basal.fill_(0.3)
        ref_m.nucleosome.w_polyA_arm.fill_(0.4)
        y_dir = ref_m(seqs_to_onehot(tr_s[:16]))
        y_cac = _forward_cached_200(ref_m, *(t[:16] for t in tr_c))
        pdiff = float(torch.max(torch.abs(y_dir - y_cac)).item())
        assert pdiff < 1e-5, f"Parity mismatch: {pdiff}"
    print(f"  Precomputed 48-PWM + 147-bp two-zone nucleosome maps in {time.perf_counter()-t0:.1f}s (parity={pdiff:.2e})", flush=True)

    results = {}
    te_preds = {}

    for arm in arms:
        torch.manual_seed(seed)
        sc = StrandTiedScanner(init_pwms=t1_pwms, trainable=False, seed=seed)
        use_nuc = arm != "no_nuc"
        m = SearchFloorReservoirC10Net(
            sc, footprints=fps, out_dim=3, n_steps=2, train_footprints=False,
            use_nucleosome=use_nuc, init_alpha_nuc=init_alpha_nuc, nuc_half_window=73,
            nuc_two_zone=(arm == "two_zone_36bp"), nuc_core_half_window=36,
            left_flank=fl_l if use_nuc else "", right_flank=fl_r if use_nuc else "", seed=seed,
        )
        m.calibrate_search_floor_from_dna(seqs_to_onehot(tr_s[:512]), quantile=0.998)
        if arm == "flat_nuc":
            with torch.no_grad():
                m.nucleosome.w_gc.zero_()
                m.nucleosome.w_polyA.zero_()
                m.nucleosome.w_rot.zero_()
            m.nucleosome.w_gc.requires_grad_(False)
            m.nucleosome.w_polyA.requires_grad_(False)
            m.nucleosome.w_rot.requires_grad_(False)

        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_val = float("inf")
        best_state = copy.deepcopy(m.state_dict())
        rng = np.random.default_rng(seed)
        t_fit = time.perf_counter()
        n = len(tr_s)

        for ep in range(epochs):
            m.train()
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                opt.zero_grad()
                pred = _forward_cached_200(m, tr_c[0][idx], tr_c[1][idx], tr_c[2][idx], tr_c[3][idx], tr_c[4][idx])
                loss = F.mse_loss(pred, y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                vp = [
                    _forward_cached_200(m, va_c[0][s:s+512], va_c[1][s:s+512], va_c[2][s:s+512], va_c[3][s:s+512], va_c[4][s:s+512])
                    for s in range(0, len(va_s), 512)
                ]
                vloss = float(F.mse_loss(torch.cat(vp), y_va).item())
                if vloss < best_val:
                    best_val = vloss
                    best_state = copy.deepcopy(m.state_dict())

        fit_s = time.perf_counter() - t_fit
        m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            tp = [
                _forward_cached_200(m, te_c[0][s:s+512], te_c[1][s:s+512], te_c[2][s:s+512], te_c[3][s:s+512], te_c[4][s:s+512]).numpy()
                for s in range(0, len(te_s), 512)
            ]
            y_hat = np.concatenate(tp, axis=0)
        te_preds[arm] = y_hat

        r_hep, r_k562, r_wtc = [_pearson(y_te[:, j], y_hat[:, j]) for j in range(3)]
        r2_hep, r2_k562, r2_wtc = [_r2(y_te[:, j], y_hat[:, j]) for j in range(3)]
        rec = dict(
            params=sum(p.numel() for p in m.parameters() if p.requires_grad),
            fit_s=round(fit_s, 1),
            val_mse=round(best_val, 5),
            mean_r=round(float(np.mean([r_hep, r_k562, r_wtc])), 5),
            mean_r2=round(float(np.mean([r2_hep, r2_k562, r2_wtc])), 5),
            r_hepg2=round(r_hep, 5), r_k562=round(r_k562, 5), r_wtc11=round(r_wtc, 5),
            r2_hepg2=round(r2_hep, 5), r2_k562=round(r2_k562, 5), r2_wtc11=round(r2_wtc, 5),
        )
        if m.nucleosome is not None:
            with torch.no_grad():
                _, _, cov = m.forward_full(seqs_to_onehot(te_s[:256]))
                rec.update(
                    alpha_nuc=round(float(m.nucleosome.alpha_nuc().item()), 4),
                    mu_nuc=round(float(m.nucleosome.mu_nuc.item()), 3),
                    mean_cov_nuc=round(float(cov.mean().item()), 4),
                    w_gc=round(float(m.nucleosome.w_gc.item()), 3),
                    w_polyA=round(float(m.nucleosome.w_polyA.item()), 3),
                    w_rot=round(float(m.nucleosome.w_rot.item()), 3),
                    w_nuc_basal=[round(float(v), 3) for v in m.w_nuc_basal.detach().tolist()],
                )
                if m.nucleosome.two_zone:
                    rec.update(
                        w_arm_evict=round(float(torch.sigmoid(m.nucleosome.raw_w_arm_evict).item()), 4),
                        w_arm_mask=round(float(torch.sigmoid(m.nucleosome.raw_w_arm_mask).item()), 4),
                        w_polyA_arm=round(float(m.nucleosome.w_polyA_arm.item()), 4),
                    )
        results[arm] = rec
        extra = ""
        if arm == "two_zone_36bp":
            extra = f" | arm_evict={rec['w_arm_evict']:.3f} arm_mask={rec['w_arm_mask']:.3f} w_pA_arm={rec['w_polyA_arm']:+.3f}"
        print(
            f"  [{arm:13s}] {fit_s:5.1f}s | mean_r={rec['mean_r']:.4f} mean_R2={rec['mean_r2']:.4f} "
            f"(HepG2={r_hep:.4f} K562={r_k562:.4f} WTC11={r_wtc:.4f}) | alpha={rec.get('alpha_nuc',0):.3f} cov={rec.get('mean_cov_nuc',0):.3f}{extra}",
            flush=True,
        )

    if preds_npz is not None:
        preds_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(preds_npz, y_te=y_te, **te_preds)

    paired = {}
    if all(k in te_preds for k in ("no_nuc", "flat_nuc", "spec_nuc", "two_zone_36bp")):
        paired = {
            "flat_minus_no": _paired_bootstrap_r(y_te, te_preds["no_nuc"], te_preds["flat_nuc"]),
            "spec_minus_no": _paired_bootstrap_r(y_te, te_preds["no_nuc"], te_preds["spec_nuc"]),
            "spec_minus_flat": _paired_bootstrap_r(y_te, te_preds["flat_nuc"], te_preds["spec_nuc"]),
            "two_zone_minus_no": _paired_bootstrap_r(y_te, te_preds["no_nuc"], te_preds["two_zone_36bp"]),
            "two_zone_minus_flat": _paired_bootstrap_r(y_te, te_preds["flat_nuc"], te_preds["two_zone_36bp"]),
            "two_zone_minus_spec": _paired_bootstrap_r(y_te, te_preds["spec_nuc"], te_preds["two_zone_36bp"]),
        }
        print("  Paired bootstrap (N_test=4,000 held-out chromosomes):", json.dumps(paired, indent=2), flush=True)
    return dict(
        dataset="Agarwal_2025_lentiMPRA_200bp_joint",
        n_train=len(tr_s), n_val=len(va_s), n_test=len(te_s),
        seq_len=200, nuc_width=147, core_width=73, arm_width=37,
        epochs=epochs, seed=seed, arms=results, paired_bootstrap=paired,
    )


def run_pilot_dream71k(
    dream_dir: Path,
    *,
    arms: tuple[str, ...] = ("no_nuc", "flat_nuc", "spec_nuc", "two_zone_36bp"),
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 0.015,
    init_alpha_nuc: float = 0.05,
    seed: int = 17,
    preds_npz: Path | None = None,
) -> dict:
    print(f"\n=== PILOT 2: DREAM 71k HIGH-DEPTH (~100 CELLS/PROMOTER) YEAST PROMOTERS (arms={list(arms)}) ===", flush=True)
    expr = {}
    for line in (dream_dir / "filtered_test_data_with_MAUDE_expression.txt").read_text().splitlines():
        s, v = line.strip().split("\t")
        expr[s] = float(v)

    def extract_ins(full_seq: str) -> str | None:
        if full_seq.startswith(DREAM_LEFT_FLANK) and full_seq.endswith(DREAM_RIGHT_FLANK):
            ins = full_seq[len(DREAM_LEFT_FLANK) : -len(DREAM_RIGHT_FLANK)]
            if len(ins) == 80 and set(ins) <= set("ACGT"):
                return ins
        return None

    # Random high-depth promoters
    rand_s, rand_y = [], []
    with (dream_dir / "test_subset_ids/all_random_seqs.csv").open() as f:
        for r in csv.DictReader(f):
            s = r["sequence"]
            ins = extract_ins(s)
            if ins is not None and s in expr:
                rand_s.append(ins); rand_y.append(expr[s])
    rand_y = np.array(rand_y, dtype=np.float32)

    # Native yeast promoters (zero-shot)
    nat_s, nat_y = [], []
    with (dream_dir / "test_subset_ids/yeast_seqs.csv").open() as f:
        for r in csv.DictReader(f):
            s = r["sequence"]
            ins = extract_ins(s)
            if ins is not None and s in expr:
                nat_s.append(ins); nat_y.append(expr[s])
    nat_y = np.array(nat_y, dtype=np.float32)

    # Causal 1-bp motif & polyA/polyT tiling (zero-shot delta evaluation)
    tile_alt, tile_ref, tile_dy, tile_mot = [], [], [], []
    with (dream_dir / "test_subset_ids/motif_tiling_seqs.csv").open() as f:
        for r in csv.DictReader(f):
            sa, sr = r["alt_sequence"], r["ref_sequence"]
            ia, ir = extract_ins(sa), extract_ins(sr)
            if ia is not None and ir is not None and sa in expr and sr in expr:
                tile_alt.append(ia); tile_ref.append(ir)
                tile_dy.append(expr[sa] - expr[sr])
                tile_mot.append(r["alt_tag"].split("_")[1])
    tile_dy = np.array(tile_dy, dtype=np.float64)
    is_polyA_tile = np.array([m in ("polyA", "polyA.RC") for m in tile_mot], dtype=bool)

    rng_s = np.random.default_rng(seed)
    perm = rng_s.permutation(len(rand_s))
    n_tr, n_va = 4500, 850
    tr_s = [rand_s[i] for i in perm[:n_tr]]; y_tr = torch.tensor(rand_y[perm[:n_tr]], dtype=torch.float32)
    va_s = [rand_s[i] for i in perm[n_tr:n_tr+n_va]]; y_va = torch.tensor(rand_y[perm[n_tr:n_tr+n_va]], dtype=torch.float32)
    te_s = [rand_s[i] for i in perm[n_tr+n_va:]]; y_te = rand_y[perm[n_tr+n_va:]]
    print(f"  High-depth random split: train={len(tr_s)}, val={len(va_s)}, test={len(te_s)} | zero-shot native={len(nat_s)}, tiling={len(tile_dy)} (polyA/T={is_polyA_tile.sum()})", flush=True)

    X_tr = seqs_to_onehot(tr_s)
    X_va = seqs_to_onehot(va_s)
    X_te = seqs_to_onehot(te_s)
    X_nat = seqs_to_onehot(nat_s)
    X_ta = seqs_to_onehot(tile_alt)
    X_trf = seqs_to_onehot(tile_ref)

    fl_l, fl_r = make_constant_flanks("dream", flank_len=100)
    results = {}
    te_preds, tile_preds, nat_preds = {}, {}, {}

    for arm in arms:
        torch.manual_seed(seed)
        sc = StrandTiedScanner(init_pwms=None, K=32, width=9, trainable=True, seed=seed)
        use_nuc = arm != "no_nuc"
        m = SearchFloorReservoirC10Net(
            sc, footprints=None, out_dim=1, n_steps=2, train_footprints=True,
            use_nucleosome=use_nuc, init_alpha_nuc=init_alpha_nuc, nuc_half_window=73,
            nuc_two_zone=(arm == "two_zone_36bp"), nuc_core_half_window=36,
            left_flank=fl_l if use_nuc else "", right_flank=fl_r if use_nuc else "", seed=seed,
        )
        m.calibrate_search_floor_from_dna(X_tr[:1024], quantile=0.97)
        if arm == "flat_nuc":
            with torch.no_grad():
                m.nucleosome.w_gc.zero_(); m.nucleosome.w_polyA.zero_(); m.nucleosome.w_rot.zero_()
            m.nucleosome.w_gc.requires_grad_(False)
            m.nucleosome.w_polyA.requires_grad_(False)
            m.nucleosome.w_rot.requires_grad_(False)

        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_val = float("inf")
        best_state = copy.deepcopy(m.state_dict())
        rng = np.random.default_rng(seed)
        t_fit = time.perf_counter()

        for ep in range(epochs):
            m.train()
            p_idx = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), batch_size):
                idx = p_idx[s : s + batch_size]
                opt.zero_grad()
                loss = F.mse_loss(m(X_tr[idx]), y_tr[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                vp = [m(X_va[s:s+512]) for s in range(0, len(X_va), 512)]
                vloss = float(F.mse_loss(torch.cat(vp), y_va).item())
                if vloss < best_val:
                    best_val = vloss
                    best_state = copy.deepcopy(m.state_dict())

        fit_s = time.perf_counter() - t_fit
        m.load_state_dict(best_state)
        m.eval()

        @torch.no_grad()
        def eval_x(X):
            return torch.cat([m(X[s:s+512]) for s in range(0, len(X), 512)]).numpy().astype(np.float64)

        p_te = eval_x(X_te)
        p_nat = eval_x(X_nat)
        p_dy = eval_x(X_ta) - eval_x(X_trf)
        te_preds[arm] = p_te
        nat_preds[arm] = p_nat
        tile_preds[arm] = p_dy

        rec = dict(
            params=sum(p.numel() for p in m.parameters() if p.requires_grad),
            fit_s=round(fit_s, 1),
            val_mse=round(best_val, 5),
            rand_r=round(_pearson(y_te, p_te), 5),
            rand_r2=round(_r2(y_te, p_te), 5),
            native_r=round(_pearson(nat_y, p_nat), 5),
            native_r2=round(_r2(nat_y, p_nat), 5),
            tiling_all_r=round(_pearson(tile_dy, p_dy), 5),
            tiling_polyA_r=round(_pearson(tile_dy[is_polyA_tile], p_dy[is_polyA_tile]), 5),
            tiling_tf_r=round(_pearson(tile_dy[~is_polyA_tile], p_dy[~is_polyA_tile]), 5),
        )
        if m.nucleosome is not None:
            with torch.no_grad():
                _, _, cov = m.forward_full(X_te[:256])
                rec.update(
                    alpha_nuc=round(float(m.nucleosome.alpha_nuc().item()), 4),
                    mean_cov_nuc=round(float(cov.mean().item()), 4),
                    w_gc=round(float(m.nucleosome.w_gc.item()), 3),
                    w_polyA=round(float(m.nucleosome.w_polyA.item()), 3),
                    w_rot=round(float(m.nucleosome.w_rot.item()), 3),
                    w_nuc_basal=round(float(m.w_nuc_basal.mean().item()), 3),
                )
                if m.nucleosome.two_zone:
                    rec.update(
                        w_arm_evict=round(float(torch.sigmoid(m.nucleosome.raw_w_arm_evict).item()), 4),
                        w_arm_mask=round(float(torch.sigmoid(m.nucleosome.raw_w_arm_mask).item()), 4),
                        w_polyA_arm=round(float(m.nucleosome.w_polyA_arm.item()), 4),
                    )
        results[arm] = rec
        extra = ""
        if arm == "two_zone_36bp":
            extra = f" | arm_evict={rec['w_arm_evict']:.3f} arm_mask={rec['w_arm_mask']:.3f} w_pA_arm={rec['w_polyA_arm']:+.3f}"
        print(
            f"  [{arm:13s}] {fit_s:5.1f}s | rand_r={rec['rand_r']:.4f} (R2={rec['rand_r2']:.4f}) "
            f"| native_r={rec['native_r']:.4f} | tile_r(all/pA/TF)={rec['tiling_all_r']:.4f}/{rec['tiling_polyA_r']:.4f}/{rec['tiling_tf_r']:.4f} "
            f"| alpha={rec.get('alpha_nuc',0):.3f}{extra}",
            flush=True,
        )

    if preds_npz is not None:
        preds_npz.parent.mkdir(parents=True, exist_ok=True)
        save_d = dict(y_te=y_te, nat_y=nat_y, tile_dy=tile_dy, is_polyA_tile=is_polyA_tile)
        for k in te_preds:
            save_d[f"te_{k}"] = te_preds[k]
            save_d[f"nat_{k}"] = nat_preds[k]
            save_d[f"tile_{k}"] = tile_preds[k]
        np.savez_compressed(preds_npz, **save_d)

    paired = {}
    if all(k in te_preds for k in ("no_nuc", "spec_nuc", "two_zone_36bp")):
        paired = {
            "rand_two_zone_minus_no": _paired_bootstrap_r(y_te, te_preds["no_nuc"], te_preds["two_zone_36bp"]),
            "tile_two_zone_minus_no": _paired_bootstrap_r(tile_dy, tile_preds["no_nuc"], tile_preds["two_zone_36bp"]),
            "tile_polyA_two_zone_minus_no": _paired_bootstrap_r(tile_dy[is_polyA_tile], tile_preds["no_nuc"][is_polyA_tile], tile_preds["two_zone_36bp"][is_polyA_tile]),
            "tile_two_zone_minus_spec": _paired_bootstrap_r(tile_dy, tile_preds["spec_nuc"], tile_preds["two_zone_36bp"]),
        }
    return dict(
        dataset="DREAM_71k_high_depth_yeast",
        n_train=len(tr_s), n_val=len(va_s), n_test_rand=len(te_s),
        n_zeroshot_native=len(nat_s), n_zeroshot_tiling=len(tile_dy),
        epochs=epochs, seed=seed, arms=results, paired_bootstrap=paired,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--agarwal-npz", type=Path, default=Path("/tmp/lit_pilot/agarwal_lenti/joint_55k.npz"))
    ap.add_argument("--dream-dir", type=Path, default=Path("/tmp/lit_pilot/dream71k"))
    ap.add_argument("--pilots", nargs="+", default=["agarwal", "dream"])
    ap.add_argument("--arms", nargs="+", default=["no_nuc", "flat_nuc", "spec_nuc", "two_zone_36bp"])
    ap.add_argument("--agarwal-n-train", type=int, default=4000)
    ap.add_argument("--agarwal-epochs", type=int, default=8)
    ap.add_argument("--preds-npz", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("benchmarks/vep_game/nucleosome_36bp_pilot_results.json"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    entries, pwms = load_compact_atlas(args.atlas)
    t1 = [i for i, e in enumerate(entries) if e["tier"] == 1][:48]
    t1_entries = [entries[i] for i in t1]
    t1_pwms = pwms[t1]

    out = {}
    if "agarwal" in args.pilots:
        out["pilot_agarwal_200bp"] = run_pilot_agarwal(
            args.agarwal_npz, t1_pwms, t1_entries,
            arms=tuple(args.arms), n_train=args.agarwal_n_train, epochs=args.agarwal_epochs,
            preds_npz=args.preds_npz,
        )
    if "dream" in args.pilots:
        out["pilot_dream71k_high_depth"] = run_pilot_dream71k(
            args.dream_dir, arms=tuple(args.arms), preds_npz=args.preds_npz,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved pilot results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
