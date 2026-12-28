"""Wu et al. (2016) eLife GB1 4-Site Combinatorial Landscape Benchmark (FLIP splits).

Gold-standard real biological epistasis benchmark (4 directly interacting positions:
V39, D40, G41, V54 -> 8,733 curated variants; fitness heavy-tailed from 0.0 to 8.76).

Evaluates the full `F45` multi-metric vector (never R^2 alone!):
  1. Higher-order extrapolation (`three_vs_rest`: 0-3 mutants -> 5,743 unseen 4-mutants):
       - Additive baseline ceiling (`H0_additive`)
       - Global epistasis (`H1_two_state_boltzmann`)
       - Global + specific pairwise couplings (`H2_boltzmann_pairwise`)
       - Global + pairwise + 3-way epistasis (`H3_boltzmann_pair_3way`)
       - Black-box baselines (`HistGBDT`, `RandomForest`, `MLP`)
     Scored on: overall R^2/r/Spearman/NLL/coverage, rare high-fitness peak (y>=3.0)
     MAE & catastrophic error rate, sign-epistasis rescue error, catastrophic rate (>1.5, >2.5)
     & q99 severity, top-100 peak recall, and Real-vs-Generated Discriminator Arena.
  2. Multi-Cycle vs. Single-Shot Prospective Active Learning on `two_vs_rest`
     (starting from 381 0-2 mutants -> acquiring 240 real unseen 3-/4-mutants):
       - Tests whether 2 recursive cycles (2 x B=120 with mid-cycle refit + 20% exploration)
         eliminates the single-shot stale-model covariate shift observed on GRB2-SH3 and beats
         `random`, `uncertainty_sampling`, `qbc_disagreement`, and `coreset_diversity` on
         rare high-fitness peak discovery and catastrophic error reduction!
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..models_e2e import pearson_r
from ..protein_dms.compression import HeteroscedasticCalibrator, evaluate_probabilistic_nll
from ..protein_dms.encoding import AA_ALPHABET, AA_PROPS
from .discriminator_arena import DiscriminatorArena
from .generative_model import InterpretableGenerativeModel

AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
GB1_4_POS = (38, 39, 40, 53)  # 0-indexed positions for V39, D40, G41, V54


def load_flip_gb1_split(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Load FLIP Wu 2016 GB1 CSV into integer 4-site codes [N, 4] and targets for train/val/test."""
    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:16]
    tr_x, tr_y, va_x, va_y, te_x, te_y = [], [], [], [], [], []
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            seq = row["sequence"].strip().upper()
            code = [AA_TO_IDX[seq[p]] for p in GB1_4_POS]
            y = float(row["target"])
            if row["set"] == "train":
                if row.get("validation", "").strip().lower() == "true":
                    va_x.append(code)
                    va_y.append(y)
                else:
                    tr_x.append(code)
                    tr_y.append(y)
            else:
                te_x.append(code)
                te_y.append(y)
    return (
        np.array(tr_x, dtype=np.int64),
        np.array(tr_y, dtype=np.float64),
        np.array(va_x, dtype=np.int64),
        np.array(va_y, dtype=np.float64),
        np.array(te_x, dtype=np.int64),
        np.array(te_y, dtype=np.float64),
        sha,
    )


def encode_4site_features(X_idx: np.ndarray) -> np.ndarray:
    """Concatenate 4x20 one-hot (80) + 4x5 physical AA properties (20) -> 100D representation."""
    N = len(X_idx)
    oh = np.zeros((N, 4, 20), dtype=np.float64)
    rows = np.arange(N)
    for p in range(4):
        oh[rows, p, X_idx[:, p]] = 1.0
    phys = AA_PROPS[X_idx]  # [N, 4, 5]
    return np.hstack([oh.reshape(N, 80), phys.reshape(N, 20)])


def encode_4site_compact_phys(X_idx: np.ndarray) -> np.ndarray:
    """Compact 20D physical property representation [4 sites x 5 AA properties] for discriminators & coreset."""
    return AA_PROPS[X_idx].reshape(len(X_idx), 20).astype(np.float64)


class FourSiteEpistaticModel(nn.Module):
    """Interpretable hierarchical biophysical model for a 4-site combinatorial protein landscape.

    order=0: Strictly additive energy readout (no nonlinearity)
    order=1: Two-state Boltzmann global epistasis y = exp(log_s) * softplus(E) or y0 + A*sigmoid(E)
             (uses softplus/Boltzmann positive-fitness readout matching Wu 2016 enrichment fitness >= 0!)
    order=2: Global epistasis + specific pairwise couplings (5x5 AA physics + low-rank residual) on all 6 pairs
    order=3: Global + pairwise + CP-factorized 3-way epistasis across all 4 site triples!
    """

    def __init__(self, order: int = 2, pair_rank: int = 4, triple_rank: int = 4, l2: float = 1e-3):
        super().__init__()
        self.order = int(order)
        self.l2 = float(l2)
        self.register_buffer("aa_props", torch.from_numpy(AA_PROPS).float())  # [20, 5]

        # Additive site free energies: AA physics + per-residue delta
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.w_phys = nn.Parameter(torch.zeros(4, 5))
        self.delta = nn.Parameter(torch.zeros(4, 20))

        # Positive-fitness biophysical readout parameters (smooth Boltzmann/softplus floor at 0)
        self.log_scale = nn.Parameter(torch.tensor(0.5))
        self.beta_temp = nn.Parameter(torch.tensor(1.0))

        self.pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
        self.triples = [(i, j, k) for i in range(4) for j in range(i + 1, 4) for k in range(j + 1, 4)]

        if self.order >= 2:
            self.M_pair = nn.Parameter(torch.zeros(6, 5, 5))
            self.U_pair = nn.Parameter(torch.randn(6, 20, pair_rank) * 0.05)
            self.V_pair = nn.Parameter(torch.randn(6, 20, pair_rank) * 0.05)
        if self.order >= 3:
            self.T_a = nn.Parameter(torch.randn(4, 20, triple_rank) * 0.04)
            self.T_b = nn.Parameter(torch.randn(4, 20, triple_rank) * 0.04)
            self.T_c = nn.Parameter(torch.randn(4, 20, triple_rank) * 0.04)

    def latent_energy(self, x_idx: torch.Tensor) -> torch.Tensor:
        # Site energies [4, 20]
        site_tbl = torch.einsum("pf,af->pa", self.w_phys, self.aa_props) + self.delta
        E = self.bias.expand(x_idx.shape[0]).clone()
        for p in range(4):
            E = E + site_tbl[p, x_idx[:, p]]

        if self.order >= 2:
            for idx_p, (i, j) in enumerate(self.pairs):
                pi = self.aa_props[x_idx[:, i]]  # [N, 5]
                pj = self.aa_props[x_idx[:, j]]  # [N, 5]
                e_phys = torch.einsum("nf,fg,ng->n", pi, self.M_pair[idx_p], pj)
                e_res = (self.U_pair[idx_p, x_idx[:, i]] * self.V_pair[idx_p, x_idx[:, j]]).sum(dim=-1)
                E = E + e_phys + e_res

        if self.order >= 3:
            for idx_t, (i, j, k) in enumerate(self.triples):
                e3 = (
                    self.T_a[idx_t, x_idx[:, i]]
                    * self.T_b[idx_t, x_idx[:, j]]
                    * self.T_c[idx_t, x_idx[:, k]]
                ).sum(dim=-1)
                E = E + e3
        return E

    def forward(self, x_idx: torch.Tensor) -> torch.Tensor:
        E = self.latent_energy(x_idx)
        if self.order == 0:
            return E
        # Smooth biophysical positive-fitness envelope: scale * softplus(beta * E) / beta
        b = F.softplus(self.beta_temp) + 0.25
        return F.softplus(self.log_scale) * F.softplus(b * E) / b

    def reg_loss(self) -> torch.Tensor:
        reg = self.l2 * (self.delta.pow(2).mean() + 0.2 * self.w_phys.pow(2).mean())
        if self.order >= 2:
            reg = reg + self.l2 * 2.0 * (
                self.M_pair.pow(2).mean() + self.U_pair.pow(2).mean() + self.V_pair.pow(2).mean()
            )
        if self.order >= 3:
            reg = reg + self.l2 * 3.5 * (
                self.T_a.pow(2).mean() + self.T_b.pow(2).mean() + self.T_c.pow(2).mean()
            )
        return reg

    def fit_data(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        epochs: int = 450,
        lr: float = 0.03,
        seed: int = 0,
        device=None,
    ) -> "FourSiteEpistaticModel":
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.to(dev)
        xt = torch.from_numpy(X_tr).long().to(dev)
        yt = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
        xv = torch.from_numpy(X_va).long().to(dev)
        yv = torch.from_numpy(y_va.astype(np.float32)).to(dev)

        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_v = float("inf")
        best_st = None
        for ep in range(epochs):
            self.train()
            loss = F.mse_loss(self.forward(xt), yt) + self.reg_loss()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if ep % 5 == 0 or ep == epochs - 1:
                self.eval()
                with torch.no_grad():
                    vl = float(F.mse_loss(self.forward(xv), yv).item())
                if vl < best_v:
                    best_v = vl
                    best_st = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        if best_st is not None:
            self.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
        self.eval()
        return self

    @torch.no_grad()
    def predict(self, X_idx: np.ndarray) -> np.ndarray:
        self.eval()
        dev = self.bias.device
        return self.forward(torch.from_numpy(X_idx).long().to(dev)).cpu().numpy().astype(np.float64)


def compute_f45_gb1_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_add_pred: np.ndarray,
    y_va: Optional[np.ndarray] = None,
    pred_va: Optional[np.ndarray] = None,
    cat_thresh: float = 1.5,
) -> Dict[str, Any]:
    """Full F45 multi-metric vector on Wu 2016 GB1 unseen combinatorial variants."""
    err = np.abs(y_true - y_pred)
    r = pearson_r(y_true, y_pred)
    r2 = 1.0 - float(np.mean((y_true - y_pred) ** 2)) / max(float(np.var(y_true)), 1e-12)
    rho = float(spearmanr(y_true, y_pred).statistic)
    cat_mask = err > cat_thresh
    ext_mask = err > 2.5

    # Rare high-fitness peaks (y >= 3.0, top ~8% functional peaks)
    peak_mask = y_true >= 3.0
    # Sign-epistasis / rescue regime: additive predicts low (<0.8) yet true fitness is high (>=2.0),
    # OR additive predicts high (>=2.0) yet variant collapses (<0.3)
    sign_epi_mask = ((y_add_pred < 0.8) & (y_true >= 2.0)) | ((y_add_pred >= 2.0) & (y_true < 0.3))

    # Top-100 discovery recall (how many of the true top-100 highest-fitness 4-mutants are in predicted top-200)
    k_top = min(100, len(y_true) // 10)
    true_top = set(np.argsort(-y_true)[:k_top].tolist())
    pred_top2k = set(np.argsort(-y_pred)[: 2 * k_top].tolist())
    top100_recall_at_200 = len(true_top & pred_top2k) / max(k_top, 1)

    out: Dict[str, Any] = {
        "overall_r": round(r, 4),
        "overall_r2": round(r2, 4),
        "spearman_rho": round(0.0 if np.isnan(rho) else rho, 4),
        "overall_mae": round(float(np.mean(err)), 4),
        "p99_abs_error": round(float(np.quantile(err, 0.99)), 4),
        "catastrophic_error_rate_gt1p5": round(float(np.mean(cat_mask)), 4),
        "extreme_catastrophic_rate_gt2p5": round(float(np.mean(ext_mask)), 4),
        "catastrophic_mean_severity": round(float(np.mean(err[cat_mask])), 4) if np.any(cat_mask) else 0.0,
        "rare_high_fitness_peak_mae": round(float(np.mean(err[peak_mask])), 4) if np.any(peak_mask) else None,
        "rare_high_fitness_peak_cat_rate": round(float(np.mean(err[peak_mask] > cat_thresh)), 4) if np.any(peak_mask) else None,
        "sign_epistasis_rescue_mae": round(float(np.mean(err[sign_epi_mask])), 4) if np.any(sign_epi_mask) else None,
        "sign_epistasis_rescue_cat_rate": round(float(np.mean(err[sign_epi_mask] > cat_thresh)), 4) if np.any(sign_epi_mask) else None,
        "top100_peak_recall_at_200": round(float(top100_recall_at_200), 4),
    }

    if y_va is not None and pred_va is not None:
        p_va_norm = np.clip(pred_va / max(float(np.percentile(pred_va, 95)), 1.0), 0.02, 0.98)
        p_te_norm = np.clip(y_pred / max(float(np.percentile(pred_va, 95)), 1.0), 0.02, 0.98)
        cal = HeteroscedasticCalibrator().fit(y_va, pred_va, p_va_norm, None)
        pr = evaluate_probabilistic_nll(y_true, y_pred, cal.predict_var(p_te_norm, None))
        out["confirm_nll_bits"] = pr["nll_bits_per_sample"]
        out["cov_95"] = pr["z_within_2sd"]
    return out


class _FourSiteShim(InterpretableGenerativeModel):
    def __init__(self, mod: FourSiteEpistaticModel, cal: HeteroscedasticCalibrator, scale_ref: float, idx_map: Dict[bytes, np.ndarray], name: str):
        super().__init__(terms=[], variance_terms=[], name=name)
        self.mod = mod
        self.cal = cal
        self.scale_ref = max(scale_ref, 1.0)
        self.idx_map = idx_map

    def _to_idx(self, X: np.ndarray) -> np.ndarray:
        return np.stack([self.idx_map[row.tobytes()] for row in X], axis=0)

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        return self.mod.predict(self._to_idx(X))

    def predict_aleatoric_var(self, X: np.ndarray) -> np.ndarray:
        mu = self.predict_mean(X)
        p = np.clip(mu / self.scale_ref, 0.02, 0.98)
        return self.cal.predict_var(p, None)


def run_wu2016_gb1_benchmark(
    splits_dir: Path,
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # =========================================================================
    # PART 1: Locked `three_vs_rest` Higher-Order Epistasis Extrapolation
    #         (Train 0-3 mutants -> Untouched Confirmation 5,743 4-mutants!)
    # =========================================================================
    X_tr, y_tr, X_va, y_va, X_te, y_te, sha3 = load_flip_gb1_split(splits_dir / "three_vs_rest.csv")
    F_tr, F_va, F_te = encode_4site_features(X_tr), encode_4site_features(X_va), encode_4site_features(X_te)

    # Explicit Additive Ceiling (F45)
    add_ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(F_tr[:, :80], y_tr)
    p_add_va = add_ridge.predict(F_va[:, :80])
    p_add_te = add_ridge.predict(F_te[:, :80])

    # Biophysical epistatic hierarchy: H0 (additive), H1 (global), H2 (+pairwise), H3 (+pairwise+3way)
    h0 = FourSiteEpistaticModel(order=0, l2=1e-3).fit_data(X_tr, y_tr, X_va, y_va, epochs=360, lr=0.04, seed=seed, device=dev)
    h1 = FourSiteEpistaticModel(order=1, l2=1e-3).fit_data(X_tr, y_tr, X_va, y_va, epochs=420, lr=0.04, seed=seed + 1, device=dev)
    h2 = FourSiteEpistaticModel(order=2, pair_rank=5, l2=1.5e-3).fit_data(X_tr, y_tr, X_va, y_va, epochs=480, lr=0.03, seed=seed + 2, device=dev)
    h3 = FourSiteEpistaticModel(order=3, pair_rank=5, triple_rank=4, l2=2e-3).fit_data(X_tr, y_tr, X_va, y_va, epochs=520, lr=0.025, seed=seed + 3, device=dev)

    # Black-box baselines
    gbdt = HistGradientBoostingRegressor(max_depth=6, max_iter=200, learning_rate=0.06, random_state=seed).fit(F_tr, y_tr)
    rf = RandomForestRegressor(n_estimators=140, max_depth=16, min_samples_leaf=3, random_state=seed, n_jobs=1).fit(F_tr, y_tr)
    mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(128, 64), alpha=2e-2, max_iter=260, early_stopping=True, random_state=seed),
    ).fit(F_tr, y_tr)

    part1_evals = {
        "Additive_OneHot_Ridge": compute_f45_gb1_metrics(y_te, p_add_te, p_add_te, y_va, p_add_va),
        "H0_additive_biophys": compute_f45_gb1_metrics(y_te, h0.predict(X_te), p_add_te, y_va, h0.predict(X_va)),
        "H1_global_epistasis": compute_f45_gb1_metrics(y_te, h1.predict(X_te), p_add_te, y_va, h1.predict(X_va)),
        "H2_global_plus_pairwise": compute_f45_gb1_metrics(y_te, h2.predict(X_te), p_add_te, y_va, h2.predict(X_va)),
        "H3_global_pair_plus_3way": compute_f45_gb1_metrics(y_te, h3.predict(X_te), p_add_te, y_va, h3.predict(X_va)),
        "BlackBox_HistGBDT": compute_f45_gb1_metrics(y_te, gbdt.predict(F_te), p_add_te, y_va, gbdt.predict(F_va)),
        "BlackBox_RandomForest": compute_f45_gb1_metrics(y_te, rf.predict(F_te), p_add_te, y_va, rf.predict(F_va)),
        "BlackBox_MLP": compute_f45_gb1_metrics(y_te, mlp.predict(F_te), p_add_te, y_va, mlp.predict(F_va)),
    }

    # Direct Real-vs-Generated Discriminator Arena progression: H0 -> H1 -> H2 -> H3
    P_tr = encode_4site_compact_phys(X_tr)
    P_va = encode_4site_compact_phys(X_va)
    idx_map: Dict[bytes, np.ndarray] = {}
    for arr, xraw in ((P_tr, X_tr), (P_va, X_va)):
        for i in range(len(arr)):
            k = arr[i].tobytes()
            if k in idx_map and not np.array_equal(idx_map[k], xraw[i]):
                arr[i, 0] += 1e-9 * (i + 1)
                k = arr[i].tobytes()
            idx_map[k] = xraw[i]
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(P_tr), size=min(1400, len(P_tr)), replace=False)

    arena = DiscriminatorArena(auroc_threshold=0.56, alpha=0.005)
    disc_prog = {}
    for mname, mod in (
        ("H0_additive", h0),
        ("H1_global_epistasis", h1),
        ("H2_global_plus_pairwise", h2),
        ("H3_global_pair_plus_3way", h3),
    ):
        pva = mod.predict(X_va)
        sc_ref = float(np.percentile(pva, 95))
        cal = HeteroscedasticCalibrator().fit(y_va, pva, np.clip(pva / max(sc_ref, 1.0), 0.02, 0.98), None)
        shim = _FourSiteShim(mod, cal, sc_ref, idx_map, mname)
        if mname == "H0_additive":
            while len(arena.active_discriminators) < 4 and arena.has_unexplored_inventions():
                arena.invent_next_discriminator(shim, P_tr[sub], y_tr[sub], P_va, y_va, seed=seed)
        ev = arena.evaluate_active(shim, P_tr[sub], y_tr[sub], P_va, y_va, seed=seed)
        disc_prog[mname] = {r["name"]: r["dev_auroc"] for r in ev["all_results"]}

    # =========================================================================
    # PART 2: Multi-Cycle vs. Single-Shot Prospective Real Active Learning
    #         on `two_vs_rest` (381 0-2 mutants -> +240 real 3-/4-mutants!)
    # =========================================================================
    X2_tr, y2_tr, X2_va, y2_va, X2_rest, y2_rest, sha2 = load_flip_gb1_split(splits_dir / "two_vs_rest.csv")
    # Partition X2_rest cleanly into: 6,309 real queryable experimental pool + 2,000 untouched confirmation 3-/4-mutants
    perm2 = rng.permutation(len(X2_rest))
    conf_idx = perm2[:2000]
    pool_idx = perm2[2000:]
    X2_conf, y2_conf = X2_rest[conf_idx], y2_rest[conf_idx]
    X2_pool, y2_pool = X2_rest[pool_idx], y2_rest[pool_idx]

    F2_tr = encode_4site_features(X2_tr)
    F2_conf = encode_4site_features(X2_conf)
    add2 = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(F2_tr[:, :80], y2_tr)
    p2_add_conf = add2.predict(F2_conf[:, :80])

    base_m = FourSiteEpistaticModel(order=2, pair_rank=4, l2=2e-3).fit_data(
        X2_tr, y2_tr, X2_va, y2_va, epochs=420, lr=0.03, seed=seed, device=dev
    )
    base_al_metrics = compute_f45_gb1_metrics(y2_conf, base_m.predict(X2_conf), p2_add_conf, y2_va, base_m.predict(X2_va))

    P2_pool = encode_4site_compact_phys(X2_pool)
    P2_tr = encode_4site_compact_phys(X2_tr)

    def _select_hybrid_eig_batch(
        cur_X: np.ndarray,
        cur_y: np.ndarray,
        avail_mask: np.ndarray,
        batch_k: int,
        explore_frac: float,
        step_seed: int,
    ) -> np.ndarray:
        """Select batch combining competing-hypothesis disagreement (H1 vs H2 vs H3 ensemble) +
        predicted high-fitness tail focus + diversity + uniform exploration floor (preventing covariate shift!)."""
        avail_ids = np.flatnonzero(avail_mask)
        X_av = X2_pool[avail_ids]
        m1 = FourSiteEpistaticModel(order=1, l2=1.5e-3).fit_data(cur_X, cur_y, X2_va, y2_va, epochs=300, lr=0.04, seed=step_seed, device=dev)
        m2 = FourSiteEpistaticModel(order=2, pair_rank=4, l2=2e-3).fit_data(cur_X, cur_y, X2_va, y2_va, epochs=360, lr=0.03, seed=step_seed + 1, device=dev)
        m3 = FourSiteEpistaticModel(order=3, pair_rank=4, triple_rank=3, l2=2.5e-3).fit_data(cur_X, cur_y, X2_va, y2_va, epochs=360, lr=0.025, seed=step_seed + 2, device=dev)
        p1, p2, p3 = m1.predict(X_av), m2.predict(X_av), m3.predict(X_av)
        struct_var = np.var(np.stack([p1, p2, p3], axis=0), axis=0)
        # Upper-confidence / rare-peak potential: focus where competing epistatic models diverge OR predict high fitness!
        mu_bar = (p1 + p2 + p3) / 3.0
        # Standardize components
        sv_n = struct_var / max(float(np.std(struct_var)), 1e-6)
        pk_n = np.maximum(mu_bar, 0.0) / max(float(np.std(mu_bar)), 1e-6)
        base_u = 1.4 * sv_n + 0.9 * pk_n

        n_exp = int(round(explore_frac * batch_k))
        n_opt = batch_k - n_exp
        rng_s = np.random.default_rng(step_seed + 99)

        # Greedy diverse top-n_opt from top-1500 candidates
        top_c = np.argsort(-base_u)[: min(1500, len(avail_ids))]
        P_top = P2_pool[avail_ids[top_c]]
        min_d = np.min(cdist(P_top, encode_4site_compact_phys(cur_X)), axis=1)
        chosen_local: List[int] = []
        used = np.zeros(len(top_c), dtype=bool)
        for _ in range(n_opt):
            d_n = min_d / max(float(np.median(min_d[~used])) if np.any(~used) else 1.0, 1e-3)
            sc = base_u[top_c] + 0.45 * np.tanh(d_n)
            sc[used] = -1e18
            b = int(np.argmax(sc))
            used[b] = True
            chosen_local.append(int(avail_ids[top_c[b]]))
            min_d = np.minimum(min_d, np.linalg.norm(P_top - P_top[b][None, :], axis=1))

        # Mix in uniform exploration floor to prevent stale-model covariate shift!
        rem = [int(i) for i in avail_ids if i not in set(chosen_local)]
        if n_exp > 0 and rem:
            exp_pick = rng_s.choice(rem, size=min(n_exp, len(rem)), replace=False).tolist()
            chosen_local.extend(exp_pick)
        return np.array(chosen_local, dtype=np.int64)

    B_total = 240
    # Strategy 1: Random
    idx_rand = rng.choice(len(X2_pool), size=B_total, replace=False)
    # Strategy 2: QBC (RF tree variance on 4-site features)
    rf_qbc = RandomForestRegressor(n_estimators=60, max_depth=12, random_state=seed, n_jobs=1).fit(F2_tr, y2_tr)
    F2_pool = encode_4site_features(X2_pool)
    qbc_v = np.var(np.stack([e.predict(F2_pool) for e in rf_qbc.estimators_], axis=0), axis=0)
    idx_qbc = np.argsort(-qbc_v)[:B_total]
    # Strategy 3: Coreset diversity
    md2 = np.min(cdist(P2_pool, P2_tr), axis=1)
    used_cs = np.zeros(len(X2_pool), dtype=bool)
    cs_sel = []
    for _ in range(B_total):
        sc = md2.copy()
        sc[used_cs] = -1e18
        b = int(np.argmax(sc))
        used_cs[b] = True
        cs_sel.append(b)
        md2 = np.minimum(md2, np.linalg.norm(P2_pool - P2_pool[b][None, :], axis=1))
    idx_cs = np.array(cs_sel, dtype=np.int64)
    # Strategy 4: Single-shot pure EIG (B=240, 0% exploration mix, no mid-cycle refit)
    idx_single = _select_hybrid_eig_batch(X2_tr, y2_tr, np.ones(len(X2_pool), dtype=bool), B_total, explore_frac=0.0, step_seed=seed + 50)
    # Strategy 5: Multi-Cycle Recursive Discovery (2 cycles x B=120 with mid-cycle refit + 25% exploration floor!)
    avail = np.ones(len(X2_pool), dtype=bool)
    c1 = _select_hybrid_eig_batch(X2_tr, y2_tr, avail, B_total // 2, explore_frac=0.25, step_seed=seed + 70)
    avail[c1] = False
    c2 = _select_hybrid_eig_batch(
        np.vstack([X2_tr, X2_pool[c1]]), np.concatenate([y2_tr, y2_pool[c1]]),
        avail, B_total - len(c1), explore_frac=0.25, step_seed=seed + 90,
    )
    idx_multi = np.concatenate([c1, c2])

    al_results: Dict[str, Any] = {
        "budget_total": B_total,
        "base_train_0_to_2_mutants": len(X2_tr),
        "confirm_unseen_3_to_4_mutants": len(X2_conf),
        "base_metrics": base_al_metrics,
        "strategies": {},
    }
    for s_name, s_idx in (
        ("random", idx_rand),
        ("qbc_disagreement", idx_qbc),
        ("coreset_diversity", idx_cs),
        ("single_shot_eig_no_explore", idx_single),
        ("multi_cycle_recursive_eig_2x120", idx_multi),
    ):
        aug_X = np.vstack([X2_tr, X2_pool[s_idx]])
        aug_y = np.concatenate([y2_tr, y2_pool[s_idx]])
        m_f = FourSiteEpistaticModel(order=2, pair_rank=4, l2=2e-3).fit_data(
            aug_X, aug_y, X2_va, y2_va, epochs=450, lr=0.03, seed=seed + 111, device=dev
        )
        met = compute_f45_gb1_metrics(y2_conf, m_f.predict(X2_conf), p2_add_conf, y2_va, m_f.predict(X2_va))
        met["high_fitness_peaks_discovered_in_batch_y_ge_3"] = int(np.sum(y2_pool[s_idx] >= 3.0))
        al_results["strategies"][s_name] = met

    report = {
        "dataset": f"Wu et al. (2016) eLife GB1 4-site (V39/D40/G41/V54) via FLIP (three_vs_rest sha={sha3}, two_vs_rest sha={sha2})",
        "part1_three_vs_rest_splits": {"train_0_to_3": len(X_tr), "val": len(X_va), "confirm_unseen_4mut": len(X_te)},
        "part1_f45_multi_metric_confirmation": part1_evals,
        "part1_discriminator_arena": disc_prog,
        "part2_two_vs_rest_active_learning": al_results,
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "wu2016_gb1_epistasis_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    splits_p = Path("/home/agy/.gemini/antigravity-cli/brain/948d7362-0909-4d49-881d-57900b594498/scratch/wu2016_gb1/splits")
    out_p = Path(__file__).resolve().parent.parent / "runs" / "discovery_engine_wu2016_gb1_4site"
    rep = run_wu2016_gb1_benchmark(splits_p, out_p, seed=42)
    print(json.dumps(rep, indent=2))
