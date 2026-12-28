"""Adversarial Falsification Arena with Progressive Discriminator Invention & Regression Bank.

Implements Section 2 of `RECURSIVE_DISCOVERY_DESIGN.md`:
  - Uses experimental data directly as the reference distribution (`(X_real, Y_real)` vs
    `(X_real, Y_gen ~ P_M(Y | X_real))`), plus optional marginal input audit (`X_real` vs `X_gen`).
  - Evaluates discriminators strictly on independent `dev` data with bootstrap confidence
    intervals, Mann-Whitney / permutation p-values, and a `Real_A vs Real_B` negative-control
    calibration check to prevent false positives.
  - When existing discriminators FAIL to distinguish Real vs Generated on `dev`, the arena
    invents and evaluates genuinely different discriminator classes (different representations,
    architectures, objectives, and two-sample statistical tests):
      Stage 0: `LinearLogisticRawXY`         (linear classifier on raw (X, Y))
      Stage 1: `MLPRawXY`                    (unrestricted neural MLP on raw (X, Y))
      Stage 2: `ResidualSpaceGBDT`           (residual-space representation (X, r, |r|, r^2, z) + GBDT)
      Stage 3: `InteractionTailForest`       (pairwise interactions x_i*x_j + tail indicators + ExtraTrees)
      Stage 4: `SpectralKernelTwoSampleTest` (multi-scale RBF MMD + Energy distance + Fourier/tail KS test)
  - Preserves every successful historical discriminator in a persistent **regression bank**
    and re-evaluates all archived discriminators after model revisions to prevent regressions.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .generative_model import InterpretableGenerativeModel


@dataclass
class DiscriminatorResult:
    """Standardized out-of-sample evaluation result from a discriminator."""

    name: str
    family: str
    representation: str
    dev_auroc: float
    auroc_ci_low: float
    auroc_ci_high: float
    p_value: float
    neg_control_auroc: float
    neg_control_passed: bool
    succeeded: bool
    elapsed_s: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "representation": self.representation,
            "dev_auroc": round(self.dev_auroc, 4),
            "auroc_ci_low": round(self.auroc_ci_low, 4),
            "auroc_ci_high": round(self.auroc_ci_high, 4),
            "p_value": float(f"{self.p_value:.3e}"),
            "neg_control_auroc": round(self.neg_control_auroc, 4),
            "neg_control_passed": bool(self.neg_control_passed),
            "succeeded": bool(self.succeeded),
            "elapsed_s": round(self.elapsed_s, 3),
            "diagnostics": self.diagnostics,
        }


def _bootstrap_auroc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 200, seed: int = 0) -> Tuple[float, float, float]:
    auc = float(roc_auc_score(y_true, scores))
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    vals = []
    for _ in range(n_boot):
        pi = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ni = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([pi, ni])
        vals.append(float(roc_auc_score(y_true[idx], scores[idx])))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return auc, float(lo), float(hi)


def _mwu_pvalue(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    try:
        res = mannwhitneyu(scores_pos, scores_neg, alternative="greater")
        return float(res.pvalue)
    except Exception:
        return 1.0


class BaseDiscriminator:
    """Base interface for all discriminators in the arena."""

    name: str = "base"
    family: str = "base"
    representation: str = "raw_xy"

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        raise NotImplementedError

    def fit_and_score(
        self,
        X_tr: np.ndarray,
        y_real_tr: np.ndarray,
        y_gen_tr: np.ndarray,
        X_dev: np.ndarray,
        y_real_dev: np.ndarray,
        y_gen_dev: np.ndarray,
        model: InterpretableGenerativeModel,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Fit strictly on train (real vs gen) and return (dev_real_scores, dev_gen_scores, diagnostics)."""
        raise NotImplementedError

    def evaluate(
        self,
        X_tr: np.ndarray,
        y_real_tr: np.ndarray,
        y_gen_tr: np.ndarray,
        X_dev: np.ndarray,
        y_real_dev: np.ndarray,
        y_gen_dev: np.ndarray,
        model: InterpretableGenerativeModel,
        auroc_threshold: float = 0.56,
        alpha: float = 0.01,
        seed: int = 0,
    ) -> DiscriminatorResult:
        t0 = time.perf_counter()
        s_real, s_gen, diag = self.fit_and_score(
            X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=seed
        )
        y_bin = np.concatenate([np.ones(len(s_real)), np.zeros(len(s_gen))])
        sc_all = np.concatenate([s_real, s_gen])
        auc, lo, hi = _bootstrap_auroc_ci(y_bin, sc_all, n_boot=200, seed=seed + 17)
        pval = _mwu_pvalue(s_real, s_gen)

        # Negative-control calibration check: Real_dev split A vs Real_dev split B
        rng = np.random.default_rng(seed + 99)
        perm = rng.permutation(len(s_real))
        half = len(perm) // 2
        if half >= 10:
            nc_y = np.concatenate([np.ones(half), np.zeros(half)])
            nc_s = np.concatenate([s_real[perm[:half]], s_real[perm[half : 2 * half]]])
            nc_auc = float(roc_auc_score(nc_y, nc_s))
            nc_ok = abs(nc_auc - 0.5) < 0.12
        else:
            nc_auc = 0.5
            nc_ok = True

        # Also support non-parametric statistical test override (e.g. MMD/KS) stored in diagnostics
        stat_p = float(diag.get("two_sample_p_value", 1.0))
        effective_p = min(pval, stat_p)
        succeeded = bool(
            nc_ok
            and (
                (auc >= auroc_threshold and lo > 0.52 and pval < alpha)
                or (stat_p < alpha / 5.0 and auc >= 0.54)
            )
        )
        return DiscriminatorResult(
            name=self.name,
            family=self.family,
            representation=self.representation,
            dev_auroc=auc,
            auroc_ci_low=lo,
            auroc_ci_high=hi,
            p_value=effective_p,
            neg_control_auroc=nc_auc,
            neg_control_passed=nc_ok,
            succeeded=succeeded,
            elapsed_s=time.perf_counter() - t0,
            diagnostics=diag,
        )


def _extract_linear_or_tree_diagnostics(
    X_dev: np.ndarray,
    y_real_dev: np.ndarray,
    y_gen_dev: np.ndarray,
    s_real: np.ndarray,
    s_gen: np.ndarray,
    model: InterpretableGenerativeModel,
    feat_names: List[str],
    importances: np.ndarray,
) -> Dict[str, Any]:
    """Identify WHICH statistical structure (mean, variance, tail, variables) caused discrimination."""
    mu_dev = model.predict_mean(X_dev)
    sd_dev = np.sqrt(np.maximum(model.predict_aleatoric_var(X_dev), 1e-6))
    r_real = y_real_dev - mu_dev
    r_gen = y_gen_dev - mu_dev
    z_real = r_real / sd_dev
    z_gen = r_gen / sd_dev

    # Weight real points by discriminator confidence s_real (high s_real = most distinguishably real/unmodeled)
    w = np.clip(s_real - float(np.median(s_real)), 0.0, None)
    if float(np.sum(w)) < 1e-8:
        w = np.ones_like(s_real)
    w = w / np.sum(w)

    D = X_dev.shape[1]
    var_focus = []
    for j in range(D):
        # Correlation of |x_j| and x_j with discriminator score s_real
        xj_sd = float(np.std(X_dev[:, j]))
        axj_sd = float(np.std(np.abs(X_dev[:, j])))
        s_sd = float(np.std(s_real))
        c_lin = abs(float(np.corrcoef(X_dev[:, j], s_real)[0, 1])) if (s_sd > 1e-8 and xj_sd > 1e-8) else 0.0
        c_abs = abs(float(np.corrcoef(np.abs(X_dev[:, j]), s_real)[0, 1])) if (s_sd > 1e-8 and axj_sd > 1e-8) else 0.0
        var_focus.append((max(c_lin, c_abs), j))
    var_focus.sort(reverse=True)

    # Separate mean-residual discrepancy vs variance-discrepancy vs tail-discrepancy
    mean_disc_corr = abs(float(np.corrcoef(r_real, s_real)[0, 1])) if np.std(s_real) > 1e-8 else 0.0
    var_disc_corr = abs(float(np.corrcoef(r_real ** 2, s_real)[0, 1])) if np.std(s_real) > 1e-8 else 0.0
    tail_rate_real = float(np.mean(np.abs(z_real) > 2.5))
    tail_rate_gen = float(np.mean(np.abs(z_gen) > 2.5))

    top_idx = np.argsort(-importances)[:6]
    top_feats = [(feat_names[int(i)], round(float(importances[int(i)]), 4)) for i in top_idx if i < len(feat_names)]

    primary_channel = "variance_or_tail" if (var_disc_corr > 1.25 * mean_disc_corr or (tail_rate_real > 2.2 * max(tail_rate_gen, 0.01))) else "mean_mechanism"
    return {
        "primary_discrepancy_channel": primary_channel,
        "mean_residual_disc_corr": round(mean_disc_corr, 4),
        "var_residual_disc_corr": round(var_disc_corr, 4),
        "tail_rate_real_gt2p5sd": round(tail_rate_real, 4),
        "tail_rate_gen_gt2p5sd": round(tail_rate_gen, 4),
        "top_discriminative_features": top_feats,
        "top_suspected_vars": [int(j) for _, j in var_focus[:4]],
    }


class LinearLogisticRawXYDiscriminator(BaseDiscriminator):
    """Stage 0 baseline: linear logistic classifier on raw (X, Y) + quadratic Y^2."""

    name = "D0_LinearLogisticRawXY"
    family = "linear_classifier"
    representation = "raw_xy"

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        D = X.shape[1]
        F = np.column_stack([X, y])
        names = [f"x{j}" for j in range(D)] + ["y"]
        return F, names

    def fit_and_score(self, X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=0):
        F_tr_p, names = self.build_features(X_tr, y_real_tr, model)
        F_tr_n, _ = self.build_features(X_tr, y_gen_tr, model)
        F_dv_p, _ = self.build_features(X_dev, y_real_dev, model)
        F_dv_n, _ = self.build_features(X_dev, y_gen_dev, model)

        scaler = StandardScaler()
        X_fit = scaler.fit_transform(np.vstack([F_tr_p, F_tr_n]))
        y_fit = np.concatenate([np.ones(len(F_tr_p)), np.zeros(len(F_tr_n))])
        clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
        clf.fit(X_fit, y_fit)
        s_real = clf.predict_proba(scaler.transform(F_dv_p))[:, 1]
        s_gen = clf.predict_proba(scaler.transform(F_dv_n))[:, 1]
        imp = np.abs(clf.coef_.ravel())
        diag = _extract_linear_or_tree_diagnostics(X_dev, y_real_dev, y_gen_dev, s_real, s_gen, model, names, imp)
        return s_real, s_gen, diag


class MLPRawXYDiscriminator(BaseDiscriminator):
    """Stage 1 neural discriminator: unrestricted MLP on raw (X, Y)."""

    name = "D1_MLPRawXY"
    family = "neural_mlp"
    representation = "raw_xy"

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        D = X.shape[1]
        return np.column_stack([X, y]), [f"x{j}" for j in range(D)] + ["y"]

    def fit_and_score(self, X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=0):
        F_tr_p, names = self.build_features(X_tr, y_real_tr, model)
        F_tr_n, _ = self.build_features(X_tr, y_gen_tr, model)
        F_dv_p, _ = self.build_features(X_dev, y_real_dev, model)
        F_dv_n, _ = self.build_features(X_dev, y_gen_dev, model)

        scaler = StandardScaler()
        X_fit = scaler.fit_transform(np.vstack([F_tr_p, F_tr_n]))
        y_fit = np.concatenate([np.ones(len(F_tr_p)), np.zeros(len(F_tr_n))])
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-2,
            max_iter=160,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
        )
        clf.fit(X_fit, y_fit)
        s_real = clf.predict_proba(scaler.transform(F_dv_p))[:, 1]
        s_gen = clf.predict_proba(scaler.transform(F_dv_n))[:, 1]
        # First-layer weight norm proxy for feature importance
        imp = np.linalg.norm(clf.coefs_[0], axis=1)
        diag = _extract_linear_or_tree_diagnostics(X_dev, y_real_dev, y_gen_dev, s_real, s_gen, model, names, imp)
        return s_real, s_gen, diag


class ResidualSpaceGBDTDiscriminator(BaseDiscriminator):
    """Stage 2 invented discriminator: transforms (X, Y) -> residual & standardized space (X, r, |r|, r^2, z)
    using HistGradientBoosting. Breaks raw-(X,Y) neural blindness once dominant mean signal is modeled!"""

    name = "D2_ResidualSpaceGBDT"
    family = "gradient_boosted_trees"
    representation = "residual_and_variance_space"

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        D = X.shape[1]
        mu = model.predict_mean(X)
        sd = np.sqrt(np.maximum(model.predict_aleatoric_var(X), 1e-6))
        r = y - mu
        z = r / sd
        F = np.column_stack([X, np.abs(X), mu, r, np.abs(r), r ** 2, z, z ** 2])
        names = (
            [f"x{j}" for j in range(D)]
            + [f"|x{j}|" for j in range(D)]
            + ["mu_hat", "resid_r", "|r|", "r^2", "z_std", "z^2"]
        )
        return F, names

    def fit_and_score(self, X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=0):
        F_tr_p, names = self.build_features(X_tr, y_real_tr, model)
        F_tr_n, _ = self.build_features(X_tr, y_gen_tr, model)
        F_dv_p, _ = self.build_features(X_dev, y_real_dev, model)
        F_dv_n, _ = self.build_features(X_dev, y_gen_dev, model)

        X_fit = np.vstack([F_tr_p, F_tr_n])
        y_fit = np.concatenate([np.ones(len(F_tr_p)), np.zeros(len(F_tr_n))])
        clf = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=120,
            learning_rate=0.06,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=seed,
        )
        clf.fit(X_fit, y_fit)
        s_real = clf.predict_proba(F_dv_p)[:, 1]
        s_gen = clf.predict_proba(F_dv_n)[:, 1]

        # Fast permutation-style feature sensitivity on dev
        X_dv_all = np.vstack([F_dv_p, F_dv_n])
        base_p = np.concatenate([s_real, s_gen])
        rng = np.random.default_rng(seed + 5)
        imp = np.zeros(X_dv_all.shape[1], dtype=np.float64)
        for col in range(X_dv_all.shape[1]):
            Xp = X_dv_all.copy()
            Xp[:, col] = rng.permutation(Xp[:, col])
            imp[col] = float(np.mean(np.abs(base_p - clf.predict_proba(Xp)[:, 1])))
        diag = _extract_linear_or_tree_diagnostics(X_dev, y_real_dev, y_gen_dev, s_real, s_gen, model, names, imp)
        return s_real, s_gen, diag


class InteractionTailForestDiscriminator(BaseDiscriminator):
    """Stage 3 invented discriminator: explicit pairwise interaction features (x_i*x_j),
    standardized tail indicators, and ExtraTrees ensemble to catch rare corner interactions and tails."""

    name = "D3_InteractionTailForest"
    family = "extra_trees_tail_interaction"
    representation = "pairwise_interaction_and_tail_space"

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        D = X.shape[1]
        mu = model.predict_mean(X)
        sd = np.sqrt(np.maximum(model.predict_aleatoric_var(X), 1e-6))
        r = y - mu
        z = r / sd
        cols = [X, np.abs(X), r[:, None], z[:, None], (z ** 2)[:, None], (np.abs(z) > 2.0).astype(np.float64)[:, None]]
        names = [f"x{j}" for j in range(D)] + [f"|x{j}|" for j in range(D)] + ["r", "z", "z^2", "tail_|z|>2"]
        for i in range(D):
            for j in range(i + 1, D):
                cols.append((X[:, i] * X[:, j])[:, None])
                names.append(f"x{i}*x{j}")
                cols.append(((X[:, i] * X[:, j]) * z)[:, None])
                names.append(f"x{i}*x{j}*z")
        return np.hstack(cols), names

    def fit_and_score(self, X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=0):
        F_tr_p, names = self.build_features(X_tr, y_real_tr, model)
        F_tr_n, _ = self.build_features(X_tr, y_gen_tr, model)
        F_dv_p, _ = self.build_features(X_dev, y_real_dev, model)
        F_dv_n, _ = self.build_features(X_dev, y_gen_dev, model)

        X_fit = np.vstack([F_tr_p, F_tr_n])
        y_fit = np.concatenate([np.ones(len(F_tr_p)), np.zeros(len(F_tr_n))])
        clf = ExtraTreesClassifier(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        )
        clf.fit(X_fit, y_fit)
        s_real = clf.predict_proba(F_dv_p)[:, 1]
        s_gen = clf.predict_proba(F_dv_n)[:, 1]
        imp = clf.feature_importances_.astype(np.float64)
        diag = _extract_linear_or_tree_diagnostics(X_dev, y_real_dev, y_gen_dev, s_real, s_gen, model, names, imp)
        return s_real, s_gen, diag


class SpectralKernelTwoSampleDiscriminator(BaseDiscriminator):
    """Stage 4 invented statistical test: non-parametric multi-scale RBF MMD witness function
    + Energy Distance + residual-tail KS test on standardized joint (X, z, z^2).

    Substantially different from neural/tree classifiers: uses kernel witness scoring and
    permutation two-sample testing!
    """

    name = "D4_SpectralKernelMMDTest"
    family = "kernel_two_sample_statistical_test"
    representation = "standardized_joint_kernel_and_tail_ks"

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        D = X.shape[1]
        mu = model.predict_mean(X)
        sd = np.sqrt(np.maximum(model.predict_aleatoric_var(X), 1e-6))
        z = (y - mu) / sd
        # Include z and z^2 with boosted weight so kernel witness is sensitive to conditional variance & tails
        F = np.column_stack([X, 1.5 * z, 1.2 * np.clip(z ** 2, 0.0, 25.0)])
        names = [f"x{j}" for j in range(D)] + ["1.5*z", "1.2*z^2"]
        return F, names

    def fit_and_score(self, X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=0):
        F_tr_p, names = self.build_features(X_tr, y_real_tr, model)
        F_tr_n, _ = self.build_features(X_tr, y_gen_tr, model)
        F_dv_p, _ = self.build_features(X_dev, y_real_dev, model)
        F_dv_n, _ = self.build_features(X_dev, y_gen_dev, model)

        scaler = StandardScaler()
        P_tr = scaler.fit_transform(F_tr_p)
        Q_tr = scaler.transform(F_tr_n)
        P_dv = scaler.transform(F_dv_p)
        Q_dv = scaler.transform(F_dv_n)

        # Multi-scale median-heuristic RBF kernel witness learned strictly on train
        sub = np.vstack([P_tr[:200], Q_tr[:200]])
        d_med = float(np.median(cdist(sub, sub)))
        sigmas = [max(0.4 * d_med, 0.2), max(1.0 * d_med, 0.5), max(2.2 * d_med, 1.0)]

        def _witness(Z: np.ndarray) -> np.ndarray:
            d_p = cdist(Z, P_tr) ** 2
            d_q = cdist(Z, Q_tr) ** 2
            w = np.zeros(len(Z), dtype=np.float64)
            for s in sigmas:
                inv2s2 = 1.0 / (2.0 * s * s)
                w += np.mean(np.exp(-d_p * inv2s2), axis=1) - np.mean(np.exp(-d_q * inv2s2), axis=1)
            return w / len(sigmas)

        s_real = _witness(P_dv)
        s_gen = _witness(Q_dv)

        # Unbiased permutation MMD^2 p-value on dev
        Z_dv = np.vstack([P_dv, Q_dv])
        n_p = len(P_dv)
        D2 = cdist(Z_dv, Z_dv) ** 2
        K = sum(np.exp(-D2 / (2.0 * s * s)) for s in sigmas) / len(sigmas)
        np.fill_diagonal(K, 0.0)

        def _mmd2(idx_p: np.ndarray, idx_q: np.ndarray) -> float:
            kpp = K[np.ix_(idx_p, idx_p)].sum() / max(len(idx_p) * (len(idx_p) - 1), 1)
            kqq = K[np.ix_(idx_q, idx_q)].sum() / max(len(idx_q) * (len(idx_q) - 1), 1)
            kpq = K[np.ix_(idx_p, idx_q)].mean()
            return float(kpp + kqq - 2.0 * kpq)

        obs_mmd2 = _mmd2(np.arange(n_p), np.arange(n_p, len(Z_dv)))
        rng = np.random.default_rng(seed + 41)
        ge = 0
        n_perm = 150
        for _ in range(n_perm):
            perm = rng.permutation(len(Z_dv))
            if _mmd2(perm[:n_p], perm[n_p:]) >= obs_mmd2:
                ge += 1
        mmd_p = (ge + 1.0) / (n_perm + 1.0)

        # Residual-distribution KS test on dev
        mu_dev = model.predict_mean(X_dev)
        sd_dev = np.sqrt(np.maximum(model.predict_aleatoric_var(X_dev), 1e-6))
        z_r = (y_real_dev - mu_dev) / sd_dev
        z_g = (y_gen_dev - mu_dev) / sd_dev
        ks_stat, ks_p = ks_2samp(z_r, z_g)
        ks2_stat, ks2_p = ks_2samp(np.abs(z_r), np.abs(z_g))

        imp = np.array([abs(float(np.corrcoef(F_dv_p[:, c], s_real)[0, 1])) for c in range(F_dv_p.shape[1])])
        diag = _extract_linear_or_tree_diagnostics(X_dev, y_real_dev, y_gen_dev, s_real, s_gen, model, names, imp)
        diag.update({
            "mmd2_dev": round(obs_mmd2, 5),
            "mmd_perm_p": float(f"{mmd_p:.3e}"),
            "ks_z_stat": round(float(ks_stat), 4),
            "ks_abs_z_stat": round(float(ks2_stat), 4),
            "two_sample_p_value": float(min(mmd_p, ks_p, ks2_p)),
        })
        return s_real, s_gen, diag


class ResidualSpaceNeuralMLPDiscriminator(BaseDiscriminator):
    """Stage 5 invented discriminator: neural MLP operating in standardized residual + variance space.

    Combines deep smooth decision boundaries with residual-space normalization, catching smooth
    nonlinear residual manifolds and conditional-variance interactions missed by both raw-XY MLPs
    and axis-aligned tree splits.
    """

    name = "D5_ResidualSpaceMLP"
    family = "neural_mlp_residual_space"
    representation = "residual_variance_and_quadratic_space"

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        D = X.shape[1]
        mu = model.predict_mean(X)
        sd = np.sqrt(np.maximum(model.predict_aleatoric_var(X), 1e-6))
        r = y - mu
        z = np.clip(r / sd, -8.0, 8.0)
        F = np.column_stack([X, X ** 2, np.abs(X), r, np.abs(r), z, z ** 2, z ** 3])
        names = (
            [f"x{j}" for j in range(D)]
            + [f"x{j}^2" for j in range(D)]
            + [f"|x{j}|" for j in range(D)]
            + ["r", "|r|", "z", "z^2", "z^3"]
        )
        return F, names

    def fit_and_score(self, X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=0):
        F_tr_p, names = self.build_features(X_tr, y_real_tr, model)
        F_tr_n, _ = self.build_features(X_tr, y_gen_tr, model)
        F_dv_p, _ = self.build_features(X_dev, y_real_dev, model)
        F_dv_n, _ = self.build_features(X_dev, y_gen_dev, model)

        scaler = StandardScaler()
        X_fit = scaler.fit_transform(np.vstack([F_tr_p, F_tr_n]))
        y_fit = np.concatenate([np.ones(len(F_tr_p)), np.zeros(len(F_tr_n))])
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="tanh",
            alpha=3e-2,
            max_iter=260,
            early_stopping=True,
            n_iter_no_change=14,
            random_state=seed,
        )
        clf.fit(X_fit, y_fit)
        s_real = clf.predict_proba(scaler.transform(F_dv_p))[:, 1]
        s_gen = clf.predict_proba(scaler.transform(F_dv_n))[:, 1]
        imp = np.linalg.norm(clf.coefs_[0], axis=1)
        diag = _extract_linear_or_tree_diagnostics(X_dev, y_real_dev, y_gen_dev, s_real, s_gen, model, names, imp)
        return s_real, s_gen, diag


class DynamicResidualTargetedDiscriminator(BaseDiscriminator):
    """Stage 6 dynamically synthesized discriminator: inspects ONLY train residuals to synthesize
    custom Fourier spectral probes, top 2-way/3-way residual-coupled interactions, and conditional
    variance/skewness features, then fits a regularized classifier & evaluates strictly on dev."""

    name = "D6_DynamicSynthesizedCritic"
    family = "dynamic_synthesized_representation"
    representation = "train_synthesized_spectral_higher_order_tail"

    def __init__(self):
        self._spec: Optional[Dict[str, Any]] = None

    def _synthesize_spec_on_train(self, X_tr: np.ndarray, y_real_tr: np.ndarray, model: InterpretableGenerativeModel) -> Dict[str, Any]:
        D = X_tr.shape[1]
        mu = model.predict_mean(X_tr)
        sd = np.sqrt(np.maximum(model.predict_aleatoric_var(X_tr), 1e-6))
        z = np.clip((y_real_tr - mu) / sd, -8.0, 8.0)

        # 1. Discover top spectral frequencies on train residuals per variable
        freqs_selected: List[Tuple[int, float]] = []
        freq_grid = np.linspace(1.0, 5.5, 19)
        for j in range(D):
            best_c, best_w = 0.0, 2.0
            for w in freq_grid:
                cs = abs(float(np.corrcoef(np.sin(w * X_tr[:, j]), z)[0, 1]))
                cc = abs(float(np.corrcoef(np.cos(w * X_tr[:, j]), z)[0, 1]))
                c = max(cs, cc)
                if c > best_c:
                    best_c, best_w = c, float(w)
            freqs_selected.append((j, best_w))

        # 2. Discover top 2-way and 3-way interaction monomials coupled to z or z^2 on train
        pairs = []
        for i in range(D):
            for j in range(i + 1, D):
                pij = X_tr[:, i] * X_tr[:, j]
                sc = max(
                    abs(float(np.corrcoef(pij, z)[0, 1])),
                    abs(float(np.corrcoef(pij, z ** 2)[0, 1])),
                )
                pairs.append((sc, i, j))
        pairs.sort(reverse=True)
        top_pairs = [(i, j) for _, i, j in pairs[: min(6, len(pairs))]]

        triples = []
        if D >= 3:
            for i in range(min(D, 6)):
                for j in range(i + 1, min(D, 6)):
                    for k in range(j + 1, min(D, 6)):
                        pijk = X_tr[:, i] * X_tr[:, j] * X_tr[:, k]
                        sc = abs(float(np.corrcoef(pijk, z)[0, 1]))
                        triples.append((sc, i, j, k))
            triples.sort(reverse=True)
        top_triples = [(i, j, k) for _, i, j, k in triples[:3]]

        return {
            "freqs": freqs_selected,
            "top_pairs": top_pairs,
            "top_triples": top_triples,
        }

    def build_features(self, X: np.ndarray, y: np.ndarray, model: InterpretableGenerativeModel) -> Tuple[np.ndarray, List[str]]:
        assert self._spec is not None, "Spec must be synthesized on train first."
        mu = model.predict_mean(X)
        sd = np.sqrt(np.maximum(model.predict_aleatoric_var(X), 1e-6))
        z = np.clip((y - mu) / sd, -8.0, 8.0)
        z2 = z ** 2
        z3 = z ** 3
        cols = [z[:, None], z2[:, None], z3[:, None], (np.abs(z) > 2.2).astype(np.float64)[:, None]]
        names = ["z", "z^2", "z^3", "tail_|z|>2.2"]

        for j, w in self._spec["freqs"]:
            s_j = np.sin(w * X[:, j])
            c_j = np.cos(w * X[:, j])
            cols.extend([(s_j * z)[:, None], (c_j * z)[:, None], (np.abs(X[:, j]) * z2)[:, None]])
            names.extend([f"sin({w:.1f}x{j})*z", f"cos({w:.1f}x{j})*z", f"|x{j}|*z^2"])
        for i, j in self._spec["top_pairs"]:
            pij = X[:, i] * X[:, j]
            cols.extend([(pij * z)[:, None], (pij * z2)[:, None]])
            names.extend([f"x{i}x{j}*z", f"x{i}x{j}*z^2"])
        for i, j, k in self._spec["top_triples"]:
            pijk = X[:, i] * X[:, j] * X[:, k]
            cols.append((pijk * z)[:, None])
            names.append(f"x{i}x{j}x{k}*z")
        return np.hstack(cols), names

    def fit_and_score(self, X_tr, y_real_tr, y_gen_tr, X_dev, y_real_dev, y_gen_dev, model, seed=0):
        self._spec = self._synthesize_spec_on_train(X_tr, y_real_tr, model)
        F_tr_p, names = self.build_features(X_tr, y_real_tr, model)
        F_tr_n, _ = self.build_features(X_tr, y_gen_tr, model)
        F_dv_p, _ = self.build_features(X_dev, y_real_dev, model)
        F_dv_n, _ = self.build_features(X_dev, y_gen_dev, model)

        scaler = StandardScaler()
        X_fit = scaler.fit_transform(np.vstack([F_tr_p, F_tr_n]))
        y_fit = np.concatenate([np.ones(len(F_tr_p)), np.zeros(len(F_tr_n))])
        clf = LogisticRegression(C=0.25, max_iter=300, random_state=seed)
        clf.fit(X_fit, y_fit)
        s_real = clf.predict_proba(scaler.transform(F_dv_p))[:, 1]
        s_gen = clf.predict_proba(scaler.transform(F_dv_n))[:, 1]
        imp = np.abs(clf.coef_.ravel())
        diag = _extract_linear_or_tree_diagnostics(X_dev, y_real_dev, y_gen_dev, s_real, s_gen, model, names, imp)
        diag["synthesized_spec"] = {
            "top_pairs": self._spec["top_pairs"],
            "top_triples": self._spec["top_triples"],
        }
        return s_real, s_gen, diag


class DiscriminatorArena:
    """Manages active discriminators, progressive discriminator invention, and historical regression suite."""

    def __init__(self, auroc_threshold: float = 0.57, alpha: float = 0.005):
        self.auroc_threshold = float(auroc_threshold)
        self.alpha = float(alpha)
        # Ordered invention ladder from simple -> raw neural -> residual trees -> tail forest -> kernel test -> residual neural -> dynamic synthesizer
        self.invention_catalog: List[Callable[[], BaseDiscriminator]] = [
            LinearLogisticRawXYDiscriminator,
            MLPRawXYDiscriminator,
            ResidualSpaceGBDTDiscriminator,
            InteractionTailForestDiscriminator,
            SpectralKernelTwoSampleDiscriminator,
            ResidualSpaceNeuralMLPDiscriminator,
            DynamicResidualTargetedDiscriminator,
        ]
        # Start with Stage 0 discriminator only; additional discriminators are invented on demand!
        self.active_discriminators: List[BaseDiscriminator] = [self.invention_catalog[0]()]
        self.next_catalog_idx: int = 1
        # Persistent historical regression bank (all discriminators that ever succeeded)
        self.regression_bank: Dict[str, BaseDiscriminator] = {}
        self.invention_history: List[Dict[str, Any]] = []

    def has_unexplored_inventions(self) -> bool:
        return self.next_catalog_idx < len(self.invention_catalog)

    def evaluate_active(
        self,
        model: InterpretableGenerativeModel,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Evaluate all currently active discriminators on experimental data vs model-generated data."""
        y_gen_tr = model.sample_conditional(X_tr, seed=seed + 101)
        y_gen_dev = model.sample_conditional(X_dev, seed=seed + 202)
        results: List[DiscriminatorResult] = []
        for idx, disc in enumerate(self.active_discriminators):
            res = disc.evaluate(
                X_tr, y_tr, y_gen_tr, X_dev, y_dev, y_gen_dev, model,
                auroc_threshold=self.auroc_threshold, alpha=self.alpha, seed=seed + 13 * idx,
            )
            results.append(res)
            if res.succeeded and disc.name not in self.regression_bank:
                self.regression_bank[disc.name] = disc

        best = max(results, key=lambda r: r.dev_auroc)
        any_succeeded = any(r.succeeded for r in results)
        return {
            "any_succeeded": bool(any_succeeded),
            "best_discriminator": best.to_dict(),
            "all_results": [r.to_dict() for r in results],
            "regression_bank_size": len(self.regression_bank),
        }

    def invent_next_discriminator(
        self,
        model: InterpretableGenerativeModel,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Invent and evaluate a substantially different discriminator when current ones fail."""
        if not self.has_unexplored_inventions():
            return {"invented": False, "reason": "all_catalog_families_tested", "result": None}

        new_disc = self.invention_catalog[self.next_catalog_idx]()
        self.next_catalog_idx += 1
        self.active_discriminators.append(new_disc)

        y_gen_tr = model.sample_conditional(X_tr, seed=seed + 301)
        y_gen_dev = model.sample_conditional(X_dev, seed=seed + 402)
        res = new_disc.evaluate(
            X_tr, y_tr, y_gen_tr, X_dev, y_dev, y_gen_dev, model,
            auroc_threshold=self.auroc_threshold, alpha=self.alpha, seed=seed + 503,
        )
        if res.succeeded:
            self.regression_bank[new_disc.name] = new_disc

        rec = {
            "invented": True,
            "discriminator_name": new_disc.name,
            "family": new_disc.family,
            "representation": new_disc.representation,
            "succeeded": bool(res.succeeded),
            "result": res.to_dict(),
        }
        self.invention_history.append(rec)
        return rec

    def run_regression_suite(
        self,
        candidate_model: InterpretableGenerativeModel,
        baseline_scores: Dict[str, float],
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_dev: np.ndarray,
        y_dev: np.ndarray,
        regression_tol: float = 0.035,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Re-evaluate all historical successful discriminators as regression tests."""
        if not self.regression_bank:
            return {"passed": True, "n_tests": 0, "scores": {}, "regressions": []}

        y_gen_tr = candidate_model.sample_conditional(X_tr, seed=seed + 701)
        y_gen_dev = candidate_model.sample_conditional(X_dev, seed=seed + 802)
        scores = {}
        regressions = []
        for idx, (name, disc) in enumerate(self.regression_bank.items()):
            res = disc.evaluate(
                X_tr, y_tr, y_gen_tr, X_dev, y_dev, y_gen_dev, candidate_model,
                auroc_threshold=self.auroc_threshold, alpha=self.alpha, seed=seed + 19 * idx,
            )
            scores[name] = round(res.dev_auroc, 4)
            prev = baseline_scores.get(name, 1.0)
            if res.dev_auroc > prev + regression_tol and res.succeeded:
                regressions.append({"discriminator": name, "prev_auroc": prev, "new_auroc": round(res.dev_auroc, 4)})
        return {
            "passed": len(regressions) == 0,
            "n_tests": len(self.regression_bank),
            "scores": scores,
            "regressions": regressions,
        }
