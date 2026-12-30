"""Comprehensive interoperability, equivalence, causal-separation, and extensibility
tests for the Self-Abstracting Networks (SAN) architecture (`san/`).
"""
from __future__ import annotations

import copy
import math
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pytest


def test_core_and_guards_have_zero_heavy_dependencies():
    """Verify `san.core`, `san.guards`, `san.eval`, and lazy `san.asa`/`san.itsa` stay zero-torch."""
    code = (
        "import sys, san, san.core, san.guards, san.eval, san.asa, san.itsa, san.autoseed; "
        "from san.itsa import LogitContrastSteerer; "
        "assert 'torch' not in sys.modules, 'torch leaked!'; "
        "assert 'scipy' not in sys.modules, 'scipy leaked into core/guards!'; "
        "assert 'autoseed_graph' not in sys.modules, 'autoseed_graph leaked!'; "
        "assert not hasattr(san.core, 'WARP_SCALE_TABLE'), 'ASE warp tables leaked into san.core!'; "
        "print('OK', san.SAN_CONTRACT_VERSION)"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "OK 0.1" in out


def test_guards_equivalence_distinction_and_provenance():
    """Verify mathematical equivalence where consolidated, explicit distinction where NOT equivalent,
    and theory-vs-implementation provenance metadata."""
    from san.guards import (
        ReversePageCUSUM,
        SpectralRLCTPhaseSwitch,
        THEORY_PROVENANCE,
        UniversalVilleShiftGate,
        UniversalVilleSwitch,
        conformal_hypersphere_denoise,
        crystal_fluid_mdl_gate,
        estimate_spectral_deff,
    )

    # 1. UniversalVilleShiftGate is mathematically identical to K=2 UniversalVilleSwitch
    rng = np.random.default_rng(7)
    for w in (0.2, 0.5, 0.8):
        sw = UniversalVilleSwitch(n_alts=2, prior_weights=[1.0 - w, w])
        gt = UniversalVilleShiftGate(alpha=0.05, mix_weight=w)
        for _ in range(25):
            lr0, lr1 = float(rng.normal(0.0, 0.4)), float(rng.normal(0.1, 0.4))
            b_sw = sw.update_log2_lr([lr0, lr1])
            gt.update(lr0, lr1)
            assert b_sw == pytest.approx(gt.log2_e_value, abs=1e-12)
            assert sw.hard_ville_triggered(alpha=0.05) == gt.triggered

    # Edge weights w=0 and w=1
    g0 = UniversalVilleShiftGate(alpha=0.05, mix_weight=0.0)
    g0.update(2.0, 100.0)
    assert g0.log2_e_value == pytest.approx(2.0)

    # 2. SpectralRLCTPhaseSwitch (uncentered X^T X, scales with N) vs estimate_spectral_deff (centered cov/N)
    X_small = rng.standard_normal((50, 6))
    X_large = np.vstack([X_small, X_small, X_small, X_small])  # 4x N, identical sample covariance!
    d_small = estimate_spectral_deff(X_small, tau2_over_sigma2=1.0)
    d_large = estimate_spectral_deff(X_large, tau2_over_sigma2=1.0)
    assert d_small["spectral_d_eff"] == pytest.approx(d_large["spectral_d_eff"], abs=1e-4)

    fl_small = SpectralRLCTPhaseSwitch.spectral_fluid_complexity(X_small, tau2=1.0, sigma2=1.0)
    fl_large = SpectralRLCTPhaseSwitch.spectral_fluid_complexity(X_large, tau2=1.0, sigma2=1.0)
    assert fl_large["fluid_spectral_bits"] > fl_small["fluid_spectral_bits"] + 2.0

    # 3. ReversePageCUSUM O(1) constant-time reversion independent of prior tenure T
    c_short = ReversePageCUSUM(threshold_bits=6.0, drift_bits=0.25)
    c_long = ReversePageCUSUM(threshold_bits=6.0, drift_bits=0.25)
    for _ in range(50):
        c_short.update(-1.0)
    for _ in range(500):
        c_long.update(-1.0)
    assert c_short.stat_bits == 0.0 and c_long.stat_bits == 0.0
    steps_short, steps_long = 0, 0
    while not c_short.update(2.0):
        steps_short += 1
    while not c_long.update(2.0):
        steps_long += 1
    assert steps_short == steps_long == 3

    # 4. crystal_fluid_mdl_gate works on both binary & Gaussian targets
    y_reg = rng.standard_normal(120)
    res_cf = crystal_fluid_mdl_gate(np.zeros_like(y_reg), y_reg * 0.9, y_reg)
    assert res_cf["task"] == "regression" and res_cf["use_fluid"] is True

    # 5. Conformal hypersphere & FULL provenance registry coverage across all exported guards
    import san.guards as sg
    hs = conformal_hypersphere_denoise(np.array([0.05, 5.0]), se=np.array([0.2, 0.2]), alpha=0.05)
    assert hs["compressed"][0] == 0.0 and hs["compressed"][1] > 0.0
    for name in sg.__all__:
        if name == "THEORY_PROVENANCE":
            continue
        assert name in THEORY_PROVENANCE, f"Missing THEORY_PROVENANCE entry for {name}"
        assert "assumptions" in THEORY_PROVENANCE[name]

    # 6. Regression tests for UniversalVilleSwitch anytime bugs (alpha isolation + historical crossing)
    sw_iso = UniversalVilleSwitch(n_alts=2)
    sw_iso.update_log2_lr([1.5, 1.5])
    assert sw_iso.hard_ville_triggered(alpha=0.5) is True
    assert sw_iso.hard_ville_triggered(alpha=1e-6) is False  # querying alpha=0.5 must NOT latch 1e-6!

    sw_hist = UniversalVilleSwitch(n_alts=2)
    sw_hist.update_log2_lr([6.5, 6.5])   # crosses 1/0.02 (~5.64 bits)
    sw_hist.update_log2_lr([-12.0, -12.0])  # subsequently drops below threshold
    assert sw_hist.hard_ville_triggered(alpha=0.02) is True  # historical crossing preserved!

    # 7. CoveringNetKraftGate collapses zero-variance constant columns
    X_const = np.column_stack([np.ones(40), np.ones(40) * 3.0, rng.standard_normal(40)])
    cn_gate = sg.CoveringNetKraftGate(corr_thresh=0.85).fit_from_features(X_const)
    assert len(cn_gate.rep_indices_) == 2


def test_unfamiliar_new_algorithm_plugin_composition_and_eval():
    """SUCCESS CRITERION: Introduce a completely unfamiliar continuous learning algorithm
    (non-MDL, non-rule, non-PyTorch RBF kernel ridge regressor with distance-based OOD uncertainty),
    compose it with `san.itsa.DynamicReversibleITSA` without rewriting internals, and evaluate
    independently via F45, strict causal online harness, and GAME transport equivalence.
    """
    from san.core import Prediction, UncertaintyEstimate, capabilities_of
    from san.eval import GamePredictorAdapter, evaluate_online_causal, evaluate_predictor_f45
    from san.itsa import DynamicReversibleITSA

    # --- Brand-new unfamiliar algorithm (~25 lines, ZERO SAN inheritance!) ---
    class RBFKernelResidualRegressor:
        """Continuous Nyström RBF kernel regressor: no discrete rules, no MDL, no torch."""

        def __init__(self, n_centers: int = 32, lengthscale: float = 2.0, lam: float = 1e-2):
            self.n_centers = n_centers
            self.lengthscale = lengthscale
            self.lam = lam

        def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
            d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
            return np.exp(-0.5 * d2 / (self.lengthscale ** 2))

        def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "RBFKernelResidualRegressor":
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), size=min(self.n_centers, len(X)), replace=False)
            self.centers_ = np.asarray(X[idx], dtype=np.float64)
            K = self._kernel(X, self.centers_)
            A = K.T @ K + self.lam * np.eye(len(self.centers_))
            self.alpha_ = np.linalg.solve(A, K.T @ np.asarray(y, dtype=np.float64))
            self.resid_std_ = float(np.std(y - K @ self.alpha_))
            return self

        def predict(self, X: np.ndarray) -> Prediction:
            X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
            K = self._kernel(X2, self.centers_)
            mean = K @ self.alpha_
            ood = 1.0 - np.max(K, axis=1)
            std = np.sqrt(self.resid_std_ ** 2 + (0.5 * ood) ** 2)
            return Prediction(mean=mean, uncertainty=UncertaintyEstimate(total_std=std, ood_score=ood))

    # 1. Verify optional capability introspection (NO rules, NO MDL forced!)
    rng = np.random.default_rng(123)
    d = 6
    X_tr = rng.binomial(1, 0.5, size=(300, d)).astype(np.float64)
    y_tr = 1.5 * X_tr[:, 0] - 1.0 * X_tr[:, 1] + 0.25 * rng.standard_normal(len(X_tr))
    X_te = rng.binomial(1, 0.5, size=(120, d)).astype(np.float64)
    y_te = 1.5 * X_te[:, 0] - 1.0 * X_te[:, 1] + 0.25 * rng.standard_normal(len(X_te))

    rbf = RBFKernelResidualRegressor(n_centers=28).fit(X_tr, y_tr, seed=123)
    caps = capabilities_of(rbf)
    assert caps["predictor"] is True and caps["learner"] is True
    assert caps["has_rules"] is False and caps["has_description_length"] is False

    # 2. Independent F45 & GAME transport equivalence evaluation
    f45 = evaluate_predictor_f45(rbf, X_te, y_te, rare_mask=(X_te[:, 2] > 0.5) & (X_te[:, 3] > 0.5))
    assert f45["r2"] > 0.70 and f45["has_native_uncertainty"] is True and "cov90" in f45

    game = GamePredictorAdapter(rbf, name="rbf_kernel_v1")
    eq = game.verify_native_game_equivalence(X_te[:20])
    assert eq["equivalent"] is True and eq["max_abs_diff"] == 0.0

    # 3. Compose unfamiliar RBF regressor with DynamicReversibleITSA under strict causal evaluation!
    # Unseen episode interaction: +3.0 * (x2 & x3) absent in offline training!
    X_ep = rng.binomial(1, 0.5, size=(220, d)).astype(np.float64)
    rare_ep = (X_ep[:, 2] > 0.5) & (X_ep[:, 3] > 0.5)
    y_ep = 1.5 * X_ep[:, 0] - 1.0 * X_ep[:, 1] + 3.0 * rare_ep.astype(np.float64) + 0.25 * rng.standard_normal(len(X_ep))

    itsa = DynamicReversibleITSA(
        base_predictor=rbf,
        base_sigma=max(rbf.resid_std_, 0.3),
        n_features=d,
        anchor_indices=(0, 1),
        enable_representation_invention=False,
        seed=42,
    )
    assert capabilities_of(itsa)["online_learner"] is True
    assert capabilities_of(itsa)["reversible"] is True

    # Test checkpoint & rollback before causal run
    snap = itsa.checkpoint()
    causal = evaluate_online_causal(itsa, [(X_ep, y_ep)], rare_masks=[rare_ep], base_predictor=rbf)
    ep0 = causal["episodes"][0]
    assert ep0["rmse"] < ep0["base_rmse"] - 0.35
    assert ep0["n_revisions"] >= 1
    assert len(itsa.get_rules()) >= 1

    itsa.rollback(snap)
    assert len(itsa.get_rules()) == 0
    assert len(itsa.revision_history.records) == 0
    assert itsa.engine.n_promotions == 0


def test_consolidated_asa_generative_predictive_and_joint_contract():
    """Verify consolidated `san.asa` across GenerativeASA (with custom proposer injection),
    PredictiveASA (router + Bernoulli-BCE + Feature-Keeper), and the `JointASA` contract."""
    import torch
    from adversarial_self_extraction.core.engine import ASEConfig
    from adversarial_self_extraction.domains.synthetic import (
        SyntheticWorldAdapter,
        build_synthetic_world,
        sample_synthetic_dataset,
    )
    from san.asa import FeatureKeeperASA, GenerativeASA, JointASA, JointASAConfig, PredictiveASA
    from san.core import CandidateProposal, DescriptionLength, Prediction, Rule, capabilities_of
    from san.eval import evaluate_generator, evaluate_predictor_f45

    # 1. GenerativeASA with custom external FeatureProposer & reversible checkpoint/rollback
    spec = build_synthetic_world("recursive_grammar", seed=11)
    tr, va, _ = sample_synthetic_dataset(spec, n_train=140, n_val=60, n_test=20, seed=11)
    adapter = SyntheticWorldAdapter(spec)

    proposer_called = {"n": 0}

    class DummyExternalProposer:
        def propose(self, data, residuals=None, current_rules=()):
            proposer_called["n"] += 1
            return []

    gen = GenerativeASA(
        adapter=adapter,
        config=ASEConfig(max_cycles=2, gate_mode="kraft_meff", seed=11, verbose=False, prefer_gpu=False),
        proposers=[DummyExternalProposer()],
    )
    rep = gen.fit(tr, va)
    assert proposer_called["n"] >= 1
    assert rep.mode == "generative"
    assert rep.description_length is not None and rep.description_length.total_mdl_bits is not None
    gen_eval = evaluate_generator(gen, va, train_samples=tr, n_gen=32, seed=11)
    assert gen_eval["mean_nll_bits"] > 0.0 and 0.0 <= gen_eval["unique_generated_frac"] <= 1.0

    # Reversible checkpoint/rollback
    snap = gen.checkpoint()
    n_rules_before = len(gen.get_rules())
    gen.rollback(snap)
    assert len(gen.get_rules()) == n_rules_before

    # 2. Adapter-free FeatureKeeperASA
    rng = np.random.default_rng(21)
    Z = rng.integers(0, 2, size=(240, 4)).astype(np.float64)
    Z[:, 1] = Z[:, 0]
    fk_rep = FeatureKeeperASA(seed=21).fit(Z[:180], Z[180:])
    assert fk_rep.mode == "generative" and len(fk_rep.rules or []) >= 1

    # 3. PredictiveASA (reconciled 71a8911 + feature_keeper router) -> pure Predictor + F45 eval
    N_tr, N_va, C, L = 180, 60, 4, 10
    idx_tr = rng.integers(0, C, size=(N_tr, L))
    idx_va = rng.integers(0, C, size=(N_va, L))
    X_tr = torch.from_numpy(np.eye(C, dtype=np.float32)[idx_tr].transpose(0, 2, 1))
    X_va = torch.from_numpy(np.eye(C, dtype=np.float32)[idx_va].transpose(0, 2, 1))
    y_tr = 2.0 * X_tr[:, 0, 3] - 1.5 * X_tr[:, 1, 5] + 0.15 * torch.from_numpy(rng.standard_normal(N_tr).astype(np.float32))
    y_va = 2.0 * X_va[:, 0, 3] - 1.5 * X_va[:, 1, 5] + 0.15 * torch.from_numpy(rng.standard_normal(N_va).astype(np.float32))
    pred_asa = PredictiveASA(
        backend="router",
        schedule=("feature_keeper",),
        null_strategy="feature_keeper",
        gate_mode="kraft",
        seed=21,
    )
    p_rep = pred_asa.fit(X_tr, y_tr, X_va, y_va, teacher=lambda xt: 2.0 * xt[:, 0, 3] - 1.5 * xt[:, 1, 5])
    assert p_rep.mode == "predictive" and p_rep.metrics["n_accepted_terms"] == 1
    f45_p = evaluate_predictor_f45(pred_asa, X_va, y_va.numpy())
    assert f45_p["r2"] > 0.85

    # 4. JointASA contract: ONE shared model co-improved by generative & predictive proposers
    class SharedBinaryJointModel:
        """Minimal reference `san.core.JointModel` over binary features X and target Y."""

        def __init__(self, d: int):
            self.d = d
            self.rules_: List[Rule] = []
            self.p_x_: np.ndarray = np.full(d, 0.5)
            self.w_y_: np.ndarray = np.zeros(d)
            self.b_y_: float = 0.0
            self.pair_boost_: float = 0.0

        def get_rules(self) -> List[Rule]:
            return list(self.rules_)

        def description_length(self, data: Any = None) -> DescriptionLength:
            return DescriptionLength(struct_bits=4.0 * len(self.rules_), param_bits=2.0 * len(self.rules_))

        def fit_joint(self, X_train, y_train, *, rules=None, rng=None):
            m = copy.deepcopy(self)
            m.rules_ = list(rules or [])
            X = np.asarray(X_train, dtype=np.float64)
            y = np.asarray(y_train, dtype=np.float64).ravel()
            m.p_x_ = np.clip(X.mean(axis=0), 0.05, 0.95)
            feats = [np.ones((len(X), 1))]
            for r in m.rules_:
                if r.kind == "linear_col":
                    feats.append(X[:, [int(r.spec["col"])]])
                elif r.kind == "pair_shared":
                    i, j = int(r.spec["i"]), int(r.spec["j"])
                    feats.append((X[:, i] * X[:, j])[:, None])
                    # Generative coupling probability lift when shared pair rule is active
                    m.pair_boost_ = float(np.mean(X[:, i] == X[:, j]))
            A = np.concatenate(feats, axis=1)
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            m._coef = coef
            return m

        def _design(self, X: np.ndarray) -> np.ndarray:
            feats = [np.ones((len(X), 1))]
            for r in self.rules_:
                if r.kind == "linear_col":
                    feats.append(X[:, [int(r.spec["col"])]])
                elif r.kind == "pair_shared":
                    i, j = int(r.spec["i"]), int(r.spec["j"])
                    feats.append((X[:, i] * X[:, j])[:, None])
            return np.concatenate(feats, axis=1)

        def predict(self, X: Any) -> Prediction:
            X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
            return Prediction(mean=self._design(X2) @ self._coef)

        def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
            return (rng.random((n, self.d)) < self.p_x_[None, :]).astype(np.float64)

        def log_prob_bits(self, samples: Sequence[Any]) -> np.ndarray:
            X = np.atleast_2d(np.asarray(samples, dtype=np.float64))
            p = np.clip(self.p_x_[None, :], 1e-4, 1.0 - 1e-4)
            nll = -np.sum(X * np.log2(p) + (1.0 - X) * np.log2(1.0 - p), axis=1)
            # If shared pair rule (0, 1) is present, account for exact correlation X[:, 1] == X[:, 0]
            if any(r.kind == "pair_shared" for r in self.rules_):
                p_eq = np.clip(self.pair_boost_, 0.05, 0.99)
                eq = (X[:, 0] == X[:, 1]).astype(np.float64)
                nll = nll - (-(X[:, 1] * np.log2(p[:, 1]) + (1.0 - X[:, 1]) * np.log2(1.0 - p[:, 1])))
                nll = nll + (-(eq * np.log2(p_eq) + (1.0 - eq) * np.log2(1.0 - p_eq)))
            return nll

    X_j = rng.integers(0, 2, size=(240, 4)).astype(np.float64)
    X_j[:, 1] = np.where(rng.random(240) < 0.92, X_j[:, 0], 1.0 - X_j[:, 0])
    y_j = 3.0 * (X_j[:, 0] * X_j[:, 1]) + 0.2 * rng.standard_normal(240)

    class SharedPairProposer:
        def propose(self, data, residuals=None, current_rules=()):
            if any(r.rule_id == "pair_0_1" for r in current_rules):
                return []
            return [
                CandidateProposal(
                    op="emerge_shared",
                    add_rules=[Rule(rule_id="pair_0_1", kind="pair_shared", spec={"i": 0, "j": 1})],
                    reason="shared generative+predictive pair",
                )
            ]

    shared = SharedBinaryJointModel(d=4)
    assert capabilities_of(shared)["joint_model"] is True
    joint = JointASA(
        shared_model=shared,
        generative_proposers=[SharedPairProposer()],
        config=JointASAConfig(max_rounds=2, gate_mode="kraft", lambda_pred=1.0),
    )
    j_rep = joint.fit(X_j[:160], y_j[:160], X_j[160:], y_j[160:])
    assert j_rep.mode == "joint" and len(j_rep.rules or []) == 1
    assert j_rep.revision_history.summary()["n_accepted"] == 1
    assert evaluate_predictor_f45(joint, X_j[160:], y_j[160:])["r2"] > 0.90


def test_autoseed_graph_optional_bridge_and_itsa_composition():
    """Verify `san.autoseed` works cleanly when `autoseed_graph` is available (LayerCake -> ITSA),
    and degrades cleanly with `OptionalDependencyError` when unavailable."""
    from san.autoseed import LayerCakeAbstractor, is_autoseed_graph_available, load_autoseed_graph
    from san.core import OptionalDependencyError
    from san.eval import evaluate_online_causal, evaluate_predictor_f45
    from san.itsa import DynamicReversibleITSA, LogitContrastSteerer

    # 1. Clean OptionalDependencyError when sibling checkout is disabled & not pip-installed
    if not is_autoseed_graph_available(allow_sibling_checkout=False):
        with pytest.raises(OptionalDependencyError):
            load_autoseed_graph(allow_sibling_checkout=False)

    # 2. If sibling checkout is present, verify end-to-end LayerCake -> DynamicReversibleITSA composition!
    if is_autoseed_graph_available(allow_sibling_checkout=True):
        rng = np.random.default_rng(77)
        d = 6
        X_tr = rng.binomial(1, 0.5, size=(280, d)).astype(np.float64)
        y_tr = 2.0 * X_tr[:, 0] - 1.5 * X_tr[:, 1] + 0.25 * rng.standard_normal(len(X_tr))
        X_va = rng.binomial(1, 0.5, size=(80, d)).astype(np.float64)
        y_va = 2.0 * X_va[:, 0] - 1.5 * X_va[:, 1] + 0.25 * rng.standard_normal(len(X_va))

        lc = LayerCakeAbstractor(task="gaussian", max_layers=3, seed=77)
        lc_rep = lc.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
        assert lc_rep.metrics["n_active"] >= 2
        f45_lc = evaluate_predictor_f45(lc, X_va, y_va)
        assert f45_lc["r2"] > 0.85

        # Wrap Layer-Cake directly with DynamicReversibleITSA on a shifted episode!
        X_ep = rng.binomial(1, 0.5, size=(200, d)).astype(np.float64)
        rare_ep = (X_ep[:, 2] > 0.5) & (X_ep[:, 3] > 0.5)
        y_ep = 2.0 * X_ep[:, 0] - 1.5 * X_ep[:, 1] + 2.8 * rare_ep.astype(np.float64) + 0.25 * rng.standard_normal(len(X_ep))
        itsa_over_lc = DynamicReversibleITSA(
            base_predictor=lc, base_sigma=0.35, n_features=d, anchor_indices=(0, 1),
            enable_representation_invention=False, seed=77,
        )
        res_c = evaluate_online_causal(itsa_over_lc, [(X_ep, y_ep)], rare_masks=[rare_ep], base_predictor=lc)
        assert res_c["episodes"][0]["rmse"] < res_c["episodes"][0]["base_rmse"] - 0.30

        # Regression test (Review High #1): full-active non-sorted active_ids (e.g. [1, 0]) MUST NOT scramble columns!
        X_2d = rng.binomial(1, 0.5, size=(200, 2)).astype(np.float64)
        y_2d = 1.0 * X_2d[:, 0] + 5.0 * X_2d[:, 1] + 0.1 * rng.standard_normal(200)
        lc2 = LayerCakeAbstractor(task="gaussian", max_layers=3, seed=77)
        lc2.fit(X_2d[:140], y_2d[:140], X_val=X_2d[140:], y_val=y_2d[140:])
        f45_2d = evaluate_predictor_f45(lc2, X_2d[140:], y_2d[140:])
        assert f45_2d["r2"] > 0.95

        # Parity check for autoseed_graph v0.1.8: confounder_cols + include_confounders=False + propose_representations=True
        X_conf = rng.standard_normal((260, 6))
        y_conf = 3.0 * X_conf[:, 0] + 1.8 * X_conf[:, 1] + 0.25 * rng.standard_normal(260)
        lc_conf = LayerCakeAbstractor(task="gaussian", confounder_cols=[0], max_layers=3, seed=78)
        lc_conf.fit(X_conf[:180], y_conf[:180], X_val=X_conf[180:], y_val=y_conf[180:])
        assert lc_conf.confounder_ids_ == [0] and 1 in lc_conf.discovered_ids_
        p_with = lc_conf.predict(X_conf[180:], include_confounders=True).mean
        p_without = lc_conf.predict(X_conf[180:], include_confounders=False).mean
        assert np.max(np.abs(p_with - p_without)) > 0.5

        # Binary propose_representations=True XOR via LayerCakeAbstractor
        X_xor = rng.standard_normal((500, 8))
        lg_xor = 2.6 * (X_xor[:, 1] * X_xor[:, 3])
        y_xor = (rng.random(500) < 1.0 / (1.0 + np.exp(-lg_xor))).astype(np.float64)
        lc_xor = LayerCakeAbstractor(task="binary", propose_representations=True, max_layers=4, seed=79)
        lc_xor.fit(X_xor[:350], y_xor[:350], X_val=X_xor[350:], y_val=y_xor[350:])
        assert len(lc_xor.proposed_features_) >= 1
        p_xor = lc_xor.predict(X_xor[350:]).probs
        assert float(np.mean((p_xor >= 0.5) == y_xor[350:])) > 0.72

    # 3. Verify LogitContrastSteerer works independently as a distinct runtime steerer
    targets = ["the quick brown fox jumps over the lazy dog"] * 8
    def _draft(prompts, art):
        if art is None:
            return ["SLOP_TOK the quick brown fox" for _ in prompts]
        pen = art.score_token_bias("SLOP_TOK")
        return [("the quick brown fox" if pen < -0.5 else "SLOP_TOK the quick") for _ in prompts]

    steerer = LogitContrastSteerer(ping_pong=1)
    s_rep = steerer.fit(targets, _draft, ["p1", "p2", "p3", "p4"])
    assert steerer.score_token_bias("SLOP_TOK") < -0.5
    assert s_rep.mode == "inference_logit_steering"


def test_autoseed_motif_proposer_and_legacy_mode_aliases():
    """Verify `AutoseedMotifProposer` emits valid `CandidateProposal`s and `self_abstractor_api`
    supports canonical `mode='predictive'` / `mode='joint'` aliases without breaking defaults."""
    import torch
    from san.autoseed import AutoseedMotifProposer, is_autoseed_graph_available
    from san.core import ResidualPacket, capabilities_of
    from self_abstractor_api import run_self_abstractor

    prop = AutoseedMotifProposer(kind="kmer_nd", patch_shape=(2, 2), top_pos=4, top_neg=2)
    assert capabilities_of(prop)["feature_proposer"] is True

    if is_autoseed_graph_available(allow_sibling_checkout=True):
        rng = np.random.default_rng(91)
        real_g = [rng.integers(0, 2, size=(5, 5), dtype=np.int64) for _ in range(30)]
        for g in real_g:
            g[1:3, 1:3] = 1
        gen_g = [rng.integers(0, 2, size=(5, 5), dtype=np.int64) for _ in range(30)]
        pkt = ResidualPacket(kind="generative", sample_weights=np.ones(30), neg_weights=np.ones(30))
        cands = prop.propose({"real_samples": real_g, "gen_samples": gen_g}, residuals=pkt)
        assert len(cands) >= 1 and len(cands[0].add_rules) == 1
        # Regression test (Review High #2): distinct non-None rule_ids & positive z-scores!
        rids = [c.add_rules[0].rule_id for c in cands]
        assert all("None" not in rid for rid in rids)
        assert len(set(rids)) == len(rids)
        assert all(c.score > 0.0 for c in cands)

    # Verify canonical `mode="predictive"` alias in legacy facade
    rng = np.random.default_rng(92)
    X_tr = torch.from_numpy(rng.standard_normal((60, 4, 12)).astype(np.float32))
    y_tr = (1.5 * X_tr[:, 0, :].mean(dim=1)).numpy()
    X_va = torch.from_numpy(rng.standard_normal((24, 4, 12)).astype(np.float32))
    y_va = (1.5 * X_va[:, 0, :].mean(dim=1)).numpy()
    res = run_self_abstractor(
        mode="predictive",
        ping_pong=1,
        f_ai=lambda xt: 1.5 * xt[:, 0, :].mean(dim=1),
        X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va,
        fqw_kwargs={"init_kwargs": {"polish_steps": 10, "enable_periodic": False, "enable_run_length": False}},
        seed=92, verbose=False,
    )
    assert res.mode == "discriminative"
    assert "n_operators" in res.summary_metrics and res.ping_pong_executed >= 1


def test_hierarchical_tri_permission_itsa_wrapper_and_eig():
    """Verify `HierarchicalTriPermissionITSA` (synced from `inference-time-self-abstraction@e1d3d0d`)
    wraps arbitrary `san.core.Predictor`s, passes causal eval, supports rollback, and exposes
    `discover_correlated_pair_groups` and `select_next_query_eig`."""
    from san.core import capabilities_of
    from san.eval import evaluate_online_causal
    from san.itsa import (
        HierarchicalTriPermissionITSA,
        discover_correlated_pair_groups,
        select_next_query_eig,
    )

    rng = np.random.default_rng(101)
    d = 5
    X_corr = rng.standard_normal((160, d))
    X_corr[:, 1] = 0.96 * X_corr[:, 0] + math.sqrt(1.0 - 0.96 ** 2) * rng.standard_normal(160)
    groups = discover_correlated_pair_groups(X_corr, corr_thresh=0.85)
    assert len(groups) >= 1 and (groups[0].i, groups[0].j) == (0, 1)

    # Active Version-Space EIG helper selects informative query
    X_pool = rng.standard_normal((20, 2))
    hyp_fns = [lambda X: X[:, 0], lambda X: -X[:, 0], lambda X: 0.5 * X[:, 0]]
    q_idx, eig_bits = select_next_query_eig(X_pool, hyp_fns, np.array([0.4, 0.4, 0.2]), sigma_noise=0.5)
    assert 0 <= int(q_idx) < len(X_pool) and len(eig_bits) == len(X_pool)

    # Wrap a simple stateless Predictor with HierarchicalTriPermissionITSA under causal evaluation
    class ZeroBase:
        def predict(self, X):
            return np.zeros(len(np.atleast_2d(X)), dtype=np.float64)

    X_ep = rng.binomial(1, 0.5, size=(160, d)).astype(np.float64)
    y_ep = 2.5 * X_ep[:, 0] + 0.25 * rng.standard_normal(160)
    hitsa = HierarchicalTriPermissionITSA(
        base_predictor=ZeroBase(),
        base_sigma=0.35,
        n_features=d,
        corr_groups=[],
        enable_invention=False,
        seed=101,
    )
    caps = capabilities_of(hitsa)
    assert caps["online_learner"] is True and caps["predictor"] is True and caps["reversible"] is True

    snap = hitsa.checkpoint()
    causal = evaluate_online_causal(hitsa, [(X_ep, y_ep)], base_predictor=ZeroBase())
    assert causal["episodes"][0]["rmse"] < causal["episodes"][0]["base_rmse"] - 0.35
    assert len(hitsa.get_rules()) >= 1

    hitsa.rollback(snap)
    assert len(hitsa.get_rules()) == 0
    assert len(hitsa.revision_history.records) == 0
    assert hitsa.engine.n_predict_promotions == 0

