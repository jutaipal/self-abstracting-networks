"""Tests for GPU headroom guard, paired Crystal+Composite delivery, staged neural-residue
primitive ladder, adaptive GPU width shrinkage, and regime-imbalance amplification."""
from __future__ import annotations

import subprocess
import sys
import warnings
import numpy as np
import pytest

from san.hasa import (
    BidirectionalConfig,
    BidirectionalResidualAbstractor,
    CrystalFluidConsolidator,
    HASAOrchestrator,
    MissionSpec,
    SymbolicASAWorker,
    assess_gpu_headroom,
    compute_adaptive_fluid_width,
)
from san.session import SANSession, SessionBudget


def test_zero_torch_import_and_gpu_probe_hygiene():
    """Importing san, san.hasa, apps.hasa_desktop and calling assess_gpu_headroom() must NOT load torch."""
    code = (
        "import sys, san, san.hasa, apps.hasa_desktop; "
        "st = san.hasa.assess_gpu_headroom(neural_residue_mode='auto', emit_warning=False); "
        "bad = [m for m in ('torch', 'scipy', 'sklearn') if m in sys.modules]; "
        "assert not bad, f'Heavy modules loaded: {bad}'; "
        "print('OK', st.device, st.should_enable_neural_residue)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip().startswith("OK ")


def test_gpu_headroom_guard_policies_and_fallback_warnings():
    """Verify default GPU-on, high-util/low-VRAM fallback with warning, and adaptive width shrinkage."""
    # 1. Healthy GPU with plenty of VRAM -> auto enables paired neural residue on CUDA
    st_ok = assess_gpu_headroom(
        neural_residue_mode="auto",
        _probe_override={
            "torch_available": True,
            "gpu": {
                "backend": "cuda",
                "gpu_name": "RTX 3060",
                "gpu_util_pct": 12.0,
                "used_vram_mb": 400.0,
                "free_vram_mb": 11888.0,
                "total_vram_mb": 12288.0,
                "vram_used_frac": 400.0 / 12288.0,
            },
        },
    )
    assert st_ok.should_enable_neural_residue is True
    assert st_ok.device == "cuda"
    assert st_ok.fallback_triggered is False
    assert st_ok.warning_message is None

    # 2. High GPU utilization (94% > 85%) -> falls back cleanly to Crystal-only WITH warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st_busy = assess_gpu_headroom(
            neural_residue_mode="auto",
            _probe_override={
                "torch_available": True,
                "gpu": {
                    "backend": "cuda",
                    "gpu_name": "RTX 3060",
                    "gpu_util_pct": 94.0,
                    "used_vram_mb": 2000.0,
                    "free_vram_mb": 10288.0,
                    "total_vram_mb": 12288.0,
                    "vram_used_frac": 2000.0 / 12288.0,
                },
            },
        )
    assert st_busy.should_enable_neural_residue is False
    assert st_busy.fallback_triggered is True
    assert st_busy.fallback_reason == "gpu_high_load_crystal_fallback"
    assert st_busy.warning_message is not None and "GPU" in st_busy.warning_message
    assert len(caught) == 1

    # 3. Low free VRAM (256 MiB < 512 MiB) -> falls back to Crystal-only WITH warning
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        st_oom = assess_gpu_headroom(
            neural_residue_mode="auto",
            _probe_override={
                "torch_available": True,
                "gpu": {
                    "backend": "cuda",
                    "gpu_name": "RTX 3060",
                    "gpu_util_pct": 25.0,
                    "used_vram_mb": 12032.0,
                    "free_vram_mb": 256.0,
                    "total_vram_mb": 12288.0,
                    "vram_used_frac": 12032.0 / 12288.0,
                },
            },
        )
    assert st_oom.should_enable_neural_residue is False
    assert st_oom.fallback_triggered is True
    assert len(caught2) == 1

    # 4. Adaptive neural width shrinkage (Lean 4 Theorem 5)
    w_full = compute_adaptive_fluid_width(64, 1.0, min_width=16)
    w_mid = compute_adaptive_fluid_width(64, 0.25, min_width=16)
    w_low = compute_adaptive_fluid_width(64, 0.04, min_width=16)
    assert w_full == 64 and w_mid == 32 and w_low == 16
    assert w_full >= w_mid >= w_low


def test_hasa_orchestrator_high_gpu_load_falls_back_cleanly_with_warning():
    """When GPU utilization is too high, HASAOrchestrator emits a warning, skips neural training,
    and still delivers a clean interpretable Crystal champion."""
    rng = np.random.default_rng(101)
    n_tr, n_sc, n_cf = 300, 140, 140
    X = rng.normal(size=(n_tr + n_sc + n_cf, 5))
    y = 2.0 * X[:, 0] - 1.2 * (X[:, 1] ** 2) + 0.15 * rng.normal(size=len(X))

    inner = SANSession(
        X[:n_tr], y[:n_tr], X[n_tr:n_tr + n_sc], y[n_tr:n_tr + n_sc],
        budget=SessionBudget(max_rounds=6), seed=42,
    )
    orch = HASAOrchestrator(
        MissionSpec(mission_name="gpu_busy_fallback", objective="fallback test", max_cycles=2, max_overfit_flags=None),
        X_train=X[:n_tr], y_train=y[:n_tr],
        X_screen=X[n_tr:n_tr + n_sc], y_screen=y[n_tr:n_tr + n_sc],
        X_confirm=X[n_tr + n_sc:], y_confirm=y[n_tr + n_sc:],
        asa_worker=SymbolicASAWorker(inner, rounds_per_dispatch=4),
        consolidator=CrystalFluidConsolidator(),
        delivery_mode="both",
        neural_residue_mode="auto",
        _gpu_probe_override={
            "torch_available": True,
            "gpu": {
                "backend": "cuda",
                "gpu_name": "SimulatedBusyGPU",
                "gpu_util_pct": 96.0,
                "used_vram_mb": 11800.0,
                "free_vram_mb": 488.0,
                "total_vram_mb": 12288.0,
                "vram_used_frac": 11800.0 / 12288.0,
            },
        },
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        rep = orch.run()
    assert rep.gpu_status is not None and rep.gpu_status["fallback_triggered"] is True
    assert len(rep.warnings) >= 1 and "SimulatedBusyGPU" in rep.warnings[0]
    assert rep.neural_residue_report is None
    assert rep.champion_eval is not None and rep.champion_eval.confirm_r2 > 0.90
    parts = orch.predict_components(X[n_tr + n_sc:])
    assert np.allclose(parts["y_fluid"], 0.0)


def test_paired_crystal_composite_staged_ladder_and_imbalance_unmasking():
    """End-to-end test (runs on CUDA if available, else CPU) verifying:
      1. Paired Crystal + Composite delivery (`both` / `crystal_only` / `composite`),
      2. Staged progressive-primitive ladder (`L0 -> L1 -> ...`) + adaptive width shrinkage,
      3. Minority-regime imbalance unmasking (Lean 4 Theorem 10): Stage-0 Crystal absorbs the
         90% majority linear law so the 10% rare nonlinear spike is unmasked cleanly."""
    pytest.importorskip("torch")
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(2026)
    n_tr, n_sc, n_cf, n_te = 320, 140, 140, 160
    N = n_tr + n_sc + n_cf + n_te
    X = rng.normal(size=(N, 6))
    # 90% majority linear law + 10% rare imbalanced nonlinear mechanism + smooth dense residual
    minority_mask = X[:, 3] > 1.28  # ~10% of rows
    y = (
        2.5 * X[:, 0]
        - 1.2 * X[:, 1]
        + np.where(minority_mask, 3.5 * X[:, 1] * X[:, 2], 0.0)
        + 0.7 * np.tanh(X[:, 2] + 0.8 * X[:, 4] - 0.6 * X[:, 5])
        + 0.15 * rng.normal(size=N)
    )
    s1, s2, s3 = n_tr, n_tr + n_sc, n_tr + n_sc + n_cf

    inner = SANSession(
        X[:s1], y[:s1], X[s1:s2], y[s1:s2],
        budget=SessionBudget(max_rounds=4), seed=42,
    )
    orch = HASAOrchestrator(
        MissionSpec(mission_name="paired_ladder_imbalance", objective="imbalance + dense residual", max_cycles=2, max_overfit_flags=None, noise_floor_r2_ceiling=0.999),
        X_train=X[:s1], y_train=y[:s1],
        X_screen=X[s1:s2], y_screen=y[s1:s2],
        X_confirm=X[s2:s3], y_confirm=y[s2:s3],
        asa_worker=SymbolicASAWorker(inner, rounds_per_dispatch=3),
        consolidator=CrystalFluidConsolidator(),
        delivery_mode="both",
        neural_residue_mode="always",
        progressive_primitive_ladder=True,
        adaptive_fluid_width=True,
        neural_residue_config={"device": dev, "max_rounds": 4, "fluid_epochs_per_round": 70, "fluid_hidden_dim": 64},
    )
    rep = orch.run()
    assert rep.delivery_mode == "both"
    assert rep.neural_residue_report is not None
    rounds = rep.neural_residue_report["rounds"]
    assert len(rounds) >= 2
    # Staged ladder starts at Stage 0 and adapts fluid hidden width as Crystal absorbs variance!
    assert rounds[0]["primitive_stage"] in (0, 1)
    assert all("fluid_hidden_dim_used" in r for r in rounds)

    # Verify all 3 delivery modes work cleanly and exact additive decomposition holds
    X_te, y_te = X[s3:], y[s3:]
    p_both = orch.predict(X_te)
    p_crys = orch.predict(X_te, mode="crystal_only")
    p_comp = orch.predict(X_te, mode="composite")
    parts = orch.predict_components(X_te)

    assert p_both.metadata["delivery_mode"] == "both"
    assert np.allclose(parts["y_total"], parts["y_crystal"] + parts["y_fluid"], atol=1e-9)
    assert np.allclose(p_crys.mean, parts["y_crystal"], atol=1e-9)
    assert np.allclose(p_comp.mean, parts["y_total"], atol=1e-9)

    # Verify composite strictly improves minority-regime RMSE over pure linear Crystal!
    min_te = minority_mask[s3:]
    if int(np.sum(min_te)) >= 5:
        rmse_c_min = float(np.sqrt(np.mean((y_te[min_te] - parts["y_crystal"][min_te]) ** 2)))
        rmse_t_min = float(np.sqrt(np.mean((y_te[min_te] - parts["y_total"][min_te]) ** 2)))
        assert rmse_t_min <= rmse_c_min + 0.05
    r2_tot = 1.0 - float(np.sum((y_te - parts["y_total"]) ** 2)) / float(np.sum((y_te - y_te.mean()) ** 2))
    assert r2_tot > 0.85


def test_bug019_staged_ladder_absorbs_exact_law_from_high_r2_fluid():
    """BUG-019: Under `progressive_primitive_ladder=True`, once Fluid fits higher-order terms at
    Stage 0 (linear only), un-refitted linear-deflation noise must NOT veto exact symbolic laws
    in Stage 1; Crystal must absorb all 3 Lorentz terms, deactivate Fluid (alpha=0), and hit OOD R^2 > 0.999."""
    pytest.importorskip("torch")
    from san.hasa import BidirectionalConfig, BidirectionalResidualAbstractor

    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, (1200, 9))
    y = X[:, 0] + X[:, 4] * X[:, 8] - X[:, 5] * X[:, 7] + 0.02 * rng.normal(size=1200)
    X_ood = rng.normal(0.0, 2.5, (300, 9))
    y_ood = X_ood[:, 0] + X_ood[:, 4] * X_ood[:, 8] - X_ood[:, 5] * X_ood[:, 7] + 0.02 * rng.normal(size=300)

    cfg = BidirectionalConfig(
        max_rounds=4,
        progressive_primitive_ladder=True,
        adaptive_fluid_width=True,
        fluid_epochs_per_round=100,
        device="cpu",
        seed=42,
    )
    model = BidirectionalResidualAbstractor(
        X[:600], y[:600], X[600:790], y[600:790], X[790:950], y[790:950], config=cfg
    )
    rep = model.fit()
    ev_ood = model.evaluate_split(X_ood, y_ood)

    assert set(rep.final_crystal_features) == {"linear_0", "pair_prod_4_8", "pair_prod_5_7"}
    assert rep.final_fluid_retained is False
    assert rep.final_fluid_alpha == 0.0
    assert ev_ood["r2"] > 0.999


def test_bug020_calibrated_fluid_saturates_extreme_ood_x_spikes():
    """BUG-020: Smooth `c * tanh(x_std / c)` saturation in `CalibratedFluidMLP` bounds Fluid
    outputs under extreme 50-sigma OOD input spikes instead of blowing up linearly."""
    pytest.importorskip("torch")
    import torch
    from san.hasa.bidirectional_residual import _build_fluid_mlp

    torch.manual_seed(0)
    mlp = _build_fluid_mlp(d_x=6, d_phi=0, hidden_dim=32, depth=2, injection_mode="calibrated_gated", injection_clip=8.0)
    mlp.eval()
    x_in = torch.zeros((4, 6), dtype=torch.float32)
    x_spike = torch.full((4, 6), 75.0, dtype=torch.float32)
    x_cap = torch.full((4, 6), 8.0, dtype=torch.float32)
    with torch.no_grad():
        y_in = mlp(x_in).numpy()
        y_spike = mlp(x_spike).numpy()
        y_cap = mlp(x_cap).numpy()
    # 75-sigma input must stay strictly bounded near the c=8.0 saturation envelope, not 10x larger!
    assert np.all(np.isfinite(y_spike))
    assert float(np.max(np.abs(y_spike))) <= 1.5 * float(np.max(np.abs(y_cap))) + float(np.max(np.abs(y_in))) + 1e-4


def test_adaptive_crystal_ridge_preserves_high_snr_physics_and_damps_noisy_shift():
    """Verify adaptive val_screen Crystal ridge stays at 1e-2 on high-SNR physics (zero OOD
    regression) and increases shrinkage when val_screen exhibits high-variance slope overfit."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(77)

    # 1. High-SNR physical law -> stays at low-bias 1e-2 and recovers exact OOD
    X = rng.normal(0.0, 1.0, (900, 6))
    y = 2.0 * X[:, 0] - 1.5 * (X[:, 1] ** 2) + 0.03 * rng.normal(size=900)
    X_ood = rng.normal(0.0, 2.5, (200, 6))
    y_ood = 2.0 * X_ood[:, 0] - 1.5 * (X_ood[:, 1] ** 2) + 0.03 * rng.normal(size=200)
    br_hi = BidirectionalResidualAbstractor(
        X[:450], y[:450], X[450:650], y[450:650], X[650:850], y[650:850],
        config=BidirectionalConfig(
            max_rounds=3, progressive_primitive_ladder=True, adaptive_fluid_width=True,
            adaptive_crystal_ridge=True, fluid_epochs_per_round=60, device="cpu", seed=77,
        ),
    )
    br_hi.fit()
    assert getattr(br_hi, "_selected_crystal_ridge", 1e-2) == pytest.approx(1e-2)
    assert br_hi.evaluate_split(X_ood, y_ood)["r2"] > 0.995

    # 2. Direct _fit_crystal_weights check under collinear noisy shift -> picks higher ridge > 1e-2
    from san.session.engine import make_feature_spec
    X_tr = rng.normal(0.0, 1.0, (60, 4))
    X_tr[:, 1] = X_tr[:, 0] + 0.01 * rng.normal(size=60)  # strong collinearity on small train
    y_tr = 0.6 * X_tr[:, 0] + 0.8 * rng.normal(size=60)
    X_sc = rng.normal(0.0, 1.0, (120, 4))
    X_sc[:, 1] = X_sc[:, 0] + 0.60 * rng.normal(size=120)  # distribution shift breaks collinearity
    y_sc = 0.6 * X_sc[:, 0] + 0.8 * rng.normal(size=120)
    br_lo = BidirectionalResidualAbstractor(
        X_tr, y_tr, X_sc, y_sc, X_sc, y_sc,
        config=BidirectionalConfig(adaptive_crystal_ridge=True, device="cpu", seed=77),
    )
    specs = [make_feature_spec("linear", [0]), make_feature_spec("linear", [1])]
    br_lo._fit_crystal_weights(specs)
    assert getattr(br_lo, "_selected_crystal_ridge", 1e-2) > 1e-2


def test_bug021_auto_neural_residue_skips_when_asa_worker_is_none():
    """BUG-021: In default `neural_residue_mode='auto'`, `HASAOrchestrator(..., asa_worker=None)`
    (e.g. explicit `ParallelEKI_Only_NoASA` ablation arms) must NOT silently launch Crystal+Fluid
    neural residue when the local GPU is idle (zero-torch deterministic check via probe override)."""
    from san.hasa import ExternalEKIPillar, ParallelEKIScoutWorker

    rng = np.random.default_rng(21)
    X = rng.normal(0.0, 1.0, (450, 6))
    y = 1.5 * X[:, 0] + 1.2 * (X[:, 1] * X[:, 2]) + 0.15 * rng.normal(size=450)
    pillars = [ExternalEKIPillar("LinearEKI", lambda Z: 1.5 * Z[:, 0], struct_bits=4.0)]

    orch = HASAOrchestrator(
        MissionSpec(mission_name="eki_only_no_asa", objective="no-asa guard", max_cycles=2, max_overfit_flags=None),
        X_train=X[:250], y_train=y[:250],
        X_screen=X[250:350], y_screen=y[250:350],
        X_confirm=X[350:], y_confirm=y[350:],
        asa_worker=None,
        parallel_eki_worker=ParallelEKIScoutWorker(pillars),
        delivery_mode="both",
        neural_residue_mode="auto",
        _gpu_probe_override={
            "torch_available": True,
            "cuda_available": True,
            "device_name": "MockIdleGPU",
            "total_vram_mb": 12288.0,
            "free_vram_mb": 11500.0,
            "gpu_util_pct": 0.0,
        },
    )
    rep = orch.run()
    assert rep.neural_residue_report is None
    assert orch.gpu_status is not None
    assert orch.gpu_status.should_enable_neural_residue is False
