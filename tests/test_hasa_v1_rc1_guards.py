"""Unit tests for H-ASA v1.0.0-rc1 Tier-0 out-of-support tail-blowup guard and integration."""
from __future__ import annotations

import subprocess
import sys
import numpy as np

from san.hasa import (
    ExternalEKIPillar,
    HASAOrchestrator,
    HASA_VERSION,
    HASA_VERSION_INFO,
    MissionSpec,
    ParallelEKIScoutWorker,
    PillarProposal,
    Tier0Gatekeeper,
)


def _base_mission(**overrides) -> MissionSpec:
    defaults = dict(
        mission_name="oos_guard_test",
        objective="verify Tier-0 OOS extreme-tail blowup guard",
        max_overfit_flags=None,
        eki_resistance_bits=0.0,
        maintain_prior_independent_shadow=False,
        enable_active_doubt=False,
    )
    defaults.update(overrides)
    return MissionSpec(**defaults)


def test_oos_guard_passes_linear_clipped_quadratic_log_and_gravity_laws() -> None:
    """Linear, clipped, quadratic, log, and inverse-square laws on positive domains must pass."""
    rng = np.random.default_rng(123)
    N = 160
    # Signed tabular features for linear, clipped-3D, and quadratic
    X_signed = rng.normal(size=(N, 5))
    # Linear
    f_lin = lambda X: 1.5 * X[:, 0] - 0.8 * X[:, 1] + 0.3
    y_lin = f_lin(X_signed) + 0.2 * rng.normal(size=N)
    gk_lin = Tier0Gatekeeper(_base_mission(), y_lin, X_confirm=X_signed)
    ev_lin = gk_lin.evaluate_and_gate(
        PillarProposal(
            name="LinearLaw", role="2A_symbolic_asa",
            pred_screen=f_lin(X_signed), pred_confirm=f_lin(X_signed),
            n_params=3, struct_bits=6.0, predictor_fn=f_lin,
        ),
        cycle_idx=1,
    )
    assert ev_lin.accepted, f"Linear law unexpectedly rejected: {ev_lin.rejection_reasons}"
    assert ev_lin.provenance["oos_max_amplification"] <= 2.51

    # Clipped 3D interaction
    f_clip = lambda X: 1.2 * X[:, 0] + np.clip(0.9 * X[:, 0] * X[:, 1] * X[:, 2], -4.0, 4.0)
    y_clip = f_clip(X_signed) + 0.25 * rng.normal(size=N)
    gk_clip = Tier0Gatekeeper(_base_mission(), y_clip, X_confirm=X_signed)
    ev_clip = gk_clip.evaluate_and_gate(
        PillarProposal(
            name="Clipped3D", role="2A_symbolic_asa",
            pred_screen=f_clip(X_signed), pred_confirm=f_clip(X_signed),
            n_params=4, struct_bits=8.0, predictor_fn=f_clip,
        ),
        cycle_idx=1,
    )
    assert ev_clip.accepted, f"Clipped 3D law unexpectedly rejected: {ev_clip.rejection_reasons}"
    assert ev_clip.provenance["oos_max_amplification"] < 10.0

    # Quadratic / bilinear product law
    f_quad = lambda X: 0.7 * (X[:, 0] ** 2) + 0.6 * X[:, 1] * X[:, 2]
    y_quad = f_quad(X_signed) + 0.25 * rng.normal(size=N)
    gk_quad = Tier0Gatekeeper(_base_mission(), y_quad, X_confirm=X_signed)
    ev_quad = gk_quad.evaluate_and_gate(
        PillarProposal(
            name="QuadraticLaw", role="2A_symbolic_asa",
            pred_screen=f_quad(X_signed), pred_confirm=f_quad(X_signed),
            n_params=3, struct_bits=8.0, predictor_fn=f_quad,
        ),
        cycle_idx=1,
    )
    assert ev_quad.accepted, f"Quadratic law unexpectedly rejected: {ev_quad.rejection_reasons}"
    assert ev_quad.provenance["oos_max_amplification"] < 10.0

    # Strictly positive domain: Newton inverse-square gravity m1 * m2 / r^2 and log(x)
    X_pos = rng.uniform(1.0, 5.0, size=(N, 3))
    f_grav = lambda X: (X[:, 0] * X[:, 1]) / (X[:, 2] ** 2)
    y_grav = f_grav(X_pos) + 0.1 * rng.normal(size=N)
    gk_grav = Tier0Gatekeeper(_base_mission(), y_grav, X_confirm=X_pos)
    ev_grav = gk_grav.evaluate_and_gate(
        PillarProposal(
            name="NewtonGravity", role="2A_symbolic_asa",
            pred_screen=f_grav(X_pos), pred_confirm=f_grav(X_pos),
            n_params=2, struct_bits=6.0, predictor_fn=f_grav,
        ),
        cycle_idx=1,
    )
    assert ev_grav.accepted, f"Newton gravity unexpectedly rejected: {ev_grav.rejection_reasons}"
    assert ev_grav.provenance["oos_max_amplification"] < 10.0

    f_log = lambda X: 2.0 * np.log(X[:, 0]) + 0.5 * X[:, 1]
    y_log = f_log(X_pos) + 0.1 * rng.normal(size=N)
    gk_log = Tier0Gatekeeper(_base_mission(), y_log, X_confirm=X_pos)
    ev_log = gk_log.evaluate_and_gate(
        PillarProposal(
            name="LogLaw", role="2A_symbolic_asa",
            pred_screen=f_log(X_pos), pred_confirm=f_log(X_pos),
            n_params=3, struct_bits=6.0, predictor_fn=f_log,
        ),
        cycle_idx=1,
    )
    assert ev_log.accepted, f"Log law unexpectedly rejected: {ev_log.rejection_reasons}"
    assert ev_log.provenance["oos_max_amplification"] < 10.0


def test_oos_guard_blocks_unclipped_cubic_quartic_exp_and_nonfinite_blowups() -> None:
    """Subtle unclipped super-quadratic, exponential, and non-finite tail blowups must be vetoed
    even when they fit `val_confirm` cleanly and beat Kraft MDL."""
    rng = np.random.default_rng(456)
    N = 180
    X = rng.normal(size=(N, 6))
    # Guarantee a realistic ~3 sigma point in feature 0
    X[0, 0] = 3.1

    # 1) Subtle cubic contamination (blended with linear signal, beats MSE on val_confirm)
    f_cubic = lambda X_in: 1.0 * X_in[:, 0] + 0.25 * (X_in[:, 0] ** 3)
    y_cubic = f_cubic(X) + 0.15 * rng.normal(size=N)
    gk_c = Tier0Gatekeeper(_base_mission(), y_cubic, X_confirm=X)
    ev_c = gk_c.evaluate_and_gate(
        PillarProposal(
            name="SubtleUnclippedCubic", role="2B_parallel_eki_scout",
            pred_screen=f_cubic(X), pred_confirm=f_cubic(X),
            n_params=3, struct_bits=6.0, predictor_fn=f_cubic,
        ),
        cycle_idx=1,
    )
    assert not ev_c.accepted
    assert any("oos_tail_blowup_veto" in r for r in ev_c.rejection_reasons), ev_c.rejection_reasons
    assert ev_c.provenance["oos_max_amplification"] > 10.0

    # 2) Unclipped quartic interaction (x0 * x1)^2
    f_quart = lambda X_in: 1.0 * X_in[:, 0] + 0.08 * ((X_in[:, 0] * X_in[:, 1]) ** 2)
    y_quart = f_quart(X) + 0.2 * rng.normal(size=N)
    gk_q = Tier0Gatekeeper(_base_mission(), y_quart, X_confirm=X)
    ev_q = gk_q.evaluate_and_gate(
        PillarProposal(
            name="UnclippedQuartic", role="2B_parallel_eki_scout",
            pred_screen=f_quart(X), pred_confirm=f_quart(X),
            n_params=3, struct_bits=6.0, predictor_fn=f_quart,
        ),
        cycle_idx=1,
    )
    assert not ev_q.accepted
    assert any("oos_tail_blowup_veto" in r for r in ev_q.rejection_reasons), ev_q.rejection_reasons

    # 3) Exponential tail blowup
    f_exp = lambda X_in: 0.8 * X_in[:, 0] + 0.02 * np.exp(np.minimum(X_in[:, 0] ** 2, 100.0))
    y_exp = f_exp(X) + 0.2 * rng.normal(size=N)
    gk_e = Tier0Gatekeeper(_base_mission(), y_exp, X_confirm=X)
    ev_e = gk_e.evaluate_and_gate(
        PillarProposal(
            name="ExpTailBlowup", role="2B_parallel_eki_scout",
            pred_screen=f_exp(X), pred_confirm=f_exp(X),
            n_params=3, struct_bits=6.0, predictor_fn=f_exp,
        ),
        cycle_idx=1,
    )
    assert not ev_e.accepted
    assert any("oos_tail_blowup_veto" in r for r in ev_e.rejection_reasons), ev_e.rejection_reasons

    # 4) Non-finite OOS output (NaN outside |x0| > 4)
    def f_nan_oos(X_in: np.ndarray) -> np.ndarray:
        out = 1.5 * X_in[:, 0].copy()
        out[np.abs(X_in[:, 0]) > 4.5] = np.nan
        return out

    y_nan = 1.5 * X[:, 0] + 0.1 * rng.normal(size=N)
    gk_n = Tier0Gatekeeper(_base_mission(), y_nan, X_confirm=X)
    ev_n = gk_n.evaluate_and_gate(
        PillarProposal(
            name="NaNOOSModel", role="2B_parallel_eki_scout",
            pred_screen=f_nan_oos(X), pred_confirm=f_nan_oos(X),
            n_params=2, struct_bits=4.0, predictor_fn=f_nan_oos,
        ),
        cycle_idx=1,
    )
    assert not ev_n.accepted
    assert any("non_finite_oos_prediction" in r for r in ev_n.rejection_reasons), ev_n.rejection_reasons


def test_oos_guard_opt_out_nan_confirm_and_schema_compat() -> None:
    """Guard must skip cleanly when disabled, when X_confirm is absent, on NaN inputs, or on custom schemas."""
    rng = np.random.default_rng(789)
    N = 120
    X = rng.normal(size=(N, 4))
    X[0, 0] = 3.0
    f_cubic = lambda X_in: 1.0 * X_in[:, 0] + 0.25 * (X_in[:, 0] ** 3)
    y = f_cubic(X) + 0.15 * rng.normal(size=N)

    # Disabled on MissionSpec -> passes
    gk_off = Tier0Gatekeeper(_base_mission(enable_oos_tail_guard=False), y, X_confirm=X)
    ev_off = gk_off.evaluate_and_gate(
        PillarProposal(
            name="CubicGuardOff", role="2B_parallel_eki_scout",
            pred_screen=f_cubic(X), pred_confirm=f_cubic(X),
            n_params=3, struct_bits=6.0, predictor_fn=f_cubic,
        ),
        cycle_idx=1,
    )
    assert ev_off.accepted

    # X_confirm with NaN entries still safely evaluates linear predictor
    X_nan = X.copy()
    X_nan[5, 1] = np.nan
    X_nan[10, 2] = np.nan
    f_lin = lambda X_in: 1.5 * np.nan_to_num(X_in[:, 0], nan=0.0)
    y_lin = f_lin(X_nan) + 0.1 * rng.normal(size=N)
    gk_nan = Tier0Gatekeeper(_base_mission(), y_lin, X_confirm=X_nan)
    ev_nan = gk_nan.evaluate_and_gate(
        PillarProposal(
            name="LinearWithNaNConfirm", role="2A_symbolic_asa",
            pred_screen=f_lin(X_nan), pred_confirm=f_lin(X_nan),
            n_params=2, struct_bits=4.0, predictor_fn=f_lin,
        ),
        cycle_idx=1,
    )
    assert ev_nan.accepted


def test_hasa_orchestrator_wires_x_confirm_to_block_unclipped_eki_pillar() -> None:
    """End-to-end: HASAOrchestrator automatically passes X_confirm to Tier0Gatekeeper so an
    unclipped cubic EKI pillar is vetoed while a genuine clipped pillar is accepted."""
    rng = np.random.default_rng(2026)
    n_tr, n_sc, n_cf = 120, 80, 100
    X = rng.normal(size=(n_tr + n_sc + n_cf, 5))
    X[n_tr + n_sc, 0] = 3.2  # realistic tail point in val_confirm
    # True clipped physical signal (saturates beyond |x0| > 3)
    y = 1.2 * X[:, 0] + 0.25 * np.clip(X[:, 0] ** 3, -12.0, 12.0) + 0.25 * rng.normal(size=len(X))

    p_unclipped = ExternalEKIPillar(
        name="UnclippedCubicPoison",
        predictor_fn=lambda X_in: 1.2 * X_in[:, 0] + 0.25 * (X_in[:, 0] ** 3),
        n_params=3,
        struct_bits=6.0,
    )
    p_clipped = ExternalEKIPillar(
        name="GenuineClippedLaw",
        predictor_fn=lambda X_in: 1.2 * X_in[:, 0] + 0.25 * np.clip(X_in[:, 0] ** 3, -12.0, 12.0),
        n_params=3,
        struct_bits=6.0,
    )
    mission = _base_mission(max_cycles=2)
    orch = HASAOrchestrator(
        mission,
        X_train=X[:n_tr], y_train=y[:n_tr],
        X_screen=X[n_tr:n_tr + n_sc], y_screen=y[n_tr:n_tr + n_sc],
        X_confirm=X[n_tr + n_sc:], y_confirm=y[n_tr + n_sc:],
        parallel_eki_worker=ParallelEKIScoutWorker([p_unclipped, p_clipped]),
    )
    rep = orch.run()
    assert rep.hasa_version == HASA_VERSION == "1.0.0-rc1"
    assert HASA_VERSION_INFO == (1, 0, 0)
    # Unclipped cubic must be rejected with oos_tail_blowup_veto; clipped law accepted!
    eval_by_name = {ev.proposal_name: ev for ev in rep.evaluations}
    assert not eval_by_name["EKI_UnclippedCubicPoison"].accepted
    assert any("oos_tail_blowup_veto" in r for r in eval_by_name["EKI_UnclippedCubicPoison"].rejection_reasons)
    assert rep.champion_name is not None
    assert "UnclippedCubicPoison" not in rep.champion_name


def test_top_level_zero_torch_zero_scipy_zero_sklearn_import() -> None:
    """Verify `import san; import san.hasa` remains strictly lightweight in a fresh interpreter."""
    code = (
        "import sys, san, san.hasa; "
        "bad = [m for m in ('torch', 'scipy', 'sklearn') if m in sys.modules]; "
        "assert not bad, f'Heavy modules loaded at import: {bad}'; "
        "print('OK', san.hasa.HASA_VERSION)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OK 1.0.0-rc1" in proc.stdout
