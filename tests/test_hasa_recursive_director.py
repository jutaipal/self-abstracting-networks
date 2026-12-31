"""Unit tests for recursive H-ASA (`SelfAbstractingDirector`, `DirectorCritic`, matched-decoy
representation, formulation specialist, and LOO Pareto consolidation).
"""
from __future__ import annotations

import numpy as np
import pytest

from san.hasa import (
    ExternalEKIPillar,
    FormulationSpecialist,
    MatchedDecoyRepresentationSpecialist,
    MissionSpec,
    ParetoParentConsolidator,
    PillarProposal,
    SelfAbstractingDirector,
    TaskBundle,
    Tier0Gatekeeper,
    collect_director_training_experience,
    extract_director_features,
    run_policy_arm,
)


def _make_world_hidden_z_vs_noise(seed: int, *, is_hidden_z: bool, rename_prefix: str = "src") -> TaskBundle:
    """Astra's exact two-world test: World 1 (Y = Z) vs World 2 (Y = independent fair sign)."""
    rng = np.random.default_rng(seed)

    def _gen(n: int):
        X = rng.choice([-1.0, 1.0], size=(n, 4))
        Z = rng.choice([-1.0, 1.0], size=n)
        D1 = rng.choice([-1.0, 1.0], size=n)
        D2 = rng.choice([-1.0, 1.0], size=n)
        if is_hidden_z:
            y = 1.5 * Z + rng.normal(0.0, 0.2, size=n)
        else:
            y = 1.5 * rng.choice([-1.0, 1.0], size=n) + rng.normal(0.0, 0.2, size=n)
        # Store external columns in cols 4..6 so predictor_fns can read them while X_tab is cols 0..3
        X_full = np.column_stack([X, Z, D1, D2])
        return X_full, y

    Xtr, ytr = _gen(180)
    Xsc, ysc = _gen(140)
    Xcf, ycf = _gen(140)
    Xte, yte = _gen(200)

    # Notice: X_train/screen/confirm/test exposed to local_rules are cols 0..3; catalogue accesses cols 4..6!
    # We keep full X in TaskBundle only via closure lookup keyed by row hash/index? Cleaner: keep X_full in X
    # ONLY for external pillars by wrapping a small hidden-state closure? Even cleaner: external pillars operate
    # on a separate hidden table attached via a deterministic lookup, OR use X[:, 4] ONLY inside external pillars
    # while masking X[:, :4] for local_rules! Let's use deterministic hashing of X[:, 0] -> external vector!
    # Wait: even simpler! In TaskBundle, external pillars take X_in and read from a deterministic seeded map
    # keyed by id(X_in), so X_train/screen/confirm/test literally contain ONLY X (4 cols), ZERO Z leakage!
    ext_map = {
        id(Xtr[:, :4]): Xtr[:, 4:],
    }
    Xt_tr, Xt_sc, Xt_cf, Xt_te = Xtr[:, :4].copy(), Xsc[:, :4].copy(), Xcf[:, :4].copy(), Xte[:, :4].copy()
    z_lookup = {
        Xt_tr.tobytes(): Xtr[:, 4:],
        Xt_sc.tobytes(): Xsc[:, 4:],
        Xt_cf.tobytes(): Xcf[:, 4:],
        Xt_te.tobytes(): Xte[:, 4:],
    }

    def _ext_col(col_idx: int):
        def _fn(X_in: np.ndarray) -> np.ndarray:
            arr = np.ascontiguousarray(X_in, dtype=np.float64)
            return z_lookup[arr.tobytes()][:, col_idx]
        return _fn

    cat = [
        ExternalEKIPillar(f"{rename_prefix}_a", _ext_col(0), n_params=2, struct_bits=6.0),
        ExternalEKIPillar(f"{rename_prefix}_b", _ext_col(1), n_params=2, struct_bits=6.0),
        ExternalEKIPillar(f"{rename_prefix}_c", _ext_col(2), n_params=2, struct_bits=6.0),
    ]
    return TaskBundle(
        task_id=f"{'hiddenZ' if is_hidden_z else 'noise'}_{seed}",
        family="hidden_z" if is_hidden_z else "pure_noise",
        X_train=Xt_tr, y_train=ytr,
        X_screen=Xt_sc, y_screen=ysc,
        X_confirm=Xt_cf, y_confirm=ycf,
        X_test=Xt_te, y_test=yte,
        catalogue=cat,
        human_hint_action="probe_decoy" if is_hidden_z else "stop",
        human_hint_sources=[f"{rename_prefix}_a"] if is_hidden_z else None,
    )


def test_matched_decoy_probe_separates_hidden_z_from_pure_noise() -> None:
    """Empirical match of Lean `HASADirectingTheory` Theorems 5 & 6."""
    t_z = _make_world_hidden_z_vs_noise(11, is_hidden_z=True)
    t_n = _make_world_hidden_z_vs_noise(12, is_hidden_z=False)

    sp_z = MatchedDecoyRepresentationSpecialist(t_z.catalogue, seed=1)
    fb_z = sp_z.probe_catalogue(t_z.X_screen, t_z.y_screen)
    assert any(r.passed_decoy for r in fb_z.probe_results)
    assert fb_z.probe_results[0].source_name == "src_a"
    assert fb_z.probe_results[0].decoy_gap > 0.50

    sp_n = MatchedDecoyRepresentationSpecialist(t_n.catalogue, seed=1)
    fb_n = sp_n.probe_catalogue(t_n.X_screen, t_n.y_screen)
    assert not any(r.passed_decoy for r in fb_n.probe_results)
    assert fb_n.needs_escalation is True


def test_pareto_parent_consolidator_loo_pruning_and_multi_objective_frontier() -> None:
    """Empirical match of Lean `HASADirectingTheory` Theorems 7 & 8."""
    rng = np.random.default_rng(77)
    n = 300
    y_sc = rng.normal(0.0, 1.5, size=n)
    y_cf = rng.normal(0.0, 1.5, size=n)

    # Good model + deadweight noise distractor that LOO MUST prune!
    good_sc = y_sc + rng.normal(0.0, 0.25, size=n)
    good_cf = y_cf + rng.normal(0.0, 0.25, size=n)
    junk_sc = rng.normal(0.0, 2.0, size=n)
    junk_cf = rng.normal(0.0, 2.0, size=n)

    p_good = PillarProposal("Good", "2A_symbolic_asa", good_sc, good_cf, n_params=4, struct_bits=8.0)
    p_junk = PillarProposal("JunkDistractor", "2B_parallel_eki_scout", junk_sc, junk_cf, n_params=10, struct_bits=20.0)

    mission = MissionSpec("Pareto_LOO_Test", "Prune junk via LOO and keep Pareto frontier", max_overfit_flags=None)
    gk = Tier0Gatekeeper(mission, y_cf, y_screen=y_sc)
    gk.evaluate_and_gate(p_good, cycle_idx=1, require_beat_champion=False)

    cons = ParetoParentConsolidator()
    _, portfolio = cons.consolidate_and_ablate([p_good, p_junk], y_sc, gk, cycle_idx=2)
    assert "JunkDistractor" in portfolio.pruned_by_loo
    assert portfolio.best_accuracy is not None
    assert portfolio.best_interpretable is not None


def test_self_abstracting_director_learns_and_freezes_without_tool_names() -> None:
    """Director learns from human hints + alternatives, runs DirectorCritic, freezes, and transfers to renamed tools."""
    train_tasks = [
        _make_world_hidden_z_vs_noise(100 + i, is_hidden_z=(i % 2 == 0), rename_prefix="train_tool")
        for i in range(12)
    ]
    exps = collect_director_training_experience(train_tasks, seed=2026)
    director = SelfAbstractingDirector(seed=2026)
    for e in exps:
        director.log_experience(e)
    critic_reps = director.fit_and_self_abstract(n_adversarial_rounds=2)
    assert len(critic_reps) == 2
    assert director.total_description_bits() >= 2.0
    director.freeze()

    with pytest.raises(RuntimeError):
        director.fit_and_self_abstract()

    # Transfer to fresh tasks with COMPLETELY RENAMED tools and ZERO hints (Arm C)!
    test_z = _make_world_hidden_z_vs_noise(901, is_hidden_z=True, rename_prefix="opaque_omega")
    test_n = _make_world_hidden_z_vs_noise(902, is_hidden_z=False, rename_prefix="opaque_omega")

    out_z = run_policy_arm(test_z, arm="C_hasa_neutral", director=director, seed=901)
    out_n = run_policy_arm(test_n, arm="C_hasa_neutral", director=director, seed=902)

    # On hidden-Z world: unaided Director C discovers probe_decoy -> representation and crushes baseline!
    assert "probe_decoy" in out_z.actions_taken
    assert "representation" in out_z.actions_taken
    assert out_z.test_mae < out_z.baseline_test_mae - 0.8

    # On pure-noise world: unaided Director C probes cheaply, sees decoy failure, and STOPS without wasting fit!
    assert "representation" not in out_n.actions_taken
    assert out_n.total_action_cost <= 0.25
