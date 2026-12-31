r"""Mathematical & Controlled-Benchmark Verification Suite for `san.visionary`.

Verifies:
  1. Exact vMF / Langevin concentration math (`bessel_ratio_vmf`, `optimal_vmf_kappa`, `sample_vmf_sphere`),
  2. `PriorEffortField` unmasking: sell-out gradient, uninhabitable zero-variance void vs.
     realizable road-less-travelled axes, negative-PMI forbidden holes, and F46 sparse outward bulge,
  3. Hard beyond-horizon exclusion (`R >= R_min > H_curr`) + Lever-Arm sparse scaling law:
     head-to-head comparison of Short Jumps vs. Dense Random ($s=D$) vs. Rigid 1D Ray ($\kappa=\infty$)
     vs. Unified `VisionaryEscapeSolver` on a block-separated distant basin with a vague ($35^\circ$) cue,
  4. Minimax Warp-11 safeguard under a completely misleading cue ($\theta_0 = 120^\circ$) / opaque block,
  5. Adaptive Basin-Escape Escalation (`R <- 2R` when a jump snaps back inside `H_solver`),
  6. Anytime Kraft-Accounted Destructor pure-null FWER conservation (40 null trials, <= 0.05),
  7. Zero-torch isolation & `san.core` (`FeatureProposer`, `RevisionRecord`, `Provenance`) composition.
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

from san.advisers.protocol import Advice, AdviceAction, Adviser, AdviserBudget, AdviserCapabilities, validate_advice_safety
from san.core import ResidualPacket, capabilities_of
from san.visionary import (
    AdviceDeviationAdviser,
    NestedMacroInvariantOperator,
    PriorEffortField,
    StereotypicVisionOperator,
    SubtractiveVisionOperator,
    VALID_VISION_MODES,
    VisionaryAdviser,
    VisionaryDestructor,
    VisionaryDirectionProposer,
    VisionaryEscapeSolver,
    bessel_ratio_vmf,
    optimal_vmf_kappa,
    run_advice_deviation_ladder,
    sample_beyond_horizon_radius,
    sample_vmf_sphere,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_vmf_langevin_math_and_sampler_accuracy():
    """Verify exact Langevin / Bessel ratio inversion and vMF sampler empirical mean alignment."""
    # Exact closed-form checks for s = 3 (Langevin function coth(k) - 1/k)
    k_35 = optimal_vmf_kappa(math.cos(math.radians(35.0)), dim=3)
    assert abs(bessel_ratio_vmf(k_35, dim=3) - math.cos(math.radians(35.0))) < 1e-6
    assert 5.0 < k_35 < 6.0  # ~5.5

    k_60 = optimal_vmf_kappa(math.cos(math.radians(60.0)), dim=3)
    assert abs(bessel_ratio_vmf(k_60, dim=3) - 0.5) < 1e-6
    assert 1.7 < k_60 < 1.9  # ~1.8

    assert optimal_vmf_kappa(-0.3, dim=3) == 0.0  # wrong hunch -> kappa = 0 (pure Warp 11)

    # Empirical sampler mean resultant length matches A_s(kappa) for s = 2, 3, 5
    rng = np.random.default_rng(2026)
    for dim, kappa in ((2, 3.0), (3, 4.0), (5, 3.5)):
        mu = np.zeros(dim, dtype=np.float64)
        mu[0] = 1.0
        draws = np.array([sample_vmf_sphere(mu, kappa, rng) for _ in range(4000)])
        norms = np.linalg.norm(draws, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-10)
        mean_cos = float(np.mean(draws @ mu))
        expected = bessel_ratio_vmf(kappa, dim=dim)
        assert abs(mean_cos - expected) < 0.025, f"dim={dim} kappa={kappa}: got {mean_cos:.4f} vs {expected:.4f}"

    # Truncated log-uniform radius strictly obeys [r_min, r_max]
    rads = np.array([sample_beyond_horizon_radius(2.0, 10.0, rng) for _ in range(500)])
    assert np.all(rads >= 2.0) and np.all(rads <= 10.0)
    # Log-uniform median is geometric mean sqrt(2 * 10) = 4.472
    assert abs(float(np.median(rads)) - math.sqrt(20.0)) < 0.45


def test_prior_effort_field_unmasking_void_vs_road_and_sparse_bulge():
    """Verify PriorEffortField distinguishes:
      - Uninhabitable zero-variance constraints (weight = 0.0),
      - Spiked prior-effort highways (high covered_frac, lower road weight),
      - Realizable road-less-travelled axes (higher road weight),
      - Negative-PMI forbidden holes,
      - Sell-out KDE gradient pointing toward the dense hit cluster,
      - F46 sparse outward bulge detection in high D without sqrt(D) dilution."""
    rng = np.random.default_rng(101)
    N, D = 320, 20
    Z = rng.standard_normal((N, D)) * 0.6

    # 1. Spiked prior-effort highway across axes 0..5 (strong shared factor)
    z_hwy = rng.standard_normal(N) * 3.0
    for j in range(6):
        Z[:, j] = z_hwy + 0.15 * rng.standard_normal(N)

    # 2. Uninhabitable zero-variance hard constraints on axes 18, 19
    Z[:, 18] = 5.0
    Z[:, 19] = -2.0

    # 3. Forbidden hole between axes 8 and 9: both individually active, NEVER simultaneously > 1!
    Z[:, 8] = 0.0
    Z[:, 9] = 0.0
    Z[:100, 8] = 2.0 + 0.2 * rng.standard_normal(100)
    Z[100:200, 9] = 2.0 + 0.2 * rng.standard_normal(100)

    # 4. Sparse outward bulge of pioneers along axes (12, 13)
    Z[:28, 12] += 3.2
    Z[:28, 13] += 2.6

    # Dense hit cluster shifted at +2.0 on axis 0..5 via salience weights
    sal = np.where(z_hwy > 1.5, 5.0, 0.2)

    pf = PriorEffortField().fit(Z, salience_weights=sal, confounder_cols=[17])

    # Uninhabitable & confounder axes get exact 0.0 road weight
    assert not pf.realizable_mask_[18] and not pf.realizable_mask_[19]
    assert pf.road_weights_[18] == 0.0 and pf.road_weights_[19] == 0.0
    assert pf.road_weights_[17] == 0.0  # locked confounder

    # Spiked highway (0..5) has high covered_frac and lower road weight than unmasked axes (10, 11)
    assert float(np.mean(pf.covered_frac_[:6])) > 0.70
    assert float(np.mean(pf.road_weights_[10:12])) > float(np.mean(pf.road_weights_[:6]))

    # Forbidden hole (8, 9) detected with negative PMI
    hole_pairs = {(a, b) for a, b, _ in pf.forbidden_pairs_}
    assert (8, 9) in hole_pairs, f"Missed forbidden hole (8, 9): {pf.forbidden_pairs_[:5]}"

    # Sell-out gradient at origin points positively along the weighted high-salience highway
    v_sell = pf.sellout_direction(np.zeros(D))
    assert float(np.mean(v_sell[:6])) > 0.15

    # Sparse outward bulge cue in D=20 recovers axes (12, 13) cleanly orthogonal to v_sell!
    u_bulge, strength = pf.outward_bulge_cue(np.zeros(D))
    assert u_bulge is not None and strength > 2.0
    assert abs(float(np.dot(u_bulge, v_sell))) < 1e-6
    top2 = set(int(i) for i in np.argsort(-np.abs(u_bulge))[:2])
    assert top2 == {12, 13}, f"Expected sparse bulge on {{12, 13}}, got top2={top2}"


def _make_blocked_distant_basin_env(
    *,
    D: int = 24,
    true_dims: Tuple[int, int] = (10, 11),
    target_dist: float = 4.5,
    basin_radius: float = 1.6,
    block_radius: float = 2.4,
    coherence_tol: float = 1.8,
):
    """Construct a clean benchmark landscape in R^D:
      - Current stalled basin at z0 = 0 (score = 0 bits) surrounded by a dead block up to `block_radius`,
      - Distant valid basin centered at z* on `true_dims` at distance `target_dist` with radius `basin_radius`
        (score = +25 bits at peak),
      - Coherence penalty if nuisance coordinates outside `true_dims` drift past `coherence_tol`
        (models white-noise / fog death on dense jumps!)."""
    u_true = np.zeros(D, dtype=np.float64)
    u_true[true_dims[0]] = 0.6
    u_true[true_dims[1]] = 0.8
    z_star = target_dist * u_true
    nuisance_mask = np.ones(D, dtype=bool)
    nuisance_mask[list(true_dims)] = False

    def score_fn(z: np.ndarray) -> float:
        d_nuis = float(np.linalg.norm(z[nuisance_mask]))
        if d_nuis > coherence_tol:
            return -20.0 - 2.0 * d_nuis  # incoherent fog / noise!
        d_star = float(np.linalg.norm(z - z_star))
        if d_star < basin_radius:
            return 25.0 * (1.0 - (d_star / basin_radius) ** 2)
        d0 = float(np.linalg.norm(z))
        if d0 < block_radius:
            return -4.0 * (d0 ** 2)  # inside local basin / block wall
        return -15.0  # empty outer desert

    def local_refine_fn(z: np.ndarray) -> np.ndarray:
        """Exact basin-of-attraction local gradient refiner:
          - Inside distant basin (d_star < basin_radius & coherent) -> converges to z*,
          - Inside block (d0 < block_radius) -> rolls straight back to z0 = 0,
          - Outside both -> stays put in outer desert."""
        d_nuis = float(np.linalg.norm(z[nuisance_mask]))
        d_star = float(np.linalg.norm(z - z_star))
        if d_nuis <= coherence_tol and d_star < basin_radius:
            return z_star.copy()
        if float(np.linalg.norm(z)) < block_radius:
            return np.zeros(D, dtype=np.float64)
        return z.copy()

    return z_star, u_true, score_fn, local_refine_fn


def test_head_to_head_beyond_horizon_sparse_cone_vs_short_dense_and_rigid_ray():
    """Head-to-head controlled benchmark validating the core mathematical laws:
      1. Short jumps (R <= H_curr): 0% escape (trapped inside block),
      2. Dense random jumps (s = D): 0% escape (lever-arm + coherence-tube death),
      3. Rigid 1D ray along vague 35-deg cue: 0% escape (lateral miss L * sin(35 deg) > rho_B),
      4. Unified `VisionaryEscapeSolver` (beyond-horizon + sparse + vague cone + Warp 11):
         reliably escapes into the distant basin and passes the Kraft-accounted Destructor!"""
    D = 24
    z_star, u_true, score_fn, refine_fn = _make_blocked_distant_basin_env(D=D)
    z0 = np.zeros(D, dtype=np.float64)

    # Prior cloud: symmetric core around z0 (prior horizon ~ 1.3)
    rng_p = np.random.default_rng(301)
    Z_prior = rng_p.standard_normal((250, D)) * 0.9
    pf = PriorEffortField().fit(Z_prior)

    # Vague 35-degree noisy visionary cue rotated in the (10, 11) plane (-35 deg keeps
    # both dims active at ~[0.95, 0.31] while STILL missing the basin on every rigid ray!)
    angle_err = math.radians(-35.0)
    u_vague = np.zeros(D, dtype=np.float64)
    c, s = math.cos(angle_err), math.sin(angle_err)
    u_vague[10] = c * 0.6 - s * 0.8
    u_vague[11] = s * 0.6 + c * 0.8
    u_vague[12] = 0.12
    u_vague /= np.linalg.norm(u_vague)
    # Verify lateral miss along rigid ray exceeds basin_radius: 4.5 * sin(35 deg) = 2.58 > 1.6!
    assert float(np.linalg.norm(4.5 * u_vague - z_star)) > 1.6

    # Baseline 1: Short jumps (R <= 2.0 < block_radius=2.4) -> 0/20 escapes
    rng_b = np.random.default_rng(302)
    short_hits = 0
    for _ in range(20):
        d = rng_b.standard_normal(D); d /= np.linalg.norm(d)
        zr = refine_fn(z0 + rng_b.uniform(0.5, 2.0) * d)
        if score_fn(zr) > 10.0:
            short_hits += 1
    assert short_hits == 0

    # Baseline 2: Dense random beyond-horizon jumps (s = D = 24, R in [3, 7]) -> 0/40 escapes
    dense_hits = 0
    for _ in range(40):
        d = rng_b.standard_normal(D); d /= np.linalg.norm(d)
        zr = refine_fn(z0 + rng_b.uniform(3.0, 7.0) * d)
        if score_fn(zr) > 10.0:
            dense_hits += 1
    assert dense_hits == 0

    # Baseline 3: Rigid 1D ray along vague 35-deg cue (any R in [2.5, 8.0]) -> 0/20 escapes!
    ray_hits = 0
    for r in np.linspace(2.5, 8.0, 20):
        zr = refine_fn(z0 + r * u_vague)
        if score_fn(zr) > 10.0:
            ray_hits += 1
    assert ray_hits == 0

    # Unified VisionaryEscapeSolver across 10 seeds: reliably clears block & beats Kraft gate!
    n_success = 0
    for seed in range(10):
        solver = VisionaryEscapeSolver(
            k_dims=(2,), n_jumps=28, warp11_frac=0.30, cone_kappas=(2.0, 4.5),
            clear_factor=1.35, r_max=7.5, max_escalations=2, seed=400 + seed,
        )
        rep = solver.escape(
            z0, score_fn, pf,
            local_refine_fn=refine_fn,
            directional_cue=u_vague,
            solver_horizon=1.2,
        )
        # Every single jump strictly respected beyond-horizon R >= horizon_min!
        assert all(jp.radius_std >= jp.horizon_min - 1e-9 for jp in rep.jumps)
        if rep.accepted and rep.best_score_bits > 20.0:
            n_success += 1
    assert n_success >= 8, f"Expected >= 8/10 escapes with vague 35-deg cue, got {n_success}/10"


def test_minimax_warp11_escapes_even_under_misleading_cue():
    """When directional cue points 120 deg AWAY (misleading hunch), the hedged Warp-11
    sparse component still escapes the block."""
    D = 8
    z_star, u_true, score_fn, refine_fn = _make_blocked_distant_basin_env(
        D=D, true_dims=(4, 5), target_dist=4.2, basin_radius=1.8, block_radius=2.2,
    )
    z0 = np.zeros(D, dtype=np.float64)
    rng_p = np.random.default_rng(501)
    Z_prior = rng_p.standard_normal((200, D)) * 0.8
    # Spiked highway on 0..3 so road_weights naturally favor unmasked axes 4..7 (C(4,2)=6 pairs)
    hwy = rng_p.standard_normal(200) * 3.0
    for j in range(4):
        Z_prior[:, j] = hwy + 0.1 * rng_p.standard_normal(200)
    pf = PriorEffortField().fit(Z_prior)

    # Deliberately misleading cue pointing opposite to u_true on wrong dims!
    u_bad = np.zeros(D, dtype=np.float64)
    u_bad[4] = -0.6
    u_bad[5] = -0.8
    u_bad[7] = 1.0
    u_bad /= np.linalg.norm(u_bad)

    n_escaped = 0
    for seed in range(10):
        solver = VisionaryEscapeSolver(
            k_dims=(2,), n_jumps=64, warp11_frac=0.50, clear_factor=1.3, r_max=7.5,
            seed=600 + seed,
        )
        rep = solver.escape(
            z0, score_fn, pf,
            local_refine_fn=refine_fn,
            directional_cue=u_bad,
            solver_horizon=1.2,
        )
        if rep.accepted and rep.best_score_bits > 20.0:
            n_escaped += 1
            assert rep.best_jump is not None
    assert n_escaped >= 2, f"Minimax Warp-11 failed to escape reliably under misleading cue: {n_escaped}/10"


def test_adaptive_basin_escape_escalation_clears_wide_block():
    """Verify that when an initial beyond-horizon jump lands inside a wide block and
    local refinement snaps back to z0, the solver escalates R <- 2R and clears the block."""
    D = 8
    # Wide block (radius 3.2) with distant basin centered at +5.2 on dim 3
    z_star = np.zeros(D, dtype=np.float64)
    z_star[3] = 5.2

    def score_fn(z: np.ndarray) -> float:
        d_s = float(np.linalg.norm(z - z_star))
        if d_s < 1.8:
            return 22.0 * (1.0 - (d_s / 1.8) ** 2)
        return 0.0

    def refine_fn(z: np.ndarray) -> np.ndarray:
        if float(np.linalg.norm(z - z_star)) < 1.8:
            return z_star.copy()
        if float(np.linalg.norm(z)) < 3.2:
            return np.zeros(D, dtype=np.float64)  # snapped back to z0!
        return z.copy()

    rng = np.random.default_rng(701)
    Z_prior = rng.standard_normal((160, D)) * 0.6
    pf = PriorEffortField().fit(Z_prior)
    cue = np.zeros(D); cue[3] = 1.0

    solver = VisionaryEscapeSolver(
        k_dims=(1,), n_jumps=6, warp11_frac=0.0, cone_kappas=(6.0,),
        clear_factor=1.25, r_max=8.0, max_escalations=3, seed=702,
    )
    rep = solver.escape(
        np.zeros(D), score_fn, pf,
        local_refine_fn=refine_fn, directional_cue=cue, solver_horizon=1.0,
    )
    assert rep.accepted and rep.best_score_bits > 20.0
    assert rep.n_escalations >= 1, "Expected at least one R <- 2R basin-escape escalation"
    assert rep.n_evaluated > len(rep.jumps), "Escalated retries must be counted in Kraft n_evaluated"


def test_kraft_destructor_conserves_pure_null_fwer():
    """Verify exact anytime Kraft Destructor holds pure-null false escapes <= alpha
    across 40 null trials with stochastic likelihood-ratio noise (Exp(ln 2) bits tail)."""
    D = 12
    rng_p = np.random.default_rng(801)
    Z_prior = rng_p.standard_normal((150, D))
    pf = PriorEffortField().fit(Z_prior)
    z0 = np.zeros(D, dtype=np.float64)

    false_escapes = 0
    n_trials = 40
    for trial in range(n_trials):
        rng_n = np.random.default_rng(9000 + trial)
        # Null log-likelihood-ratio score in bits: P(delta_bits > t) <= 2^{-t}
        # (exact exponential-bits null tail matching Ville / Bayes-factor martingale bound!)
        def null_score_fn(z: np.ndarray) -> float:
            if float(np.linalg.norm(z)) < 1e-12:
                return 0.0
            # Draw null excess bits with exact P(X > t) = 2^{-t} (Exp(rate=ln 2))
            return float(rng_n.exponential(scale=1.0 / math.log(2.0)))

        solver = VisionaryEscapeSolver(
            k_dims=(1, 2), n_jumps=16, max_escalations=0,
            destructor=VisionaryDestructor(alpha=0.05, kraft_mode="anytime"),
            seed=1000 + trial,
        )
        rep = solver.escape(z0, null_score_fn, pf, solver_horizon=1.0, round_idx=1)
        if rep.accepted:
            false_escapes += 1
        else:
            # Clean rollback to exact z0 on rejection!
            assert np.allclose(rep.z_result, z0)
            assert rep.revision_record is not None and rep.revision_record.accepted is False

    assert false_escapes <= 2, f"Pure-null FWER drifted above alpha=0.05: {false_escapes}/{n_trials}"


def test_zero_torch_isolation_and_san_core_interop():
    """Verify `import san.visionary` loads ZERO torch/scipy and `VisionaryDirectionProposer`
    satisfies `san.core.FeatureProposer` cleanly."""
    code = (
        "import sys; import san.visionary; "
        "assert 'torch' not in sys.modules, 'san.visionary leaked torch!'; "
        "assert 'scipy' not in sys.modules, 'san.visionary leaked scipy!'; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OK" in proc.stdout

    # Stall helper sanity
    assert VisionaryEscapeSolver.is_stalled([1.0, 2.0, 2.02, 2.03], min_gain_bits=0.1, patience=2) is True
    assert VisionaryEscapeSolver.is_stalled([1.0, 2.0, 2.5, 3.0], min_gain_bits=0.1, patience=2) is False

    # FeatureProposer protocol compliance
    prop = VisionaryDirectionProposer(k_dims=(1, 2), n_proposals=6, seed=42)
    assert capabilities_of(prop)["feature_proposer"] is True
    rng = np.random.default_rng(42)
    Z = rng.standard_normal((120, 8))
    pkt = ResidualPacket(kind="predictive", values=rng.standard_normal(120))
    cands = prop.propose({"Z_prior": Z, "solver_horizon": 1.0}, residuals=pkt)
    assert len(cands) == 6
    assert all(c.add_rules[0].spec["radius_std"] >= c.add_rules[0].spec["horizon_min"] - 1e-9 for c in cands)


def test_advice_deviation_ladder_light_default_and_all_four_regimes():
    """Verify the light `lazy_on_stall` default stops at Stage 0 on good advice (zero extra compute)
    and progressively catches noisy (`perturbed`), inverted (`reverse`), orthogonal (`orthogonal`),
    and centroid-slop (`out_of_advice`) advice — plus `audit` mode exposing local-minimum slop."""
    D = 10
    z_star, u_true, score_fn, refine_fn = _make_blocked_distant_basin_env(
        D=D, true_dims=(4, 5), target_dist=4.2, basin_radius=1.8, block_radius=2.2,
    )
    z0 = np.zeros(D, dtype=np.float64)
    rng_p = np.random.default_rng(1101)
    Z_prior = rng_p.standard_normal((180, D)) * 0.85
    pf = PriorEffortField().fit(Z_prior)

    # 1. Good advice -> light default stops IMMEDIATELY after Stage 0 (`follow`)!
    rep_good = run_advice_deviation_ladder(
        z0, u_true, score_fn, pf, local_refine_fn=refine_fn,
        deviation_mode="lazy_on_stall", n_follow=4, solver_horizon=1.1, seed=1102,
    )
    assert rep_good.accepted and rep_good.winning_stage == "follow"
    assert rep_good.slop_verdict == "advice_confirmed"
    assert rep_good.stages_executed == ["follow"]
    assert rep_good.n_evaluated <= 6

    # 2. Noisy advice (35 deg off) -> Stage 0 misses, Stage 1 (`perturbed`) repairs & stops early!
    ang = math.radians(-35.0)
    u_noisy = np.zeros(D, dtype=np.float64)
    u_noisy[4] = math.cos(ang) * 0.6 - math.sin(ang) * 0.8
    u_noisy[5] = math.sin(ang) * 0.6 + math.cos(ang) * 0.8
    rep_noisy = run_advice_deviation_ladder(
        z0, u_noisy, score_fn, pf, local_refine_fn=refine_fn,
        deviation_mode="lazy_on_stall", n_follow=2, n_perturbed=12, solver_horizon=1.1, seed=1103,
    )
    assert rep_noisy.accepted and rep_noisy.winning_stage == "perturbed"
    assert rep_noisy.slop_verdict == "advice_repaired"
    assert rep_noisy.stages_executed == ["follow", "perturbed"]

    # 3. Inverted advice (-u_true) -> Stage 2 (`reverse`) catches it & stops before Stage 3!
    rep_inv = run_advice_deviation_ladder(
        z0, -u_true, score_fn, pf, local_refine_fn=refine_fn,
        deviation_mode="lazy_on_stall", n_follow=2, n_perturbed=4, n_orth_rev=8,
        solver_horizon=1.1, seed=1104,
    )
    assert rep_inv.accepted and rep_inv.winning_stage == "reverse"
    assert rep_inv.slop_verdict == "advice_inverted_or_orth"
    assert rep_inv.stages_executed == ["follow", "perturbed", "orth_rev"]

    # 4. Orthogonal advice (90 deg in (4,5) plane) -> Stage 2 (`orthogonal`) catches it!
    u_orth = np.zeros(D, dtype=np.float64)
    u_orth[4] = -0.8
    u_orth[5] = 0.6
    assert abs(float(np.dot(u_orth, u_true))) < 1e-12
    rep_orth = run_advice_deviation_ladder(
        z0, u_orth, score_fn, pf, local_refine_fn=refine_fn,
        deviation_mode="lazy_on_stall", n_follow=2, n_perturbed=2, n_orth_rev=10,
        perturb_kappa=8.0, solver_horizon=1.1, seed=1105,
    )
    assert rep_orth.accepted and rep_orth.winning_stage == "orthogonal"
    assert rep_orth.slop_verdict == "advice_inverted_or_orth"

    # 5. Centroid slop advice on completely wrong dims (0, 1) -> Stage 3 (`out_of_advice`) exposes slop!
    u_slop = np.zeros(D, dtype=np.float64)
    u_slop[0] = 0.7
    u_slop[1] = 0.7
    # Restrict prior to spiked highway on 0..3 so road_weights favor unmasked dims 4..9
    Z_slop = rng_p.standard_normal((180, D)) * 0.8
    hwy = rng_p.standard_normal(180) * 3.0
    for j in range(4):
        Z_slop[:, j] = hwy + 0.1 * rng_p.standard_normal(180)
    pf_slop = PriorEffortField().fit(Z_slop)

    slop_caught = False
    for sd in range(6):
        rep_slop = run_advice_deviation_ladder(
            z0, u_slop, score_fn, pf_slop, local_refine_fn=refine_fn,
            deviation_mode="lazy_on_stall", n_follow=2, n_perturbed=2, n_orth_rev=2,
            n_out_of_advice=40, k_dims=(2,), solver_horizon=1.1, r_max=7.5, seed=1200 + sd,
        )
        if rep_slop.accepted and rep_slop.winning_stage == "out_of_advice":
            assert rep_slop.slop_verdict == "advice_was_slop"
            assert rep_slop.best_jump is not None
            assert set(rep_slop.best_jump.active_dims).isdisjoint({0, 1})
            slop_caught = True
            break
    assert slop_caught, "Stage 3 out_of_advice Warp-11 failed to catch wrong-dimension slop advice"

    # 6. `audit` mode exposes modest local-minimum slop (+12b) when a +35b disjoint breakthrough exists
    z_decoy = np.zeros(D); z_decoy[0] = 4.0
    z_break = np.zeros(D); z_break[6] = 4.2

    def decoy_score(z: np.ndarray) -> float:
        if float(np.linalg.norm(z - z_break)) < 1.8:
            return 35.0
        if float(np.linalg.norm(z - z_decoy)) < 1.8:
            return 14.0
        return 0.0

    def decoy_refine(z: np.ndarray) -> np.ndarray:
        if float(np.linalg.norm(z - z_break)) < 1.8:
            return z_break.copy()
        if float(np.linalg.norm(z - z_decoy)) < 1.8:
            return z_decoy.copy()
        return z.copy()

    u_decoy = np.zeros(D); u_decoy[0] = 1.0
    rep_audit = run_advice_deviation_ladder(
        z0, u_decoy, decoy_score, pf_slop, local_refine_fn=decoy_refine,
        deviation_mode="audit", n_follow=4, n_perturbed=2, n_orth_rev=2,
        n_out_of_advice=30, k_dims=(1,), solver_horizon=1.0, r_max=7.0, seed=1300,
    )
    assert rep_audit.accepted and rep_audit.stages_executed == ["follow", "perturbed", "orth_rev", "out_of_advice"]
    assert rep_audit.stage_best_delta_bits["follow"] >= 13.0
    assert rep_audit.winning_stage == "out_of_advice" and rep_audit.slop_verdict == "advice_was_slop"


def test_advice_deviation_ladder_pure_null_fwer():
    """Verify exact stage-split Kraft weights [0.50, 0.25, 0.15, 0.10] conserve pure-null
    FWER <= alpha across all 4 escalation stages."""
    D = 10
    rng_p = np.random.default_rng(1401)
    pf = PriorEffortField().fit(rng_p.standard_normal((140, D)))
    z0 = np.zeros(D)
    u_adv = np.zeros(D); u_adv[0] = 0.7; u_adv[1] = 0.7

    fp = 0
    n_trials = 60
    for t in range(n_trials):
        rng_n = np.random.default_rng(15000 + t)
        def null_sc(z: np.ndarray) -> float:
            return 0.0 if float(np.linalg.norm(z)) < 1e-12 else float(rng_n.exponential(1.0 / math.log(2.0)))

        rep = run_advice_deviation_ladder(
            z0, u_adv, null_sc, pf,
            deviation_mode="lazy_on_stall", n_follow=2, n_perturbed=4, n_orth_rev=4,
            n_out_of_advice=6, max_escalations=0,
            destructor=VisionaryDestructor(alpha=0.05, kraft_mode="anytime"),
            seed=1600 + t,
        )
        if rep.accepted:
            fp += 1
    assert fp <= 3, f"4-stage advice ladder pure-null FWER drifted: {fp}/{n_trials}"


def test_visionary_adviser_and_advice_deviation_wrapper_protocol():
    """Verify `VisionaryAdviser` and `AdviceDeviationAdviser` satisfy `san.advisers.Adviser`,
    keep default `lazy_on_stall` light (zero overhead when unstalled), produce safe declarative
    counter-proposals on stall/audit, and track per-adviser `slop_rate`."""
    # 1. VisionaryAdviser: Adviser protocol + direct ask_where_to_go + custom direction_fn hook
    vis = VisionaryAdviser(only_on_stall=True, n_proposals=3, seed=7)
    assert isinstance(vis, Adviser)
    budget = AdviserBudget(max_calls=10)
    # Unstalled -> returns None (light!)
    assert vis.advise({"n_features": 10, "stalled": False}, [], budget) is None
    assert budget.calls_used == 0
    # Stalled -> returns safe declarative Advice on unexplored features
    adv_v = vis.advise({"n_features": 10, "stalled": True, "active_feature_indices": [0, 1, 2]}, [], budget)
    assert adv_v is not None and budget.calls_used == 1
    ok_v, msg_v = validate_advice_safety(adv_v, n_features=10)
    assert ok_v, msg_v
    assert all(set(a.params["indices"]).isdisjoint({0, 1, 2}) for a in adv_v.actions)

    # Direct ask_where_to_go with custom future direction_fn hook
    rng = np.random.default_rng(77)
    Z = rng.standard_normal((120, 8))
    custom_called = {"n": 0}
    def _custom_dir(z0, pf, _rng):
        custom_called["n"] += 1
        d = np.zeros(pf.dim_); d[5] = 1.0
        return d
    vis_custom = VisionaryAdviser(direction_fn=_custom_dir, seed=8)
    dirs = vis_custom.ask_where_to_go(np.zeros(8), Z, n_directions=4, solver_horizon=1.0)
    assert custom_called["n"] == 1 and len(dirs) == 4
    assert all(p["radius_std"] >= p["horizon_min"] - 1e-9 for p in dirs)

    # 2. AdviceDeviationAdviser wrapping a stub LLM/Human adviser
    class StubCentroidAdviser:
        name = "stub_llm"
        kind = "llm"
        capabilities = AdviserCapabilities(categories=("invent_representation",))
        def advise(self, context, questions, budget):
            return Advice(
                adviser_name=self.name,
                adviser_kind=self.kind,
                category="invent_representation",
                actions=[AdviceAction(action_type="propose_feature", params={"kind": "corr_sum", "indices": [0, 1]})],
                rationale="familiar centroid pair",
                confidence=0.8,
            )

    wrapped = AdviceDeviationAdviser(StubCentroidAdviser(), deviation_mode="lazy_on_stall", seed=9)
    assert isinstance(wrapped, Adviser)
    b2 = AdviserBudget(max_calls=10)

    # Unstalled: light default returns verbatim 1 action (0 extra actions, 0 overhead!)
    adv_light = wrapped.advise({"n_features": 10, "stalled": False}, [], b2)
    assert adv_light is not None and len(adv_light.actions) == 1

    # Stalled: appends perturbed + reverse (`corr_diff`) + orthogonal + out_of_advice (disjoint!)
    adv_dev = wrapped.advise({"n_features": 10, "stalled": True}, [], b2)
    assert adv_dev is not None
    ok_d, msg_d = validate_advice_safety(adv_dev, n_features=10)
    assert ok_d, msg_d
    tags = adv_dev.metadata["action_deviation_tags"]
    assert tags == ["follow", "perturbed", "reverse", "orthogonal", "out_of_advice"]
    assert adv_dev.actions[2].params == {"kind": "corr_diff", "indices": [0, 1]}  # exact reverse!
    assert set(adv_dev.actions[4].params["indices"]).isdisjoint({0, 1})          # strictly disjoint Warp 11!

    # Rolling slop_rate tracking
    wrapped.record_outcome("follow")
    wrapped.record_outcome("out_of_advice")
    wrapped.record_outcome("reverse")
    assert abs(wrapped.slop_rate - (2.0 / 3.0)) < 1e-9


def test_audit_single_outlier_hijack_and_group_pileup_guard():
    """Stage 23 audit regression (1a):
      - 3 extreme tracks (0.3% of N=1000) MUST NOT hijack `outward_bulge_cue` via cubic leverage;
      - Lone-artist/single-group spikes MUST be rejected when `group_ids` is supplied (`N_eff < 2`),
        while multi-artist horizon pile-ups pass cleanly."""
    rng = np.random.default_rng(2301)
    N, D = 1000, 14
    Z = rng.standard_normal((N, D)) * 0.7
    artists = np.array([f"a_{i % 100}" for i in range(N)])

    # Genuine multi-artist horizon pile-up (90 tracks across 30 distinct artists) on axes (10, 11)
    Z[:90, 10] += 3.0
    Z[:90, 11] += 2.6
    # Extreme 0.3% single-outlier hijack (3 tracks at +18 sigma!) on decoy axis 2
    Z[997:, 2] += 18.0

    pf = PriorEffortField().fit(Z, group_ids=artists)
    u_bulge, strength = pf.outward_bulge_cue(np.zeros(D))
    assert u_bulge is not None and strength > 2.0
    assert abs(float(u_bulge[2])) < 0.08, f"0.3% extreme outlier hijacked bulge axis 2: u[2]={u_bulge[2]:.3f}"
    top2 = set(int(i) for i in np.argsort(-np.abs(u_bulge))[:2])
    assert top2 == {10, 11}, f"Expected true multi-artist bulge on {{10, 11}}, got {top2}"

    # Lone-artist pile-up test: 50 tracks from ONE lone artist on axis 6 -> MUST be rejected!
    Z_lone = rng.standard_normal((400, 10)) * 0.7
    g_lone = np.array([f"bg_{i}" for i in range(400)], dtype=object)
    Z_lone[:50, 6] += 3.8
    g_lone[:50] = "lone_artist"
    pf_lone = PriorEffortField().fit(Z_lone, group_ids=g_lone)
    u_lone, s_lone = pf_lone.outward_bulge_cue(np.zeros(10))
    assert u_lone is None and s_lone == 0.0, f"Lone-artist spike should be rejected, got strength={s_lone}"

    # Same 50 tracks spread across 10 distinct artists -> MUST be accepted!
    g_multi = g_lone.copy()
    for k in range(50):
        g_multi[k] = f"pioneer_{k % 10}"
    u_multi, s_multi = pf_lone.outward_bulge_cue(np.zeros(10), group_ids=g_multi)
    assert u_multi is not None and s_multi > 2.0
    assert int(np.argmax(np.abs(u_multi))) == 6


def test_audit_opposing_shoulders_do_not_cancel():
    """Stage 23 audit regression (1b): opposing multi-artist shoulders (+u and -u) MUST NOT
    cancel to zero — `outward_bulge_modes(..., top_m=3)` returns both distinct opposing rays."""
    rng = np.random.default_rng(2302)
    N, D = 500, 10
    Z = rng.standard_normal((N, D)) * 0.65
    groups = np.array([f"g_{i % 50}" for i in range(N)])
    # Symmetric opposing shoulders along axis 4 (60 tracks at +3.2 AND 60 tracks at -3.2!)
    Z[:60, 4] += 3.2
    Z[60:120, 4] -= 3.2

    pf = PriorEffortField().fit(Z, group_ids=groups)
    modes = pf.outward_bulge_cue(np.zeros(D), return_modes=True, top_m=3)
    assert len(modes) >= 2, f"Opposing shoulders cancelled! Got {len(modes)} modes"
    vecs = [m[0] for m in modes]
    has_pos = any(float(v[4]) > 0.7 for v in vecs)
    has_neg = any(float(v[4]) < -0.7 for v in vecs)
    assert has_pos and has_neg, f"Expected both +e4 and -e4 opposing shoulders, got e4={[round(float(v[4]),2) for v in vecs]}"


def test_audit_prior_horizon_transverse_tube_blocks_off_axis_inflation():
    """Stage 23 audit regression (2): an off-axis cluster in the half-space `diff @ d > 0`
    inflates raw half-space projection > 4x, while transverse-tube weighting keeps `H_prior` tight."""
    rng = np.random.default_rng(2303)
    D = 8
    Z_core = rng.standard_normal((220, D)) * 0.75
    # Off-axis cluster sitting at +6.0 along d=e0 AND +6.0 along orthogonal axis e1!
    Z_off = rng.standard_normal((90, D)) * 0.5
    Z_off[:, 0] += 6.0
    Z_off[:, 1] += 6.0
    Z = np.vstack([Z_core, Z_off])

    pf = PriorEffortField().fit(Z)
    d0 = np.zeros(D); d0[0] = 1.0
    z0 = np.zeros(D)

    h_raw = pf.prior_horizon(z0, d0, transverse_sigma=None)
    h_tube = pf.prior_horizon(z0, d0, transverse_sigma=1.5)
    assert h_raw > 2.2 * h_tube, f"Expected raw half-space ({h_raw:.2f}) >> tube ({h_tube:.2f})"
    assert h_tube < 1.35, f"Transverse-tube prior_horizon still inflated by off-axis cluster: {h_tube:.2f}"


def test_audit_visionary_adviser_wires_bulge_and_direction_fn_in_advise():
    """Stage 23 audit regression (3): `VisionaryAdviser.advise()` wires both `direction_fn`
    and `outward_bulge_modes` when `prior_cloud` is present in session context."""
    rng = np.random.default_rng(2304)
    N, D = 360, 12
    Z = rng.standard_normal((N, D)) * 0.7
    groups = np.array([f"grp_{i % 40}" for i in range(N)])
    # Plant a genuine multi-group outward bulge on axes (7, 8)
    Z[:55, 7] += 3.2
    Z[:55, 8] += 2.8

    called = {"n": 0}
    def _custom_dir(z0, pf, _rng):
        called["n"] += 1
        u = np.zeros(pf.dim_, dtype=np.float64)
        u[3] = 0.8
        u[4] = 0.6
        return u

    vis = VisionaryAdviser(only_on_stall=True, n_proposals=3, direction_fn=_custom_dir, seed=23)
    budget = AdviserBudget(max_calls=5)
    adv = vis.advise(
        {
            "n_features": D,
            "stalled": True,
            "active_feature_indices": [0, 1],
            "prior_cloud": Z,
            "z0": np.zeros(D),
            "group_ids": groups,
        },
        [],
        budget,
    )
    assert adv is not None and called["n"] == 1
    ok, msg = validate_advice_safety(adv, n_features=D)
    assert ok, msg
    sources = adv.metadata["proposal_sources"]
    assert "direction_fn" in sources and "outward_bulge" in sources
    proposed_pairs = [tuple(a.params["indices"]) for a in adv.actions]
    assert (3, 4) in proposed_pairs, f"direction_fn pair (3, 4) missing: {proposed_pairs}"
    assert (7, 8) in proposed_pairs, f"outward_bulge pair (7, 8) missing: {proposed_pairs}"


def test_subtractive_stereotypic_and_nested_operators_exact_invariants():
    """Verify pure-NumPy Subtractive, Stereotypic, and NestedMacroInvariant operators
    enforce clutter omission, main-axis purity, peak-shift sharpening, and exact zero macro drift."""
    assert VALID_VISION_MODES == ("expansive", "subtractive", "stereotypic", "nested")
    rng = np.random.default_rng(2701)
    N, D = 200, 12
    # Construct cloud with 2 strong structural axes (0, 1) and 10 cluttered ornament axes
    Z = rng.standard_normal((N, D)) * 0.4
    Z[:, 0] = rng.standard_normal(N) * 3.0
    Z[:, 1] = rng.standard_normal(N) * 2.5
    z_ornate = np.zeros(D, dtype=np.float64)
    z_ornate[:2] = [2.2, -1.8]
    z_ornate[2:] = rng.standard_normal(D - 2) * 1.4

    # 1. SubtractiveVisionOperator (Bauhaus / Clean Scandi)
    sub_op = SubtractiveVisionOperator(keep_k=2, clutter_shrink=0.0).fit(Z)
    z_sub, m_sub = sub_op.transform(z_ornate)
    assert m_sub["clutter_omitted_pct"] > 50.0
    assert abs(m_sub["main_axis_purity"] - 1.0) < 1e-6
    assert float(np.linalg.norm(z_sub[2:])) < 0.35 * float(np.linalg.norm(z_ornate[2:]))

    # 2. StereotypicVisionOperator (Archetypal Peak-Shift)
    st_op = StereotypicVisionOperator(main_k=2, sharpen_alpha=1.75).fit(Z)
    z_st, m_st = st_op.transform(z_ornate)
    assert m_st["clutter_omitted_pct"] > 50.0
    assert m_st["main_axis_purity"] == 1.0
    assert abs(m_st["sharpen_factor"] - 1.75) < 1e-2
    assert float(np.linalg.norm(z_st[:2])) > 1.4 * float(np.linalg.norm(z_ornate[:2]))

    # 3. NestedMacroInvariantOperator (Theorem-3 exact macro lock)
    nest_op = NestedMacroInvariantOperator(macro_dims=(0, 1, 2), micro_k=2, inject_scale=1.6)
    z_donor = z_ornate.copy()
    z_donor[0] = 99.0  # must NEVER leak into locked macro dim 0!
    z_donor[7] = z_ornate[7] + 3.5
    z_donor[9] = z_ornate[9] - 2.8
    z_nest, m_nest = nest_op.inject(z_ornate, z_donor)
    assert m_nest["max_macro_drift"] == 0.0
    assert np.allclose(z_nest[:3], z_ornate[:3], atol=0.0)
    assert set(m_nest["injected_dims"]) == {7, 9}


def test_escape_solver_subtractive_stereotypic_and_nested_modes_with_kraft_gate():
    """Verify `VisionaryEscapeSolver.escape(vision_mode=...)` cleanly accepts genuine
    subtractive/stereotypic/nested gains, locks macro_dims bit-for-bit in nested mode,
    and rejects pure-null noise via the Kraft Destructor."""
    rng = np.random.default_rng(2702)
    N, D = 220, 10
    Z = rng.standard_normal((N, D)) * 0.6
    Z[:, 0] = rng.standard_normal(N) * 2.8
    Z[:, 1] = rng.standard_normal(N) * 2.4
    pf = PriorEffortField().fit(Z)

    z0 = np.zeros(D, dtype=np.float64)
    z0[0], z0[1] = 2.0, -1.6
    z0[2:] = np.array([1.2, -1.1, 0.9, -1.3, 1.0, -0.8, 1.1, -0.9])

    # 1. Subtractive mode: rewards stripping clutter dims 2..9 to near-zero while preserving dims 0..1
    def sub_score(z: np.ndarray) -> float:
        clutter_e = float(np.sum(z[2:] ** 2))
        struct_ok = float(np.sum((z[:2] - z0[:2]) ** 2))
        return 26.0 * math.exp(-0.5 * clutter_e) - 2.0 * struct_ok

    rep_sub = VisionaryEscapeSolver(vision_mode="subtractive", keep_k=2, n_jumps=12, seed=11).escape(
        z0, sub_score, pf,
    )
    assert rep_sub.accepted and rep_sub.delta_bits > 15.0
    assert float(np.linalg.norm(rep_sub.z_result[2:])) < 0.25 * float(np.linalg.norm(z0[2:]))

    # 2. Stereotypic mode: rewards zero clutter AND sharpened peak-shift norm on dims 0..1
    def stereo_score(z: np.ndarray) -> float:
        clutter_e = float(np.sum(z[2:] ** 2))
        mag01 = float(np.linalg.norm(z[:2]))
        base01 = float(np.linalg.norm(z0[:2]))
        return 28.0 * math.exp(-0.5 * clutter_e) * min(1.0, max(0.0, (mag01 / base01) - 1.0))

    rep_st = VisionaryEscapeSolver(
        vision_mode="stereotypic", keep_k=2, sharpen_alpha=1.65, n_jumps=12, seed=12,
    ).escape(z0, stereo_score, pf)
    assert rep_st.accepted and rep_st.delta_bits > 15.0
    assert float(np.linalg.norm(rep_st.z_result[:2])) > 1.3 * float(np.linalg.norm(z0[:2]))

    # 3. Nested mode: locks macro_dims=(0, 1) bit-for-bit while injecting sparse micro-feature on (6, 7)
    z_donor = z0.copy()
    z_donor[0] = -99.0  # attempt to corrupt macro dim 0
    z_donor[6] = 4.2
    z_donor[7] = -3.8

    def nested_score(z: np.ndarray) -> float:
        if float(np.max(np.abs(z[:2] - z0[:2]))) > 1e-12:
            return -50.0  # strict macro-invariance oracle
        if abs(z[6] - z0[6]) > 2.5 and abs(z[7] - z0[7]) > 2.5:
            return 28.0
        return 0.0

    rep_nest = VisionaryEscapeSolver(
        vision_mode="nested", macro_dims=(0, 1), keep_k=2, n_jumps=12, seed=13,
    ).escape(z0, nested_score, pf, z_micro_source=z_donor)
    assert rep_nest.accepted and rep_nest.delta_bits > 20.0
    assert np.allclose(rep_nest.z_result[:2], z0[:2], atol=0.0)

    # 4. Pure-null Kraft rollback check across all 3 new modes
    for mode in ("subtractive", "stereotypic", "nested"):
        rep_null = VisionaryEscapeSolver(vision_mode=mode, n_jumps=8, seed=14).escape(
            z0, lambda _z: 0.0, pf,
        )
        assert not rep_null.accepted
        assert np.allclose(rep_null.z_result, z0)

    # 5. VisionaryDirectionProposer supports vision_mode cleanly
    prop = VisionaryDirectionProposer(vision_mode="subtractive", keep_k=2, n_proposals=4, seed=15)
    cands = prop.propose({"Z_prior": Z, "z0": z0})
    assert len(cands) == 4 and all("subtractive" in c.op for c in cands)

    # 6. Invalid mode raises clean ValueError
    with pytest.raises(ValueError, match="vision_mode"):
        VisionaryEscapeSolver(vision_mode="invalid_mode")



