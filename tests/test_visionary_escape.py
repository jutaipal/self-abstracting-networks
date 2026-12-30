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

from san.core import ResidualPacket, capabilities_of
from san.visionary import (
    PriorEffortField,
    VisionaryDestructor,
    VisionaryDirectionProposer,
    VisionaryEscapeSolver,
    bessel_ratio_vmf,
    optimal_vmf_kappa,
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
    D = 10
    z_star, u_true, score_fn, refine_fn = _make_blocked_distant_basin_env(
        D=D, true_dims=(4, 5), target_dist=4.2, basin_radius=1.8, block_radius=2.2,
    )
    z0 = np.zeros(D, dtype=np.float64)
    rng_p = np.random.default_rng(501)
    Z_prior = rng_p.standard_normal((200, D)) * 0.8
    # Spiked highway on 0..3 so road_weights naturally favor unmasked axes 4..9 (C(6,2)=15 pairs)
    hwy = rng_p.standard_normal(200) * 3.0
    for j in range(4):
        Z_prior[:, j] = hwy + 0.1 * rng_p.standard_normal(200)
    pf = PriorEffortField().fit(Z_prior)

    # Deliberately misleading cue pointing opposite to u_true on wrong dims!
    u_bad = np.zeros(D, dtype=np.float64)
    u_bad[4] = -0.6
    u_bad[5] = -0.8
    u_bad[8] = 1.0
    u_bad /= np.linalg.norm(u_bad)

    escaped_any = False
    for seed in range(8):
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
            escaped_any = True
            assert rep.best_jump is not None
            break
    assert escaped_any, "Minimax Warp-11 failed to escape under a misleading directional cue"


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
