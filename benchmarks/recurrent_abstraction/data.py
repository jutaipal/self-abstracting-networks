"""Discriminating Track 1 synthetic benchmark for recurrent self-abstraction and prior addition.

Generates multi-context (C=6) regulatory-like response data from d=48 Gaussian inputs with:
  - 4 common strong anchors (creating ~30-60:1 amplitude masking, ~1000:1 variance masking),
  - 6 imperfect-prior active mechanisms (some with sparse tissue-specific private exceptions),
  - 4 missing rare strong mechanisms (active on ~3-4% of examples, absent from prior bank),
  - 6 subtle moderate mechanisms (2 imperfect priors + 4 missing),
  - 16 decoy priors (8 correlated at cosine ~0.65 with active features, 8 independent; zero true effect).

Supports paired scenarios on identical seeds:
  - main_hybrid: imperfect + decoy priors supplied alongside plastic discovery slots,
  - mid_prior_add: half of priors supplied initially, second half injected mid-training,
  - pure_denovo: zero priors supplied (all slots plastic),
  - whole_label_perm: intact multi-context training labels permuted (null safety test),
  - outlier_spike: genuine main_hybrid plus 2% extreme (+/-25) spikes in replica half D1 only.

All evaluation uses independent test rows and exact paired counterfactual feature interventions.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


BETA_ACT = 6.0


def softplus_act(u: np.ndarray, beta: float = BETA_ACT) -> np.ndarray:
    """Numerically stable smooth ReLU: log(1 + exp(beta * u)) / beta."""
    bu = beta * u
    return np.where(bu > 30.0, u, np.log1p(np.exp(np.clip(bu, -40.0, 30.0))) / beta)


def softplus_grad(u: np.ndarray, beta: float = BETA_ACT) -> np.ndarray:
    """Derivative of softplus_act with respect to u: sigmoid(beta * u)."""
    bu = np.clip(beta * u, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-bu))


def normalize_cols(W: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(W, axis=0, keepdims=True)
    return W / np.maximum(norms, eps)


@dataclass
class Track1Problem:
    seed: int
    scenario: str
    d: int
    n_contexts: int
    # Ground truth active mechanisms (K_true = 20)
    W_true: np.ndarray         # (d, 20) unit columns
    theta_true: np.ndarray     # (20,)
    B_true: np.ndarray         # (20, C)
    B_true_shared: np.ndarray  # (20, C) rank-2 component
    B_true_priv: np.ndarray    # (20, C) sparse private exceptions
    group_names: list[str]     # per true feature: anchor / imp_prior / rare_missing / mod_prior / mod_missing
    has_private: np.ndarray    # (20,) bool mask for true private exceptions
    # Decoy bank for intervention specificity evaluation (K_decoy = 16)
    W_decoy: np.ndarray        # (d, 16) unit columns (8 correlated, 8 independent)
    theta_decoy: np.ndarray    # (16,)
    # Prior bank supplied to the learner (possibly empty or split for mid_prior_add)
    W_prior_init: np.ndarray   # (d, P0)
    theta_prior_init: np.ndarray
    prior_init_is_decoy: np.ndarray  # (P0,) bool
    W_prior_late: np.ndarray   # (d, P_late) injected mid-training in mid_prior_add
    theta_prior_late: np.ndarray
    prior_late_is_decoy: np.ndarray
    n_plastic: int
    # Data splits (all strictly disjoint)
    X_train: np.ndarray        # (n_train, d)
    Y_train: np.ndarray        # (n_train, C)
    X_val: np.ndarray          # (n_val, d)
    Y_val: np.ndarray          # (n_val, C)
    X_test: np.ndarray         # (n_test, d)
    Y_test_clean: np.ndarray   # (n_test, C)
    Y_test_noisy: np.ndarray   # (n_test, C)
    # Paired counterfactual intervention probes for each true (20) & decoy (16) mechanism
    X_probe_pre: np.ndarray    # (N_p, n_probe, d) background with target component zeroed
    X_probe_post: np.ndarray   # (N_p, n_probe, d) same background with target set to theta + 1.0
    true_probe_delta: np.ndarray  # (N_p, C) exact mean clean effect of intervention
    noise_sd: float
    prior_family_ids: np.ndarray | None = None  # (P0,) family group IDs (-1 for ungrouped)
    n_true: int = 20


def _orthonormal_directions(rng: np.random.Generator, d: int, k: int) -> np.ndarray:
    A = rng.normal(size=(d, k))
    Q, _ = np.linalg.qr(A)
    return Q[:, :k]


def _perturb_direction(rng: np.random.Generator, w: np.ndarray, target_cos: float) -> np.ndarray:
    """Create unit vector with exact cosine target_cos to unit vector w."""
    noise = rng.normal(size=w.shape)
    noise = noise - (noise @ w) * w
    noise = noise / np.maximum(np.linalg.norm(noise), 1e-12)
    sin_val = np.sqrt(max(0.0, 1.0 - target_cos * target_cos))
    v = target_cos * w + sin_val * noise
    return v / np.linalg.norm(v)


def generate_problem(
    seed: int,
    scenario: str = "main_hybrid",
    n_train: int = 2048,
    n_val: int = 512,
    n_test: int = 2048,
    n_probe: int = 128,
    d: int = 48,
    n_contexts: int = 6,
    noise_sd: float = 0.5,
) -> Track1Problem:
    """Generate a reproducible paired Track 1 problem instance."""
    if scenario in ("family_hasse", "family_hasse_perm"):
        return _generate_family_hasse(
            seed=seed,
            scenario=scenario,
            n_train=n_train,
            n_val=n_val,
            n_test=n_test,
            n_probe=n_probe,
            d=d,
            n_contexts=n_contexts,
            noise_sd=noise_sd,
        )
    rng = np.random.default_rng(seed)

    # 20 orthogonal true directions + 8 independent decoy directions inside R^48
    Q_base = _orthonormal_directions(rng, d, 28)
    W_true = Q_base[:, :20]
    W_indep_decoy = Q_base[:, 20:28]

    # Groups among the 20 true mechanisms:
    # 0..3:   4 common strong anchors (supplied imperfect prior)
    # 4..9:   6 imperfect-prior active mechanisms (3 carry sparse tissue-specific private exceptions)
    # 10..13: 4 missing rare strong mechanisms (absent from priors; fire ~3.5-4.5%, strong effect)
    # 14..15: 2 moderate prior mechanisms
    # 16..19: 4 missing moderate mechanisms
    group_names = (
        ["anchor"] * 4
        + ["imp_prior"] * 6
        + ["rare_missing"] * 4
        + ["mod_prior"] * 2
        + ["mod_missing"] * 4
    )

    theta_true = np.array(
        [0.65, 0.70, 0.75, 0.80]                # anchors (~21-26% active)
        + [1.10, 1.15, 1.15, 1.20, 1.20, 1.25]  # imp_prior (~10-14% active)
        + [1.75, 1.75, 1.80, 1.85]              # rare_missing (~3.2-4.0% active)
        + [1.05, 1.10]                          # mod_prior (~14% active)
        + [1.05, 1.10, 1.15, 1.20],             # mod_missing (~12-15% active)
        dtype=np.float64,
    )

    # Shared rank-2 regulatory programs across C=6 contexts
    V_shared = _orthonormal_directions(rng, n_contexts, 2)  # (C, 2)
    U_raw = rng.normal(size=(20, 2))
    U_raw = U_raw / np.maximum(np.linalg.norm(U_raw, axis=1, keepdims=True), 1e-12)

    amplitudes = np.array(
        [24.0, 16.0, 10.0, 7.0]             # anchors (large masking)
        + [3.6, 3.2, 2.8, 2.5, 2.2, 2.0]    # imperfect priors
        + [6.5, 6.0, 5.5, 5.0]              # missing rare strong (large conditional effect!)
        + [2.0, 1.8]                        # moderate priors
        + [2.4, 2.1, 1.9, 1.7],             # missing moderate
        dtype=np.float64,
    )
    B_shared = (U_raw * amplitudes[:, None]) @ V_shared.T

    # Sparse tissue-specific private exceptions orthogonal to V_shared
    P_perp = np.eye(n_contexts) - V_shared @ V_shared.T
    B_priv = np.zeros((20, n_contexts), dtype=np.float64)
    has_private = np.zeros(20, dtype=bool)
    # Put clear private exceptions on 3 imp_prior features and 1 rare_missing feature
    for idx, amp in [(4, 3.0), (6, 2.8), (8, 2.6), (10, 4.5)]:
        e_ctx = np.zeros(n_contexts)
        ctx = int(rng.integers(0, n_contexts))
        sign = float(rng.choice([-1.0, 1.0]))
        e_ctx[ctx] = sign
        v_p = P_perp @ e_ctx
        v_p = v_p / np.maximum(np.linalg.norm(v_p), 1e-12)
        B_priv[idx] = amp * v_p
        has_private[idx] = True

    B_true = B_shared + B_priv

    # Construct 16 decoys: 8 correlated (cos=0.65) with active mechanisms, 8 independent
    corr_targets = [0, 1, 2, 3, 4, 5, 10, 11]
    W_corr_decoy = np.column_stack([
        _perturb_direction(rng, W_true[:, j], 0.65) for j in corr_targets
    ])
    W_decoy = np.hstack([W_corr_decoy, W_indep_decoy])  # (d, 16)
    theta_decoy = np.array(
        [0.8, 0.8, 0.9, 0.9, 1.1, 1.2, 1.5, 1.5] + [1.1] * 8,
        dtype=np.float64,
    )

    # Build imperfect prior versions of indices 0..9 and 14..15 (12 active priors) + 16 decoy priors = 28 priors
    active_prior_indices = list(range(0, 10)) + [14, 15]
    W_act_prior = np.column_stack([
        _perturb_direction(rng, W_true[:, j], float(rng.uniform(0.68, 0.78)))
        for j in active_prior_indices
    ])
    theta_act_prior = np.clip(
        theta_true[active_prior_indices] + rng.normal(0.0, 0.20, size=len(active_prior_indices)),
        0.3,
        2.0,
    )

    # Full prior pool: 12 imperfect active + 16 decoys = 28 priors
    W_prior_all = np.hstack([W_act_prior, W_decoy])
    theta_prior_all = np.concatenate([theta_act_prior, theta_decoy])
    prior_all_is_decoy = np.array([False] * 12 + [True] * 16, dtype=bool)

    if scenario in ("main_hybrid", "whole_label_perm", "outlier_spike"):
        W_prior_init = W_prior_all
        theta_prior_init = theta_prior_all
        prior_init_is_decoy = prior_all_is_decoy
        W_prior_late = np.zeros((d, 0), dtype=np.float64)
        theta_prior_late = np.zeros((0,), dtype=np.float64)
        prior_late_is_decoy = np.zeros((0,), dtype=bool)
        n_plastic = 12
    elif scenario == "mid_prior_add":
        # Start with half of each group; inject the other half mid-training
        early_idx = [0, 1, 4, 5, 6, 10] + list(range(12, 20))   # 6 active + 8 decoys
        late_idx = [2, 3, 7, 8, 9, 11] + list(range(20, 28))    # 6 active + 8 decoys
        W_prior_init = W_prior_all[:, early_idx]
        theta_prior_init = theta_prior_all[early_idx]
        prior_init_is_decoy = prior_all_is_decoy[early_idx]
        W_prior_late = W_prior_all[:, late_idx]
        theta_prior_late = theta_prior_all[late_idx]
        prior_late_is_decoy = prior_all_is_decoy[late_idx]
        n_plastic = 12
    elif scenario == "pure_denovo":
        W_prior_init = np.zeros((d, 0), dtype=np.float64)
        theta_prior_init = np.zeros((0,), dtype=np.float64)
        prior_init_is_decoy = np.zeros((0,), dtype=bool)
        W_prior_late = np.zeros((d, 0), dtype=np.float64)
        theta_prior_late = np.zeros((0,), dtype=np.float64)
        prior_late_is_decoy = np.zeros((0,), dtype=bool)
        n_plastic = 32
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    def eval_truth(X: np.ndarray) -> np.ndarray:
        Z = softplus_act(X @ W_true - theta_true[None, :])
        return Z @ B_true

    X_train = rng.normal(size=(n_train, d))
    Y_train_clean = eval_truth(X_train)
    Y_train = Y_train_clean + rng.normal(0.0, noise_sd, size=(n_train, n_contexts))

    X_val = rng.normal(size=(n_val, d))
    Y_val = eval_truth(X_val) + rng.normal(0.0, noise_sd, size=(n_val, n_contexts))

    X_test = rng.normal(size=(n_test, d))
    Y_test_clean = eval_truth(X_test)
    Y_test_noisy = Y_test_clean + rng.normal(0.0, noise_sd, size=(n_test, n_contexts))

    if scenario == "whole_label_perm":
        perm_tr = rng.permutation(n_train)
        Y_train = Y_train[perm_tr]
        perm_va = rng.permutation(n_val)
        Y_val = Y_val[perm_va]
    elif scenario == "outlier_spike":
        # Corrupt 2% of replica-1 rows ONLY with extreme +/-25 spikes (tests single-replica spike resistance)
        half = n_train // 2
        n_spikes = max(1, int(0.02 * half))
        spike_rows = rng.choice(half, size=n_spikes, replace=False)
        spike_vals = rng.choice([-25.0, 25.0], size=(n_spikes, n_contexts))
        Y_train[spike_rows] = Y_train[spike_rows] + spike_vals

    # Exact paired counterfactual intervention probes for all 20 true + 16 decoy directions
    # For probe direction w with threshold th:
    #   pre:  subtract (x . w) w  (component along w is 0, below firing threshold)
    #   post: set component along w to th + 1.0 (clean +1.0 activation above threshold)
    # Because true directions are mutually orthogonal, intervening on true j leaves all other true i untouched!
    W_all_probes = np.hstack([W_true, W_decoy])
    th_all_probes = np.concatenate([theta_true, theta_decoy])
    n_total_probes = W_all_probes.shape[1]
    X_bg = rng.normal(size=(n_probe, d))

    X_probe_pre = np.empty((n_total_probes, n_probe, d), dtype=np.float64)
    X_probe_post = np.empty((n_total_probes, n_probe, d), dtype=np.float64)
    true_probe_delta = np.empty((n_total_probes, n_contexts), dtype=np.float64)

    for m in range(n_total_probes):
        w = W_all_probes[:, m]
        th = th_all_probes[m]
        proj = X_bg @ w
        x_zero = X_bg - np.outer(proj, w)
        # For correlated decoys, project out ONLY the decoy's orthogonal component or test exact
        # directional intervention? Wait: intervening along a correlated decoy w_dec = 0.65 w_true + 0.76 w_perp
        # ALSO moves x along w_true! To measure pure decoy false response (zero true change),
        # evaluate decoy intervention along the component of w_dec ORTHOGONAL to W_true!
        if m >= 20:
            w_orth = w - W_true @ (W_true.T @ w)
            w_orth = w_orth / np.maximum(np.linalg.norm(w_orth), 1e-12)
            proj_o = X_bg @ w_orth
            x_pre = X_bg - np.outer(proj_o, w_orth)
            x_post = x_pre + np.outer(np.full(n_probe, th + 1.0), w_orth)
        else:
            x_pre = x_zero
            x_post = x_zero + np.outer(np.full(n_probe, th + 1.0), w)
        X_probe_pre[m] = x_pre
        X_probe_post[m] = x_post
        true_probe_delta[m] = (eval_truth(x_post) - eval_truth(x_pre)).mean(axis=0)

    return Track1Problem(
        seed=seed,
        scenario=scenario,
        d=d,
        n_contexts=n_contexts,
        W_true=W_true,
        theta_true=theta_true,
        B_true=B_true,
        B_true_shared=B_shared,
        B_true_priv=B_priv,
        group_names=group_names,
        has_private=has_private,
        W_decoy=W_decoy,
        theta_decoy=theta_decoy,
        W_prior_init=W_prior_init,
        theta_prior_init=theta_prior_init,
        prior_init_is_decoy=prior_init_is_decoy,
        W_prior_late=W_prior_late,
        theta_prior_late=theta_prior_late,
        prior_late_is_decoy=prior_late_is_decoy,
        n_plastic=n_plastic,
        X_train=X_train,
        Y_train=Y_train,
        X_val=X_val,
        Y_val=Y_val,
        X_test=X_test,
        Y_test_clean=Y_test_clean,
        Y_test_noisy=Y_test_noisy,
        X_probe_pre=X_probe_pre,
        X_probe_post=X_probe_post,
        true_probe_delta=true_probe_delta,
        noise_sd=noise_sd,
    )


def _generate_family_hasse(
    seed: int,
    scenario: str,
    n_train: int = 768,
    n_val: int = 512,
    n_test: int = 2048,
    n_probe: int = 128,
    d: int = 48,
    n_contexts: int = 6,
    noise_sd: float = 0.5,
) -> Track1Problem:
    """Rare TF-family containment benchmark: general family rules + sparse exceptions + decoy families.

    20 true orthogonal mechanisms:
      - 0..3:   4 common strong anchors (amplitudes 18, 13, 9, 6; imperfect priors)
      - 4..19:  4 rare motif families x 4 variants each (theta ~ 1.88, active ~3% of rows).
                In each family, all 4 variants share a general rule (amp 2.4); variant 0 in each
                family ALSO carries a strong particular exception (ick, amp 5.2, orthogonal/opposing).
    16 decoy mechanisms:
      - 4 all-decoy rare families x 4 variants each (zero true effect, grouped with family IDs 4..7
        so the learner cannot tell active vs decoy families from family labels alone).
    Group mapping for uniform metrics:
      - anchor (4): strong anchors
      - imp_prior (12): the 12 pure-general rare family variants (test of Hasse pooling!)
      - rare_missing (4): the 4 particular-exception (ick) variants (test of child release!)
    """
    rng = np.random.default_rng(seed)
    Q_all = _orthonormal_directions(rng, d, 36)
    W_true = Q_all[:, :20]
    W_decoy = Q_all[:, 20:36]

    theta_true = np.array(
        [0.70, 0.75, 0.80, 0.85] + [1.88] * 16,
        dtype=np.float64,
    )
    theta_decoy = np.full(16, 1.88, dtype=np.float64)

    V_shared = _orthonormal_directions(rng, n_contexts, 2)
    P_perp = np.eye(n_contexts) - V_shared @ V_shared.T

    B_shared = np.zeros((20, n_contexts), dtype=np.float64)
    B_priv = np.zeros((20, n_contexts), dtype=np.float64)
    has_private = np.zeros(20, dtype=bool)
    group_names: list[str] = ["anchor"] * 4

    # 4 strong anchors in rank-2 shared subspace
    for j, amp in enumerate([18.0, 13.0, 9.0, 6.0]):
        u = rng.normal(size=2)
        u = u / np.maximum(np.linalg.norm(u), 1e-12)
        B_shared[j] = amp * (u @ V_shared.T)

    # 4 active rare families (indices 4..19)
    for fam in range(4):
        u_gen = rng.normal(size=2)
        u_gen = u_gen / np.maximum(np.linalg.norm(u_gen), 1e-12)
        b_gen = 2.4 * (u_gen @ V_shared.T)
        for mem in range(4):
            idx = 4 + 4 * fam + mem
            B_shared[idx] = b_gen.copy()
            if mem == 0:
                # Particular exception (ick): strong private tissue exception + partial sign flip!
                e_ctx = np.zeros(n_contexts)
                e_ctx[int(rng.integers(0, n_contexts))] = float(rng.choice([-1.0, 1.0]))
                v_p = P_perp @ e_ctx
                v_p = v_p / np.maximum(np.linalg.norm(v_p), 1e-12)
                B_priv[idx] = 5.2 * v_p
                has_private[idx] = True
                group_names.append("rare_missing")  # tracks exception recovery
            else:
                group_names.append("imp_prior")     # tracks rare family-general recovery

    B_true = B_shared + B_priv

    # Supply slightly imperfect priors (cos ~ 0.80-0.88) for all 20 true + 16 decoy variants
    # along with family IDs: anchors=-1, active families=0..3, decoy families=4..7
    W_prior_true = np.column_stack([
        _perturb_direction(rng, W_true[:, j], float(rng.uniform(0.80, 0.88)))
        for j in range(20)
    ])
    th_prior_true = np.clip(theta_true + rng.normal(0.0, 0.12, size=20), 0.3, 2.3)

    W_prior_init = np.hstack([W_prior_true, W_decoy])
    theta_prior_init = np.concatenate([th_prior_true, theta_decoy])
    prior_init_is_decoy = np.array([False] * 20 + [True] * 16, dtype=bool)
    prior_family_ids = np.array(
        [-1] * 4
        + [f for f in range(4) for _ in range(4)]
        + [f for f in range(4, 8) for _ in range(4)],
        dtype=np.int64,
    )

    def eval_truth(X: np.ndarray) -> np.ndarray:
        Z = softplus_act(X @ W_true - theta_true[None, :])
        return Z @ B_true

    X_train = rng.normal(size=(n_train, d))
    Y_train = eval_truth(X_train) + rng.normal(0.0, noise_sd, size=(n_train, n_contexts))
    X_val = rng.normal(size=(n_val, d))
    Y_val = eval_truth(X_val) + rng.normal(0.0, noise_sd, size=(n_val, n_contexts))
    X_test = rng.normal(size=(n_test, d))
    Y_test_clean = eval_truth(X_test)
    Y_test_noisy = Y_test_clean + rng.normal(0.0, noise_sd, size=(n_test, n_contexts))

    if scenario == "family_hasse_perm":
        Y_train = Y_train[rng.permutation(n_train)]
        Y_val = Y_val[rng.permutation(n_val)]

    W_all_probes = np.hstack([W_true, W_decoy])
    th_all_probes = np.concatenate([theta_true, theta_decoy])
    X_bg = rng.normal(size=(n_probe, d))
    X_probe_pre = np.empty((36, n_probe, d), dtype=np.float64)
    X_probe_post = np.empty((36, n_probe, d), dtype=np.float64)
    true_probe_delta = np.empty((36, n_contexts), dtype=np.float64)
    for m in range(36):
        w = W_all_probes[:, m]
        th = th_all_probes[m]
        proj = X_bg @ w
        x_pre = X_bg - np.outer(proj, w)
        x_post = x_pre + np.outer(np.full(n_probe, th + 1.0), w)
        X_probe_pre[m] = x_pre
        X_probe_post[m] = x_post
        true_probe_delta[m] = (eval_truth(x_post) - eval_truth(x_pre)).mean(axis=0)

    return Track1Problem(
        seed=seed,
        scenario=scenario,
        d=d,
        n_contexts=n_contexts,
        W_true=W_true,
        theta_true=theta_true,
        B_true=B_true,
        B_true_shared=B_shared,
        B_true_priv=B_priv,
        group_names=group_names,
        has_private=has_private,
        W_decoy=W_decoy,
        theta_decoy=theta_decoy,
        W_prior_init=W_prior_init,
        theta_prior_init=theta_prior_init,
        prior_init_is_decoy=prior_init_is_decoy,
        W_prior_late=np.zeros((d, 0), dtype=np.float64),
        theta_prior_late=np.zeros((0,), dtype=np.float64),
        prior_late_is_decoy=np.zeros((0,), dtype=bool),
        n_plastic=4,
        X_train=X_train,
        Y_train=Y_train,
        X_val=X_val,
        Y_val=Y_val,
        X_test=X_test,
        Y_test_clean=Y_test_clean,
        Y_test_noisy=Y_test_noisy,
        X_probe_pre=X_probe_pre,
        X_probe_post=X_probe_post,
        true_probe_delta=true_probe_delta,
        noise_sd=noise_sd,
        prior_family_ids=prior_family_ids,
        n_true=20,
    )
