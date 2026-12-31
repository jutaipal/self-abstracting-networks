"""Locked Synthetic Terrain for Functional Hypersphere Subtraction Falsification.

Strictly decoupled from all solvers (`san.fhs`). Defines 9 controlled regimes with known
ground truth, strict train/confirm/probe/ID-test/OOD-test splits, rare-stratum masks,
and exact active-variable / interaction ground-truth sets for mechanism-recovery scoring.

Regimes:
  1. `S1_PureNoise`             — Pure noise null control (0 true mechanisms).
  2. `S2a_Confounder_SameEnv`   — Reproducible spurious confounder shared across all splits
                                  (tests the fundamental theoretical wall of same-env FHS!).
  3. `S2b_Confounder_CrossEnv`  — Same causal truth, replicas span shifted environments
                                  (tests Cross-Environment FHS confounder subtraction!).
  4. `S3_RareMasked`            — Dominant smooth mechanisms (90% var) + 4.5% rare localized
                                  conjunction masked in d=20.
  5. `S4_XOR_Complementary`     — Pure 2-XOR + 3-XOR interactions (zero 1D marginal effects!).
  6. `S5_CrossArchitecture`     — Nonlinear composite function trained across 4 heterogeneous
                                  architectures (ReLU MLP, GELU ResNet, SiLU Bottleneck, Tanh).
  7. `S6_NestedIntrinsicDim`    — Rotated nested 1D periodic + 2D radial shell + 3D triple
                                  interaction embedded in R^20 (14 orthogonal noise dims).
  8. `S7_CollinearCollective`   — Strongly correlated block (rho=0.96) where individual
                                  weights are irreproducible but collective sum is reproducible.
  9. `S8_DenseUnstructured`     — Honest boundary: dense high-intrinsic-dim smooth function
                                  with no compact exact symbolic formula.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np


@dataclass
class RegimeDataset:
    name: str
    d: int
    X_disc: np.ndarray
    y_disc: np.ndarray
    X_cf: np.ndarray
    y_cf: np.ndarray
    X_probe: np.ndarray
    X_test_id: np.ndarray
    y_test_id_true: np.ndarray
    y_test_id_obs: np.ndarray
    X_test_ood: np.ndarray
    y_test_ood_true: np.ndarray
    y_test_ood_obs: np.ndarray
    rare_mask_id: Optional[np.ndarray]
    rare_mask_ood: Optional[np.ndarray]
    true_active_vars: Set[int]
    noise_sigma: float
    cat_threshold: float
    replica_splits: List[np.ndarray]  # Disjoint index partitions of X_disc for R=4 replicas
    replica_envs: List[int]           # Environment label per replica (all 0 except S2b)
    heterogeneous_archs: bool = False
    description: str = ""
    extra: Dict[str, object] = field(default_factory=dict)


def _random_orthonormal(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(d, k))
    Q, _ = np.linalg.qr(A)
    return Q[:, :k]


def generate_regime(
    name: str,
    seed: int = 0,
    n_disc: int = 1200,
    n_cf: int = 250,
    n_probe: int = 450,
    n_test: int = 800,
    n_replicas: int = 4,
) -> RegimeDataset:
    """Generate a deterministic, zero-leakage dataset for the requested regime and seed."""
    rng = np.random.default_rng(1000 * seed + sum(ord(c) for c in name))

    def _split_indices(n: int, r: int) -> List[np.ndarray]:
        return [arr for arr in np.array_split(np.arange(n), r)]

    if name == "S1_PureNoise":
        d = 20
        sigma = 1.0
        X_disc = rng.normal(size=(n_disc, d))
        X_cf = rng.normal(size=(n_cf, d))
        X_probe = rng.normal(size=(n_probe, d))
        X_id = rng.normal(size=(n_test, d))
        X_ood = rng.normal(scale=1.5, size=(n_test, d))
        f_true = lambda X: np.zeros(len(X), dtype=np.float64)
        active = set()
        rare_fn = None
        cat_th = 2.0
        envs = [0] * n_replicas
        desc = "Pure Gaussian noise y ~ N(0,1) in R^20 (0 true mechanisms)."

    elif name == "S2a_Confounder_SameEnv":
        d = 16
        sigma = 0.35
        def _sample_env(n: int, conf_strength: float, scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
            X = rng.normal(scale=scale, size=(n, d))
            f = 1.5 * X[:, 0] - 1.2 * X[:, 1]
            # Spurious confounder x_2 tracks causal truth in training env, broken OOD
            if conf_strength != 0.0:
                X[:, 2] = conf_strength * f + 0.35 * rng.normal(size=n)
            return X, f

        X_disc, f_disc = _sample_env(n_disc, 0.85)
        X_cf, f_cf = _sample_env(n_cf, 0.85)
        X_probe, _ = _sample_env(n_probe, 0.85)
        X_id, f_id = _sample_env(n_test, 0.85)
        X_ood, f_ood = _sample_env(n_test, 0.0, scale=1.35)  # Confounder broken OOD!
        return RegimeDataset(
            name=name, d=d,
            X_disc=X_disc, y_disc=f_disc + rng.normal(scale=sigma, size=n_disc),
            X_cf=X_cf, y_cf=f_cf + rng.normal(scale=sigma, size=n_cf),
            X_probe=X_probe,
            X_test_id=X_id, y_test_id_true=f_id, y_test_id_obs=f_id + rng.normal(scale=sigma, size=n_test),
            X_test_ood=X_ood, y_test_ood_true=f_ood, y_test_ood_obs=f_ood + rng.normal(scale=sigma, size=n_test),
            rare_mask_id=None, rare_mask_ood=None,
            true_active_vars={0, 1}, noise_sigma=sigma, cat_threshold=1.5,
            replica_splits=_split_indices(n_disc, n_replicas),
            replica_envs=[0] * n_replicas,
            description="Spurious confounder x_2 correlated in ALL training replicas (same-env wall).",
        )

    elif name == "S2b_Confounder_CrossEnv":
        d = 16
        sigma = 0.35
        # Replicas 0,1 come from Env +1 (x_2 = +0.85 f + noise); Replicas 2,3 from Env -1 (x_2 = -0.85 f + noise)
        splits = _split_indices(n_disc, n_replicas)
        X_disc = rng.normal(size=(n_disc, d))
        f_disc = 1.5 * X_disc[:, 0] - 1.2 * X_disc[:, 1]
        envs = [0, 0, 1, 1][:n_replicas]
        for r_idx, s_idx in enumerate(splits):
            sgn = 1.0 if envs[r_idx] == 0 else -1.0
            X_disc[s_idx, 2] = sgn * 0.85 * f_disc[s_idx] + 0.35 * rng.normal(size=len(s_idx))

        # Balanced confirmation & probe pools spanning both environments (interventional/multi-env probe!)
        X_cf = rng.normal(size=(n_cf, d))
        f_cf = 1.5 * X_cf[:, 0] - 1.2 * X_cf[:, 1]
        half_cf = n_cf // 2
        X_cf[:half_cf, 2] = 0.85 * f_cf[:half_cf] + 0.35 * rng.normal(size=half_cf)
        X_cf[half_cf:, 2] = -0.85 * f_cf[half_cf:] + 0.35 * rng.normal(size=n_cf - half_cf)

        X_probe = rng.normal(size=(n_probe, d))  # Independent marginal probe breaks confounder
        X_id = rng.normal(size=(n_test, d))
        f_id = 1.5 * X_id[:, 0] - 1.2 * X_id[:, 1]
        X_id[: n_test // 2, 2] = 0.85 * f_id[: n_test // 2] + 0.35 * rng.normal(size=n_test // 2)
        X_id[n_test // 2 :, 2] = -0.85 * f_id[n_test // 2 :] + 0.35 * rng.normal(size=n_test - n_test // 2)

        X_ood = rng.normal(scale=1.35, size=(n_test, d))
        f_ood = 1.5 * X_ood[:, 0] - 1.2 * X_ood[:, 1]
        return RegimeDataset(
            name=name, d=d,
            X_disc=X_disc, y_disc=f_disc + rng.normal(scale=sigma, size=n_disc),
            X_cf=X_cf, y_cf=f_cf + rng.normal(scale=sigma, size=n_cf),
            X_probe=X_probe,
            X_test_id=X_id, y_test_id_true=f_id, y_test_id_obs=f_id + rng.normal(scale=sigma, size=n_test),
            X_test_ood=X_ood, y_test_ood_true=f_ood, y_test_ood_obs=f_ood + rng.normal(scale=sigma, size=n_test),
            rare_mask_id=None, rare_mask_ood=None,
            true_active_vars={0, 1}, noise_sigma=sigma, cat_threshold=1.5,
            replica_splits=splits,
            replica_envs=envs,
            description="Cross-environment replicas flip confounder x_2; FHS subtracts environment bias.",
        )

    elif name == "S3_RareMasked":
        d = 20
        sigma = 0.35
        X_disc = rng.normal(size=(n_disc, d))
        X_cf = rng.normal(size=(n_cf, d))
        X_probe = rng.normal(size=(n_probe, d))
        X_id = rng.normal(size=(n_test, d))
        X_ood = rng.normal(scale=1.35, size=(n_test, d))
        def f_true(X: np.ndarray) -> np.ndarray:
            dom = 2.0 * X[:, 0] - 1.7 * X[:, 1] + 0.9 * (X[:, 2] ** 2)
            rare = 4.2 * ((X[:, 4] > 0.95) & (X[:, 5] > 0.95)).astype(np.float64)
            return dom + rare
        rare_fn = lambda X: (X[:, 4] > 0.95) & (X[:, 5] > 0.95)
        active = {0, 1, 2, 4, 5}
        cat_th = 1.8
        envs = [0] * n_replicas
        desc = "Dominant smooth terms (~85% var) + rare localized conjunction I(x4>0.95 & x5>0.95) (~3% freq)."

    elif name == "S4_XOR_Complementary":
        d = 12
        sigma = 0.35
        X_disc = rng.normal(size=(n_disc, d))
        X_cf = rng.normal(size=(n_cf, d))
        X_probe = rng.normal(size=(n_probe, d))
        X_id = rng.normal(size=(n_test, d))
        X_ood = rng.normal(scale=1.35, size=(n_test, d))
        def f_true(X: np.ndarray) -> np.ndarray:
            return 2.0 * np.tanh(8.0 * X[:, 0] * X[:, 1]) + 1.3 * (X[:, 2] * X[:, 3] * X[:, 4])
        rare_fn = lambda X: np.abs(X[:, 2] * X[:, 3] * X[:, 4]) > 1.5
        active = {0, 1, 2, 3, 4}
        cat_th = 1.8
        envs = [0] * n_replicas
        desc = "Pure 2-XOR + 3-XOR complementary interactions in R^12 (strictly zero 1D marginal correlations)."

    elif name == "S5_CrossArchitecture":
        d = 18
        sigma = 0.35
        X_disc = rng.normal(size=(n_disc, d))
        X_cf = rng.normal(size=(n_cf, d))
        X_probe = rng.normal(size=(n_probe, d))
        X_id = rng.normal(size=(n_test, d))
        X_ood = rng.normal(scale=1.4, size=(n_test, d))
        def f_true(X: np.ndarray) -> np.ndarray:
            return 1.8 * X[:, 0] * X[:, 1] - 1.5 * np.sin(1.7 * X[:, 2]) + 1.3 * X[:, 3]
        rare_fn = None
        active = {0, 1, 2, 3}
        cat_th = 1.5
        envs = [0] * n_replicas
        desc = "4 completely heterogeneous neural architectures (ReLU MLP, GELU ResNet, SiLU Bottleneck, Tanh)."
        return RegimeDataset(
            name=name, d=d,
            X_disc=X_disc, y_disc=f_true(X_disc) + rng.normal(scale=sigma, size=n_disc),
            X_cf=X_cf, y_cf=f_true(X_cf) + rng.normal(scale=sigma, size=n_cf),
            X_probe=X_probe,
            X_test_id=X_id, y_test_id_true=f_true(X_id), y_test_id_obs=f_true(X_id) + rng.normal(scale=sigma, size=n_test),
            X_test_ood=X_ood, y_test_ood_true=f_true(X_ood), y_test_ood_obs=f_true(X_ood) + rng.normal(scale=sigma, size=n_test),
            rare_mask_id=None, rare_mask_ood=None,
            true_active_vars=active, noise_sigma=sigma, cat_threshold=cat_th,
            replica_splits=_split_indices(n_disc, n_replicas),
            replica_envs=envs,
            heterogeneous_archs=True,
            description=desc,
        )

    elif name == "S6_NestedIntrinsicDim":
        d = 20
        sigma = 0.30
        # Sparse-rotated orthonormal block on first 8 coordinates so both rotation & sparsity exist!
        Q_sub = _random_orthonormal(8, 6, rng)
        Q = np.zeros((d, 6), dtype=np.float64)
        Q[:8, :] = Q_sub

        X_disc = rng.normal(size=(n_disc, d))
        X_cf = rng.normal(size=(n_cf, d))
        X_probe = rng.normal(size=(n_probe, d))
        X_id = rng.normal(size=(n_test, d))
        X_ood = rng.normal(scale=1.35, size=(n_test, d))

        def f_true(X: np.ndarray) -> np.ndarray:
            Z = X @ Q  # (N, 6)
            m1d = 2.0 * np.sin(1.5 * Z[:, 0])
            m2d = 2.4 * np.exp(-0.5 * (Z[:, 1] ** 2 + Z[:, 2] ** 2))
            m3d = 1.2 * Z[:, 3] * Z[:, 4] * Z[:, 5]
            return m1d + m2d + m3d

        rare_fn = lambda X: (X @ Q[:, 1]) ** 2 + (X @ Q[:, 2]) ** 2 < 0.4
        active = set(range(8))
        cat_th = 1.8
        envs = [0] * n_replicas
        desc = "Rotated nested 1D periodic + 2D Gaussian radial + 3D triple interaction in R^20."
        return RegimeDataset(
            name=name, d=d,
            X_disc=X_disc, y_disc=f_true(X_disc) + rng.normal(scale=sigma, size=n_disc),
            X_cf=X_cf, y_cf=f_true(X_cf) + rng.normal(scale=sigma, size=n_cf),
            X_probe=X_probe,
            X_test_id=X_id, y_test_id_true=f_true(X_id), y_test_id_obs=f_true(X_id) + rng.normal(scale=sigma, size=n_test),
            X_test_ood=X_ood, y_test_ood_true=f_true(X_ood), y_test_ood_obs=f_true(X_ood) + rng.normal(scale=sigma, size=n_test),
            rare_mask_id=rare_fn(X_id), rare_mask_ood=rare_fn(X_ood),
            true_active_vars=active, noise_sigma=sigma, cat_threshold=cat_th,
            replica_splits=_split_indices(n_disc, n_replicas),
            replica_envs=envs,
            description=desc,
            extra={"Q_true": Q},
        )

    elif name == "S7_CollinearCollective":
        d = 20
        sigma = 0.35
        def _sample_corr(n: int, scale: float = 1.0) -> np.ndarray:
            X = rng.normal(scale=scale, size=(n, d))
            z_shared = rng.normal(scale=scale, size=n)
            # Block of 4 collinear variables (pairwise corr ~ 0.96)
            for j in range(4):
                X[:, j] = 0.98 * z_shared + 0.20 * rng.normal(scale=scale, size=n)
            return X

        X_disc = _sample_corr(n_disc)
        X_cf = _sample_corr(n_cf)
        X_probe = _sample_corr(n_probe)
        X_id = _sample_corr(n_test)
        X_ood = _sample_corr(n_test, scale=1.4)
        def f_true(X: np.ndarray) -> np.ndarray:
            return 0.65 * (X[:, 0] + X[:, 1] + X[:, 2] + X[:, 3]) + 1.1 * (X[:, 4] ** 2)
        rare_fn = None
        active = {0, 1, 2, 3, 4}
        cat_th = 1.5
        envs = [0] * n_replicas
        desc = "Collinear 4-var block (rho=0.96) with individually irreproducible splits + quadratic x4^2."

    elif name == "S8_DenseUnstructured":
        d = 16
        sigma = 0.30
        W_dense = rng.normal(scale=0.6, size=(14, d))
        a_dense = rng.normal(scale=0.7, size=14)
        X_disc = rng.normal(size=(n_disc, d))
        X_cf = rng.normal(size=(n_cf, d))
        X_probe = rng.normal(size=(n_probe, d))
        X_id = rng.normal(size=(n_test, d))
        X_ood = rng.normal(scale=1.35, size=(n_test, d))
        def f_true(X: np.ndarray) -> np.ndarray:
            return np.tanh(X @ W_dense.T) @ a_dense
        rare_fn = None
        active = set(range(d))
        cat_th = 1.5
        envs = [0] * n_replicas
        desc = "Honest boundary: dense 14-mode smooth non-symbolic teacher in R^16."

    else:
        raise ValueError(f"Unknown regime: {name!r}")

    y_disc = f_true(X_disc) + rng.normal(scale=sigma, size=n_disc)
    y_cf = f_true(X_cf) + rng.normal(scale=sigma, size=n_cf)
    y_id_true = f_true(X_id)
    y_ood_true = f_true(X_ood)
    return RegimeDataset(
        name=name, d=d,
        X_disc=X_disc, y_disc=y_disc,
        X_cf=X_cf, y_cf=y_cf,
        X_probe=X_probe,
        X_test_id=X_id, y_test_id_true=y_id_true, y_test_id_obs=y_id_true + rng.normal(scale=sigma, size=n_test),
        X_test_ood=X_ood, y_test_ood_true=y_ood_true, y_test_ood_obs=y_ood_true + rng.normal(scale=sigma, size=n_test),
        rare_mask_id=None if rare_fn is None else rare_fn(X_id),
        rare_mask_ood=None if rare_fn is None else rare_fn(X_ood),
        true_active_vars=active, noise_sigma=sigma, cat_threshold=cat_th,
        replica_splits=_split_indices(n_disc, n_replicas),
        replica_envs=envs,
        description=desc,
    )


ALL_REGIMES: Tuple[str, ...] = (
    "S1_PureNoise",
    "S2a_Confounder_SameEnv",
    "S2b_Confounder_CrossEnv",
    "S3_RareMasked",
    "S4_XOR_Complementary",
    "S5_CrossArchitecture",
    "S6_NestedIntrinsicDim",
    "S7_CollinearCollective",
    "S8_DenseUnstructured",
)
