"""
The Three Vectors of Creativity (`san.visionary.creativity_vectors`)
=====================================================================
Pure-NumPy geometric & topological decomposition of creativity grounded in our
splintered higher-genus manifold findings (`Ordinary`, `Associative`, `Visionary`):

  1. **Ordinary Creativity (`v_ordinary`)** — Tangent-bundle craft (`T_x M_c`) inside an
     existing shard/style (e.g., painting *like* Picasso, writing a virtuosic blues solo
     inside Gary Moore's shard). Preserves topology (`Δβ₀ = 0, Δβ₁ = 0, Δd = 0`).
  2. **Associative Creativity (`v_associative`)** — Oblique-angle bridge & constructive
     bulge across existing shards (`span{μ_i - μ_j}` + non-commuting commutator / nesting
     `A ⊃ B` — e.g., Erdős bridging combinatorics & probability, or *Ribbons × Dig Dug*).
     Changes handle/loop connectivity (`Δβ₁ = +1` or `Δβ₀ = -1`).
  3. **Visionary Creativity (`v_visionary`)** — Orthogonal normal-bundle escape strictly
     perpendicular to ALL existing style associations `(span{μ_1..μ_K})⊥`, filtered by a
     GIGO coherence gate (`TopologicalPeeler` / non-noise eigen-spectrum) so it spawns a
     coherent new continent/coordinate chart (Cubism, Calculus; `Δβ₀ = +1` or `Δd = +1`)
     rather than pure random static!

Zero SciPy / Torch / sklearn dependencies. Strictly respects GIGO on pure noise!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CreativityDecomposition:
    ordinary_share: float
    associative_share: float
    visionary_share: float
    noise_share: float
    total_norm: float
    dominant_mode: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ordinary_share": round(self.ordinary_share, 4),
            "associative_share": round(self.associative_share, 4),
            "visionary_share": round(self.visionary_share, 4),
            "noise_share": round(self.noise_share, 4),
            "total_norm": round(self.total_norm, 4),
            "dominant_mode": self.dominant_mode,
        }


@dataclass
class ThreeVectorsReport:
    n_samples: int
    n_features: int
    n_shards: int
    ordinary_subspace_dim: int
    associative_subspace_dim: int
    visionary_subspace_dim: int
    variance_in_ordinary: float
    variance_in_associative: float
    variance_in_visionary: float
    variance_in_noise_floor: float
    mean_oblique_angle_deg: float
    max_constructive_bulge: float
    gigo_is_pure_noise: bool
    oblique_pairs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "n_shards": self.n_shards,
            "ordinary_subspace_dim": self.ordinary_subspace_dim,
            "associative_subspace_dim": self.associative_subspace_dim,
            "visionary_subspace_dim": self.visionary_subspace_dim,
            "variance_in_ordinary": round(self.variance_in_ordinary, 4),
            "variance_in_associative": round(self.variance_in_associative, 4),
            "variance_in_visionary": round(self.variance_in_visionary, 4),
            "variance_in_noise_floor": round(self.variance_in_noise_floor, 4),
            "mean_oblique_angle_deg": round(self.mean_oblique_angle_deg, 2),
            "max_constructive_bulge": round(self.max_constructive_bulge, 3),
            "gigo_is_pure_noise": self.gigo_is_pure_noise,
        }


class ThreeCreativityVectors:
    """
    Learns and operates the exact Pythagorean 4-way decomposition of:
      - `Associative` (`V_assoc`): affine span of existing shard centroids (`μ_i - μ_j`)
      - `Ordinary` (`V_ord ⊂ V_assoc⊥`): within-shard craft tangents orthogonal to inter-shard bridges
      - `Visionary` (`V_vis ⊂ (V_assoc ⊕ V_ord)⊥`): coherent orthogonal normal complement above GIGO floor
      - `Noise` (`V_noise`): residual isotropic GIGO noise floor
    """

    def __init__(self, n_shards: int = 5, ordinary_rank: int = 3, gigo_alpha: float = 0.05, seed: int = 42):
        self.n_shards = int(n_shards)
        self.ordinary_rank = int(ordinary_rank)
        self.gigo_alpha = float(gigo_alpha)
        self.seed = int(seed)

        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.gigo_is_noise_: bool = False
        self.shard_ids_: List[Any] = []
        self.centroids_: Optional[np.ndarray] = None
        self.ordinary_bases_: Dict[Any, np.ndarray] = {}  # shard_id -> (r, D) orthonormal tangent rows in V_assoc⊥
        self.ordinary_global_basis_: Optional[np.ndarray] = None  # pooled within-shard tangent basis in V_assoc⊥
        self.assoc_basis_: Optional[np.ndarray] = None    # (r_a, D) orthonormal rows spanning centroids
        self.vis_basis_: Optional[np.ndarray] = None      # (r_v, D) orthonormal rows in coherent (V_assoc ⊕ V_ord)⊥
        self.report_: Optional[ThreeVectorsReport] = None

    @staticmethod
    def _simple_kmeans(X: np.ndarray, k: int, seed: int = 42, iters: int = 25) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n = len(X)
        k_use = min(max(2, k), n)
        # k-means++ deterministic-seeded initialization
        centers = [X[int(rng.integers(0, n))]]
        for _ in range(1, k_use):
            d2 = np.min([np.sum((X - c) ** 2, axis=1) for c in centers], axis=0)
            p = d2 / max(float(d2.sum()), 1e-12)
            centers.append(X[int(rng.choice(n, p=p))])
        C = np.array(centers)
        labels = np.zeros(n, dtype=int)
        for _ in range(iters):
            d2 = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
            new_l = np.argmin(d2, axis=1)
            if np.array_equal(new_l, labels):
                break
            labels = new_l
            for j in range(k_use):
                m = labels == j
                if np.any(m):
                    C[j] = X[m].mean(axis=0)
        return labels

    @staticmethod
    def _orthonormal_complement_basis(M: np.ndarray, exclude_basis: np.ndarray, max_rank: int) -> np.ndarray:
        if len(M) == 0 or max_rank <= 0:
            return np.zeros((0, M.shape[1] if M.ndim == 2 else 0))
        M_perp = M - (M @ exclude_basis.T) @ exclude_basis if len(exclude_basis) else M
        _, S, Vt = np.linalg.svd(M_perp, full_matrices=False)
        r = min(max_rank, int(np.sum(S > 1e-6 * max(float(S[0]) if len(S) else 1.0, 1e-9))))
        return Vt[:r] if r > 0 else np.zeros((0, M.shape[1]))

    def fit(self, X: np.ndarray, shard_labels: Optional[Sequence[Any]] = None) -> "ThreeCreativityVectors":
        from san.hasa.topology import HolmManifoldPeeler, _standardize

        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        Xs, mu, sd, _ = _standardize(X)
        self.mu_, self.sd_ = mu, sd

        # Strict GIGO guard: if unsupervised Holm TopologicalPeeler finds ZERO signal manifolds
        # and no shard_labels were supplied, refuse to hallucinate creative vectors out of noise!
        if shard_labels is None:
            hp = HolmManifoldPeeler(alpha=self.gigo_alpha, audit_each_topology=False, gate="holm").fit(Xs)
            if hp.report_ is not None and hp.report_.n_kept < 2:
                self.gigo_is_noise_ = True
                self.shard_ids_ = []
                self.centroids_ = np.zeros((0, d))
                self.ordinary_bases_ = {}
                self.ordinary_global_basis_ = np.zeros((0, d))
                self.assoc_basis_ = np.zeros((0, d))
                self.vis_basis_ = np.zeros((0, d))
                self.report_ = ThreeVectorsReport(
                    n_samples=n, n_features=d, n_shards=0,
                    ordinary_subspace_dim=0, associative_subspace_dim=0, visionary_subspace_dim=0,
                    variance_in_ordinary=0.0, variance_in_associative=0.0, variance_in_visionary=0.0,
                    variance_in_noise_floor=1.0,
                    mean_oblique_angle_deg=90.0, max_constructive_bulge=1.0, gigo_is_pure_noise=True,
                )
                return self
            labels = self._simple_kmeans(Xs, self.n_shards, seed=self.seed)
        else:
            labels = np.asarray(shard_labels)
        self.gigo_is_noise_ = False

        uniq = list(dict.fromkeys(labels.tolist()))
        self.shard_ids_ = uniq
        centroids = np.array([Xs[labels == cid].mean(axis=0) for cid in uniq], dtype=np.float64)
        self.centroids_ = centroids

        # 1. Associative Subspace = exact affine span of existing shard centroids (`μ_i - μ_mean`)
        C_cent = centroids - centroids.mean(axis=0, keepdims=True)
        _, S_a, Vt_a = np.linalg.svd(C_cent, full_matrices=False)
        r_a = int(np.sum(S_a > 1e-6 * max(float(S_a[0]) if len(S_a) else 1.0, 1e-9)))
        B_assoc = Vt_a[:r_a] if r_a > 0 else np.zeros((0, d))
        self.assoc_basis_ = B_assoc

        # 2. Ordinary Within-Shard Tangent Bases = within-shard craft directions strictly orthogonal to V_assoc!
        #    Pooled within-shard residuals define the shared craft tangent subspace `V_ord`, while each shard
        #    also keeps its own local `T_c M_c ∩ V_assoc⊥` basis.
        within_blocks = []
        self.ordinary_bases_ = {}
        for cid, c_vec in zip(uniq, centroids):
            Xc = Xs[labels == cid] - c_vec[None, :]
            if len(Xc) >= 2:
                within_blocks.append(Xc)
                self.ordinary_bases_[cid] = self._orthonormal_complement_basis(Xc, B_assoc, self.ordinary_rank)
            else:
                self.ordinary_bases_[cid] = np.zeros((0, d))

        X_within = np.vstack(within_blocks) if within_blocks else np.zeros((0, d))
        r_ord_max = min(self.ordinary_rank, max(0, d - r_a - 1))
        B_ord_global = self._orthonormal_complement_basis(X_within, B_assoc, r_ord_max)
        self.ordinary_global_basis_ = B_ord_global
        r_o = len(B_ord_global)

        # 3. Visionary Subspace = coherent eigen-directions in `(V_assoc ⊕ V_ord)⊥`!
        #    Strictly perpendicular to BOTH existing inter-shard bridges AND ordinary within-shard craft,
        #    gated by Marchenko-Pastur coherence so it discovers new axes without grabbing pure noise!
        B_known = np.vstack([b for b in (B_assoc, B_ord_global) if len(b)]) if (r_a + r_o) > 0 else np.zeros((0, d))
        P_a = B_assoc.T @ B_assoc if r_a > 0 else np.zeros((d, d))
        P_o = B_ord_global.T @ B_ord_global if r_o > 0 else np.zeros((d, d))
        X_assoc = Xs @ P_a
        X_ord = Xs @ P_o
        X_rem = Xs - X_assoc - X_ord

        _, S_p, Vt_p = np.linalg.svd(X_rem, full_matrices=False)
        d_rem = max(0, d - r_a - r_o)
        evals_p = (S_p[:d_rem] ** 2) / max(n, 1) if d_rem > 0 else np.zeros(0)
        if d_rem > 0:
            # Project singular vectors strictly into complement of B_known for numerical exactness
            med_ev = float(np.median(evals_p)) if len(evals_p) else 1.0
            mp_edge = (1.0 + math.sqrt(d_rem / max(n, 1))) ** 2 * max(med_ev, 1e-6)
            r_v = int(np.sum(evals_p > 0.85 * mp_edge))
            if r_v == 0 and float(evals_p[0]) > 0.05:
                r_v = min(2, max(1, d_rem // 2))
            B_vis = self._orthonormal_complement_basis(Vt_p[:r_v], B_known, r_v) if r_v > 0 else np.zeros((0, d))
        else:
            B_vis = np.zeros((0, d))
        self.vis_basis_ = B_vis
        r_v = len(B_vis)

        P_v = B_vis.T @ B_vis if r_v > 0 else np.zeros((d, d))
        X_vis = X_rem @ P_v
        X_noise = X_rem - X_vis
        tot_var = max(float(np.sum(Xs * Xs)), 1e-12)

        # Measure oblique angles & constructive bulges between pairwise shard bridge vectors from shard 0
        angles: List[float] = []
        bulges: List[float] = []
        oblique_pairs: List[Dict[str, Any]] = []
        if len(centroids) >= 3:
            c0 = centroids[0]
            bvecs = []
            for idx_j in range(1, len(centroids)):
                v = centroids[idx_j] - c0
                nv = float(np.linalg.norm(v))
                if nv > 1e-8:
                    bvecs.append((uniq[idx_j], v / nv))
            for i in range(len(bvecs)):
                for j in range(i + 1, len(bvecs)):
                    cos_ij = float(np.clip(np.dot(bvecs[i][1], bvecs[j][1]), -1.0, 1.0))
                    ang = float(math.degrees(math.acos(cos_ij)))
                    bulge = float(np.linalg.norm(bvecs[i][1] + bvecs[j][1]) / math.sqrt(2.0))
                    angles.append(ang)
                    bulges.append(bulge)
                    oblique_pairs.append({"pair": [str(bvecs[i][0]), str(bvecs[j][0])], "angle_deg": round(ang, 1), "bulge_ratio": round(bulge, 3)})

        self.report_ = ThreeVectorsReport(
            n_samples=n,
            n_features=d,
            n_shards=len(uniq),
            ordinary_subspace_dim=r_o,
            associative_subspace_dim=r_a,
            visionary_subspace_dim=r_v,
            variance_in_ordinary=float(np.sum(X_ord * X_ord) / tot_var),
            variance_in_associative=float(np.sum(X_assoc * X_assoc) / tot_var),
            variance_in_visionary=float(np.sum(X_vis * X_vis) / tot_var),
            variance_in_noise_floor=float(np.sum(X_noise * X_noise) / tot_var),
            mean_oblique_angle_deg=float(np.mean(angles)) if angles else 90.0,
            max_constructive_bulge=float(np.max(bulges)) if bulges else 1.0,
            gigo_is_pure_noise=False,
            oblique_pairs=oblique_pairs,
        )
        return self

    def decompose_displacement(self, delta_x: np.ndarray, shard_id: Optional[Any] = None) -> CreativityDecomposition:
        """Exact orthogonal Pythagorean decomposition of `dx` into Associative, Ordinary, Visionary & Noise shares."""
        if self.mu_ is None or self.sd_ is None or self.assoc_basis_ is None or self.vis_basis_ is None:
            raise RuntimeError("Call fit(X) first")
        dx = np.asarray(delta_x, dtype=np.float64) / self.sd_
        tot2 = float(np.dot(dx, dx))
        if tot2 <= 1e-12 or self.gigo_is_noise_:
            return CreativityDecomposition(0.0, 0.0, 0.0, 1.0, math.sqrt(tot2), "noise_gigo")

        # 1. Associative component (inter-shard bridge subspace V_assoc)
        dx_assoc = (dx @ self.assoc_basis_.T) @ self.assoc_basis_ if len(self.assoc_basis_) else np.zeros_like(dx)
        rem1 = dx - dx_assoc

        # 2. Ordinary component (within-shard craft tangent V_ord ⊂ V_assoc⊥)
        B_ord = self.ordinary_global_basis_ if (self.ordinary_global_basis_ is not None and len(self.ordinary_global_basis_)) else (
            self.ordinary_bases_.get(shard_id, np.zeros((0, len(dx)))) if shard_id in self.ordinary_bases_ else np.zeros((0, len(dx)))
        )
        dx_ord = (rem1 @ B_ord.T) @ B_ord if len(B_ord) else np.zeros_like(dx)
        rem2 = rem1 - dx_ord

        # 3. Visionary component (coherent orthogonal normal V_vis ⊂ (V_assoc ⊕ V_ord)⊥)
        dx_vis = (rem2 @ self.vis_basis_.T) @ self.vis_basis_ if len(self.vis_basis_) else np.zeros_like(dx)
        dx_noise = rem2 - dx_vis

        s_ord = float(np.dot(dx_ord, dx_ord) / tot2)
        s_ass = float(np.dot(dx_assoc, dx_assoc) / tot2)
        s_vis = float(np.dot(dx_vis, dx_vis) / tot2)
        s_noi = max(0.0, 1.0 - s_ord - s_ass - s_vis)
        dom = max(
            [("ordinary", s_ord), ("associative", s_ass), ("visionary", s_vis), ("noise_gigo", s_noi)],
            key=lambda kv: kv[1],
        )[0]
        return CreativityDecomposition(s_ord, s_ass, s_vis, s_noi, math.sqrt(tot2), dom)

    def synthesize_step(
        self,
        x0: np.ndarray,
        ordinary_w: float = 0.0,
        associative_w: float = 0.0,
        visionary_w: float = 0.0,
        shard_a: Optional[Any] = None,
        shard_b: Optional[Any] = None,
        step_size: float = 1.0,
    ) -> np.ndarray:
        """Synthesizes a controlled move along the mutually orthogonal Three Vectors of Creativity (GIGO-safe)."""
        x0 = np.asarray(x0, dtype=np.float64)
        if self.gigo_is_noise_ or self.mu_ is None or self.sd_ is None or self.centroids_ is None:
            return x0.copy()
        d = len(x0)
        ca = shard_a if shard_a in self.shard_ids_ else self.shard_ids_[0]
        cb = shard_b if shard_b in self.shard_ids_ else self.shard_ids_[min(1, len(self.shard_ids_) - 1)]

        # 1. Ordinary tangent unit vector in V_ord (strictly orthogonal to V_assoc & V_vis)
        if self.ordinary_global_basis_ is not None and len(self.ordinary_global_basis_):
            B_loc = self.ordinary_bases_.get(ca, np.zeros((0, d)))
            if len(B_loc):
                # Prefer shard ca's local tangent projected onto the global ordinary craft subspace
                v_proj = (B_loc[0] @ self.ordinary_global_basis_.T) @ self.ordinary_global_basis_
                v_ord = v_proj / float(np.linalg.norm(v_proj)) if float(np.linalg.norm(v_proj)) > 1e-8 else self.ordinary_global_basis_[0]
            else:
                v_ord = self.ordinary_global_basis_[0]
        else:
            v_ord = np.zeros(d)

        # 2. Associative oblique bridge unit vector from shard_a -> shard_b (in V_assoc)
        ia, ib = self.shard_ids_.index(ca), self.shard_ids_.index(cb)
        diff_ab = self.centroids_[ib] - self.centroids_[ia]
        n_ab = float(np.linalg.norm(diff_ab))
        v_assoc = diff_ab / n_ab if n_ab > 1e-8 else (self.assoc_basis_[0] if len(self.assoc_basis_) else np.zeros(d))

        # 3. Visionary orthogonal normal unit vector (strictly in (V_assoc ⊕ V_ord)⊥!)
        v_vis = self.vis_basis_[0] if (self.vis_basis_ is not None and len(self.vis_basis_)) else np.zeros(d)

        delta_z = ordinary_w * v_ord + associative_w * v_assoc + visionary_w * v_vis
        nz = float(np.linalg.norm(delta_z))
        if nz <= 1e-12:
            return x0.copy()
        return x0 + (delta_z / nz) * float(step_size) * self.sd_
