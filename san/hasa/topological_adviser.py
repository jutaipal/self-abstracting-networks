"""Overfitting-Safe Topological Peeler & Neural Topology Integration for H-ASA (`san.hasa.topological_adviser`).

Wires `TopologicalPeeler` (BH-FDR / Holm manifold peeling) and `NeuralTopologyProbe`
(concentric-shell / radial nonlinear manifold discovery) into BOTH H-ASA layers without
breaking any existing behavior or introducing overfitting risk:

  1. `TopologicalPeelerAdviser` (implements `san.advisers.protocol.Adviser` for `SANSession`):
       - **Zero PyTorch**, 100% pure NumPy.
       - Fits `TopologicalPeeler` + `NeuralTopologyProbe` **strictly on `X_train` ONLY**
         (unsupervised — NEVER peeks at `y_train`, `X_val_screen`, or `X_val_confirm`!).
       - **Triple overfitting lock:**
           (a) *Unsupervised GIGO gate:* if BOTH peelers detect pure noise, aborts with 0 proposals.
           (b) *Sign-consistent `val_screen` check:* proposed symbolic features (`l2_norm`,
               `square`, `abs`, `pair_prod`, `linear`) must have matching correlation sign
               on `train` and `val_screen` AND `|corr_screen| >= min_screen_corr`.
           (c) *Untouched `val_confirm` Kraft MDL Surveyor:* `TopologicalPeelerAdviser` NEVER
               accepts features itself — `SANSession` validates every proposal on untouched
               `val_confirm` under anytime Law-2 Kraft MDL.

  2. `build_topological_peeler_pillar(...)` (returns `ExternalEKIPillar` for `HASAOrchestrator`):
       - Fits `TopologicalPeeler` + `NeuralTopologyProbe` strictly on `X_train`.
       - Extracts peeled coordinates + radial shell norms (`sqrt(sum x_i^2)` for detected
         coupled shards) and fits an L2 ridge regressor selecting `alpha` strictly on `val_screen`.
       - If BOTH peelers report pure noise (`GIGO`), abstains safely to a 1-parameter constant
         train-mean predictor (zero variance, zero noise overfitting).
       - Competes fairly against `Crystal_SAN_ASA` strictly on untouched `val_confirm` through
         `Tier0Gatekeeper`, guaranteeing zero regression even on isolated univariate causes!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.advisers.protocol import Advice, AdviceAction, AdviserCapabilities, Question

from .orchestrator import ExternalEKIPillar
from .topology import NeuralTopologyProbe, ReversibleTopologicalPeeler


def _is_heavy_tailed_feature(col: np.ndarray, *, kurt_thresh: float = 3.0, max_z_thresh: float = 5.0) -> bool:
    """Detect fat-tailed / crash-prone features strictly from `X_train` (zero `y` or val access!).

    Gaussian has excess kurtosis `0.0`, uniform/rings have `< 0.0`, whereas heavy-tailed
    financial volatility (`rvol_21d`), drawdowns, or power-law biological counts exhibit
    excess kurtosis `> 3.0` and/or extreme spikes `max(|z|) > 5.0` where unbounded `x^2`
    or `(x_i - x_j)^2` explodes OOS.
    """
    v = np.asarray(col, dtype=np.float64).ravel()
    if len(v) < 12:
        return False
    sd = float(np.std(v))
    if sd < 1e-12:
        return False
    z = (v - float(np.mean(v))) / sd
    excess_kurt = float(np.mean(z ** 4)) - 3.0
    max_z = float(np.max(np.abs(z)))
    return bool(excess_kurt > kurt_thresh or max_z > max_z_thresh)


@dataclass
class TopologicalAdviserAudit:
    round_idx: int
    n_peeled_features: int
    n_neural_features: int
    gigo_aborted: bool
    detected_pairs: List[Tuple[int, int]] = field(default_factory=list)
    n_proposed: int = 0
    heavy_tailed_indices: List[int] = field(default_factory=list)
    blocked_quadratic_proposals: int = 0
    wall_seconds: float = 0.0


class TopologicalPeelerAdviser:
    """Pure-NumPy, overfitting-safe `Adviser` wiring `TopologicalPeeler` + `NeuralTopologyProbe` into `SANSession`."""

    def __init__(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val_screen: np.ndarray,
        y_val_screen: np.ndarray,
        predict_fn: Any = None,
        feature_units: Optional[Sequence[Optional[str]]] = None,
        peeler_alpha: float = 0.05,
        peeler_gate: str = "bh_fdr",
        neural_r2_thresh: float = 0.10,
        min_screen_corr: float = 0.08,
        max_proposals_per_call: int = 8,
        allow_unbounded_quadratic: str = "auto",
        heavy_tail_kurt_thresh: float = 3.0,
        heavy_tail_max_z_thresh: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.name = "topological_peeler_adviser"
        self.kind = "algorithmic"
        self.capabilities = AdviserCapabilities(
            categories=("invent_representation", "propose_knowledge"),
            supports_ask_tell=False,
            is_asynchronous=False,
            uses_external_api=False,
            optional_dependency=None,
        )
        self.X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        self.y_train = np.asarray(y_train, dtype=np.float64).ravel()
        self.X_val_screen = np.atleast_2d(np.asarray(X_val_screen, dtype=np.float64))
        self.y_val_screen = np.asarray(y_val_screen, dtype=np.float64).ravel()
        self.predict_fn = predict_fn
        self.feature_units = None if feature_units is None else list(feature_units)
        self.peeler_alpha = float(peeler_alpha)
        self.peeler_gate = str(peeler_gate)
        self.neural_r2_thresh = float(neural_r2_thresh)
        self.min_screen_corr = float(min_screen_corr)
        self.max_proposals_per_call = int(max_proposals_per_call)
        if isinstance(allow_unbounded_quadratic, bool):
            self.allow_unbounded_quadratic = "always" if allow_unbounded_quadratic else "never"
        else:
            mode_q = str(allow_unbounded_quadratic).lower()
            if mode_q not in ("auto", "never", "always"):
                raise ValueError(f"allow_unbounded_quadratic must be 'auto', 'never', or 'always'; got {allow_unbounded_quadratic!r}")
            self.allow_unbounded_quadratic = mode_q
        self.heavy_tail_kurt_thresh = float(heavy_tail_kurt_thresh)
        self.heavy_tail_max_z_thresh = float(heavy_tail_max_z_thresh)
        self.seed = int(seed)

        self._session_ref: Any = None
        self._call_idx = 0
        self._fitted_topology = False
        self.peeler_: Optional[ReversibleTopologicalPeeler] = None
        self.neural_probe_: Optional[NeuralTopologyProbe] = None
        self.signal_indices_: List[int] = []
        self.manifold_pairs_: List[Tuple[int, int]] = []
        self.heavy_tailed_indices_: set[int] = set()
        self.gigo_is_noise_: bool = False
        self.audit_log: List[TopologicalAdviserAudit] = []

    def bind_session(self, session: Any) -> "TopologicalPeelerAdviser":
        """Bind to a `SANSession` so residuals come strictly from train & val_screen (never val_confirm!)."""
        self._session_ref = session
        self.X_train = session.X_train
        self.y_train = session.y_train
        self.X_val_screen = session.X_val[session._val_screen_idx]
        self.y_val_screen = session.y_val[session._val_screen_idx]
        self.feature_units = session.feature_units
        self._fitted_topology = False
        return self

    def _same_unit(self, i: int, j: int) -> bool:
        if self.feature_units is None:
            return True
        ui = self.feature_units[i] if i < len(self.feature_units) else None
        uj = self.feature_units[j] if j < len(self.feature_units) else None
        return (ui is None) or (uj is None) or (ui == uj)

    def _fit_unsupervised_topology_once(self) -> None:
        """Fit `TopologicalPeeler` + `NeuralTopologyProbe` strictly on `X_train` (ZERO `y` or val access!)."""
        if self._fitted_topology:
            return
        self._fitted_topology = True
        X = self.X_train
        d = X.shape[1]
        if d < 2 or len(X) < 16:
            self.gigo_is_noise_ = True
            self.signal_indices_ = []
            self.manifold_pairs_ = []
            return

        tp = ReversibleTopologicalPeeler(
            alpha=self.peeler_alpha,
            audit_each_topology=False,
            gate=self.peeler_gate,
        ).fit(X)
        np_probe = NeuralTopologyProbe(
            latent_dim=min(4, d),
            r2_thresh=self.neural_r2_thresh,
            seed=self.seed,
        ).fit(X)
        self.peeler_ = tp
        self.neural_probe_ = np_probe
        self.heavy_tailed_indices_ = {
            int(j)
            for j in range(d)
            if _is_heavy_tailed_feature(
                X[:, j],
                kurt_thresh=self.heavy_tail_kurt_thresh,
                max_z_thresh=self.heavy_tail_max_z_thresh,
            )
        }

        topo_idx = (
            set(int(i) for i in np.where(tp.mask_)[0])
            if (tp.mask_ is not None and tp.report_ is not None and tp.report_.n_kept >= 2)
            else set()
        )
        neural_idx = (
            set(int(i) for i in np.where(np_probe.mask_)[0])
            if (np_probe.mask_ is not None and np_probe.report_ is not None and not np_probe.report_.gigo_is_noise)
            else set()
        )
        union_idx = sorted(topo_idx | neural_idx)

        if len(union_idx) == 0:
            self.gigo_is_noise_ = True
            self.signal_indices_ = []
            self.manifold_pairs_ = []
            return

        self.gigo_is_noise_ = False
        self.signal_indices_ = union_idx

        # Collect coupled pairs strictly from peeled shards + neural-probe nonlinear coordinates
        pairs: List[Tuple[int, int]] = []
        seen_p = set()
        if tp.report_ is not None:
            for mf in tp.report_.manifolds:
                m_idx = sorted(int(c) for c in mf.dims)[:8]
                for a_i in range(len(m_idx)):
                    for b_i in range(a_i + 1, len(m_idx)):
                        p = (m_idx[a_i], m_idx[b_i])
                        if p not in seen_p:
                            seen_p.add(p)
                            pairs.append(p)
        n_list = sorted(neural_idx)[:8]
        for a_i in range(len(n_list)):
            for b_i in range(a_i + 1, len(n_list)):
                p = (n_list[a_i], n_list[b_i])
                if p not in seen_p:
                    seen_p.add(p)
                    pairs.append(p)
        self.manifold_pairs_ = pairs[:24]

    @staticmethod
    def _signed_corr(v: np.ndarray, r: np.ndarray) -> float:
        vs = float(np.std(v))
        rs = float(np.std(r))
        if vs < 1e-12 or rs < 1e-12 or not np.all(np.isfinite(v)):
            return 0.0
        return float(np.dot(v - np.mean(v), r - np.mean(r)) / (len(v) * vs * rs))

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: Any,
    ) -> Optional[Advice]:
        t0 = time.perf_counter()
        self._call_idx += 1
        round_idx = int(context.get("round_idx", self._call_idx))
        self._fit_unsupervised_topology_once()

        n_peel = int(np.sum(self.peeler_.mask_)) if (self.peeler_ is not None and self.peeler_.mask_ is not None) else 0
        n_neur = int(np.sum(self.neural_probe_.mask_)) if (self.neural_probe_ is not None and self.neural_probe_.mask_ is not None) else 0

        if self.gigo_is_noise_:
            aud = TopologicalAdviserAudit(
                round_idx=round_idx,
                n_peeled_features=0,
                n_neural_features=0,
                gigo_aborted=True,
                wall_seconds=round(time.perf_counter() - t0, 4),
            )
            self.audit_log.append(aud)
            return None

        if self._session_ref is not None:
            r_tr = self._session_ref._working_residual_train()
            p_sc = self._session_ref.predict(self.X_val_screen).mean
            r_sc = self.y_val_screen - p_sc
        elif callable(self.predict_fn):
            r_tr = self.y_train - np.asarray(self.predict_fn(self.X_train), dtype=np.float64).ravel()
            r_sc = self.y_val_screen - np.asarray(self.predict_fn(self.X_val_screen), dtype=np.float64).ravel()
        else:
            m0 = float(np.mean(self.y_train))
            r_tr = self.y_train - m0
            r_sc = self.y_val_screen - m0

        scored_specs: List[Tuple[float, Dict[str, Any], str]] = []
        blocked_quad_count = 0

        def _quad_allowed(*idxs: int) -> bool:
            if self.allow_unbounded_quadratic == "always":
                return True
            if self.allow_unbounded_quadratic == "never":
                return False
            # "auto": block unbounded quadratic (`square`, `sq_diff`) on any heavy-tailed feature!
            return not any(int(i) in self.heavy_tailed_indices_ for i in idxs)

        def _consider(v_tr: np.ndarray, v_sc: np.ndarray, spec_d: Dict[str, Any], desc: str) -> None:
            c_tr = self._signed_corr(v_tr, r_tr)
            c_sc = self._signed_corr(v_sc, r_sc)
            # Overfitting guard: require matching correlation sign on train AND val_screen!
            if (c_tr * c_sc) > 0.0 and abs(c_sc) >= self.min_screen_corr:
                scored_specs.append((min(abs(c_tr), abs(c_sc)), spec_d, desc))

        # 1. 1D symbolic terms on peeled / neural-probe manifold coordinates
        for ci in self.signal_indices_[:10]:
            xtr_i, xsc_i = self.X_train[:, ci], self.X_val_screen[:, ci]
            _consider(xtr_i, xsc_i, {"kind": "linear", "indices": [ci], "params": {}}, f"topo_linear({ci})")
            _consider(np.abs(xtr_i), np.abs(xsc_i), {"kind": "abs", "indices": [ci], "params": {}}, f"topo_abs({ci})")
            if _quad_allowed(ci):
                _consider(xtr_i ** 2, xsc_i ** 2, {"kind": "square", "indices": [ci], "params": {}}, f"topo_square({ci})")
            else:
                blocked_quad_count += 1
                # Safe sub-linear substitute for positive heavy-tailed features (e.g. `rvol_21d` -> `log_pos`)!
                if float(np.min(xtr_i)) >= -1e-12 and float(np.max(xtr_i)) > 1e-6:
                    fl = max(float(np.percentile(xtr_i[xtr_i > 0.0], 1)) * 0.1 if np.any(xtr_i > 0.0) else 1e-6, 1e-6)
                    _consider(
                        np.log(np.maximum(xtr_i, fl)),
                        np.log(np.maximum(xsc_i, fl)),
                        {"kind": "log_pos", "indices": [ci], "params": {"floor": fl}},
                        f"topo_log_pos({ci})",
                    )

        # 2. 2D manifold geometry terms (l2_norm for concentric shells/donuts, pair_prod, abs_diff / guarded sq_diff)
        for ci, cj in self.manifold_pairs_:
            xtr_i, xtr_j = self.X_train[:, ci], self.X_train[:, cj]
            xsc_i, xsc_j = self.X_val_screen[:, ci], self.X_val_screen[:, cj]
            # Block disguised `square(x)` via `pair_prod(x_i, x_j)` when BOTH features are heavy-tailed
            # AND highly collinear (e.g. `rvol_21d * hl_range ~ 1.2 * rvol^2`), while preserving genuine
            # cross-factor interactions like `ret_21d * ret_63d`!
            disguised_heavy_sq = (
                self.allow_unbounded_quadratic != "always"
                and (ci in self.heavy_tailed_indices_ and cj in self.heavy_tailed_indices_)
                and (self.allow_unbounded_quadratic == "never" or abs(self._signed_corr(xtr_i, xtr_j)) > 0.70)
            )
            if not disguised_heavy_sq:
                _consider(xtr_i * xtr_j, xsc_i * xsc_j, {"kind": "pair_prod", "indices": [ci, cj], "params": {}}, f"topo_pair_prod({ci},{cj})")
            else:
                blocked_quad_count += 1
            if self._same_unit(ci, cj):
                ch_pair = [
                    {"feature_id": f"linear_{ci}", "kind": "linear", "indices": [ci], "params": {}, "struct_bits": 4.0, "origin": "topo_peeler"},
                    {"feature_id": f"linear_{cj}", "kind": "linear", "indices": [cj], "params": {}, "struct_bits": 4.0, "origin": "topo_peeler"},
                ]
                _consider(
                    np.sqrt(xtr_i ** 2 + xtr_j ** 2),
                    np.sqrt(xsc_i ** 2 + xsc_j ** 2),
                    {"kind": "compose", "indices": [ci, cj], "params": {"op": "l2_norm", "children": ch_pair}},
                    f"topo_l2_norm({ci},{cj})",
                )
                _consider(
                    np.abs(xtr_i - xtr_j),
                    np.abs(xsc_i - xsc_j),
                    {"kind": "abs_diff", "indices": [ci, cj], "params": {}},
                    f"topo_abs_diff({ci},{cj})",
                )
                if _quad_allowed(ci, cj):
                    _consider(
                        (xtr_i - xtr_j) ** 2,
                        (xsc_i - xsc_j) ** 2,
                        {"kind": "sq_diff", "indices": [ci, cj], "params": {}},
                        f"topo_sq_diff({ci},{cj})",
                    )
                else:
                    blocked_quad_count += 1

        scored_specs.sort(key=lambda t: t[0], reverse=True)
        actions: List[AdviceAction] = []
        seen_keys = set()
        for sc, spec_d, desc in scored_specs:
            key = (spec_d["kind"], tuple(spec_d["indices"]), str(spec_d.get("params", {}).get("op", "")))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            actions.append(AdviceAction(action_type="propose_feature", params=spec_d, description=f"{desc} (screen_corr={sc:.3f})"))
            if len(actions) >= self.max_proposals_per_call:
                break

        dt = round(time.perf_counter() - t0, 4)
        aud = TopologicalAdviserAudit(
            round_idx=round_idx,
            n_peeled_features=n_peel,
            n_neural_features=n_neur,
            gigo_aborted=(len(actions) == 0),
            detected_pairs=list(self.manifold_pairs_[:6]),
            n_proposed=len(actions),
            heavy_tailed_indices=sorted(self.heavy_tailed_indices_),
            blocked_quadratic_proposals=blocked_quad_count,
            wall_seconds=dt,
        )
        self.audit_log.append(aud)
        if not actions:
            return None
        return Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category="invent_representation",
            actions=actions,
            rationale=(
                f"Unsupervised TopologicalPeeler ({n_peel} dims) + NeuralTopologyProbe ({n_neur} dims) "
                f"proposed {len(actions)} sign-consistent manifold features."
            ),
            confidence=0.80,
            wall_seconds=dt,
            metadata={"n_peeled": n_peel, "n_neural": n_neur, "pairs": self.manifold_pairs_[:6]},
        )


def build_topological_peeler_pillar(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_screen: np.ndarray,
    y_screen: np.ndarray,
    *,
    name: str = "TopologicalPeeler_Manifold_Pillar",
    peeler_alpha: float = 0.05,
    peeler_gate: str = "bh_fdr",
    neural_r2_thresh: float = 0.10,
    alpha_grid: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
    min_screen_r2: float = 0.03,
    allow_unbounded_quadratic: str = "auto",
    seed: int = 42,
) -> ExternalEKIPillar:
    """Build an overfitting-safe `ExternalEKIPillar` powered by `ReversibleTopologicalPeeler` + `NeuralTopologyProbe`.

    Fits unsupervised topology strictly on `X_train`, replaces unbounded `r^2` with bounded
    Hill saturation `r^2 / (1 + r^2)` on heavy-tailed groups (`allow_unbounded_quadratic="auto"`),
    selects ridge regularization strictly on `(X_screen, y_screen)`, abstains to constant
    train-mean on pure GIGO noise, and leaves final acceptance strictly to `HASAOrchestrator`'s
    `Tier0Gatekeeper` on untouched `val_confirm`.
    """
    Xtr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    ytr = np.asarray(y_train, dtype=np.float64).ravel()
    Xsc = np.atleast_2d(np.asarray(X_screen, dtype=np.float64))
    ysc = np.asarray(y_screen, dtype=np.float64).ravel()
    y_mean = float(np.mean(ytr))

    tp = ReversibleTopologicalPeeler(alpha=peeler_alpha, audit_each_topology=False, gate=peeler_gate).fit(Xtr)
    np_probe = NeuralTopologyProbe(latent_dim=min(4, Xtr.shape[1]), r2_thresh=neural_r2_thresh, seed=seed).fit(Xtr)
    heavy_set = {int(j) for j in range(Xtr.shape[1]) if _is_heavy_tailed_feature(Xtr[:, j])}
    quad_mode = ("always" if allow_unbounded_quadratic else "never") if isinstance(allow_unbounded_quadratic, bool) else str(allow_unbounded_quadratic).lower()

    topo_idx = (
        set(int(i) for i in np.where(tp.mask_)[0])
        if (tp.mask_ is not None and tp.report_ is not None and tp.report_.n_kept >= 2)
        else set()
    )
    neural_idx = (
        set(int(i) for i in np.where(np_probe.mask_)[0])
        if (np_probe.mask_ is not None and np_probe.report_ is not None and not np_probe.report_.gigo_is_noise)
        else set()
    )
    sel_idx = sorted(topo_idx | neural_idx)

    # Strict GIGO abstention on pure noise (or isolated features): zero variance, zero overfitting!
    if len(sel_idx) == 0:
        return ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_abstained": True, "n_peeled": 0, "n_neural": 0},
        )

    # Build manifold feature map strictly from X_train statistics: standardized peeled dims + radial norms
    mu_sel = Xtr[:, sel_idx].mean(axis=0)
    sd_sel = np.where(Xtr[:, sel_idx].std(axis=0) > 1e-8, Xtr[:, sel_idx].std(axis=0), 1.0)
    shell_groups: List[List[int]] = []
    if len(neural_idx) >= 2:
        shell_groups.append(sorted(neural_idx)[:8])
    if tp.report_ is not None:
        for mf in tp.report_.manifolds:
            g = sorted(int(c) for c in mf.dims)[:8]
            if len(g) >= 2 and g not in shell_groups:
                shell_groups.append(g)

    def _featurize(X_in: np.ndarray) -> np.ndarray:
        Xa = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
        Z = (Xa[:, sel_idx] - mu_sel[None, :]) / sd_sel[None, :]
        cols = [Z]
        for grp in shell_groups:
            mu_g = Xtr[:, grp].mean(axis=0)
            sd_g = np.where(Xtr[:, grp].std(axis=0) > 1e-8, Xtr[:, grp].std(axis=0), 1.0)
            Zg = (Xa[:, grp] - mu_g[None, :]) / sd_g[None, :]
            r_norm = np.sqrt(np.sum(Zg * Zg, axis=1, keepdims=True))
            cols.append(r_norm)
            use_raw_r2 = (quad_mode == "always") or (quad_mode == "auto" and not any(g in heavy_set for g in grp))
            if use_raw_r2:
                cols.append(r_norm * r_norm)
            else:
                # Bounded Hill radial curvature `r^2 / (1 + r^2)` — prevents OOS tail blowup!
                r2 = r_norm * r_norm
                cols.append(r2 / (1.0 + r2))
        cols.append(np.ones((len(Xa), 1), dtype=np.float64))
        return np.hstack(cols)

    Phi_tr = _featurize(Xtr)
    Phi_sc = _featurize(Xsc)
    p_dim = Phi_tr.shape[1]

    best_w: Optional[np.ndarray] = None
    null_mse = float(np.mean((ysc - y_mean) ** 2))
    best_mse = null_mse * (1.0 - float(min_screen_r2))
    best_alpha = float("inf")
    I_reg = np.eye(p_dim, dtype=np.float64)
    I_reg[-1, -1] = 1e-8  # unpenalized intercept

    for a in alpha_grid:
        w = np.linalg.solve(Phi_tr.T @ Phi_tr + float(a) * I_reg, Phi_tr.T @ ytr)
        mse_sc = float(np.mean((ysc - Phi_sc @ w) ** 2))
        if mse_sc < best_mse - 1e-9:
            best_mse = mse_sc
            best_w = w
            best_alpha = float(a)

    # If ridge on peeled manifold cannot beat constant mean on val_screen, abstain cleanly!
    if best_w is None:
        return ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_abstained": False, "screen_abstained": True, "n_peeled": len(topo_idx), "n_neural": len(neural_idx)},
        )

    w_frozen = best_w.copy()
    return ExternalEKIPillar(
        name=name,
        predictor_fn=lambda X_in, wf=w_frozen, feat=_featurize: feat(X_in) @ wf,
        n_params=int(p_dim),
        struct_bits=float(4.0 * len(sel_idx) + 6.0 * len(shell_groups)),
        provenance={
            "gigo_abstained": False,
            "n_peeled": len(topo_idx),
            "n_neural": len(neural_idx),
            "n_shell_groups": len(shell_groups),
            "heavy_tailed_indices": sorted(heavy_set),
            "allow_unbounded_quadratic": quad_mode,
            "selected_ridge_alpha": best_alpha,
        },
    )


__all__ = [
    "TopologicalAdviserAudit",
    "TopologicalPeelerAdviser",
    "build_topological_peeler_pillar",
]
