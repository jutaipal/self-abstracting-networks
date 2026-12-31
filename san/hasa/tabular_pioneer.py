"""Generalized Tabular/Continuous 3-Role Neural Pioneer–Frontier–Surveyor Adviser (`san.hasa.tabular_pioneer`).

Generalizes `san.hasa.pioneer_frontier.PioneerSurveyorFrontierLoop` (originally 1D discrete
sequence motifs) to arbitrary continuous / mixed tabular scientific domains by implementing
the `san.advisers.protocol.Adviser` interface cleanly on top of `SANSession`:

  - Role 1 (Lazy-Torch Neural Pioneer Critic): Fits a compact smooth SiLU MLP strictly on
    `(X_train, r_train)` where `r_train = y_train - crystal_pred`, early-stopped strictly on
    `val_screen` (NEVER touches `val_confirm` or `test`!). Aborts with `None` (0 proposals)
    if inner `val_screen` residual R^2 < `min_critic_val_r2` (zero false alarms on null!).
  - Confounder Guard (Lean Theorem 2): Optionally audits gradient attribution share on
    protected `confounder_channels` and strictly zeros those channels before proposing.
  - Role 2 (Gradient + Exact Autograd Hessian Symbolic Harvester): Computes exact first-order
    sensitivities `E[|d f_p / d x_j|]` and exact second-order interaction Hessians
    `E[|d^2 f_p / (d x_i d x_j)|]` on `X_train` to propose targeted declarative `FeatureSpec`
    actions (`abs`, `square`, `log_pos`, `sin`/`cos`, `pair_prod`, `abs_diff`, `cos_diff`,
    and 1-step compositions `l2_norm`, `max`, `min`, `prod`) directly to `SANSession`.
  - Role 3 (Kraft Surveyor): Executed strictly inside `SANSession.step()` on untouched
    `val_confirm` under anytime Law-2 Kraft MDL — the Pioneer NEVER accepts features!

Strictly zero-torch at import time (PyTorch is imported lazily inside `_fit_critic_and_extract`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.advisers.protocol import Advice, AdviceAction, AdviserCapabilities, Question


@dataclass
class TabularPioneerAudit:
    round_idx: int
    critic_val_r2: float
    aborted_low_signal: bool
    confounder_attr_share: float = 0.0
    confounder_standalone_r2: float = 0.0
    confounder_warning: bool = False
    top_1d_indices: List[int] = field(default_factory=list)
    top_hessian_pairs: List[Tuple[int, int, float]] = field(default_factory=list)
    n_proposed: int = 0
    wall_seconds: float = 0.0


class TabularNeuralPioneerAdviser:
    """Generalized Tabular Neural Pioneer (`Adviser` protocol) for `SANSession`.

    Attach via `SANSession(..., adviser=TabularNeuralPioneerAdviser(session_ref=...))` or
    call `propose_for_session(session)` directly for one-shot pioneer guidance.
    """

    def __init__(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val_screen: np.ndarray,
        y_val_screen: np.ndarray,
        predict_fn: Any = None,
        feature_units: Optional[Sequence[Optional[str]]] = None,
        confounder_channels: Optional[Sequence[int]] = None,
        min_critic_val_r2: float = 0.04,
        max_proposals_per_call: int = 8,
        epochs: int = 45,
        hidden: Tuple[int, int] = (64, 32),
        seed: int = 42,
    ) -> None:
        self.name = "tabular_neural_pioneer"
        self.kind = "algorithmic"
        self.capabilities = AdviserCapabilities(
            categories=("invent_representation", "propose_knowledge"),
            supports_ask_tell=False,
            is_asynchronous=False,
            uses_external_api=False,
            optional_dependency="torch",
        )
        self.X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        self.y_train = np.asarray(y_train, dtype=np.float64).ravel()
        self.X_val_screen = np.atleast_2d(np.asarray(X_val_screen, dtype=np.float64))
        self.y_val_screen = np.asarray(y_val_screen, dtype=np.float64).ravel()
        self.predict_fn = predict_fn
        self.feature_units = None if feature_units is None else list(feature_units)
        self.confounder_channels = set(int(c) for c in (confounder_channels or ()))
        self.min_critic_val_r2 = float(min_critic_val_r2)
        self.max_proposals_per_call = int(max_proposals_per_call)
        self.epochs = int(epochs)
        self.hidden = tuple(int(h) for h in hidden)
        self.seed = int(seed)
        self.audit_log: List[TabularPioneerAudit] = []
        self._call_idx = 0
        self._session_ref: Any = None

    def bind_session(self, session: Any) -> "TabularNeuralPioneerAdviser":
        """Bind to a `SANSession` so the Pioneer inspects live train/val_screen residuals."""
        self._session_ref = session
        self.X_train = session.X_train
        self.y_train = session.y_train
        self.X_val_screen = session.X_val[session._val_screen_idx]
        self.y_val_screen = session.y_val[session._val_screen_idx]
        self.feature_units = session.feature_units
        return self

    def _fit_critic_and_extract(
        self,
        r_tr: np.ndarray,
        r_sc: np.ndarray,
        *,
        round_idx: int,
    ) -> Tuple[List[AdviceAction], TabularPioneerAudit]:
        import torch
        import torch.nn as nn

        t0 = time.perf_counter()
        n_tr, d = self.X_train.shape
        r_sd = float(np.std(r_tr))
        if r_sd < 1e-8 or d == 0:
            aud = TabularPioneerAudit(round_idx=round_idx, critic_val_r2=0.0, aborted_low_signal=True)
            return [], aud

        # Standardize inputs strictly on X_train for smooth neural critic training
        mu_x = np.mean(self.X_train, axis=0)
        sd_x = np.std(self.X_train, axis=0)
        sd_x = np.where(sd_x < 1e-8, 1.0, sd_x)
        Z_tr = (self.X_train - mu_x) / sd_x
        Z_sc = (self.X_val_screen - mu_x) / sd_x
        r_tr_n = (r_tr - float(np.mean(r_tr))) / r_sd
        r_sc_n = (r_sc - float(np.mean(r_tr))) / r_sd

        # Mask protected confounder channels before training if requested, after optional audit
        conf_share = 0.0
        conf_standalone_r2 = 0.0
        conf_warn = False

        def _train_mlp(Ztr_in: np.ndarray, Zsc_in: np.ndarray, seed_off: int) -> Tuple[nn.Module, float]:
            torch.manual_seed(self.seed + seed_off)
            dev = torch.device("cpu")  # compact 64x32 MLP is faster & deterministic on CPU!
            net = nn.Sequential(
                nn.Linear(d, self.hidden[0]),
                nn.SiLU(),
                nn.Linear(self.hidden[0], self.hidden[1]),
                nn.SiLU(),
                nn.Linear(self.hidden[1], 1),
            ).to(dev)
            xt = torch.as_tensor(Ztr_in, dtype=torch.float32, device=dev)
            yt = torch.as_tensor(r_tr_n, dtype=torch.float32, device=dev)
            xv = torch.as_tensor(Zsc_in, dtype=torch.float32, device=dev)
            yv = torch.as_tensor(r_sc_n, dtype=torch.float32, device=dev)
            opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=2e-3)
            best_loss = float("inf")
            best_sd = {k: v.clone() for k, v in net.state_dict().items()}
            bs = min(256, max(32, n_tr // 4))
            gen = torch.Generator().manual_seed(self.seed + seed_off + 19)
            bad = 0
            for _ in range(self.epochs):
                net.train()
                perm = torch.randperm(n_tr, generator=gen)
                for s0 in range(0, n_tr, bs):
                    idx = perm[s0 : s0 + bs]
                    opt.zero_grad(set_to_none=True)
                    pred = net(xt[idx]).squeeze(-1)
                    loss = torch.mean((pred - yt[idx]) ** 2)
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    vp = net(xv).squeeze(-1)
                    vloss = float(torch.mean((vp - yv) ** 2).item())
                if vloss < best_loss - 1e-4:
                    best_loss = vloss
                    best_sd = {k: v.clone() for k, v in net.state_dict().items()}
                    bad = 0
                else:
                    bad += 1
                    if bad >= 7:
                        break
            net.load_state_dict(best_sd)
            net.eval()
            with torch.no_grad():
                vp = net(xv).squeeze(-1).numpy()
            ss_res = float(np.sum((r_sc_n - vp) ** 2))
            ss_tot = float(np.sum((r_sc_n - float(np.mean(r_sc_n))) ** 2)) + 1e-12
            val_r2 = 1.0 - ss_res / ss_tot
            return net, val_r2

        # Optional confounder audit (Lean Theorem 2 + BUG-011 standalone collinear check)
        if self.confounder_channels:
            valid_conf = sorted(c for c in self.confounder_channels if 0 <= c < d)
            if valid_conf:
                # 1. Standalone protected-channel linear predictability on untouched val_screen
                Zc_tr = np.column_stack([Z_tr[:, valid_conf], np.ones(n_tr, dtype=np.float64)])
                Zc_sc = np.column_stack([Z_sc[:, valid_conf], np.ones(len(Z_sc), dtype=np.float64)])
                beta_c, *_ = np.linalg.lstsq(Zc_tr, r_tr_n, rcond=None)
                pred_c = Zc_sc @ beta_c
                ss_res_c = float(np.sum((r_sc_n - pred_c) ** 2))
                ss_tot_c = float(np.sum((r_sc_n - float(np.mean(r_sc_n))) ** 2)) + 1e-12
                conf_standalone_r2 = float(max(0.0, 1.0 - ss_res_c / ss_tot_c))
            # 2. Joint MLP input-gradient attribution share
            net_raw, r2_raw = _train_mlp(Z_tr, Z_sc, seed_off=round_idx * 17)
            if r2_raw >= self.min_critic_val_r2:
                sub = torch.tensor(Z_tr[: min(256, n_tr)], dtype=torch.float32, requires_grad=True)
                out = net_raw(sub).sum()
                g = torch.autograd.grad(out, sub)[0].abs().mean(dim=0).detach().numpy()
                tot_g = float(np.sum(g)) + 1e-12
                conf_share = float(sum(g[c] for c in valid_conf)) / tot_g
            conf_warn = bool(conf_share > 0.25 or conf_standalone_r2 > 0.25)
            Z_tr_use = Z_tr.copy()
            Z_sc_use = Z_sc.copy()
            for c in valid_conf:
                Z_tr_use[:, c] = 0.0
                Z_sc_use[:, c] = 0.0
        else:
            Z_tr_use, Z_sc_use = Z_tr, Z_sc

        net, val_r2 = _train_mlp(Z_tr_use, Z_sc_use, seed_off=round_idx * 31 + 7)
        if val_r2 < self.min_critic_val_r2:
            dt = time.perf_counter() - t0
            aud = TabularPioneerAudit(
                round_idx=round_idx,
                critic_val_r2=round(val_r2, 4),
                aborted_low_signal=True,
                confounder_attr_share=round(conf_share, 4),
                confounder_standalone_r2=round(conf_standalone_r2, 4),
                confounder_warning=conf_warn,
                wall_seconds=round(dt, 3),
            )
            return [], aud

        # Role 2: Exact autograd gradient + Hessian probing on a deterministic train subsample
        n_probe = min(192, n_tr)
        probe_idx = np.linspace(0, n_tr - 1, n_probe, dtype=np.int64)
        zp = torch.tensor(Z_tr_use[probe_idx], dtype=torch.float32, requires_grad=True)
        fp = net(zp).squeeze(-1)
        g1 = torch.autograd.grad(fp.sum(), zp, create_graph=True)[0]  # (n_probe, d)
        g1_imp = g1.abs().mean(dim=0).detach().numpy()
        for c in self.confounder_channels:
            if 0 <= c < d:
                g1_imp[c] = 0.0

        # Exact diagonal & off-diagonal Hessian magnitudes for top coordinates (cap <= 12 coords -> < 15 ms!)
        top_coords = [int(i) for i in np.argsort(g1_imp)[::-1][: min(12, d)] if g1_imp[i] > 1e-4]
        hess_mat = np.zeros((d, d), dtype=np.float64)
        for ci in top_coords:
            h_row = torch.autograd.grad(g1[:, ci].sum(), zp, retain_graph=True)[0]  # (n_probe, d)
            hess_mat[ci] = h_row.abs().mean(dim=0).detach().numpy()
        hess_sym = 0.5 * (hess_mat + hess_mat.T)
        for c in self.confounder_channels:
            if 0 <= c < d:
                hess_sym[c, :] = 0.0
                hess_sym[:, c] = 0.0

        # Rank off-diagonal Hessian interaction pairs (captures zero-marginal 2-way interactions!)
        hess_pairs: List[Tuple[int, int, float]] = []
        for idx_a, ci in enumerate(top_coords):
            for cj in top_coords[idx_a + 1 :]:
                sc_h = float(hess_sym[ci, cj])
                if sc_h > 1e-3:
                    a_c, b_c = (ci, cj) if ci < cj else (cj, ci)
                    hess_pairs.append((a_c, b_c, sc_h))
        hess_pairs.sort(key=lambda t: t[2], reverse=True)

        # Build ranked declarative candidate actions scored directly on `r_tr`
        r_c = r_tr - float(np.mean(r_tr))
        r_n = float(np.linalg.norm(r_c)) + 1e-8
        scored_specs: List[Tuple[float, Dict[str, Any], str]] = []

        def _corr_of(vec: np.ndarray) -> float:
            if not np.all(np.isfinite(vec)):
                return 0.0
            vc = vec - float(np.mean(vec))
            vn = float(np.linalg.norm(vc))
            if vn <= 1e-8:
                return 0.0
            return abs(float(np.dot(vc, r_c) / (vn * r_n)))

        def _same_unit(i: int, j: int) -> bool:
            if self.feature_units is None:
                return True
            ui, uj = self.feature_units[i], self.feature_units[j]
            return ui is not None and uj is not None and ui == uj

        def _is_cont(j: int) -> bool:
            return len(np.unique(np.round(self.X_train[:, j], 6))) > 12

        # 1D Pioneer proposals on top-curvature coordinates
        for ci in top_coords[:6]:
            xi = self.X_train[:, ci]
            for kind_1d, vec_1d, p_1d in [
                ("abs", np.abs(xi), {}),
                ("square", xi ** 2, {}),
            ]:
                sc = _corr_of(vec_1d)
                if sc >= 0.06:
                    scored_specs.append((sc, {"kind": kind_1d, "indices": [ci], "params": p_1d}, f"pioneer_1d_{kind_1d}({ci})"))
            mn_i = float(np.min(xi))
            if mn_i > 0.0 and _is_cont(ci):
                fl = max(1e-12, 0.01 * mn_i)
                for kind_1d, vec_1d in [("log_pos", np.log(np.maximum(xi, fl))), ("inv_pos", 1.0 / np.maximum(xi, fl))]:
                    sc = _corr_of(vec_1d)
                    if sc >= 0.06:
                        scored_specs.append((sc, {"kind": kind_1d, "indices": [ci], "params": {"floor": fl}}, f"pioneer_1d_{kind_1d}({ci})"))
            if _is_cont(ci):
                for kind_1d, vec_1d in [("sin", np.sin(xi)), ("cos", np.cos(xi))]:
                    sc = _corr_of(vec_1d)
                    if sc >= 0.06:
                        scored_specs.append((sc, {"kind": kind_1d, "indices": [ci], "params": {}}, f"pioneer_1d_{kind_1d}({ci})"))

        # 2D Hessian-guided proposals (pair_prod, abs_diff, cos_diff, AND 1-step compose l2_norm/max/min!)
        for ci, cj, _h_val in hess_pairs[:8]:
            xi, xj = self.X_train[:, ci], self.X_train[:, cj]
            cand_2d: List[Tuple[str, np.ndarray, Dict[str, Any]]] = [
                ("pair_prod", xi * xj, {}),
            ]
            if _same_unit(ci, cj):
                cand_2d.append(("abs_diff", np.abs(xi - xj), {}))
                cand_2d.append(("sq_diff", (xi - xj) ** 2, {}))
                if _is_cont(ci) and _is_cont(cj):
                    cand_2d.append(("cos_diff", np.cos(xi - xj), {}))
                    cand_2d.append(("sin_diff", np.sin(xi - xj), {}))
                # Direct 1-step compose `l2_norm`, `max`, `min` on Pioneer-identified Hessian pairs!
                ch_pair = [
                    {"feature_id": f"linear_{ci}", "kind": "linear", "indices": [ci], "params": {}, "struct_bits": 4.0, "origin": "pioneer"},
                    {"feature_id": f"linear_{cj}", "kind": "linear", "indices": [cj], "params": {}, "struct_bits": 4.0, "origin": "pioneer"},
                ]
                for c_op, vec_c in [
                    ("l2_norm", np.sqrt(xi ** 2 + xj ** 2)),
                    ("max", np.maximum(xi, xj)),
                    ("min", np.minimum(xi, xj)),
                ]:
                    sc_c = _corr_of(vec_c)
                    if sc_c >= 0.06:
                        scored_specs.append((
                            sc_c,
                            {"kind": "compose", "indices": [ci, cj], "params": {"op": c_op, "children": ch_pair}},
                            f"pioneer_hessian_{c_op}({ci},{cj})",
                        ))
            if _is_cont(ci) and _is_cont(cj):
                cand_2d.append(("cos_prod", np.cos(xi) * np.cos(xj), {}))
                cand_2d.append(("sin_prod", np.sin(xi) * np.sin(xj), {}))
            for kind_2d, vec_2d, p_2d in cand_2d:
                sc = _corr_of(vec_2d)
                if sc >= 0.06:
                    scored_specs.append((sc, {"kind": kind_2d, "indices": [ci, cj], "params": p_2d}, f"pioneer_hessian_{kind_2d}({ci},{cj})"))

        scored_specs.sort(key=lambda t: t[0], reverse=True)
        actions: List[AdviceAction] = []
        seen_keys = set()
        for sc, spec_d, desc in scored_specs:
            key = (spec_d["kind"], tuple(spec_d["indices"]), str(spec_d.get("params", {}).get("op", "")))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            actions.append(AdviceAction(action_type="propose_feature", params=spec_d, description=f"{desc} (corr={sc:.3f})"))
            if len(actions) >= self.max_proposals_per_call:
                break

        dt = time.perf_counter() - t0
        aud = TabularPioneerAudit(
            round_idx=round_idx,
            critic_val_r2=round(val_r2, 4),
            aborted_low_signal=False,
            confounder_attr_share=round(conf_share, 4),
            confounder_standalone_r2=round(conf_standalone_r2, 4),
            confounder_warning=conf_warn,
            top_1d_indices=top_coords[:6],
            top_hessian_pairs=[(a, b, round(v, 4)) for a, b, v in hess_pairs[:6]],
            n_proposed=len(actions),
            wall_seconds=round(dt, 3),
        )
        return actions, aud

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: Any,
    ) -> Optional[Advice]:
        self._call_idx += 1
        round_idx = int(context.get("round_idx", self._call_idx))
        if self._session_ref is not None:
            r_tr = self._session_ref._working_residual_train()
            p_sc = self._session_ref.predict(self.X_val_screen).mean
            r_sc = self.y_val_screen - p_sc
        elif callable(self.predict_fn):
            r_tr = self.y_train - np.asarray(self.predict_fn(self.X_train), dtype=np.float64).ravel()
            r_sc = self.y_val_screen - np.asarray(self.predict_fn(self.X_val_screen), dtype=np.float64).ravel()
        else:
            r_tr = self.y_train - float(np.mean(self.y_train))
            r_sc = self.y_val_screen - float(np.mean(self.y_train))

        actions, aud = self._fit_critic_and_extract(r_tr, r_sc, round_idx=round_idx)
        self.audit_log.append(aud)
        if not actions:
            return None
        return Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category="invent_representation",
            actions=actions,
            rationale=(
                f"Neural Pioneer critic val_screen R^2={aud.critic_val_r2:.3f}; "
                f"extracted {len(actions)} gradient/Hessian-guided symbolic proposals."
            ),
            confidence=float(np.clip(0.5 + 0.5 * aud.critic_val_r2, 0.5, 0.99)),
            wall_seconds=aud.wall_seconds,
            metadata={
                "top_hessian_pairs": aud.top_hessian_pairs,
                "confounder_warning": aud.confounder_warning,
                "confounder_standalone_r2": aud.confounder_standalone_r2,
            },
        )


__all__ = [
    "TabularNeuralPioneerAdviser",
    "TabularPioneerAudit",
]
