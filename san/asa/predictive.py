"""Predictive Adversarial Self-Abstractor (`san.asa.predictive`).

Wraps ASA's predictive distillation engines (`proposer_router` with reconciled 71a8911
Kraft + Bernoulli-BCE + Fluid-vs-Crystal + Feature-Keeper + MinLoopSAN, and
`UnifiedFQWSelfAbstractor`) behind SAN's pure `Predictor` protocol and optional
capabilities (`HasRules`, `Reversible`), plus an explicit helper converting
`discovery_engine`'s 4-way uncertainty into `san.core.UncertaintyEstimate`.
"""
from __future__ import annotations

import copy
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.asa.schedules import StructurePrior, apply_stage_warp_to_fqw, resolve_fqw_kwargs
from san.core.types import (
    AbstractionReport,
    CostReport,
    DescriptionLength,
    Prediction,
    Provenance,
    RevisionHistory,
    RevisionRecord,
    Rule,
    UncertaintyEstimate,
)


def uncertainty_from_discovery_engine(decomp: Any) -> UncertaintyEstimate:
    """Convert `adversarial_self_abstractor.discovery_engine.UncertaintyDecomposition`
    into an optional `san.core.UncertaintyEstimate`."""
    total_var = np.asarray(decomp.total_var, dtype=np.float64)
    return UncertaintyEstimate(
        total_std=np.sqrt(np.maximum(total_var, 0.0)),
        aleatoric_var=np.asarray(decomp.aleatoric_var, dtype=np.float64),
        parameter_var=np.asarray(decomp.param_var, dtype=np.float64),
        structural_var=np.asarray(decomp.structural_var, dtype=np.float64),
        ood_score=np.asarray(decomp.ood_score, dtype=np.float64),
        extra={"measurement_noise_var": getattr(decomp, "measurement_noise_var", None)},
    )


class PredictiveASA:
    """Consolidated Predictive Adversarial Self-Abstractor (distills `P(Y | X)` / `f_AI(X)`).

    Supports two backends:
      - `backend="router"` (default): `run_mixed_self_abstraction` (`simple`, `feature_keeper`,
        `fqw_jth`, `hierarchical_fqw`, `minloop_san`, `eki`, `algo_eki`, Telescoping Kraft,
        native Bernoulli-BCE for binary `{0, 1}`, and Fluid-vs-Crystal switch).
      - `backend="fqw"`: `UnifiedFQWSelfAbstractor` (functional-divergence Wake-Sleep).

    Implements pure `Predictor` (`predict(X) -> Prediction` without mutating state),
    `HasRules`, and `Reversible` (`checkpoint` / `rollback`).
    """

    def __init__(
        self,
        *,
        backend: str = "router",
        schedule: Sequence[str] = ("simple", "fqw_jth", "eki", "fqw_jth"),
        gate_mode: str = "kraft",
        target_type: str = "auto",
        kraft_alpha: float = 0.05,
        enable_fluid_switch: bool = False,
        null_strategy: str = "auto",
        prior: Optional[Any] = None,
        stage: str = "auto",
        warp: Any = "auto",
        router_kwargs: Optional[Dict[str, Any]] = None,
        fqw_kwargs: Optional[Dict[str, Any]] = None,
        use_deeplift_proposer: bool = False,
        confounder_channels: Optional[Sequence[int]] = None,
        deeplift_proposer_kwargs: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        if backend not in ("router", "fqw"):
            raise ValueError(f"Unknown backend={backend!r}; expected 'router' or 'fqw'")
        self.backend = backend
        self.schedule = tuple(schedule)
        self.gate_mode = str(gate_mode)
        self.target_type = str(target_type)
        self.kraft_alpha = float(kraft_alpha)
        self.enable_fluid_switch = bool(enable_fluid_switch)
        self.null_strategy = str(null_strategy)
        self.prior = StructurePrior.from_spec(prior)
        self.stage = str(stage)
        self.warp = warp
        self.router_kwargs = dict(router_kwargs or {})
        self.fqw_kwargs = dict(fqw_kwargs or {})
        self.use_deeplift_proposer = bool(use_deeplift_proposer)
        self.confounder_channels = None if confounder_channels is None else tuple(int(c) for c in confounder_channels)
        self.deeplift_proposer_kwargs = dict(deeplift_proposer_kwargs or {})
        self.seed = int(seed)
        self.verbose = bool(verbose)

        self.model_: Any = None
        self.rules_: List[Rule] = []
        self.revision_history_: RevisionHistory = RevisionHistory()
        self._fit_result: Any = None
        self._fqw_readout_: Optional[Tuple[np.ndarray, np.ndarray, bool]] = None
        self.deeplift_report_: Optional[Any] = None
        self.deeplift_proposals_: List[Any] = []

    def _run_optional_deeplift_audit(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        *,
        X_seq_train: Optional[Any] = None,
        discrete_seqs_train: Optional[Sequence[np.ndarray]] = None,
        discrete_seqs_val: Optional[Sequence[np.ndarray]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Opt-in residual DeepLIFT proposer & confounder audit (`use_deeplift_proposer=True`)."""
        if not self.use_deeplift_proposer:
            return None
        from san.asa.deeplift_proposer import (
            DeepLIFTResidualProposer,
            select_deeplift_proposals_kraft_mdl,
        )

        x_seq = X_seq_train if X_seq_train is not None else X_train
        x_seq_np = x_seq.detach().cpu().numpy() if hasattr(x_seq, "detach") else np.asarray(x_seq)
        if x_seq_np.ndim != 3:
            return None

        if discrete_seqs_train is None:
            # Infer discrete argmax symbols strictly from non-confounder channels
            conf_set = set(self.confounder_channels or ())
            sig_ch = [c for c in range(x_seq_np.shape[1]) if c not in conf_set] or list(range(x_seq_np.shape[1]))
            d_tr = [np.argmax(x_seq_np[i, sig_ch, :], axis=0).astype(np.int64) for i in range(len(x_seq_np))]
        else:
            d_tr = list(discrete_seqs_train)

        pred_tr = self.predict(X_train).mean.ravel()
        y_tr_np = np.asarray(y_train, dtype=np.float64).ravel()
        resid_tr = y_tr_np - pred_tr

        kw = dict(self.deeplift_proposer_kwargs)
        kw.setdefault("seed", self.seed)
        proposer = DeepLIFTResidualProposer(**kw)
        proposals, rep = proposer.propose(
            x_seq_np, d_tr, resid_tr, confounder_channels=self.confounder_channels
        )

        if proposals and X_val is not None and y_val is not None:
            x_va_np = X_val.detach().cpu().numpy() if hasattr(X_val, "detach") else np.asarray(X_val)
            if discrete_seqs_val is not None:
                d_va = list(discrete_seqs_val)
            elif x_va_np.ndim == 3:
                conf_set = set(self.confounder_channels or ())
                sig_ch = [c for c in range(x_va_np.shape[1]) if c not in conf_set] or list(range(x_va_np.shape[1]))
                d_va = [np.argmax(x_va_np[i, sig_ch, :], axis=0).astype(np.int64) for i in range(len(x_va_np))]
            else:
                d_va = None
            if d_va is not None:
                pred_va = self.predict(X_val).mean.ravel()
                resid_va = np.asarray(y_val, dtype=np.float64).ravel() - pred_va
                acc, gains = select_deeplift_proposals_kraft_mdl(
                    proposals, d_tr, resid_tr, d_va, resid_va, alpha=self.kraft_alpha
                )
                rep.n_accepted = len(acc)
                rep.accepted_names = [p.name for p in acc]
                self.deeplift_proposals_ = list(acc)
                for p, g in zip(acc, gains):
                    self.rules_.append(
                        Rule(
                            rule_id=f"deeplift:{p.name}",
                            kind=f"deeplift_{p.kind}",
                            description=p.name,
                            spec={"motif_a": p.motif_a, "motif_b": p.motif_b, "min_gap": p.min_gap, "max_gap": p.max_gap, "val_mdl_gain_bits": g},
                            provenance=Provenance(origin="san.asa.DeepLIFTResidualProposer", op="kraft_accept"),
                        )
                    )
        else:
            self.deeplift_proposals_ = list(proposals)

        self.deeplift_report_ = rep
        return rep.to_dict()

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        *,
        teacher: Optional[Callable] = None,
        X_test: Optional[Any] = None,
        y_test: Optional[Any] = None,
        eki_priors: Optional[List[Any]] = None,
        X_seq_train: Optional[Any] = None,
        discrete_seqs_train: Optional[Sequence[np.ndarray]] = None,
        discrete_seqs_val: Optional[Sequence[np.ndarray]] = None,
    ) -> AbstractionReport:
        import torch

        t0 = time.perf_counter()
        x_tr_t = X_train if isinstance(X_train, torch.Tensor) else torch.as_tensor(X_train, dtype=torch.float32)
        x_va_t = X_val if isinstance(X_val, torch.Tensor) else torch.as_tensor(X_val, dtype=torch.float32)

        if self.backend == "router":
            from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction

            y_tr_t = y_train if isinstance(y_train, torch.Tensor) else torch.as_tensor(y_train, dtype=torch.float32).ravel()
            y_va_t = y_val if isinstance(y_val, torch.Tensor) else torch.as_tensor(y_val, dtype=torch.float32).ravel()
            bb_fn = teacher if teacher is not None else (lambda xt: torch.full((len(xt),), float(y_tr_t.mean().item()), device=xt.device))

            kw = dict(self.router_kwargs)
            kw.setdefault("schedule", self.schedule)
            kw.setdefault("gate_mode", self.gate_mode)
            kw.setdefault("target_type", self.target_type)
            kw.setdefault("kraft_alpha", self.kraft_alpha)
            kw.setdefault("enable_fluid_switch", self.enable_fluid_switch)
            kw.setdefault("null_strategy", self.null_strategy)
            kw.setdefault("seed", self.seed)
            if eki_priors is not None:
                kw["eki_priors"] = eki_priors

            res = run_mixed_self_abstraction(bb_fn, x_tr_t, y_tr_t, x_va_t, y_va_t, **kw)
            self.model_ = res["model"]
            if hasattr(self.model_, "eval"):
                self.model_.eval()
            self._fit_result = res
            self._fqw_readout_ = None

            rev_hist = RevisionHistory()
            for entry in res.get("history", []):
                if entry.get("round", 0) == 0:
                    continue
                rev_hist.append(
                    RevisionRecord(
                        step=int(entry["round"]),
                        op=str(entry.get("tier", "round")),
                        accepted=bool(entry.get("accepted", False)),
                        added_ids=(str(entry["name"]),) if entry.get("accepted") and "name" in entry else (),
                        gate_name=self.gate_mode,
                        reason=str(entry.get("reason", entry.get("name", ""))),
                    )
                )
            self.revision_history_ = rev_hist
            self.rules_ = [
                Rule(
                    rule_id=f"asa_term_{i}:{m.get('name', i)}",
                    kind=str(m.get("source", "asa_term")),
                    description=str(m.get("name", f"term_{i}")),
                    spec={"k_eff": int(m.get("k_eff", 1))},
                    description_length=DescriptionLength(param_bits=float(m.get("k_eff", 1))),
                    provenance=Provenance(origin=str(m.get("source", "router")), op="accept"),
                )
                for i, m in enumerate(res.get("term_provenance", []))
            ]
            fs = res.get("final_stats", {})
            dl = DescriptionLength(
                param_bits=float(self.model_.total_k_eff()) if hasattr(self.model_, "total_k_eff") else None,
                data_nll_bits=float(fs["mdl_bits"]) if "mdl_bits" in fs else None,
            )
            metrics = {
                "likelihood": res.get("likelihood"),
                "controller_action": res.get("controller_action"),
                "fluid_unlocked": res.get("fluid_unlocked"),
                "n_accepted_terms": res.get("n_accepted_terms"),
                "final_stats": fs,
            }
            if "feature_keeper_audit" in res:
                metrics["feature_keeper_audit"] = res["feature_keeper_audit"]
            dl_rep = self._run_optional_deeplift_audit(
                X_train, y_train, X_val, y_val,
                X_seq_train=X_seq_train,
                discrete_seqs_train=discrete_seqs_train,
                discrete_seqs_val=discrete_seqs_val,
            )
            if dl_rep is not None:
                metrics["deeplift_proposal_report"] = dl_rep
            return AbstractionReport(
                method="PredictiveASA",
                mode="predictive",
                model=self,
                metrics=metrics,
                cost=CostReport(
                    wall_seconds=time.perf_counter() - t0,
                    n_params=int(self.model_.total_k_eff()) if hasattr(self.model_, "total_k_eff") else len(self.rules_),
                ),
                description_length=dl,
                rules=list(self.rules_),
                revision_history=rev_hist,
                provenance=Provenance(origin="san.asa.PredictiveASA", op="fit", extra={"backend": "router"}),
                backend_result=res,
            )

        # backend == "fqw"
        if teacher is None:
            raise ValueError("PredictiveASA(backend='fqw') requires `teacher` black-box callable.")
        from adversarial_self_abstractor.unified_fqw_abstractor import UnifiedFQWSelfAbstractor

        init_kw, fit_kw = resolve_fqw_kwargs(self.fqw_kwargs, self.prior, ping_pong="auto")
        init_kw, fit_kw = apply_stage_warp_to_fqw(init_kw, fit_kw, stage=self.stage, warp=self.warp)
        init_kw.setdefault("seed", self.seed)
        fit_kw.setdefault("verbose", self.verbose)
        engine = UnifiedFQWSelfAbstractor(**init_kw)

        y_tr_np = np.asarray(y_train, dtype=np.float32)
        y_va_np = np.asarray(y_val, dtype=np.float32)
        y_te_np = None if y_test is None else np.asarray(y_test, dtype=np.float32)
        x_te_t = None if X_test is None else (X_test if isinstance(X_test, torch.Tensor) else torch.as_tensor(X_test, dtype=torch.float32))
        squeeze_1d = (y_tr_np.ndim == 1)
        if squeeze_1d:
            y_tr_np = y_tr_np[:, None]
            y_va_np = y_va_np[:, None]
            if y_te_np is not None and y_te_np.ndim == 1:
                y_te_np = y_te_np[:, None]

            def _bb_wrap(xt: torch.Tensor) -> torch.Tensor:
                out = teacher(xt)
                return out.unsqueeze(-1) if out.ndim == 1 else out

            bb_eff = _bb_wrap
        else:
            bb_eff = teacher

        fqw_res = engine.fit(bb_eff, x_tr_t, y_tr_np, x_va_t, y_va_np, x_te=x_te_t, y_te=y_te_np, **fit_kw)
        self.model_ = engine
        self._fit_result = fqw_res

        # Fit pure linear readout over the discovered operator library for clean pure `predict(X)`
        Phi_tr = engine._eval_library(engine.library, x_tr_t, {})
        if Phi_tr.shape[1] == 0:
            w_read = np.zeros((0, y_tr_np.shape[1]), dtype=np.float64)
            b_read = np.mean(y_tr_np, axis=0).astype(np.float64)
        else:
            A = np.concatenate([Phi_tr.astype(np.float64), np.ones((len(Phi_tr), 1))], axis=1)
            reg = 1e-4 * np.eye(A.shape[1])
            reg[-1, -1] = 0.0
            coef = np.linalg.solve(A.T @ A + reg, A.T @ y_tr_np.astype(np.float64))
            w_read, b_read = coef[:-1], coef[-1]

        self._fqw_readout_ = (w_read, b_read, squeeze_1d)
        self.rules_ = [
            Rule(
                rule_id=getattr(op, "op_id", f"fqw_op_{i}"),
                kind=type(op).__name__,
                description=f"{type(op).__name__}({getattr(op, 'op_id', i)})",
                description_length=DescriptionLength(
                    struct_bits=float(op.struct_bits()) if hasattr(op, "struct_bits") else 10.0,
                    param_bits=float(op.effective_params()) if hasattr(op, "effective_params") else 4.0,
                ),
                provenance=Provenance(origin=getattr(op, "origin", "fqw"), op="fqw_wake_sleep"),
            )
            for i, op in enumerate(engine.library)
        ]
        val_r2 = fqw_res.get("val_r2", fqw_res.get("final_val", {}).get("r2"))
        val_mdl = fqw_res.get("val_mdl_bits", fqw_res.get("final_val", {}).get("mdl_total_bits"))
        fqw_metrics: Dict[str, Any] = {"n_operators": len(engine.library), "val_r2": val_r2, "val_mdl_bits": val_mdl}
        dl_rep = self._run_optional_deeplift_audit(
            X_train, y_train, X_val, y_val,
            X_seq_train=X_seq_train,
            discrete_seqs_train=discrete_seqs_train,
            discrete_seqs_val=discrete_seqs_val,
        )
        if dl_rep is not None:
            fqw_metrics["deeplift_proposal_report"] = dl_rep
        return AbstractionReport(
            method="PredictiveASA",
            mode="predictive",
            model=self,
            metrics=fqw_metrics,
            cost=CostReport(wall_seconds=time.perf_counter() - t0, n_params=len(self.rules_)),
            description_length=DescriptionLength(data_nll_bits=float(val_mdl) if val_mdl is not None else None),
            rules=list(self.rules_),
            provenance=Provenance(origin="san.asa.PredictiveASA", op="fit", extra={"backend": "fqw"}),
            backend_result={"engine": engine, "fit_output": fqw_res},
        )

    def predict(self, X: Any) -> Prediction:
        """Strictly pure prediction (no state mutation, no label access; enforces `.eval()`)."""
        if self.model_ is None:
            raise RuntimeError("PredictiveASA has not been fitted yet; call fit() first.")
        import torch

        xt = X if isinstance(X, torch.Tensor) else torch.as_tensor(X, dtype=torch.float32)
        if self.backend == "fqw":
            assert self._fqw_readout_ is not None
            w_read, b_read, squeeze_1d = self._fqw_readout_
            Phi = self.model_._eval_library(self.model_.library, xt, {})
            pred = (
                (Phi.astype(np.float64) @ w_read + b_read)
                if Phi.shape[1] > 0
                else np.broadcast_to(b_read, (len(xt), len(b_read))).copy()
            )
            return Prediction(mean=np.asarray(pred[:, 0] if squeeze_1d else pred, dtype=np.float64))

        if hasattr(self.model_, "eval"):
            self.model_.eval()
        with torch.no_grad():
            out = self.model_(xt).detach().cpu().numpy().astype(np.float64)
        return Prediction(mean=out)

    def get_rules(self) -> List[Rule]:
        return list(self.rules_)

    def checkpoint(self) -> Any:
        return (
            copy.deepcopy(self.model_),
            list(self.rules_),
            copy.deepcopy(self._fqw_readout_),
            list(self.revision_history_.records),
            copy.deepcopy(self._fit_result),
        )

    def rollback(self, snapshot: Any) -> None:
        m, r, ro, hist, fr = snapshot
        self.model_ = copy.deepcopy(m)
        self.rules_ = list(r)
        self._fqw_readout_ = copy.deepcopy(ro)
        self.revision_history_ = RevisionHistory(records=list(hist))
        self._fit_result = copy.deepcopy(fr)


__all__ = ["PredictiveASA", "uncertainty_from_discovery_engine"]
