"""Pure-API Backend for H-ASA Desktop GUI (`apps/hasa_desktop/backend.py`).

Consumes ONLY the public `san` API (`san.session`, `san.hasa`, `san.advisers`,
`san.visionary`, `san.eval`, `san.core`) — serving simultaneously as a standalone
end-user scientific workbench and a full-stack integration test of the SAN API.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import platform
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

import san
from san.advisers import (
    AdviserBudget,
    CompositeAdviser,
    ReasoningHelperAdviser,
    detect_heavy_tails,
)
from san.core import capabilities_of
from san.eval import evaluate_predictor_f45
from san.hasa import (
    CrystalFluidConsolidator,
    HASAOrchestrator,
    HASA_VERSION,
    MissionSpec,
    SymbolicASAWorker,
    assess_gpu_headroom,
)
from san.session import MulticlassSAN, SANSession, SessionBudget
from san.visionary import AdviceDeviationAdviser, VisionaryAdviser


BUILTIN_PRESETS: Dict[str, Dict[str, str]] = {
    "ising_quadratic": {
        "name": "Ising / Galileo Even Quadratic (BUG-002)",
        "description": "Pure even-symmetry quadratic law y = -1.5*x0^2 - 1.0*x1^2 + noise (zero linear marginals).",
        "task_hint": "regression",
    },
    "gravity_knee": {
        "name": "14-Decade Gravity Scale-Break Knee (BUG-003)",
        "description": "Continuous piecewise-linear transition y = 0.5*log_gbar + 0.5*max(0, log_gbar + 10.0) + noise.",
        "task_hint": "regression",
    },
    "binary_minigo": {
        "name": "Binary Win Classification {0, 1} (BUG-001)",
        "description": "Logistic binary classification with calibrated probabilities in (0, 1) and Bernoulli-BCE MDL.",
        "task_hint": "binary",
    },
    "multiclass_shapes": {
        "name": "3-Class Label-Invariant Classification (MulticlassSAN)",
        "description": "3-class One-vs-Rest Kraft-gated symbolic classifier invariant to class relabeling.",
        "task_hint": "multiclass",
    },
    "heavy_tail_f44": {
        "name": "Heavy-Tail Outliers -> F44 Auto-Hardening",
        "description": "Linear + quadratic signal corrupted by extreme -12 sigma outliers triggering ReasoningHelper F44.",
        "task_hint": "regression",
    },
}


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _format_rule_formula(kind: str, indices: Sequence[int], params: Dict[str, Any], names: Sequence[str]) -> str:
    def _nm(i: int) -> str:
        return names[i] if 0 <= i < len(names) else f"x{i}"

    if kind == "linear":
        return _nm(indices[0])
    if kind == "square":
        return f"{_nm(indices[0])}^2"
    if kind == "abs":
        return f"|{_nm(indices[0])}|"
    if kind == "hinge_pos":
        k = _safe_float(params.get("knot", params.get("threshold", 0.0)))
        sign = "-" if k >= 0 else "+"
        return f"max(0, {_nm(indices[0])} {sign} {abs(k):.3g})"
    if kind == "threshold":
        t = _safe_float(params.get("threshold", 0.0))
        return f"I({_nm(indices[0])} > {t:.3g})"
    if kind == "abs_diff":
        return f"|{_nm(indices[0])} - {_nm(indices[1])}|"
    if kind == "pair_prod":
        return f"{_nm(indices[0])}*{_nm(indices[1])}"
    if kind == "corr_diff":
        return f"0.5*({_nm(indices[0])} - {_nm(indices[1])})"
    return f"{kind}({','.join(_nm(i) for i in indices)})"


def _build_svg_parity_plot(y_true: np.ndarray, y_pred: np.ndarray, *, task: str) -> str:
    """Generate a crisp zero-dependency inline SVG parity / probability diagnostic plot."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    w, h, pad = 420, 270, 42
    if len(yt) == 0:
        return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg"></svg>'

    # Deterministic downsample to <= 240 points for crisp SVG rendering
    if len(yt) > 240:
        idx = np.linspace(0, len(yt) - 1, 240, dtype=np.int64)
        yt, yp = yt[idx], yp[idx]

    if task == "binary":
        # Score distribution histogram by class 0 vs class 1
        bins = np.linspace(0.0, 1.0, 11)
        h0, _ = np.histogram(yp[yt < 0.5], bins=bins)
        h1, _ = np.histogram(yp[yt >= 0.5], bins=bins)
        ymax = max(int(np.max(h0)), int(np.max(h1)), 1)
        plot_w, plot_h = w - 2 * pad, h - 2 * pad
        bw = plot_w / 10.0
        bars = []
        for i in range(10):
            x0 = pad + i * bw + 2
            bh0 = (h0[i] / ymax) * plot_h
            bh1 = (h1[i] / ymax) * plot_h
            bars.append(f'<rect x="{x0:.1f}" y="{pad + plot_h - bh0:.1f}" width="{bw*0.44:.1f}" height="{bh0:.1f}" fill="#60a5fa" opacity="0.82"/>')
            bars.append(f'<rect x="{x0 + bw*0.46:.1f}" y="{pad + plot_h - bh1:.1f}" width="{bw*0.44:.1f}" height="{bh1:.1f}" fill="#34d399" opacity="0.82"/>')
        return (
            f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" class="san-svg">'
            f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>'
            f'<text x="{w/2:.0f}" y="20" text-anchor="middle" fill="#e2e8f0" font-size="12" font-family="sans-serif">Predicted Probability Distribution (Blue: y=0, Green: y=1)</text>'
            f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#475569"/>'
            f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#475569"/>'
            + "".join(bars)
            + f'<text x="{pad}" y="{h-14}" fill="#94a3b8" font-size="10">0.0</text>'
            + f'<text x="{w/2:.0f}" y="{h-14}" text-anchor="middle" fill="#94a3b8" font-size="10">Predicted P(y=1)</text>'
            + f'<text x="{w-pad}" y="{h-14}" text-anchor="end" fill="#94a3b8" font-size="10">1.0</text>'
            + "</svg>"
        )

    lo = float(min(np.min(yt), np.min(yp)))
    hi = float(max(np.max(yt), np.max(yp)))
    span = max(hi - lo, 1e-6)
    lo -= 0.05 * span
    hi += 0.05 * span
    span = hi - lo
    plot_w, plot_h = w - 2 * pad, h - 2 * pad

    def _sx(v: float) -> float:
        return pad + ((v - lo) / span) * plot_w

    def _sy(v: float) -> float:
        return pad + plot_h - ((v - lo) / span) * plot_h

    pts = "".join(
        f'<circle cx="{_sx(float(a)):.1f}" cy="{_sy(float(b)):.1f}" r="2.7" fill="#38bdf8" opacity="0.72"/>'
        for a, b in zip(yt, yp)
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" class="san-svg">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#0f172a"/>'
        f'<text x="{w/2:.0f}" y="20" text-anchor="middle" fill="#e2e8f0" font-size="12" font-family="sans-serif">Locked Test Parity (Predicted vs. Actual)</text>'
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#475569"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#475569"/>'
        f'<line x1="{_sx(lo):.1f}" y1="{_sy(lo):.1f}" x2="{_sx(hi):.1f}" y2="{_sy(hi):.1f}" stroke="#f59e0b" stroke-dasharray="4,3" stroke-width="1.3"/>'
        + pts
        + f'<text x="{w/2:.0f}" y="{h-10}" text-anchor="middle" fill="#94a3b8" font-size="10">Actual y ({lo:.2g} .. {hi:.2g})</text>'
        + f'<text x="14" y="{h/2:.0f}" text-anchor="middle" fill="#94a3b8" font-size="10" transform="rotate(-90 14 {h/2:.0f})">Predicted y</text>'
        + "</svg>"
    )


def _detect_compute_node() -> Dict[str, Any]:
    gpu_name: Optional[str] = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=1.5, check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpu_name = proc.stdout.strip().splitlines()[0].strip()
    except Exception:
        gpu_name = None
    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_count": int(os.cpu_count() or 1),
        "gpu": gpu_name,
        "python": platform.python_version(),
    }


class HASADesktopBackend:
    """Stateful desktop workbench controller built strictly over the public `san` API."""

    def __init__(self) -> None:
        self.dataset_name: str = ""
        self.feature_names: List[str] = []
        self.target_name: str = "y"
        self.task_type: str = "regression"  # "regression" | "binary" | "multiclass"
        self.X_train: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.X_val: Optional[np.ndarray] = None
        self.y_val: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.heavy_tail_info: Dict[str, Any] = {}
        self.csv_warnings: List[str] = []
        self.csv_columns: List[str] = []

        # Active model handles
        self.engine_mode: str = "san_session"  # "san_session" | "multiclass" | "hasa_orchestrator"
        self.session: Optional[SANSession] = None
        self.multiclass_model: Optional[MulticlassSAN] = None
        self.orchestrator: Optional[HASAOrchestrator] = None
        self.last_hasa_report: Optional[Dict[str, Any]] = None
        self.last_run_wall: float = 0.0
        self.last_config: Dict[str, Any] = {}

    def get_system_info(self) -> Dict[str, Any]:
        gpu_st = assess_gpu_headroom(neural_residue_mode="auto", emit_warning=False)
        return {
            "san_version": san.__version__,
            "san_contract_version": san.SAN_CONTRACT_VERSION,
            "hasa_version": HASA_VERSION,
            "compute_node": _detect_compute_node(),
            "gpu_headroom": gpu_st.to_dict(),
            "presets": BUILTIN_PRESETS,
            "has_dataset": self.X_train is not None,
            "dataset_name": self.dataset_name,
            "task_type": self.task_type,
        }

    def _split_and_store(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: List[str],
        target_name: str,
        dataset_name: str,
        task_type: str,
        seed: int = 42,
        warnings: Optional[List[str]] = None,
        csv_columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        n = len(X)
        if n < 30:
            raise ValueError(f"Dataset must have at least 30 rows for train/val/test splitting, got {n}")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_tr = int(round(0.55 * n))
        n_va = int(round(0.25 * n))
        i_tr = perm[:n_tr]
        i_va = perm[n_tr : n_tr + n_va]
        i_te = perm[n_tr + n_va :]

        self.X_train, self.y_train = X[i_tr], y[i_tr]
        self.X_val, self.y_val = X[i_va], y[i_va]
        self.X_test, self.y_test = X[i_te], y[i_te]
        self.feature_names = list(feature_names)
        self.target_name = str(target_name)
        self.dataset_name = str(dataset_name)
        self.task_type = str(task_type)
        self.heavy_tail_info = detect_heavy_tails(np.nan_to_num(self.X_train, nan=0.0))
        self.csv_warnings = list(warnings or [])
        self.csv_columns = list(csv_columns) if csv_columns is not None else (list(feature_names) + [str(target_name)])

        # Reset active models
        self.session = None
        self.multiclass_model = None
        self.orchestrator = None
        self.last_hasa_report = None

        return self.dataset_summary()

    def dataset_summary(self) -> Dict[str, Any]:
        if self.X_train is None or self.y_train is None:
            return {"has_dataset": False}
        n_nan = int(np.isnan(self.X_train).sum())
        return _json_safe({
            "has_dataset": True,
            "dataset_name": self.dataset_name,
            "task_type": self.task_type,
            "target_name": self.target_name,
            "feature_names": self.feature_names,
            "n_features": int(self.X_train.shape[1]),
            "n_train": int(len(self.X_train)),
            "n_val": int(len(self.X_val)) if self.X_val is not None else 0,
            "n_test": int(len(self.X_test)) if self.X_test is not None else 0,
            "n_train_nans": n_nan,
            "heavy_tail": self.heavy_tail_info,
            "warnings": self.csv_warnings,
            "csv_columns": self.csv_columns,
        })

    def load_preset(self, preset_id: str, *, seed: int = 42) -> Dict[str, Any]:
        if preset_id not in BUILTIN_PRESETS:
            raise ValueError(f"Unknown preset_id={preset_id!r}; expected one of {sorted(BUILTIN_PRESETS)}")
        rng = np.random.default_rng(int(seed))
        if preset_id == "ising_quadratic":
            n, d = 800, 8
            X = rng.uniform(-2.0, 2.0, size=(n, d))
            y = -1.5 * (X[:, 0] ** 2) - 1.0 * (X[:, 1] ** 2) + rng.normal(0.0, 0.08, size=n)
            names = [f"h_{j}" for j in range(d)]
            return self._split_and_store(X, y, feature_names=names, target_name="E0", dataset_name="Ising Even Quadratic", task_type="regression", seed=seed)

        if preset_id == "gravity_knee":
            n, d = 900, 5
            X = rng.normal(0.0, 1.0, size=(n, d))
            X[:, 0] = rng.uniform(-12.5, -5.0, size=n)
            y = 0.5 * X[:, 0] + 0.5 * np.maximum(0.0, X[:, 0] + 10.0) + rng.normal(0.0, 0.05, size=n)
            names = ["log10_gbar", "log10_R", "log10_M", "noise_1", "noise_2"]
            return self._split_and_store(X, y, feature_names=names, target_name="log10_gobs", dataset_name="14-Decade Gravity Knee", task_type="regression", seed=seed)

        if preset_id == "binary_minigo":
            n, d = 1200, 8
            X = rng.normal(0.0, 1.0, size=(n, d))
            logits = 2.4 * X[:, 0] - 2.1 * X[:, 1] + 1.1 * (X[:, 0] * X[:, 1])
            probs = 1.0 / (1.0 + np.exp(-logits))
            y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(np.float64)
            names = ["stone_diff", "liberty_diff", "center_ctrl", "atari_flag", "ko_flag", "noise_a", "noise_b", "noise_c"]
            return self._split_and_store(X, y, feature_names=names, target_name="black_win", dataset_name="Binary Win {0,1}", task_type="binary", seed=seed)

        if preset_id == "multiclass_shapes":
            n, d = 900, 6
            X = rng.normal(0.0, 1.0, size=(n, d))
            scores = np.column_stack([2.5 * X[:, 0], 2.5 * X[:, 1], -2.0 * (X[:, 0] + X[:, 1])])
            y = np.array(["alpha", "beta", "gamma"], dtype=object)[np.argmax(scores + rng.normal(0, 0.35, scores.shape), axis=1)]
            names = [f"feat_{j}" for j in range(d)]
            return self._split_and_store(X, y, feature_names=names, target_name="regime_class", dataset_name="3-Class Regimes", task_type="multiclass", seed=seed)

        # heavy_tail_f44
        n, d = 800, 6
        X = rng.normal(0.0, 1.0, size=(n, d))
        X[:10, 0] = -12.0  # extreme heavy-tail covariate spikes
        y = 1.8 * np.clip(X[:, 0], -4.0, 4.0) - 0.9 * X[:, 1] + rng.normal(0.0, 0.2, size=n)
        y[10:18] += 18.0  # extreme heavy-tail residual spikes
        names = [f"sensor_{j}" for j in range(d)]
        return self._split_and_store(X, y, feature_names=names, target_name="target_y", dataset_name="Heavy-Tail Outliers (F44)", task_type="regression", seed=seed)

    def load_csv_text(
        self,
        csv_text: str,
        *,
        target_col: Optional[str] = None,
        dataset_name: str = "Uploaded CSV",
        seed: int = 42,
    ) -> Dict[str, Any]:
        reader = csv.reader(io.StringIO(csv_text.strip()))
        rows = [r for r in reader if any(cell.strip() for cell in r)]
        if len(rows) < 32:
            raise ValueError("CSV must contain a header plus at least 31 data rows.")
        header = [c.strip() for c in rows[0]]
        if len(header) < 2:
            raise ValueError("CSV must have at least 1 feature column and 1 target column.")
        if target_col is not None and str(target_col).strip() != "":
            if target_col not in header:
                raise ValueError(f"Requested target_col={target_col!r} not found in CSV header {header}")
            t_idx = header.index(target_col)
        else:
            t_idx = len(header) - 1
        f_indices = [i for i in range(len(header)) if i != t_idx]
        f_names = [header[i] for i in f_indices]
        t_name = header[t_idx]

        X_rows: List[List[float]] = []
        y_raw: List[str] = []
        dropped_malformed = 0
        dropped_missing_target = 0
        non_numeric_counts = [0] * len(f_indices)
        missing_tokens = {"", "nan", "na", "null", "none"}

        for r in rows[1:]:
            if len(r) != len(header):
                dropped_malformed += 1
                continue
            y_cell = r[t_idx].strip()
            if y_cell.lower() in missing_tokens:
                dropped_missing_target += 1
                continue
            vals = []
            for pos, fi in enumerate(f_indices):
                cell = r[fi].strip()
                if cell.lower() in missing_tokens:
                    vals.append(float("nan"))
                else:
                    try:
                        vals.append(float(cell))
                    except ValueError:
                        non_numeric_counts[pos] += 1
                        vals.append(float("nan"))
            X_rows.append(vals)
            y_raw.append(y_cell)

        if len(X_rows) < 30:
            raise ValueError(
                f"CSV has only {len(X_rows)} valid rows after dropping {dropped_malformed} malformed "
                f"and {dropped_missing_target} missing-target rows (minimum 30 required)."
            )

        X = np.asarray(X_rows, dtype=np.float64)
        warnings_list: List[str] = []
        if dropped_malformed > 0:
            warnings_list.append(f"Dropped {dropped_malformed} malformed row(s) with mismatched column count.")
        if dropped_missing_target > 0:
            warnings_list.append(f"Dropped {dropped_missing_target} row(s) with missing target value.")
        all_nan_cols = [f_names[i] for i in range(len(f_names)) if bool(np.all(np.isnan(X[:, i])))]
        if all_nan_cols:
            warnings_list.append(
                f"Feature column(s) {all_nan_cols} contain only missing/non-numeric values (all NaN)."
            )
        partial_non_num = [
            f_names[i]
            for i, cnt in enumerate(non_numeric_counts)
            if cnt > 0 and f_names[i] not in all_nan_cols
        ]
        if partial_non_num:
            warnings_list.append(
                f"Coerced non-numeric cell(s) to NaN in feature column(s): {partial_non_num}."
            )

        # Auto-detect target type: binary {0,1}, multiclass strings/small ints, or continuous regression
        all_numeric = True
        y_num: List[float] = []
        for s in y_raw:
            try:
                v = float(s)
                if not math.isfinite(v):
                    raise ValueError("non-finite")
                y_num.append(v)
            except ValueError:
                all_numeric = False
                break

        if not all_numeric:
            y = np.asarray(y_raw, dtype=object)
            uniq = np.unique(y)
            if len(uniq) == 2:
                y = (y == uniq[1]).astype(np.float64)
                task_type = "binary"
            else:
                task_type = "multiclass"
        else:
            y_arr = np.asarray(y_num, dtype=np.float64)
            uniq = np.unique(y_arr[np.isfinite(y_arr)])
            if len(uniq) <= 2 and all(abs(u) <= 1e-12 or abs(u - 1.0) <= 1e-12 for u in uniq):
                y = y_arr
                task_type = "binary"
            elif 3 <= len(uniq) <= 10 and all(abs(u - round(u)) <= 1e-9 for u in uniq) and len(y_arr) >= 60:
                y = y_arr.astype(np.int64)
                task_type = "multiclass"
            else:
                y = y_arr
                task_type = "regression"

        return self._split_and_store(
            X,
            y,
            feature_names=f_names,
            target_name=t_name,
            dataset_name=dataset_name,
            task_type=task_type,
            seed=seed,
            warnings=warnings_list,
            csv_columns=header,
        )

    def _build_adviser(self, cfg: Dict[str, Any]):
        advs = []
        if bool(cfg.get("use_reasoning_helper", True)):
            advs.append(ReasoningHelperAdviser())
        if bool(cfg.get("use_visionary", False)):
            advs.append(
                AdviceDeviationAdviser(
                    VisionaryAdviser(only_on_stall=True, seed=int(cfg.get("seed", 42))),
                    deviation_mode="lazy_on_stall",
                    seed=int(cfg.get("seed", 42)),
                )
            )
        if not advs:
            return None
        if len(advs) == 1:
            return advs[0]
        return CompositeAdviser(advs, name="hasa_desktop_advisers")

    def configure_and_run(self, cfg: Dict[str, Any], *, step_only: bool = False) -> Dict[str, Any]:
        if self.X_train is None or self.y_train is None or self.X_val is None or self.y_val is None:
            raise RuntimeError("Load a preset or CSV dataset before running.")

        t0 = time.perf_counter()
        self.last_config = dict(cfg)
        mode = str(cfg.get("engine_mode", "auto"))
        if mode == "auto":
            mode = "multiclass" if self.task_type == "multiclass" else "san_session"
        if self.task_type == "multiclass" and mode != "multiclass":
            mode = "multiclass"
        self.engine_mode = mode

        seed = int(cfg.get("seed", 42))
        max_rounds = int(cfg.get("max_rounds", 10))
        max_wall_seconds = float(np.clip(float(cfg.get("max_wall_seconds", 60.0)), 5.0, 3600.0))
        kraft_alpha = float(cfg.get("kraft_alpha", 0.05))
        strategy: Dict[str, Any] = {
            "interaction_order": int(cfg.get("interaction_order", 2)),
            "max_candidates": int(cfg.get("max_candidates", 48)),
            "max_stall_rounds": int(cfg.get("max_stall_rounds", 4)),
            "pair_corr_floor": float(cfg.get("pair_corr_floor", 0.08)),
            "ridge_alpha": float(cfg.get("ridge_alpha", 1e-2)),
            "enable_hinge_pairs": bool(cfg.get("enable_hinge_pairs", False)),
            "enable_odd_primitives": bool(cfg.get("enable_odd_primitives", False)),
            "enable_prune_replace": bool(cfg.get("enable_prune_replace", False)),
            "rich_primitives": bool(cfg.get("rich_primitives", False)),
            "robust_loss": cfg.get("robust_loss") or None,
            "robust_df": float(cfg.get("robust_df", 4.0)),
        }
        target_chart = str(cfg.get("target_chart", "raw"))

        if mode == "multiclass":
            self.session = None
            self.orchestrator = None
            self.multiclass_model = MulticlassSAN(
                self.X_train, self.y_train, self.X_val, self.y_val,
                strategy=strategy,
                budget=SessionBudget(max_rounds=max_rounds, max_wall_seconds=max_wall_seconds),
                feature_names=self.feature_names,
                kraft_alpha=kraft_alpha,
                seed=seed,
            )
            self.multiclass_model.run(max_rounds=1 if step_only else max_rounds)

        elif mode == "hasa_orchestrator":
            self.multiclass_model = None
            # Split X_val into val_screen and val_confirm for Tier-0 isolation
            n_va = len(self.y_val)
            split_k = max(10, int(round(0.65 * n_va)))
            X_sc, y_sc = self.X_val[:split_k], self.y_val[:split_k]
            X_cf, y_cf = self.X_val[split_k:], self.y_val[split_k:]

            mission = MissionSpec(
                mission_name=f"desktop_{self.dataset_name}",
                objective=f"Autonomous H-ASA discovery on {self.dataset_name}",
                kraft_alpha=kraft_alpha,
                max_cycles=max(1, min(6, int(cfg.get("max_cycles", 3)))),
                eki_resistance_bits=float(cfg.get("eki_resistance_bits", 2.0)),
                maintain_prior_independent_shadow=bool(cfg.get("maintain_prior_independent_shadow", True)),
                enable_active_doubt=bool(cfg.get("enable_active_doubt", True)),
                enable_oos_tail_guard=bool(cfg.get("enable_oos_tail_guard", True)),
                student_t_nu=(5.0 if strategy["robust_loss"] == "student_t" else None),
            )
            inner_sess = SANSession(
                self.X_train, self.y_train, X_sc, y_sc,
                adviser=self._build_adviser(cfg),
                strategy=strategy,
                budget=SessionBudget(max_rounds=max_rounds, max_wall_seconds=max_wall_seconds),
                feature_names=self.feature_names,
                kraft_alpha=kraft_alpha,
                target_chart=target_chart,
                seed=seed,
            )
            self.session = inner_sess
            worker = SymbolicASAWorker(inner_sess, rounds_per_dispatch=max(2, max_rounds // 2))
            delivery_mode = str(cfg.get("delivery_mode", "both")).strip().lower()
            neural_residue_mode = str(cfg.get("neural_residue_mode", "auto")).strip().lower()
            progressive_ladder = bool(cfg.get("progressive_primitive_ladder", True))
            self.orchestrator = HASAOrchestrator(
                mission,
                X_train=self.X_train, y_train=self.y_train,
                X_screen=X_sc, y_screen=y_sc,
                X_confirm=X_cf, y_confirm=y_cf,
                asa_worker=worker,
                consolidator=CrystalFluidConsolidator(),
                delivery_mode=delivery_mode,
                neural_residue_mode=neural_residue_mode,
                progressive_primitive_ladder=progressive_ladder,
                adaptive_fluid_width=True,
            )
            rep = self.orchestrator.run()
            self.last_hasa_report = rep.to_dict() if hasattr(rep, "to_dict") else {
                "champion_name": rep.champion_name,
                "champion_role": rep.champion_role,
                "cycles_completed": rep.cycles_completed,
                "stop_reason": rep.stop_reason,
                "hasa_version": rep.hasa_version,
                "prior_independent_shadow_name": rep.prior_independent_shadow_name,
                "n_active_doubt_events": len(rep.active_doubt_events),
                "delivery_mode": rep.delivery_mode,
                "gpu_status": rep.gpu_status,
                "warnings": list(rep.warnings),
            }

        else:  # san_session
            self.multiclass_model = None
            self.orchestrator = None
            self.last_hasa_report = None
            need_new = (
                self.session is None
                or bool(cfg.get("reset", False))
                or (not step_only and self.session.status in ("COMPLETED", "STOPPED_BUDGET"))
            )
            if need_new:
                self.session = SANSession(
                    self.X_train, self.y_train, self.X_val, self.y_val,
                    adviser=self._build_adviser(cfg),
                    strategy=strategy,
                    budget=SessionBudget(max_rounds=max_rounds, max_wall_seconds=max_wall_seconds),
                    feature_names=self.feature_names,
                    kraft_alpha=kraft_alpha,
                    target_chart=target_chart,
                    seed=seed,
                )
            if step_only:
                if self.session.status in ("READY", "RUNNING"):
                    self.session.step()
            else:
                self.session.run(max_rounds=max_rounds)

        self.last_run_wall = time.perf_counter() - t0
        return self.get_results()

    def get_results(self) -> Dict[str, Any]:
        if self.X_test is None or self.y_test is None:
            return {"has_model": False}

        if self.engine_mode == "multiclass" and self.multiclass_model is not None:
            mc = self.multiclass_model
            test_m = mc.evaluate_test(self.X_test, self.y_test)
            dl = mc.description_length((self.X_test, self.y_test))
            rules_out = [
                {
                    "rule_id": r.rule_id,
                    "kind": r.kind,
                    "formula": r.description,
                    "weight": round(float(r.weight or 0.0), 5),
                    "struct_bits": round(float(r.description_length.struct_bits), 2) if r.description_length else 0.0,
                    "origin": r.provenance.origin if r.provenance else "autonomous",
                }
                for r in mc.get_rules()
            ]
            return _json_safe({
                "has_model": True,
                "engine_mode": "multiclass",
                "task": "multiclass",
                "wall_seconds": round(self.last_run_wall, 4),
                "capabilities": capabilities_of(mc),
                "equation": f"One-vs-Rest MulticlassSAN ({len(mc.classes_)} classes: {mc.classes_.tolist()})",
                "rules": rules_out,
                "test_metrics": test_m,
                "description_length": {
                    "struct_bits": dl.struct_bits,
                    "param_bits": dl.param_bits,
                    "data_nll_bits": dl.data_nll_bits,
                },
                "svg_plot": "",
                "checkpoints": [],
                "interventions": [],
            })

        if self.engine_mode == "hasa_orchestrator" and self.orchestrator is not None:
            orch = self.orchestrator
            pred_te = orch.predict(self.X_test)
            pred_c_te = orch.predict_crystal(self.X_test)
            parts_te = orch.predict_components(self.X_test)
            test_m = evaluate_predictor_f45(orch, self.X_test, self.y_test, task=self.task_type)
            crystal_m = evaluate_predictor_f45(
                lambda X_in: orch.predict_crystal(X_in),
                self.X_test,
                self.y_test,
                task=self.task_type,
            )
            sess = self.session
            nr_model = getattr(orch, "_neural_residue_model", None)
            rules_out = []
            eq_terms = []
            if nr_model is not None and len(nr_model.active_features) > 0:
                eq_terms.append(f"{float(nr_model._crystal_bias):+.4f}")
                for sp, w in zip(nr_model.active_features, nr_model._crystal_weights):
                    fm = _format_rule_formula(sp.kind, sp.indices, sp.params, self.feature_names)
                    eq_terms.append(f"{float(w):+.4f}*std({fm})")
                    rules_out.append({
                        "rule_id": sp.feature_id,
                        "kind": sp.kind,
                        "formula": fm,
                        "weight": round(float(w), 5),
                        "struct_bits": round(float(sp.struct_bits), 2),
                        "origin": sp.origin,
                    })
            elif sess is not None:
                eq_terms.append(f"{sess.bias_:+.4f}")
                for sp, w in zip(sess.active_features, sess.weights_):
                    fm = _format_rule_formula(sp.kind, sp.indices, sp.params, self.feature_names)
                    eq_terms.append(f"{float(w):+.4f}*{fm}")
                    rules_out.append({
                        "rule_id": sp.feature_id,
                        "kind": sp.kind,
                        "formula": fm,
                        "weight": round(float(w), 5),
                        "struct_bits": round(float(sp.struct_bits), 2),
                        "origin": sp.origin,
                    })
            fluid_alpha = float(parts_te.get("fluid_alpha", 0.0))
            fluid_retained = bool(parts_te.get("fluid_retained", False))
            eq_core = " ".join(eq_terms) if eq_terms else "H-ASA Champion"
            if fluid_retained and orch.delivery_mode != "crystal_only":
                eq_str = f"{self.target_name} = [Crystal: {eq_core}] + {fluid_alpha:.3f} * Fluid_NN(x, Phi_C)"
            else:
                eq_str = f"{self.target_name} = {eq_core}"
            nr_rep = getattr(orch, "_neural_residue_report", None)
            svg = _build_svg_parity_plot(self.y_test, pred_te.mean, task=self.task_type)
            return _json_safe({
                "has_model": True,
                "engine_mode": "hasa_orchestrator",
                "delivery_mode": orch.delivery_mode,
                "task": self.task_type,
                "wall_seconds": round(self.last_run_wall, 4),
                "capabilities": capabilities_of(orch),
                "equation": eq_str,
                "rules": rules_out,
                "test_metrics": test_m,
                "crystal_metrics": crystal_m,
                "fluid_alpha": fluid_alpha,
                "fluid_retained": fluid_retained,
                "gpu_status": None if orch.gpu_status is None else orch.gpu_status.to_dict(),
                "warnings": list(getattr(orch, "_warnings", [])),
                "neural_residue_summary": (
                    None
                    if nr_rep is None
                    else {
                        "final_fluid_alpha": nr_rep.get("final_fluid_alpha"),
                        "final_fluid_retained": nr_rep.get("final_fluid_retained"),
                        "final_interpretable_coverage_var": nr_rep.get("final_interpretable_coverage_var"),
                        "round_trace": [
                            {
                                "round": r.get("round_idx"),
                                "stage": r.get("primitive_stage"),
                                "hidden_dim": r.get("fluid_hidden_dim_used"),
                                "crystal_r2": r.get("confirm_crystal_r2"),
                                "joint_r2": r.get("confirm_joint_r2"),
                                "alpha": r.get("fluid_alpha_active"),
                                "gpu_mb": r.get("gpu_allocated_mb"),
                            }
                            for r in nr_rep.get("rounds", [])
                        ],
                    }
                ),
                "hasa_report": self.last_hasa_report,
                "svg_plot": svg,
                "checkpoints": sess.list_checkpoints() if sess is not None else [],
                "interventions": [iv.to_dict() for iv in sess.intervention_log[-10:]] if sess is not None else [],
            })

        if self.session is not None:
            sess = self.session
            pred_te = sess.predict(self.X_test)
            test_m = sess.evaluate_test(self.X_test, self.y_test)
            dl = sess.description_length((self.X_test, self.y_test))
            eq_terms = [f"{sess.bias_:+.4f}"]
            rules_out = []
            for sp, w in zip(sess.active_features, sess.weights_):
                fm = _format_rule_formula(sp.kind, sp.indices, sp.params, self.feature_names)
                eq_terms.append(f"{float(w):+.4f}*{fm}")
                rules_out.append({
                    "rule_id": sp.feature_id,
                    "kind": sp.kind,
                    "formula": fm,
                    "weight": round(float(w), 5),
                    "struct_bits": round(float(sp.struct_bits), 2),
                    "origin": sp.origin,
                })
            lhs = f"logit(P({self.target_name}=1))" if sess.task == "binary" else self.target_name
            svg = _build_svg_parity_plot(self.y_test, pred_te.mean, task=sess.task)
            return _json_safe({
                "has_model": True,
                "engine_mode": "san_session",
                "task": sess.task,
                "status": sess.status,
                "round_idx": sess.round_idx,
                "strategy": dict(sess.strategy),
                "wall_seconds": round(self.last_run_wall, 4),
                "capabilities": capabilities_of(sess),
                "equation": f"{lhs} = " + " ".join(eq_terms),
                "rules": rules_out,
                "test_metrics": test_m,
                "val_audit": sess.audit_validation_splits(),
                "description_length": {
                    "struct_bits": dl.struct_bits,
                    "param_bits": dl.param_bits,
                    "data_nll_bits": dl.data_nll_bits,
                },
                "cumulative_candidates_tested": sess.cumulative_candidates_tested,
                "svg_plot": svg,
                "checkpoints": sess.list_checkpoints(),
                "interventions": [iv.to_dict() for iv in sess.intervention_log[-10:]],
            })

        return {"has_model": False}

    def run_null_control(self, *, seed: int = 999) -> Dict[str, Any]:
        """Run matched permuted-target GIGO null control through the exact same pipeline."""
        if self.X_train is None or self.y_train is None or self.X_val is None or self.y_val is None:
            raise RuntimeError("Load a dataset first.")
        rng = np.random.default_rng(int(seed))
        y_tr_p = rng.permutation(self.y_train)
        y_va_p = rng.permutation(self.y_val)
        cfg = dict(self.last_config)
        if self.task_type == "multiclass":
            mc = MulticlassSAN(
                self.X_train, y_tr_p, self.X_val, y_va_p,
                budget=SessionBudget(max_rounds=6), kraft_alpha=float(cfg.get("kraft_alpha", 0.05)), seed=seed,
            ).run()
            n_fp = len(mc.get_rules())
            return {"task": "multiclass", "false_discoveries": n_fp, "passed": n_fp == 0}

        sn = SANSession(
            self.X_train, y_tr_p, self.X_val, y_va_p,
            strategy={"interaction_order": int(cfg.get("interaction_order", 2)), "max_candidates": 48},
            budget=SessionBudget(max_rounds=6),
            kraft_alpha=float(cfg.get("kraft_alpha", 0.05)),
            seed=seed,
        )
        sn.run()
        n_fp = len(sn.active_features)
        return {
            "task": sn.task,
            "false_discoveries": n_fp,
            "passed": n_fp == 0,
            "candidates_tested": sn.cumulative_candidates_tested,
        }

    def predict_rows(self, rows: Sequence[Sequence[float]]) -> Dict[str, Any]:
        X_new = np.atleast_2d(np.asarray(rows, dtype=np.float64))
        if self.X_train is not None and X_new.shape[1] != self.X_train.shape[1]:
            raise ValueError(f"Expected {self.X_train.shape[1]} features per row, got {X_new.shape[1]}")
        if self.engine_mode == "multiclass" and self.multiclass_model is not None:
            ps = self.multiclass_model.predict_structured(X_new)
            return _json_safe({"labels": ps.mean, "probs": ps.probs, "classes": self.multiclass_model.classes_})
        if self.engine_mode == "hasa_orchestrator" and self.orchestrator is not None:
            p = self.orchestrator.predict(X_new)
            parts = self.orchestrator.predict_components(X_new)
            std = p.uncertainty.resolved_std() if p.uncertainty is not None else None
            return _json_safe({
                "mean": p.mean,
                "crystal_mean": parts["y_crystal"],
                "fluid_residual": parts["y_fluid"],
                "fluid_alpha": parts["fluid_alpha"],
                "fluid_retained": parts["fluid_retained"],
                "delivery_mode": self.orchestrator.delivery_mode,
                "probs": p.probs,
                "std": std,
            })
        if self.session is not None:
            p = self.session.predict(X_new)
            std = p.uncertainty.resolved_std() if p.uncertainty is not None else None
            return _json_safe({"mean": p.mean, "probs": p.probs, "std": std})
        raise RuntimeError("No trained model yet; run discovery first.")

    def create_checkpoint(self, label: str) -> Dict[str, Any]:
        if self.session is None:
            raise RuntimeError("Checkpoints require an active SANSession.")
        cid = self.session.checkpoint(label or None)
        return {"checkpoint_id": cid, "checkpoints": self.session.list_checkpoints()}

    def rollback_checkpoint(self, checkpoint_id: str) -> Dict[str, Any]:
        if self.session is None:
            raise RuntimeError("Rollback requires an active SANSession.")
        self.session.rollback(checkpoint_id)
        return self.get_results()

    def export_session_json(self) -> str:
        if self.session is None:
            raise RuntimeError("Save requires an active SANSession.")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "session.json"
            self.session.save(p)
            return p.read_text(encoding="utf-8")

    def import_session_json(self, json_text: str) -> Dict[str, Any]:
        if self.X_train is None or self.y_train is None or self.X_val is None or self.y_val is None:
            raise RuntimeError("Load matching dataset before importing a session JSON.")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "session.json"
            p.write_text(json_text, encoding="utf-8")
            self.session = SANSession.load(
                p, X_train=self.X_train, y_train=self.y_train, X_val=self.X_val, y_val=self.y_val
            )
            self.engine_mode = "san_session"
            self.multiclass_model = None
            self.orchestrator = None
        return self.get_results()
