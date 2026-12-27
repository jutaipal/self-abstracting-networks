"""Paired Rung 1 scores. Only this evaluator consumes intervention truth."""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


class PairedInterventions(dict):
    """Keep the existing (positive, negative, mean effect) tuple interface."""
    def __init__(self):
        super().__init__()
        self.total = {}
        self.direct = {}

    def add(self, k, pos, neg, delta_occ, betas):
        # An insertion can change other occupancies even when betas[k] == 0.
        self[k] = (pos, neg, float(np.mean(delta_occ @ betas)))
        delta = np.asarray(delta_occ, dtype=np.float64)
        self.total[k] = delta @ betas
        self.direct[k] = delta[:, k] * betas[k]


@dataclass
class EvalMetrics:
    rare_rec_frac: float
    rare_mean_ratio: float
    null_rms: float
    test_r2: float
    train_sec: float
    legacy_rare_rec_frac: float
    null_error_rms: float
    relative_errors: Tuple[float, ...]

    def paired_fields(self):
        """Additional per-run diagnostics in rare_ids order."""
        return {
            "legacy_rare_rec_frac": round(self.legacy_rare_rec_frac, 4),
            "null_error_rms": round(self.null_error_rms, 8),
            "relative_errors": self.relative_errors,
        }


def paired_summary(rows):
    return {key: float(np.mean([row[key] for row in rows]))
            for key in ("legacy_rare_rec_frac", "null_error_rms")}


def evaluate_predictor(
    predict_fn,
    interventions: PairedInterventions,
    rare_ids: List[int],
    null_ids: List[int],
    seqs_te: np.ndarray,
    y_te: np.ndarray,
    train_sec: float,
) -> EvalMetrics:
    """Measure recovery of total paired responses relative to the target effect."""
    if not isinstance(interventions, PairedInterventions):
        raise TypeError("Paired scoring requires regenerated Rung 1 interventions")
    if not len(rare_ids) or not len(null_ids):
        raise ValueError("Both rare and control probes are required")

    def predict(x):
        pred = np.asarray(predict_fn(x))
        if pred.shape != (len(x),) or not np.isfinite(pred).all():
            raise ValueError("Expected one finite prediction per sequence")
        return pred

    pred_te = predict(seqs_te)
    ss_res = float(np.sum((y_te - pred_te) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2)) + 1e-12

    def contrast(k):
        pos, neg, _ = interventions[k]
        return predict(pos) - predict(neg)

    # Retain the raw control RMS only for the historical score.
    null_deltas = []
    null_errors = []
    for k in null_ids:
        d = contrast(k)
        null_deltas.append(float(np.mean(d)))
        null_errors.append(float(np.mean(d - interventions.total[k])))
    null_rms = float(np.sqrt(np.mean(np.square(null_deltas))))
    null_error_rms = float(np.sqrt(np.mean(np.square(null_errors))))

    ratios, errors = [], []
    legacy_hits = 0
    for k in rare_ids:
        d = contrast(k)
        scale = np.linalg.norm(interventions.direct[k])
        if not np.isfinite(scale) or scale <= 1e-8:
            raise ValueError(f"Uninformative rare intervention for target {k}")
        err = np.linalg.norm(d - interventions.total[k]) / scale
        if not np.isfinite(err):
            raise ValueError(f"Invalid paired error for target {k}")
        errors.append(float(err))

        true_d = interventions[k][2]
        pred_d = float(np.mean(d))
        ratio = pred_d / true_d if abs(true_d) > 1e-6 else 0.0
        ratios.append(float(np.clip(ratio, -0.5, 1.5)))
        if 0.5 <= ratio <= 1.5 and abs(pred_d) > max(3.0 * null_rms, 0.15):
            legacy_hits += 1

    return EvalMetrics(
        rare_rec_frac=float(np.mean(np.asarray(errors) <= 0.5)),
        rare_mean_ratio=float(np.mean(ratios)),
        null_rms=null_rms,
        test_r2=1.0 - ss_res / ss_tot,
        train_sec=train_sec,
        legacy_rare_rec_frac=legacy_hits / len(rare_ids),
        null_error_rms=null_error_rms,
        relative_errors=tuple(errors),
    )
