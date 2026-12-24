"""Resumable Track 2 PWM500 v2 runner (smoke CPU, pilot/full RTX 3060) + summary audit.

Compares 7 explicitly scoped arms on identical PowerPanel splits, genuine + permuted labels:
  - cnn_denovo         (0 supplied PWMs; pure end-to-end AdamW CNN)
  - cnn_prior_init     (60% perturbed active + 100% decoy PWMs; end-to-end AdamW CNN)
  - frozen_prior_ridge (same prior bank frozen + validation-tuned ridge)
  - varpro_prior       (same prior bank + single-replica Adam+VarPro, no twin/gate/Hasse/seed)
  - twin_denovo        (0 supplied PWMs; TwinHasseSeqNet with cross-half window seeding)
  - twin_prior_hasse   (same prior bank; TwinHasseSeqNet + Huber VarPro + Matrix Hasse Cover)
  - twin_mid_prior_add (half prior bank initially, second half injected mid-training)

Checkpoints each finished fit atomically to JSON so any interruption resumes cleanly.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_BENCH = HERE.parent.parent
PWM500_DIR = REPO_BENCH / "pwm500"
V2_DIR = PWM500_DIR / "v2"
for p in (str(HERE), str(V2_DIR), str(PWM500_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import check_splits  # noqa: E402
from panel_utils import PowerPanel, build_imperfect_partial_prior, evaluate_pwm500_predictions  # noqa: E402
from seq_model import (  # noqa: E402
    fit_cnn_baseline,
    fit_frozen_prior_ridge_seq,
    fit_twin_hasse_seq,
    fit_varpro_single_seq,
)


ARMS = (
    "cnn_denovo",
    "cnn_prior_init",
    "frozen_prior_ridge",
    "varpro_prior",
    "twin_denovo",
    "twin_prior_hasse",
    "twin_mid_prior_add",
)


def stage_config(stage: str) -> tuple[dict, list[tuple[int, int, int]]]:
    if stage == "smoke":
        cfg = dict(
            val=64, test=128, reps=1, batch=32,
            cnn_epochs=4, twin_cycles=2, local_epochs=1,
            n_plastic_hybrid=24, n_plastic_denovo=64,
            max_priors=None,
        )
        jobs = [(68001, 128, 0), (68001, 128, 1)]
        return cfg, jobs
    if stage == "pilot":
        cfg = dict(
            val=1024, test=4096, reps=8, batch=64,
            cnn_epochs=16, twin_cycles=4, local_epochs=2,
            n_plastic_hybrid=128, n_plastic_denovo=256,
            max_priors=None,
        )
        jobs = [(s, 4096, perm) for s in (68001, 68002) for perm in (0, 1)]
        return cfg, jobs
    if stage == "full":
        cfg = dict(
            val=1024, test=8192, reps=16, batch=64,
            cnn_epochs=24, twin_cycles=6, local_epochs=2,
            n_plastic_hybrid=192, n_plastic_denovo=384,
            max_priors=None,
        )
        jobs = [(s, n, perm) for n in (4096, 16384) for s in range(68001, 68007) for perm in (0, 1)]
        return cfg, jobs
    raise ValueError(f"Unknown stage: {stage}")


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(path)


def run_single_arm(
    panel: PowerPanel,
    prior_bank,
    arm: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    clean: np.ndarray,
    pre: np.ndarray,
    post: np.ndarray,
    delta: np.ndarray,
    cfg: dict,
    device: torch.device,
) -> dict:
    max_p = cfg["max_priors"]
    F_p = prior_bank.filters_init[:max_p] if max_p else prior_bank.filters_init
    th_p = prior_bank.thresholds_init[:max_p] if max_p else prior_bank.thresholds_init
    fam_p = prior_bank.family_ids_init[:max_p] if max_p else prior_bank.family_ids_init

    if arm == "cnn_denovo":
        model = fit_cnn_baseline(
            x_tr, y_tr, x_va, y_va, seed=panel.seed, name=arm, device=device,
            F_prior_init=None, th_prior_init=None,
            n_plastic=cfg["n_plastic_denovo"], epochs=cfg["cnn_epochs"], batch_size=cfg["batch"],
        )
    elif arm == "cnn_prior_init":
        model = fit_cnn_baseline(
            x_tr, y_tr, x_va, y_va, seed=panel.seed, name=arm, device=device,
            F_prior_init=F_p, th_prior_init=th_p,
            n_plastic=cfg["n_plastic_hybrid"], epochs=cfg["cnn_epochs"], batch_size=cfg["batch"],
        )
    elif arm == "frozen_prior_ridge":
        model = fit_frozen_prior_ridge_seq(
            x_tr, y_tr, x_va, y_va, F_prior=F_p, th_prior=th_p,
            name=arm, device=device, batch_size=max(64, cfg["batch"]),
        )
    elif arm == "varpro_prior":
        model = fit_varpro_single_seq(
            x_tr, y_tr, x_va, y_va, seed=panel.seed, name=arm, device=device,
            F_prior_init=F_p, th_prior_init=th_p,
            n_plastic=cfg["n_plastic_hybrid"],
            n_cycles=cfg["twin_cycles"], local_epochs=cfg["local_epochs"], batch_size=cfg["batch"],
        )
    elif arm == "twin_denovo":
        model = fit_twin_hasse_seq(
            x_tr, y_tr, seed=panel.seed, name=arm, device=device,
            F_prior_init=None, th_prior_init=None, family_ids_init=None,
            n_plastic=cfg["n_plastic_denovo"],
            n_cycles=cfg["twin_cycles"], local_epochs=cfg["local_epochs"], batch_size=cfg["batch"],
            use_hasse=True, use_robust=True, use_window_seed=True,
        )
    elif arm == "twin_prior_hasse":
        model = fit_twin_hasse_seq(
            x_tr, y_tr, seed=panel.seed, name=arm, device=device,
            F_prior_init=F_p, th_prior_init=th_p, family_ids_init=fam_p,
            n_plastic=cfg["n_plastic_hybrid"],
            n_cycles=cfg["twin_cycles"], local_epochs=cfg["local_epochs"], batch_size=cfg["batch"],
            use_hasse=True, use_robust=True, use_window_seed=True,
        )
    elif arm == "twin_mid_prior_add":
        mid = len(F_p) // 2
        model = fit_twin_hasse_seq(
            x_tr, y_tr, seed=panel.seed, name=arm, device=device,
            F_prior_init=F_p[:mid], th_prior_init=th_p[:mid], family_ids_init=fam_p[:mid],
            F_prior_late=F_p[mid:], th_prior_late=th_p[mid:], family_ids_late=fam_p[mid:],
            n_plastic=cfg["n_plastic_hybrid"],
            n_cycles=cfg["twin_cycles"], local_epochs=cfg["local_epochs"], batch_size=cfg["batch"],
            use_hasse=True, use_robust=True, use_window_seed=True,
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    bs = max(64, cfg["batch"])
    pred_te = model.predict_array(x_te, batch_size=bs, device=device)
    pred_pre = model.predict_array(pre, batch_size=bs, device=device)
    pred_post = model.predict_array(post, batch_size=bs, device=device)
    metrics = evaluate_pwm500_predictions(
        panel, clean, delta, pred_te, pred_pre, pred_post, reps=cfg["reps"], prior_bank=prior_bank,
    )
    metrics["fit_s"] = float(model.fit_seconds)
    metrics["peak_mb"] = float(model.peak_mb)
    metrics["n_active_slots"] = float(np.sum(np.linalg.norm(model.B, axis=1) > 1e-4))
    metrics["n_total_slots"] = float(len(model.filters))
    return metrics


def summarize_stage(stage_dir: Path) -> None:
    fits_dir = stage_dir / "fits"
    rows = []
    for jf in sorted(fits_dir.glob("*.json")):
        rows.append(json.loads(jf.read_text()))
    if not rows:
        return

    raw_path = stage_dir / "raw.tsv"
    keys = list(rows[0].keys())
    with raw_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    groups = sorted({(r["n"], r["perm"], r["arm"]) for r in rows})
    metric_cols = [k for k in keys if k not in ("seed", "n", "perm", "arm", "mode", "stage")]
    sum_rows = []
    for n_val, perm_val, arm in groups:
        sub = [r for r in rows if (r["n"], r["perm"], r["arm"]) == (n_val, perm_val, arm)]
        sr: dict[str, object] = {"n": n_val, "perm": perm_val, "arm": arm, "n_seeds": len(sub)}
        for k in metric_cols:
            vals = np.array([float(r[k]) for r in sub])
            sr[f"{k}_mean"] = float(np.mean(vals))
            sr[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        sum_rows.append(sr)

    sum_path = stage_dir / "summary.tsv"
    with sum_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(sum_rows)

    print(f"\n=== PWM500 v2 Track 2 summary ({stage_dir}) ===")
    hdr = (
        f"{'n':>5s} {'p':>1s} {'arm':20s} | {'MSE':>7s} | {'R2':>6s} | {'rs@95':>6s} | "
        f"{'rsAP':>5s} | {'supRS':>5s} | {'misRS':>5s} | {'hSp95':>5s} | {'decRMS':>6s} | {'act':>5s} | {'sec':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for sr in sum_rows:
        print(
            f"{int(sr['n']):5d} {int(sr['perm']):1d} {sr['arm']:20s} | "
            f"{sr['mse_mean']:7.2f} | "
            f"{sr['clean_r2_mean']:6.3f} | "
            f"{sr['rare_strong_rate_spec95_mean']:6.3f} | "
            f"{sr['rare_strong_ap_mean']:5.3f} | "
            f"{sr['supplied_rs_rate95_mean']:5.3f} | "
            f"{sr['missing_rs_rate95_mean']:5.3f} | "
            f"{sr['held_spec95_mean']:5.3f} | "
            f"{sr['decoy_rms_mean']:6.3f} | "
            f"{sr['n_active_slots_mean']:5.1f} | "
            f"{sr['fit_s_mean']:5.1f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("smoke", "pilot", "full"))
    ap.add_argument("--mode", choices=("independent", "aligned", "opposed"), default="independent")
    ap.add_argument("--source", type=Path, required=True, help="Path to pinned JASPAR 2024 PFM file")
    ap.add_argument("--out", type=Path, default=Path.home() / "recurrent-abstraction-pwm500")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg, jobs = stage_config(args.stage)
    stage_dir = args.out / args.mode / args.stage
    fits_dir = stage_dir / "fits"
    fits_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    for seed, n_tr, perm in jobs:
        pending = [
            arm for arm in ARMS
            if not (fits_dir / f"s{seed}_n{n_tr}_p{perm}_{arm}.json").exists()
        ]
        if not pending:
            continue
        panel = PowerPanel(args.source, seed=seed, mode=args.mode)
        prior_bank = build_imperfect_partial_prior(panel)
        x_tr, _, y_tr = panel.sample(n_tr, 1, "base")
        x_va, _, y_va = panel.sample(cfg["val"], 2, "base")
        x_te, clean, _ = panel.sample(cfg["test"], 3, "base")
        pre, post, delta = panel.probes(cfg["reps"], "base")
        check_splits(x_tr, x_va, x_te, pre)
        check_splits(x_tr, x_va, x_te, post)

        if perm:
            half = n_tr // 2
            y_tr = y_tr.copy()
            y_va = y_va.copy()
            y_tr[:half] = y_tr[:half][panel.rng(701).permutation(half)]
            y_tr[half:] = y_tr[half:][panel.rng(702).permutation(n_tr - half)]
            y_va = y_va[panel.rng(703).permutation(len(y_va))]

        for arm in ARMS:
            out_file = fits_dir / f"s{seed}_n{n_tr}_p{perm}_{arm}.json"
            if out_file.exists():
                continue
            metrics = run_single_arm(
                panel, prior_bank, arm, x_tr, y_tr, x_va, y_va, x_te, clean, pre, post, delta, cfg, device,
            )
            payload = {
                "stage": args.stage,
                "mode": args.mode,
                "seed": seed,
                "n": n_tr,
                "perm": perm,
                "arm": arm,
                **metrics,
            }
            _atomic_write_json(out_file, payload)
            print(
                f"[done] s={seed} n={n_tr} perm={perm} arm={arm:20s} "
                f"mse={metrics['mse']:.2f} r2={metrics['clean_r2']:.3f} "
                f"decRMS={metrics['decoy_rms']:.3f} sec={metrics['fit_s']:.1f}s "
                f"(total={time.perf_counter() - t_all:.1f}s)",
                flush=True,
            )

    summarize_stage(stage_dir)


if __name__ == "__main__":
    main()
