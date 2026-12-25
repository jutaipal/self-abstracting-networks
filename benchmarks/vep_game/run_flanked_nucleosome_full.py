#!/usr/bin/env python3
"""Full-dataset 147-bp flanked nucleosome specificity test (`no_nuc` vs `flat_nuc` vs `spec_nuc`).

Embeds every 80-bp variable sequence inside constant 100-bp flanks (280 bp total) so a full
147-bp nucleosome (`nuc_half_window=73`) wraps continuous DNA across every dyad position that
masks the central 80-bp insert (zero artificial zero-padding):
  - DREAM (ALL 5,197 intact real yeast promoters from demo_train.txt):
      Uses the EXACT verified assay flanks (`TGCATTTTTTTCACATC` 5' and `GGTTACGGCTGTT` 3')
      extended outward to 100 bp each side with fixed neutral plasmid-like DNA.
      3 seeds (17, 18, 19) x 3 arms (`no_nuc`, `flat_nuc`, `spec_nuc`).
  - SAHU (ALL 30,000 balanced sequences: 15,000 real human STARR-seq signal + 15,000 shuffled):
      Uses fixed RC-symmetric 100-bp neutral flanks (`right_flank = rc(left_flank)`), 48 Tier-1
      human TF PFMs + TFin3D C=10 footprints.
      3 seeds (17, 18, 19) x 3 arms (`no_nuc`, `flat_nuc`, `spec_nuc`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BUILDERS = HERE / "builders"
for d in (str(HERE), str(BUILDERS)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_experimental import (  # noqa: E402
    DREAM_LEFT_FLANK,
    DREAM_RIGHT_FLANK,
    build_dream_demo,
    build_sahu_signal_vs_shuffle,
)
from evaluator import evaluate_native  # noqa: E402
from footprint_layer import StrandTiedScanner, load_compact_atlas, seqs_to_onehot  # noqa: E402
from run_search_floor_benchmark import _split_arrays, _train_torch_model  # noqa: E402
from schema import load_bundle, rc  # noqa: E402
from search_floor_models import SearchFloorReservoirC10Net  # noqa: E402


def make_constant_flanks(tag: str, flank_len: int = 100, seed: int = 2026) -> tuple[str, str]:
    """Build deterministic constant 100-bp flanks (zero label information across sequences)."""
    rng = np.random.default_rng(seed)
    base_l = "".join("ACGT"[int(i)] for i in rng.integers(4, size=flank_len))
    base_r = rc(base_l)
    if tag == "dream":
        # Preserve DREAM's exact verified 17-bp 5' and 13-bp 3' assay flanks immediately adjacent to insert.
        fl_l = base_l[: flank_len - len(DREAM_LEFT_FLANK)] + DREAM_LEFT_FLANK
        fl_r = DREAM_RIGHT_FLANK + base_r[len(DREAM_RIGHT_FLANK) :]
        return fl_l, fl_r
    return base_l, base_r


def run_three_way_flanked(
    bundle_dir: Path,
    *,
    entries: list[dict] | None,
    pwms: np.ndarray | None,
    trainable_scanner: bool,
    left_flank: str,
    right_flank: str,
    n_learned_filters: int = 32,
    filter_width: int = 9,
    epochs: int = 20,
    lr: float = 0.02,
    batch_size: int = 256,
    init_alpha_nuc: float = 0.02,
    seeds: tuple[int, ...] = (17, 18, 19),
    arms: tuple[str, ...] = ("no_nuc", "flat_nuc", "spec_nuc"),
) -> dict:
    bundle = load_bundle(bundle_dir)
    tr_s, tr_y, va_s, va_y, te_s, te_y, is_cls = _split_arrays(bundle)
    X_tr = seqs_to_onehot(tr_s)
    X_va = seqs_to_onehot(va_s)
    X_te = seqs_to_onehot(te_s)
    y_tr_t = torch.tensor(tr_y, dtype=torch.float32)
    y_va_t = torch.tensor(va_y, dtype=torch.float32)

    fps = [e["footprint"] for e in entries] if entries is not None else None
    cal_q = 0.97 if trainable_scanner else 0.998
    X_cal = X_tr[: min(1024, len(X_tr))]

    per_arm: dict[str, list[dict]] = {a: [] for a in arms}

    for sd in seeds:
        for arm in arms:
            if pwms is not None:
                sc = StrandTiedScanner(init_pwms=pwms, trainable=trainable_scanner, seed=sd)
            else:
                sc = StrandTiedScanner(init_pwms=None, K=n_learned_filters, width=filter_width, trainable=True, seed=sd)

            m = SearchFloorReservoirC10Net(
                sc,
                footprints=fps,
                out_dim=1,
                n_steps=2,
                train_footprints=trainable_scanner,
                ste_binary=False,
                init_tau_ns=0.0,
                init_copy_number=2.5,
                use_nucleosome=(arm != "no_nuc"),
                init_alpha_nuc=init_alpha_nuc,
                nuc_half_window=73,  # full 147-bp nucleosome!
                left_flank=left_flank if arm != "no_nuc" else "",
                right_flank=right_flank if arm != "no_nuc" else "",
                seed=sd,
            )
            m.calibrate_search_floor_from_dna(X_cal, quantile=cal_q)
            if arm == "flat_nuc":
                with torch.no_grad():
                    m.nucleosome.w_gc.zero_()
                    m.nucleosome.w_polyA.zero_()
                    m.nucleosome.w_rot.zero_()
                m.nucleosome.w_gc.requires_grad_(False)
                m.nucleosome.w_polyA.requires_grad_(False)
                m.nucleosome.w_rot.requires_grad_(False)

            fit_s, best_val = _train_torch_model(
                m, X_tr, y_tr_t, X_va, y_va_t,
                is_cls=is_cls, epochs=epochs, lr=lr, batch_size=batch_size, seed=sd,
            )

            @torch.no_grad()
            def pred(seqs: list[str]) -> np.ndarray:
                m.eval()
                out = []
                for i in range(0, len(seqs), 512):
                    lg = m(seqs_to_onehot(seqs[i : i + 512]))
                    out.append((torch.sigmoid(lg) if is_cls else lg).detach().cpu().numpy())
                return np.concatenate(out, axis=0).astype(np.float64)

            ev = evaluate_native(bundle, pred, predictor_name=f"{arm}_s{sd}")["scores"]
            st = ev["seq_total"]
            rd = st.get("redraws", {}).get("dinuc_full", {})
            rec: dict[str, object] = dict(
                seed=sd,
                fit_s=round(fit_s, 2),
                val_loss=round(best_val, 5),
                params=sum(p.numel() for p in m.parameters() if p.requires_grad),
            )
            if is_cls:
                rec["auroc"] = float(st["auroc"])
                rec["auprc"] = float(st["auprc"])
                rec["dinuc_dauc"] = None if rd.get("delta_auroc") is None else float(rd["delta_auroc"])
            else:
                rec["pearson_r"] = float(st["pearson_r"])
                rec["r2"] = float(st["r2"])
                rec["dinuc_dr"] = None if rd.get("delta_r") is None else float(rd["delta_r"])

            if m.nucleosome is not None:
                with torch.no_grad():
                    _, _, cov_te = m.forward_full(X_te[: min(512, len(X_te))])
                    rec["alpha_nuc"] = float(m.nucleosome.alpha_nuc().item())
                    rec["mu_nuc"] = float(m.nucleosome.mu_nuc.item())
                    rec["mean_cov_nuc"] = float(cov_te.mean().item())
                    rec["w_gc"] = float(m.nucleosome.w_gc.item())
                    rec["w_polyA"] = float(m.nucleosome.w_polyA.item())
                    rec["w_rot"] = float(m.nucleosome.w_rot.item())
                    rec["w_nuc_basal"] = float(m.w_nuc_basal.mean().item())
            else:
                rec["alpha_nuc"] = 0.0
                rec["mean_cov_nuc"] = 0.0

            per_arm[arm].append(rec)
            if is_cls:
                extra = ""
                if m.nucleosome is not None:
                    extra = f" w(gc/pA/rot)={rec['w_gc']:+.2f}/{rec['w_polyA']:+.2f}/{rec['w_rot']:+.2f} basal={rec['w_nuc_basal']:+.2f}"
                print(
                    f"  [s={sd}] {arm:8s} | {fit_s:5.1f}s | AUROC={rec['auroc']:.4f} AUPRC={rec['auprc']:.4f} "
                    f"dinuc_dAUC={rec['dinuc_dauc']:+.4f} | alpha={rec['alpha_nuc']:.3f} cov={rec['mean_cov_nuc']:.3f}{extra}",
                    flush=True,
                )
            else:
                print(
                    f"  [s={sd}] {arm:8s} | {fit_s:5.1f}s | r={rec['pearson_r']:.4f} R2={rec['r2']:.4f} "
                    f"| alpha={rec['alpha_nuc']:.3f} cov={rec['mean_cov_nuc']:.3f}",
                    flush=True,
                )

    summary = {}
    for arm, rows in per_arm.items():
        if is_cls:
            aucs = [r["auroc"] for r in rows]
            auprs = [r["auprc"] for r in rows]
            summary[arm] = dict(
                auroc_mean=float(np.mean(aucs)), auroc_std=float(np.std(aucs)),
                auprc_mean=float(np.mean(auprs)), auprc_std=float(np.std(auprs)),
                alpha_mean=float(np.mean([r["alpha_nuc"] for r in rows])),
                cov_mean=float(np.mean([r["mean_cov_nuc"] for r in rows])),
            )
        else:
            rs = [r["pearson_r"] for r in rows]
            r2s = [r["r2"] for r in rows]
            summary[arm] = dict(
                r_mean=float(np.mean(rs)), r_std=float(np.std(rs)),
                r2_mean=float(np.mean(r2s)), r2_std=float(np.std(r2s)),
                alpha_mean=float(np.mean([r["alpha_nuc"] for r in rows])),
                cov_mean=float(np.mean([r["mean_cov_nuc"] for r in rows])),
            )

    paired = {}
    if "spec_nuc" in per_arm and "no_nuc" in per_arm:
        if is_cls:
            d = [per_arm["spec_nuc"][i]["auroc"] - per_arm["no_nuc"][i]["auroc"] for i in range(len(seeds))]
            paired["spec_minus_no_auroc_mean"] = float(np.mean(d))
            paired["spec_minus_no_auroc_std"] = float(np.std(d))
        else:
            d = [per_arm["spec_nuc"][i]["r2"] - per_arm["no_nuc"][i]["r2"] for i in range(len(seeds))]
            paired["spec_minus_no_r2_mean"] = float(np.mean(d))
            paired["spec_minus_no_r2_std"] = float(np.std(d))
    if "spec_nuc" in per_arm and "flat_nuc" in per_arm:
        if is_cls:
            d = [per_arm["spec_nuc"][i]["auroc"] - per_arm["flat_nuc"][i]["auroc"] for i in range(len(seeds))]
            paired["spec_minus_flat_auroc_mean"] = float(np.mean(d))
            paired["spec_minus_flat_auroc_std"] = float(np.std(d))
        else:
            d = [per_arm["spec_nuc"][i]["r2"] - per_arm["flat_nuc"][i]["r2"] for i in range(len(seeds))]
            paired["spec_minus_flat_r2_mean"] = float(np.mean(d))
            paired["spec_minus_flat_r2_std"] = float(np.std(d))

    return dict(
        task=bundle.manifest["task_name"],
        n_total=len(bundle.sequences),
        n_train=len(tr_s),
        n_val=len(va_s),
        n_test=len(te_s),
        nuc_width_bp=147,
        flank_len_each=len(left_flank),
        init_alpha_nuc=init_alpha_nuc,
        seeds=list(seeds),
        summary=summary,
        paired_deltas=paired,
        runs=per_arm,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--atlas", type=Path, required=True)
    ap.add_argument("--sahu-signal", type=Path, required=True)
    ap.add_argument("--sahu-shuffled", type=Path, required=True)
    ap.add_argument("--dream-demo", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=["dream", "sahu"])
    ap.add_argument("--arms", nargs="+", default=["no_nuc", "flat_nuc", "spec_nuc"])
    ap.add_argument("--sahu-epochs", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--init-alpha-nuc", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 18, 19])
    ap.add_argument("--out", type=Path, default=Path("benchmarks/vep_game/flanked_nucleosome_full_results.json"))
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    entries, pwms = load_compact_atlas(args.atlas)
    reports: dict[str, dict] = {}

    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        if "dream" in args.tasks:
            fl_l, fl_r = make_constant_flanks("dream", flank_len=100)
            b_dream = build_dream_demo(args.dream_demo, root / "dream_full", n_redraw_test=100)
            print(f"\n=== FULL DREAM (N=5,197 intact yeast promoters, 100-bp real flanks, 147-bp nucleosome) ===", flush=True)
            rep_d = run_three_way_flanked(
                b_dream, entries=None, pwms=None, trainable_scanner=True,
                left_flank=fl_l, right_flank=fl_r,
                n_learned_filters=32, filter_width=9, epochs=25, lr=0.015, batch_size=256,
                init_alpha_nuc=args.init_alpha_nuc, seeds=tuple(args.seeds), arms=tuple(args.arms),
            )
            print("  SUMMARY:", json.dumps(rep_d["summary"], indent=2), flush=True)
            print("  PAIRED DELTAS:", json.dumps(rep_d["paired_deltas"], indent=2), flush=True)
            reports["exp_dream_full_flanked147"] = rep_d

        if "sahu" in args.tasks:
            fl_l, fl_r = make_constant_flanks("sahu", flank_len=100)
            t1 = [i for i, e in enumerate(entries) if e["tier"] == 1][:48]
            b_sahu = build_sahu_signal_vs_shuffle(
                args.sahu_signal, args.sahu_shuffled, root / "sahu_full",
                max_per_class=15000, n_redraw_test=200,
            )
            print(f"\n=== FULL SAHU (N=30,000: 15k signal + 15k shuffled, 100-bp RC flanks, 147-bp nucleosome) ===", flush=True)
            rep_s = run_three_way_flanked(
                b_sahu, entries=[entries[i] for i in t1], pwms=pwms[t1], trainable_scanner=False,
                left_flank=fl_l, right_flank=fl_r,
                epochs=args.sahu_epochs, lr=0.025, batch_size=512,
                init_alpha_nuc=args.init_alpha_nuc, seeds=tuple(args.seeds), arms=tuple(args.arms),
            )
            print("  SUMMARY:", json.dumps(rep_s["summary"], indent=2), flush=True)
            print("  PAIRED DELTAS:", json.dumps(rep_s["paired_deltas"], indent=2), flush=True)
            reports["exp_sahu_full_flanked147"] = rep_s

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2) + "\n")
    print(f"\nSaved flanked 147-bp full-dataset results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
