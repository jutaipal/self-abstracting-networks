"""Benchmark a neutral-pair invariance penalty against the current training recipe.

Same bundle, same models, same seeds, same epochs; the only difference is an extra loss term
that penalises the prediction difference across label-preserving (neutral) 1-bp pairs on the
TRAIN split. Those pairs are generated here with the project's own verification rule,
`_scan_sites(alt) == _scan_sites(ref)`, because the bundle builder emits neutral variants for the
test split only (`add_variants(..., add_neutral=False)` for train).

The training loop is copied from steric/run_track1.py:train_one and left unchanged apart from
the added penalty, so the baseline arm is bit-identical to the current recipe.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VEP = Path("/home/claude/jutaipal/san-steric/benchmarks/vep_game")
for d in (str(VEP), str(VEP / "builders"), str(VEP / "steric")):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_feature_kept import _scan_sites  # noqa: E402
from evaluator import evaluate_native  # noqa: E402
from models_overlap import MotifOccupancyNet, ShortKmerCNN, seqs_to_onehot  # noqa: E402
from run_track1 import compute_overlap_clutter_corr  # noqa: E402
from schema import load_bundle, parse_vector, rc  # noqa: E402

ALPHABET = "ACGT"


def load_split(bundle, split):
    rows = [r for r in bundle.sequences if r["split"] == split]
    seqs = [r["sequence"] for r in rows]
    y = np.vstack([parse_vector(r, "label", bundle.output_dim) for r in rows])
    return seqs, seqs_to_onehot(seqs), torch.as_tensor(y, dtype=torch.float32)


def word_catalogue(bundle_dir):
    """the 48 exact words, as captured from the builder itself while the bundle was made
    (insertions.tsv carries only the 42 probed 7-mers, so it is not the full catalogue)"""
    words = json.loads((Path(bundle_dir) / "words.json").read_text())
    if len(words) != 48:
        raise SystemExit("expected 48 words, got %d" % len(words))
    mapping = {k: j for j, w in enumerate(words) for k in (w, rc(w))}
    return words, mapping


def neutral_pairs(seqs, mapping, words, per_seq=2, seed=0, tries=24):
    """label-preserving 1-bp pairs, verified exactly as the bundle builder verifies them"""
    rng = np.random.default_rng(seed)
    refs, alts = [], []
    for s in seqs:
        sites = _scan_sites(s, mapping, words)
        kept = 0
        for _ in range(tries):
            if kept >= per_seq:
                break
            pos = int(rng.integers(len(s)))
            alt_base = ALPHABET[int(rng.integers(4))]
            if alt_base == s[pos]:
                continue
            cand = s[:pos] + alt_base + s[pos + 1:]
            if _scan_sites(cand, mapping, words) == sites:
                refs.append(s)
                alts.append(cand)
                kept += 1
    return seqs_to_onehot(refs), seqs_to_onehot(alts)


def train_one_inv(model, x_tr, y_tr, x_va, y_va, seed, epochs=45, batch_size=128, lr=1.2e-2,
                  weight_decay=1e-4, staged_steric="none", inv_ref=None, inv_alt=None, lam=0.0):
    """run_track1.train_one with an optional invariance penalty (lam = 0 reproduces it exactly)"""
    if staged_steric is True:
        staged_steric = "unconstrained_warm"
    elif staged_steric is False:
        staged_steric = "none"
    torch.manual_seed(seed)
    np.random.seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = x_tr.shape[0]
    n_pairs = 0 if inv_ref is None or lam <= 0 else inv_ref.shape[0]
    best_val, best_state, best_epoch = float("inf"), None, 0
    warm_end = max(1, (2 * epochs) // 5)
    ramp_end = max(warm_end + 1, (3 * epochs) // 5)
    pen_last = 0.0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        if staged_steric == "maxwarm":
            if ep <= warm_end:
                model.warmup_within_max, model.clash_scale = True, 0.0
            else:
                model.warmup_within_max, model.clash_scale = False, 1.0
        elif staged_steric == "unconstrained_warm" and hasattr(model, "clash_scale"):
            model.warmup_within_max = False
            if ep <= warm_end:
                model.clash_scale = 0.0
            elif ep < ramp_end:
                model.clash_scale = float(ep - warm_end) / float(ramp_end - warm_end)
            else:
                model.clash_scale = 1.0
        else:
            if hasattr(model, "warmup_within_max"):
                model.warmup_within_max = False
            if hasattr(model, "clash_scale"):
                model.clash_scale = 1.0

        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(x_tr[idx])
            loss = F.mse_loss(pred, y_tr[idx])
            if n_pairs:
                j = torch.randint(0, n_pairs, (min(batch_size, n_pairs),))
                d = model(inv_ref[j]) - model(inv_alt[j])
                pen = (d ** 2).mean()
                pen_last = float(pen.detach())
                loss = loss + lam * pen
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        can_select = (staged_steric == "none") or (staged_steric == "maxwarm" and ep > warm_end) or (ep >= ramp_end)
        if can_select and (ep % 2 == 0 or ep == epochs):
            model.eval()
            with torch.no_grad():
                v_loss = float(F.mse_loss(model(x_va), y_va).item())
            if v_loss < best_val:
                best_val, best_epoch = v_loss, ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    if hasattr(model, "warmup_within_max"):
        model.warmup_within_max = False
    if hasattr(model, "clash_scale"):
        model.clash_scale = 1.0
    model.eval()
    return dict(train_s=round(train_s, 3), best_val_mse=round(best_val, 5), best_epoch=best_epoch,
                final_train_penalty=round(pen_last, 6), n_inv_pairs=n_pairs)


def make_followup_model(name, out_dim, anchor, n_motifs, width):
    """the three constructions this benchmark needs, copied from
    steric/run_track2_followup.py:make_followup_model (importing that module pulls in motifteach,
    which is not installed here)"""
    max_dp = min(6, max(4, width - 2))
    if name == "short_kmer_cnn":
        return ShortKmerCNN(out_dim=out_dim, channels=48, kernel_size=5), "none"
    if name == "motif_within_max":
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width,
                                 mode="within_max"), "none"
    if name == "motif_3d_learned_maxwarm":
        return MotifOccupancyNet(out_dim=out_dim, n_motifs=n_motifs, width=width, mode="3d_learned",
                                 max_dp=max_dp, n_iters=1), "maxwarm"
    raise ValueError("unknown model: %s" % name)


SPECS = {
    "motif_3d_learned_maxwarm": dict(n_motifs=48, width=7, epochs=40),
    "short_kmer_cnn": dict(n_motifs=48, width=16, epochs=30),
    "motif_within_max": dict(n_motifs=48, width=7, epochs=40),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="bundles/fk_synth")
    ap.add_argument("--models", nargs="+", default=["motif_3d_learned_maxwarm"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[201, 202])
    ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--out", default="compare_results.tsv")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    torch.set_num_threads(2)
    bundle = load_bundle(Path(args.bundle))
    tr_seqs, x_tr, y_tr = load_split(bundle, "train")
    _, x_va, y_va = load_split(bundle, "val")
    words, mapping = word_catalogue(args.bundle)
    anchor = x_tr[:64]

    inv_ref, inv_alt = neutral_pairs(tr_seqs, mapping, words, per_seq=2, seed=7)
    print("train sequences %d, verified neutral train pairs %d, words %d"
          % (len(tr_seqs), inv_ref.shape[0], len(words)), flush=True)

    rows = []
    for mname in args.models:
        spec = dict(SPECS[mname])
        if args.epochs:
            spec["epochs"] = args.epochs
        for lam in args.lams:
            for sd in args.seeds:
                torch.manual_seed(sd)
                model, staged = make_followup_model(mname, bundle.output_dim, anchor,
                                                    n_motifs=spec["n_motifs"], width=spec["width"])
                det = train_one_inv(model, x_tr, y_tr, x_va, y_va, seed=sd, epochs=spec["epochs"],
                                    staged_steric=staged, inv_ref=inv_ref, inv_alt=inv_alt, lam=lam)

                def predict_fn(seqs, _m=model):
                    with torch.no_grad():
                        return _m(seqs_to_onehot(seqs)).numpy()

                ev = evaluate_native(bundle, predict_fn, predictor_name="%s_lam%g_s%d" % (mname, lam, sd))
                ov = compute_overlap_clutter_corr(model, bundle, ev["raw"]["var_deltas"])
                sc = ev["scores"]
                nc = sc["var_feature"]["neutral_clutter"]
                assert nc.get("available", True), "neutral clutter unavailable"
                row = dict(model=mname, lam=lam, seed=sd,
                           n_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                           seq_r=sc["seq_total"].get("pearson_r"),
                           snv_r=sc["var_total"].get("snv_r"),
                           snv_slope=sc["var_total"].get("snv_slope"),
                           neut_rms=nc.get("rms"),
                           flank_rms=(nc["by_stratum"].get("flank") or nc["by_stratum"].get("flank_clash") or {}).get("rms"),
                           distant_rms=(nc["by_stratum"].get("distant") or {}).get("rms"),
                           null_causal_e=sc["var_feature"].get("null_to_causal_snv_energy_per_snv"),
                           clt_ratio=((sc["clt_cancellation"].get("by_redraw_kind") or {}).get("uniform") or {}).get("clt_ratio"),
                           base_mult=ov.get("base_multiplicity"),
                           train_pen=det["final_train_penalty"], train_s=det["train_s"],
                           best_epoch=det["best_epoch"], val_mse=det["best_val_mse"])
                rows.append(row)
                print(json.dumps(row), flush=True)
                with open(args.out, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
                    w.writeheader()
                    w.writerows(rows)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
