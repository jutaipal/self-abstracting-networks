"""Track 2B: Real Human GP5d 170-bp Random Enhancer Activity (Sahu et al. 2022, Zenodo 5101420).

Evaluates the full Adversarial Self-Abstractor triad on REAL measured human enhancer activity
(replicate-confirmed active enhancers GRE1&2 vs real measured input library; official Sahu splits,
zero leakage):
  - Motifs discovered strictly on Active-train vs Input-train via motifscan.autoseed + dedup
  - Trains BOTH diverse black-box activity predictors on GPU:
      * f_BB1: DilatedSequenceNet (binary BCE)
      * f_BB2: MultiScaleExpressionNet (binary BCE)
      * G_E2E: Causal Dilated DNA LM on active enhancers
  - Fits white-box BiophysicalModel (v1 indep vs v2 genint-syntax + GC-mixture + Fermi-Dirac)
    and runs E2E-fed self-abstraction + 2-black-box epistemic triage for optimal follow-up
    human enhancer MPRA / STARR-seq / CAP-SELEX experiments!
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

_MOTIFSCAN_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/motifscan")
if _MOTIFSCAN_ROOT.is_dir() and str(_MOTIFSCAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOTIFSCAN_ROOT))
_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

import tss_motif as tm

from adversarial_self_abstractor.constructor import advise_optimal_experiments
from adversarial_self_abstractor.genint_syntax_ext import deduplicate_motifs
from adversarial_self_abstractor.models_biophys import BiophysicalModel
from adversarial_self_abstractor.models_e2e import (
    DilatedSequenceNet,
    MultiScaleExpressionNet,
    auroc_score,
    encode_onehot,
    train_e2e_generator,
)

DATA_ROOT = Path("/workspace/steric_gpu/data/priority2/sahu_quant/STARR-seq-Zenodo/GP5d_random_enhancer_STARR-seq_data")


def _read_fasta_gz(path: Path, max_n: int, seq_len: int = 170, seed: int = 42):
    """Uniform reservoir sample of `max_n` sequences across the ENTIRE gzipped FASTA file.

    CRITICAL: Sahu GP5d FASTA files are alphabetically sorted (AAA... -> TTT...); taking the
    first N lines creates catastrophic train/test prefix inversion! Reservoir sampling guarantees
    an exact uniform random draw over the full split.
    """
    rng = np.random.default_rng(seed)
    reservoir, cur = [], []
    valid = set("ACGT")
    seen = 0

    def _consider(seq_str):
        nonlocal seen
        if len(seq_str) == seq_len and set(seq_str) <= valid:
            seen += 1
            if len(reservoir) < max_n:
                reservoir.append(seq_str)
            else:
                j = int(rng.integers(0, seen))
                if j < max_n:
                    reservoir[j] = seq_str

    with gzip.open(path, "rt") as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur:
                    _consider("".join(cur).upper())
                cur = []
            else:
                cur.append(ln.strip())
    if cur:
        _consider("".join(cur).upper())
    return reservoir


def train_binary_nn(model, tr_seqs, tr_y, va_seqs, va_y, epochs=12, batch_size=128, lr=2e-3, seed=0, device=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = model.to(dev)
    x_tr = torch.from_numpy(encode_onehot(tr_seqs))
    y_tr = torch.from_numpy(np.asarray(tr_y, dtype=np.float32))
    x_va = torch.from_numpy(encode_onehot(va_seqs))
    y_va = np.asarray(va_y, dtype=np.int32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def _pred_p(xt):
        model.eval()
        out = []
        for a in range(0, len(xt), 256):
            out.append(torch.sigmoid(model(xt[a : a + 256].to(dev))).cpu().numpy())
        return np.concatenate(out)

    best_auc, best_state = -1.0, None
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(x_tr))
        for a in range(0, len(x_tr), batch_size):
            idx = perm[a : a + batch_size]
            loss = F.binary_cross_entropy_with_logits(model(x_tr[idx].to(dev)), y_tr[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        auc = auroc_score(y_va, _pred_p(x_va))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, float(best_auc)


@torch.no_grad()
def predict_binary_nn(model, seqs, device=None):
    dev = torch.device(device or next(model.parameters()).device)
    model.eval()
    X = encode_onehot(seqs)
    out = []
    for a in range(0, len(X), 256):
        out.append(torch.sigmoid(model(torch.from_numpy(X[a : a + 256]).to(dev))).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


class _SigmoidWrapper(torch.nn.Module):
    """Wraps a logit NN so predict_expression() in advise_optimal_experiments returns probabilities [0,1]."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def run_sahu_activity(out_dir: Path, n_tr_per_class=6000, n_va_per_class=1500, n_te_per_class=2000):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Track 2B Real Human GP5d 170-bp Enhancer Activity] Running on {dev}")

    act_tr = _read_fasta_gz(DATA_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_train.fasta.gz", n_tr_per_class)
    inp_tr = _read_fasta_gz(DATA_ROOT / "Input_for_common_seqs_train.fasta.gz", n_tr_per_class)
    act_va = _read_fasta_gz(DATA_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_val.fasta.gz", n_va_per_class)
    inp_va = _read_fasta_gz(DATA_ROOT / "Input_for_common_seqs_val.fasta.gz", n_va_per_class)
    act_te = _read_fasta_gz(DATA_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_test.fasta.gz", n_te_per_class)
    inp_te = _read_fasta_gz(DATA_ROOT / "Input_for_common_seqs_test.fasta.gz", n_te_per_class)

    tr_seqs = act_tr + inp_tr
    tr_y = np.concatenate([np.ones(len(act_tr)), np.zeros(len(inp_tr))])
    va_seqs = act_va + inp_va
    va_y = np.concatenate([np.ones(len(act_va)), np.zeros(len(inp_va))])
    te_seqs = act_te + inp_te
    te_y = np.concatenate([np.ones(len(act_te)), np.zeros(len(inp_te))])
    print(f"Loaded official GP5d splits: train={len(tr_seqs)}, val={len(va_seqs)}, test={len(te_seqs)}")

    # 1. Train-only motif discovery: Active-train vs real Input-train (zero leakage!)
    t0 = time.perf_counter()
    f_sig = out_dir / "_act_tr.seq"
    f_bg = out_dir / "_inp_tr.seq"
    f_sig.write_text("\n".join(act_tr) + "\n")
    f_bg.write_text("\n".join(inp_tr) + "\n")
    auto = tm.autoseed(str(f_sig), str(f_bg), top_n=100, fast=True)
    f_sig.unlink(missing_ok=True)
    f_bg.unlink(missing_ok=True)
    raw_m = []
    for i, m in enumerate(auto["motifs"][:25]):
        nm = m.get("best_match", {}).get("tf") or m.get("refined_seed") or f"M{i+1}"
        raw_m.append({"name": nm, "counts": m["counts"]})
    motifs, dropped = deduplicate_motifs(raw_m, sim_threshold=0.65)
    motifs = motifs[:14]
    seen_n = {}
    for m in motifs:
        nm = m["name"]
        if nm in seen_n:
            seen_n[nm] += 1
            m["name"] = f"{nm}_{seen_n[nm]}"
        else:
            seen_n[nm] = 1
    print(f"Autoseed Active vs Input ({time.perf_counter()-t0:.1f}s): {len(motifs)} deduped motifs -> {[m['name'] for m in motifs]}")

    # 2. Train 2 diverse black-box activity predictors + G_E2E on active enhancers
    f_bb1, bb1_va = train_binary_nn(DilatedSequenceNet(hidden=48, stranded=False), tr_seqs, tr_y, va_seqs, va_y, epochs=12, seed=42, device=dev)
    f_bb2, bb2_va = train_binary_nn(MultiScaleExpressionNet(hidden=36, stranded=False), tr_seqs, tr_y, va_seqs, va_y, epochs=12, seed=43, device=dev)
    bb1_te_p = predict_binary_nn(f_bb1, te_seqs, device=dev)
    bb2_te_p = predict_binary_nn(f_bb2, te_seqs, device=dev)
    bb1_te_auc = auroc_score(te_y, bb1_te_p)
    bb2_te_auc = auroc_score(te_y, bb2_te_p)
    ens_te_auc = auroc_score(te_y, 0.5 * (bb1_te_p + bb2_te_p))
    print(f"f_BB1 (DilatedCNN) test AUROC={bb1_te_auc:.4f} | f_BB2 (MultiScale) test AUROC={bb2_te_auc:.4f} | Ensemble={ens_te_auc:.4f}")

    e2e_gen, e2e_stats = train_e2e_generator(act_tr, act_va, hidden=64, epochs=10, seed=42, device=dev)
    print(f"G_E2E (Active enhancers) val_bits/bp={e2e_stats['val_bits_per_bp']:.4f}")

    # 3. Fit white-box BiophysicalModel: v1 (indep, raw PFM) vs v2 (genint-syntax + GC-mixture + Fermi-Dirac)
    bio_v1 = BiophysicalModel(
        motifs, stranded=False, anchor="center", markov_order=2, bg_components=1,
        use_syntax=False, use_weak_smoothing=False, use_anchor=False,
        affinity_mode="pfm", cooccurrence="empirical", use_struct3d=False,
    ).fit_generative(act_tr).fit_expression(tr_seqs, tr_y, l2=2.0, binary=True)
    bio_v1_auc = auroc_score(te_y, bio_v1.predict_expression(te_seqs))

    bio_v2 = BiophysicalModel(
        motifs, stranded=False, anchor="center", markov_order=2, bg_components=6,
        use_syntax=True, use_weak_smoothing=True, use_anchor=True,
        affinity_mode="fermi_dirac", cooccurrence="parametric", use_struct3d=False,
        strong_pvalue=3.5, weak_pvalue=2.0, min_pair_counts=60.0,
    ).fit_generative(act_tr).fit_expression(tr_seqs, tr_y, l2=2.0, binary=True)
    bio_v2_p = bio_v2.predict_expression(te_seqs)
    bio_v2_auc = auroc_score(te_y, bio_v2_p)
    print(f"Biophys v1 (indep/PFM) test AUROC={bio_v1_auc:.4f} | Biophys v2 (genint-syntax/Fermi-Dirac) test AUROC={bio_v2_auc:.4f}")
    print(f"Top biophysical activity weights: {bio_v2.top_expression_weights(8)}")

    # 4. 2-Black-Box Epistemic Triage & Optimal Experiment Recommendations on real human GP5d enhancers!
    advice = advise_optimal_experiments(
        bio_v2, e2e_gen,
        f_bb1=_SigmoidWrapper(f_bb1).to(dev),
        f_bb2=_SigmoidWrapper(f_bb2).to(dev),
        seq_length=170, n_candidates_per_pair=16, n_e2e_pool=500, seed=19, device=dev,
    )
    n_ext = sum(1 for r in advice["recommendations"] if r["triage"] == "EXTRACTION_TARGET")
    n_exp = sum(1 for r in advice["recommendations"] if r["triage"] == "EXPERIMENT_TARGET")
    print(f"Optimal Experiment Triage (top 15): {n_exp} EXPERIMENT_TARGET, {n_ext} EXTRACTION_TARGET")

    summary = {
        "dataset": "Sahu et al. 2022 GP5d random enhancers 170-bp (GRE1&2 Active vs real Input)",
        "splits": {"n_train": len(tr_seqs), "n_val": len(va_seqs), "n_test": len(te_seqs)},
        "motifs_deduped": [m["name"] for m in motifs],
        "dropped_siblings": dropped,
        "test_auroc": {
            "f_bb1_dilated_cnn": round(bb1_te_auc, 4),
            "f_bb2_multiscale_cnn": round(bb2_te_auc, 4),
            "bb_ensemble": round(ens_te_auc, 4),
            "biophys_v1_indep": round(bio_v1_auc, 4),
            "biophys_v2_syntax": round(bio_v2_auc, 4),
        },
        "e2e_gen_stats": e2e_stats,
        "top_biophys_weights": bio_v2.top_expression_weights(15),
        "experiment_recommendations": advice["recommendations"][:12],
    }
    (out_dir / "sahu_gp5d_activity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'sahu_gp5d_activity_summary.json'}")
    return summary


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("adversarial_self_abstractor/runs/sahu_track2b_activity")
    run_sahu_activity(out)
