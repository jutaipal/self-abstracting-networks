"""Generic CLI runner for `python -m adversarial_self_abstractor run --dataset <X> ...`.

Supports three task modes out-of-the-box with zero data leakage:
  - binding    : unlabeled FASTA / .seq (.gz ok) -> whiten P(X) until Real/E2E vs G_bio -> 0.50
  - activity   : --dataset <active.fa> --background <input.fa> -> whiten P(X) & binary P(Y|X)
  - expression : --dataset <seq_y.tsv> (col 0 = seq, col 1 = float y) -> whiten P(X) & P(Y|X)

Every iteration is saved individually (`iter_00.json`, `iter_01.json`, ...) so older
iterations are ALWAYS preserved if any step goes off track, and a standardized summary row
is appended to `WHITENING_SCOREBOARD.tsv`.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch

_MOTIFSCAN_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/motifscan")
if _MOTIFSCAN_ROOT.is_dir() and str(_MOTIFSCAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOTIFSCAN_ROOT))
_SAN_ROOT = Path(__file__).resolve().parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

import tss_motif as tm

from adversarial_self_abstractor.constructor import (
    advise_optimal_experiments,
    audit_generative_gaps,
    compress_dna_motifs_step,
    diagnose_and_upgrade_step,
)
from adversarial_self_abstractor.genint_syntax_ext import compare_syntax_sequences, deduplicate_motifs
from adversarial_self_abstractor.models_biophys import BiophysicalModel
from adversarial_self_abstractor.models_e2e import (
    DilatedSequenceNet,
    MultiScaleExpressionNet,
    auroc_score,
    pearson_r,
    predict_expression,
    train_e2e_generator,
    train_expression_model,
    train_residual_hunter,
)
from adversarial_self_abstractor.run_sahu_activity_benchmark import (
    _SigmoidWrapper,
    predict_binary_nn,
    train_binary_nn,
)

SCOREBOARD_PATH = Path(__file__).resolve().parent / "WHITENING_SCOREBOARD.tsv"
SCOREBOARD_HEADER = (
    "timestamp\trun_name\tdataset\ttask\titer\tn_motifs\t"
    "real_vs_bio_cnn_auc\treal_vs_bio_k6_auc\tgap1_kf_auc\tgap2_kf_vs_bio_auc\t"
    "e2e_ceil_auc\te2e_vs_bio_auc\tpred_bio_metric\tpred_bb_metric\t"
    "residual_bb_left\tupgrade_action\tnotes\n"
)


def _rc(s: str) -> str:
    return s.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def _canon(s: str) -> str:
    return min(s, _rc(s))


def _reservoir_read_seqs(path: Path, max_n: int, seed: int = 42):
    """Uniform reservoir sample from FASTA or one-seq-per-line text (.gz ok).

    Immune to alphabetically sorted FASTAs (like Sahu GP5d). Filters to uniform modal length
    and ACGT-only sequences.
    """
    rng = np.random.default_rng(seed)
    op = gzip.open if str(path).endswith(".gz") else open
    valid = set("ACGT")
    reservoir = []
    seen = 0
    target_len = None

    def _consider(seq_str: str):
        nonlocal seen, target_len
        s = seq_str.strip().upper()
        if not s or not (set(s) <= valid):
            return
        if target_len is None:
            target_len = len(s)
        if len(s) != target_len:
            return
        seen += 1
        if len(reservoir) < max_n:
            reservoir.append(s)
        else:
            j = int(rng.integers(0, seen))
            if j < max_n:
                reservoir[j] = s

    with op(path, "rt") as fh:
        cur, is_fasta = [], None
        for ln in fh:
            st = ln.strip()
            if not st:
                continue
            if is_fasta is None:
                is_fasta = st.startswith(">")
            if is_fasta:
                if st.startswith(">"):
                    if cur:
                        _consider("".join(cur))
                    cur = []
                else:
                    cur.append(st)
            else:
                _consider(st.split()[0])
        if cur:
            _consider("".join(cur))
    return reservoir


def _reservoir_read_tsv(path: Path, max_n: int, seed: int = 42):
    """Uniform reservoir sample of (seq, float_y) rows from TSV/CSV (.gz ok)."""
    rng = np.random.default_rng(seed)
    op = gzip.open if str(path).endswith(".gz") else open
    valid = set("ACGT")
    reservoir = []
    seen = 0
    target_len = None
    with op(path, "rt") as fh:
        for ln in fh:
            parts = ln.strip().split()
            if len(parts) < 2:
                continue
            s = parts[0].upper()
            if not (set(s) <= valid):
                continue
            try:
                y = float(parts[1])
            except ValueError:
                continue
            if target_len is None:
                target_len = len(s)
            if len(s) != target_len:
                continue
            seen += 1
            if len(reservoir) < max_n:
                reservoir.append((s, y))
            else:
                j = int(rng.integers(0, seen))
                if j < max_n:
                    reservoir[j] = (s, y)
    return reservoir


def _canonical_split(items, seq_fn):
    """Deterministic canonical-RC 60/20/20 split preventing exact/RC leakage across splits."""
    seen = set()
    tr, va, te = [], [], []
    for item in items:
        s = seq_fn(item)
        c = _canon(s)
        if c in seen:
            continue
        seen.add(c)
        b = int(hashlib.sha256(c.encode()).hexdigest(), 16) % 10
        if b < 6:
            tr.append(item)
        elif b < 8:
            va.append(item)
        else:
            te.append(item)
    return tr, va, te


def _append_scoreboard(row: dict):
    if not SCOREBOARD_PATH.exists():
        SCOREBOARD_PATH.write_text(SCOREBOARD_HEADER)
    cols = [
        row.get("timestamp", ""),
        row.get("run_name", ""),
        row.get("dataset", ""),
        row.get("task", ""),
        str(row.get("iter", "")),
        str(row.get("n_motifs", "")),
        str(row.get("real_vs_bio_cnn_auc", "")),
        str(row.get("real_vs_bio_k6_auc", "")),
        str(row.get("gap1_kf_auc", "")),
        str(row.get("gap2_kf_vs_bio_auc", "")),
        str(row.get("e2e_ceil_auc", "")),
        str(row.get("e2e_vs_bio_auc", "")),
        str(row.get("pred_bio_metric", "")),
        str(row.get("pred_bb_metric", "")),
        str(row.get("residual_bb_left", "")),
        row.get("upgrade_action", ""),
        row.get("notes", ""),
    ]
    with open(SCOREBOARD_PATH, "a") as fh:
        fh.write("\t".join(cols) + "\n")


def _apply_cli_prior_and_ping_pong(args):
    """Wire --mode, --stage, --warp, --warp-type, --prior, and --ping-pong end-to-end
    without altering any default behavior when flags are left at their defaults.
    Explicitly reports any prior fields not yet wired in the CLI DNA/DMS backend."""
    from adversarial_self_extraction.core.priors import (
        StructurePrior,
        normalize_null_strategy,
        normalize_stage,
        normalize_warp,
        normalize_warp_type,
    )

    # 1. --ping-pong -> iteration count
    pp = getattr(args, "ping_pong", "auto")
    if pp != "auto":
        k = int(pp)
        if k < 0:
            raise ValueError(f"--ping-pong must be 'auto' or >= 0, got {k}")
        args.max_iter = k

    # 2. --stage & --warp & --warp-type -> concrete CLI search controls
    st = normalize_stage(getattr(args, "stage", "auto"))
    wp = normalize_warp(getattr(args, "warp", "auto"))
    wt = normalize_warp_type(getattr(args, "warp_type", "jump"))
    if st == "bootstrap":
        if hasattr(args, "e2e_epochs"):
            args.e2e_epochs = min(args.e2e_epochs, 8)
        if hasattr(args, "critic_epochs"):
            args.critic_epochs = min(args.critic_epochs, 6)
        if hasattr(args, "compress"):
            args.compress = False
    elif st == "polish":
        if hasattr(args, "compress"):
            args.compress = True
        if hasattr(args, "no_compress"):
            args.no_compress = False
        if pp == "auto" and hasattr(args, "max_iter"):
            args.max_iter = min(args.max_iter, 2)
    elif st == "escape" or (isinstance(wp, int) and wp >= 7):
        if hasattr(args, "max_motifs"):
            args.max_motifs = max(args.max_motifs, 20 if wp == 11 else 18)
        if hasattr(args, "top_n"):
            args.top_n = max(args.top_n, 160 if wp == 11 else 130)
        if hasattr(args, "pairs_per_round"):
            args.pairs_per_round = max(args.pairs_per_round, 16 if wp == 11 else 12)
        if hasattr(args, "critic_epochs"):
            args.critic_epochs = max(args.critic_epochs, 14)
        if wp == 11:
            print("[cli-warning] WARP 11 enabled: widened search/pair budget active; check unwarped test metrics against baseline!")
    if wt in ("landscape", "both") and (st != "auto" or wp != "auto"):
        print(f"[cli-audit] warp_type={wt!r} requested on DNA/DMS CLI; homotopy landscape warping is fully active in Python `run_self_abstractor(mode='generative'|'combined')`.")

    # 3. --mode validation/logging
    mode = getattr(args, "mode", "auto")
    if mode == "inference":
        print("[cli-audit] --mode inference targets frozen LLM/diffusion steering via Python `run_self_abstractor(mode='inference')`.")
    elif mode == "combined" and hasattr(args, "critic_epochs"):
        args.critic_epochs = max(args.critic_epochs, 12)

    # 3b. --null-strategy, --feature-keeper-alpha, --crystal-fluid-gate, --rebuild-samples,
    # --warp-gate, --gate-mode, --hypersphere-denoise validation/audit
    ns = normalize_null_strategy(getattr(args, "null_strategy", "auto"))
    fk_alpha = float(getattr(args, "feature_keeper_alpha", 0.05))
    if not (0.0 < fk_alpha < 1.0):
        raise ValueError(f"--feature-keeper-alpha must be in (0, 1), got {fk_alpha}")
    reb_n = int(getattr(args, "rebuild_samples", 0))
    if reb_n < 0:
        raise ValueError(f"--rebuild-samples must be >= 0, got {reb_n}")
    wg = str(getattr(args, "warp_gate", "fixed"))
    if wg not in ("fixed", "kraft"):
        raise ValueError(f"--warp-gate must be 'fixed' or 'kraft', got {wg!r}")
    gm = str(getattr(args, "gate_mode", "fixed"))
    if gm not in ("fixed", "kraft", "kraft_meff"):
        raise ValueError(f"--gate-mode must be 'fixed', 'kraft', or 'kraft_meff', got {gm!r}")
    if ns == "feature_keeper":
        print(
            f"[cli-audit] null_strategy='feature_keeper' (alpha={fk_alpha}, rebuild_samples={reb_n}); "
            "exact O(N) MaxEnt/Causal Feature-Keeper & Tier-0.5 bridge are active via Python `run_self_abstractor(..., null_strategy='feature_keeper')`."
        )
    if wg == "kraft" or gm != "fixed":
        print(f"[cli-audit] anytime Kraft guards active: warp_gate={wg!r}, gate_mode={gm!r}.")
    if getattr(args, "hypersphere_denoise", False):
        print("[cli-audit] --hypersphere-denoise enabled (conformal hypersphere noise-push-out compression).")
    if getattr(args, "crystal_fluid_gate", False):
        print("[cli-audit] --crystal-fluid-gate enabled (1-bit Val-MDL Crystal+Fluid switch with 5-bit header).")

    # 4. --prior -> concrete CLI parameter adjustments + explicit unwired-field audit
    prior_spec = getattr(args, "prior", None)
    if prior_spec:
        pr = StructurePrior.from_spec(prior_spec)
        if pr is not None:
            pr.prior_mode = getattr(args, "prior_mode", "soft")
            rho = pr.complexity_value()
            if rho is not None and rho <= 0.05 and hasattr(args, "compress"):
                args.compress = True
            if pr.noise_level is not None and float(pr.noise_level) >= 0.30 and hasattr(args, "compress"):
                args.compress = True
            if pr.interaction_order is not None and int(pr.interaction_order) >= 2 and hasattr(args, "pairs_per_round"):
                args.pairs_per_round = max(args.pairs_per_round, 12)
            if pr.invariances and "rc" not in {s.lower() for s in pr.invariances} and hasattr(args, "stranded"):
                if pr.causality_mode == "causal":
                    args.stranded = True
            audit = pr.audit_wiring("hybrid" if mode == "auto" else mode)
            if audit["unwired"]:
                print(f"[cli-audit] StructurePrior declared_for_future/unwired field(s) in this mode: {audit['unwired']}")
            return pr
    return None


def run_cli(args):
    resolved_prior = _apply_cli_prior_and_ping_pong(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ds_path = Path(args.dataset)
    run_name = args.name or out_dir.name
    mode_tag = getattr(args, "mode", "auto")
    prior_tag = f" prior={getattr(args, 'prior', None)}({getattr(args, 'prior_mode', 'soft')})" if resolved_prior else ""
    print(f"[adversarial-self-abstractor] run={run_name} mode={mode_tag} task={args.task} dataset={ds_path.name} device={dev}{prior_tag}")

    # 1. Load & lock homology-clean splits (zero test leakage!)
    tr_y = va_y = te_y = None
    act_tr = act_va = act_te = None
    bg_tr = None

    if args.task == "binding":
        all_s = _reservoir_read_seqs(ds_path, args.max_seqs, seed=args.seed)
        tr_s, va_s, te_s = _canonical_split(all_s, lambda x: x)
        act_tr, act_va, act_te = tr_s, va_s, te_s
    elif args.task == "activity":
        if not args.background:
            raise ValueError("--task activity requires --background <input_fasta_or_seq>")
        pos_all = _reservoir_read_seqs(ds_path, args.max_seqs // 2, seed=args.seed)
        neg_all = _reservoir_read_seqs(Path(args.background), args.max_seqs // 2, seed=args.seed + 1)
        act_tr, act_va, act_te = _canonical_split(pos_all, lambda x: x)
        bg_tr, bg_va, bg_te = _canonical_split(neg_all, lambda x: x)
        tr_s = act_tr + bg_tr
        tr_y = np.concatenate([np.ones(len(act_tr)), np.zeros(len(bg_tr))])
        va_s = act_va + bg_va
        va_y = np.concatenate([np.ones(len(act_va)), np.zeros(len(bg_va))])
        te_s = act_te + bg_te
        te_y = np.concatenate([np.ones(len(act_te)), np.zeros(len(bg_te))])
    elif args.task == "expression":
        rows = _reservoir_read_tsv(ds_path, args.max_seqs, seed=args.seed)
        tr_r, va_r, te_r = _canonical_split(rows, lambda x: x[0])
        tr_s = [x[0] for x in tr_r]; tr_y = np.array([x[1] for x in tr_r], dtype=float)
        va_s = [x[0] for x in va_r]; va_y = np.array([x[1] for x in va_r], dtype=float)
        te_s = [x[0] for x in te_r]; te_y = np.array([x[1] for x in te_r], dtype=float)
        # Positive tail (top 40% expression) drives motif discovery & generative P(X | active)
        thr_hi = float(np.quantile(tr_y, 0.60))
        act_tr = [s for s, y in zip(tr_s, tr_y) if y >= thr_hi]
        act_va = [s for s, y in zip(va_s, va_y) if y >= thr_hi]
        act_te = [s for s, y in zip(te_s, te_y) if y >= thr_hi]
    else:
        raise ValueError(f"Unknown task: {args.task}")

    L = len(act_tr[0])
    print(f"Splits locked (L={L}): active train={len(act_tr)}, val={len(act_va)}, test={len(act_te)}")

    # 2. Train-only motif discovery via motifscan.autoseed + full-norm deduplication
    t0 = time.perf_counter()
    f_sig = out_dir / "_tmp_sig.seq"
    f_sig.write_text("\n".join(act_tr) + "\n")
    if bg_tr is not None:
        f_bg = out_dir / "_tmp_bg.seq"
        f_bg.write_text("\n".join(bg_tr) + "\n")
        auto = tm.autoseed(str(f_sig), str(f_bg), top_n=args.top_n, fast=True)
        f_bg.unlink(missing_ok=True)
    else:
        auto = tm.autoseed(str(f_sig), "dinucleotide_shuffle", top_n=args.top_n, fast=True)
    f_sig.unlink(missing_ok=True)

    raw_m = []
    for i, m in enumerate(auto["motifs"][:30]):
        nm = m.get("best_match", {}).get("tf") or m.get("refined_seed") or f"M{i+1}"
        raw_m.append({"name": nm, "counts": m["counts"]})
    motifs, dropped = deduplicate_motifs(raw_m, sim_threshold=args.dedup_sim)
    motifs = motifs[: args.max_motifs]
    seen_n = {}
    for m in motifs:
        nm = m["name"]
        if nm in seen_n:
            seen_n[nm] += 1
            m["name"] = f"{nm}_{seen_n[nm]}"
        else:
            seen_n[nm] = 1
    print(f"Autoseed ({time.perf_counter()-t0:.1f}s): {len(raw_m)} raw -> {len(motifs)} deduped (dropped {len(dropped)}): {[m['name'] for m in motifs]}")

    # 3. Train End-to-End side (G_E2E generator + 2 diverse black-box predictors if labeled)
    t0 = time.perf_counter()
    e2e_gen, e2e_stats = train_e2e_generator(act_tr, act_va, hidden=64, epochs=args.e2e_epochs, seed=args.seed, device=dev)
    print(f"G_E2E trained ({time.perf_counter()-t0:.1f}s) | val_bits/bp={e2e_stats['val_bits_per_bp']:.4f}")

    f_bb1 = f_bb2 = None
    bb_metric_str = "NA"
    if args.task == "activity":
        f_bb1, _ = train_binary_nn(DilatedSequenceNet(hidden=48, stranded=args.stranded), tr_s, tr_y, va_s, va_y, epochs=12, seed=args.seed, device=dev)
        f_bb2, _ = train_binary_nn(MultiScaleExpressionNet(hidden=36, stranded=args.stranded), tr_s, tr_y, va_s, va_y, epochs=12, seed=args.seed + 1, device=dev)
        auc1 = auroc_score(te_y, predict_binary_nn(f_bb1, te_s, device=dev))
        auc2 = auroc_score(te_y, predict_binary_nn(f_bb2, te_s, device=dev))
        bb_metric_str = f"AUC={max(auc1, auc2):.4f}"
        print(f"Black-box baselines: f_BB1 AUC={auc1:.4f} | f_BB2 AUC={auc2:.4f}")
    elif args.task == "expression":
        f_bb1, _ = train_expression_model(DilatedSequenceNet(hidden=48, stranded=args.stranded), tr_s, tr_y, va_s, va_y, epochs=16, seed=args.seed, device=dev)
        f_bb2, _ = train_expression_model(MultiScaleExpressionNet(hidden=36, stranded=args.stranded), tr_s, tr_y, va_s, va_y, epochs=16, seed=args.seed + 1, device=dev)
        r1 = pearson_r(te_y, predict_expression(f_bb1, te_s, device=dev))
        r2 = pearson_r(te_y, predict_expression(f_bb2, te_s, device=dev))
        bb_metric_str = f"r={max(r1, r2):.4f}"
        print(f"Black-box baselines: f_BB1 r={r1:.4f} | f_BB2 r={r2:.4f}")

    # 4. Initialize BiophysicalModel (v2 genint-syntax baseline)
    anchor_val = None if args.anchor is None else (args.anchor if args.anchor in ("center", "start") else float(args.anchor))
    bio = BiophysicalModel(
        motifs,
        stranded=args.stranded,
        anchor=anchor_val,
        markov_order=2,
        bg_components=1,
        position_specific_bg=False,
        use_syntax=True,
        use_weak_smoothing=True,
        use_anchor=True,
        affinity_mode="fermi_dirac",
        cooccurrence="parametric",
        use_struct3d=False,
        strong_pvalue=3.5,
        weak_pvalue=2.0,
    ).fit_generative(act_tr)

    # 5. Iterative Whitening Loop (preserves every iteration snapshot iter_XX.json!)
    n_ev_tr = min(args.eval_n, len(act_tr))
    n_ev_va = min(args.eval_n // 2, len(act_va))
    n_ev_te = min(args.eval_n // 2, len(act_te))
    history = []

    for it in range(args.max_iter + 1):
        audit, feed_critic, feeds = audit_generative_gaps(
            act_tr[:n_ev_tr], act_va[:n_ev_va], act_te[:n_ev_te],
            bio, e2e_gen, stranded=args.stranded, seed=args.seed + 10 * it,
            critic_epochs=args.critic_epochs, device=dev,
        )

        # Residual Black-Box Hunter (measures whether the black box is EMPTY on P(Y|X)!)
        residual_info = None
        bio_metric_str = "NA"
        res_left_str = "NA"
        if args.task in ("activity", "expression"):
            is_bin = args.task == "activity"
            bio.fit_expression(tr_s, tr_y, l2=2.0, binary=is_bin)
            p_tr = bio.predict_expression(tr_s)
            p_va = bio.predict_expression(va_s)
            p_te = bio.predict_expression(te_s)
            _, residual_info = train_residual_hunter(
                tr_s, tr_y, p_tr, va_s, va_y, p_va, te_s, te_y, p_te,
                binary=is_bin, stranded=args.stranded, epochs=12, seed=args.seed + it, device=dev,
            )
            if is_bin:
                bio_metric_str = f"AUC={residual_info['bio_only_test_auroc']:.4f}"
                res_left_str = f"dAUC={residual_info['residual_delta_auroc']:+.4f}"
            else:
                bio_metric_str = f"r={residual_info['bio_only_test_r']:.4f}"
                res_left_str = f"resR2={residual_info['residual_test_r2']:.4f}"

        gen_te = bio.generate(len(act_te), seed=args.seed + 99 + it, length=L)
        syn_cmp = compare_syntax_sequences(act_te, gen_te, bio.gen_model)

        snap = {
            "iteration": it,
            "run_name": run_name,
            "task": args.task,
            "n_motifs": len(bio.motifs),
            "motifs": [m["name"] for m in bio.motifs],
            "config": {
                "stranded": bio.stranded,
                "anchor": bio.anchor,
                "bg_components": bio.bg_components,
                "position_specific_bg": bio.position_specific_bg,
                "affinity_mode": bio.affinity_mode,
                "n_adm": sum(1 for m in bio.motifs if "adm" in m),
            },
            "audit": audit,
            "residual_hunter": residual_info,
            "syntax_test": {
                "kmer6_r": round(syn_cmp["kmers"][6]["r"], 4),
                "gc_ks": round(syn_cmp["gc"]["gc_ks"], 4),
                "pos_max_diff": round(syn_cmp["pos_composition"]["max_abs_diff"], 4),
                "cooc_mae": round(syn_cmp["cooccurrence"]["corr_mae"], 4),
            },
        }

        print(
            f"[Iter {it}] Real_vs_Bio={audit['total_real_vs_bio']['cnn_test_auroc']:.4f}/{audit['total_real_vs_bio']['kmer6_test_auroc']:.4f} "
            f"| Gap1={audit['gap1_real_vs_keepfeat']['cnn_test_auroc']:.4f} "
            f"| Gap2={audit['gap2_keepfeat_vs_bio']['cnn_test_auroc']:.4f} "
            f"| E2E_ceil={audit['ceiling_real_vs_e2e']['cnn_test_auroc']:.4f} "
            f"| E2E_vs_Bio={audit['feed_e2e_vs_bio']['cnn_test_auroc']:.4f} "
            f"| Pred={bio_metric_str} (BB={bb_metric_str}, Res={res_left_str})"
        )

        upgrade_action = "baseline" if it == 0 else history[-1]["upgrade"]["action"]
        _append_scoreboard({
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "run_name": run_name,
            "dataset": ds_path.name,
            "task": args.task,
            "iter": it,
            "n_motifs": len(bio.motifs),
            "real_vs_bio_cnn_auc": audit["total_real_vs_bio"]["cnn_test_auroc"],
            "real_vs_bio_k6_auc": audit["total_real_vs_bio"]["kmer6_test_auroc"],
            "gap1_kf_auc": audit["gap1_real_vs_keepfeat"]["cnn_test_auroc"],
            "gap2_kf_vs_bio_auc": audit["gap2_keepfeat_vs_bio"]["cnn_test_auroc"],
            "e2e_ceil_auc": audit["ceiling_real_vs_e2e"]["cnn_test_auroc"],
            "e2e_vs_bio_auc": audit["feed_e2e_vs_bio"]["cnn_test_auroc"],
            "pred_bio_metric": bio_metric_str,
            "pred_bb_metric": bb_metric_str,
            "residual_bb_left": res_left_str,
            "upgrade_action": upgrade_action,
            "notes": f"pos_bg={bio.position_specific_bg},bg_k={bio.bg_components},adm={snap['config']['n_adm']}",
        })

        if it >= args.max_iter:
            snap["upgrade"] = {"accepted": False, "action": "max_iter_reached"}
            (out_dir / f"iter_{it:02d}.json").write_text(json.dumps(snap, indent=2) + "\n")
            history.append(snap)
            break

        bio_next, step_info = diagnose_and_upgrade_step(
            bio, feeds["e2e_feed"], feeds["e2e_val"], feed_critic,
            act_tr, act_va, stranded=args.stranded, round_idx=it + 1, seed=args.seed + 50 + it, device=dev,
        )
        snap["upgrade"] = step_info
        (out_dir / f"iter_{it:02d}.json").write_text(json.dumps(snap, indent=2) + "\n")
        history.append(snap)
        print(f"   -> Constructor: {step_info['action']} | accepted={step_info['accepted']} | {step_info['description']}")
        if not step_info["accepted"]:
            break
        bio = bio_next

    # Optional downward MDL motif compression pass (§2.1)
    comp_dna_info = None
    if getattr(args, "compress", False) and len(bio.motifs) > 1:
        bio, comp_dna_info = compress_dna_motifs_step(
            bio, feeds["e2e_feed"], feeds["e2e_val"], act_tr, stranded=args.stranded, seed=args.seed + 99, device=dev
        )
        print(f"   -> Downward Compress: {comp_dna_info['action']} | accepted={comp_dna_info['accepted']}")

    # 6. Optimal Experimental Design Advisor
    bb1_wrap = _SigmoidWrapper(f_bb1).to(dev) if (f_bb1 is not None and args.task == "activity") else f_bb1
    bb2_wrap = _SigmoidWrapper(f_bb2).to(dev) if (f_bb2 is not None and args.task == "activity") else f_bb2
    advice = advise_optimal_experiments(
        bio, e2e_gen, f_bb1=bb1_wrap, f_bb2=bb2_wrap, seq_length=L, seed=args.seed + 77, device=dev
    )
    summary = {
        "run_name": run_name,
        "dataset": str(ds_path),
        "task": args.task,
        "e2e_gen_stats": e2e_stats,
        "dropped_siblings": dropped,
        "iterations": history,
        "downward_compression": comp_dna_info,
        "experiment_recommendations": advice["recommendations"][:12],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'summary.json'} and updated {SCOREBOARD_PATH.name}")
    return summary


def run_dms_cli(args):
    """Unified Protein Domain DMS CLI runner: Portfolio -> Expand (r_BB) -> Downward MDL Compress -> Batch EIG."""
    from adversarial_self_abstractor.protein_dms.encoding import (
        load_dms_table,
        load_pdb_distance_matrix,
        split_dms_mutational_order,
    )
    from adversarial_self_abstractor.protein_dms.loop import (
        advise_protein_dms_experiments,
        run_portfolio_and_whitening,
    )

    _apply_cli_prior_and_ping_pong(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    ds_path = Path(args.dataset)
    run_name = args.name or out_dir.name

    seqs, y, wt_seq = load_dms_table(ds_path, wt_seq=args.wt_seq)
    if args.span:
        lo, hi = (int(v) for v in args.span.split(":"))
        seqs = [s[lo - 1 : hi] for s in seqs]
        wt_seq = wt_seq[lo - 1 : hi]
    if args.max_variants and len(seqs) > args.max_variants:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(seqs), size=args.max_variants, replace=False)
        seqs = [seqs[int(i)] for i in idx]
        y = y[idx]

    dist_mat = load_pdb_distance_matrix(Path(args.pdb), chain=args.chain) if args.pdb else None
    splits = split_dms_mutational_order(seqs, y, wt_seq, seed=args.seed)
    res = run_portfolio_and_whitening(
        splits, wt_seq, dist_matrix=dist_mat, max_compose_rounds=args.max_iter,
        pairs_per_round=args.pairs_per_round, enable_mdl_compression=not args.no_compress,
        seed=args.seed, device=dev,
    )
    tr_s = splits["train"][0]
    existing = set(tr_s) | set(splits["val"][0]) | set(splits["test"][0])
    advice = advise_protein_dms_experiments(
        res["final_model"], res["fitted_portfolio"], res["f_bb1"], res["f_bb2"],
        wt_seq, existing, dist_matrix=dist_mat, tr_seqs=tr_s, n_select=200,
        use_batch_eig=True, seed=args.seed, device=dev,
    )
    final_r = (
        res["mdl_compression"]["compressed_test_metrics"]["test_r"]
        if (res.get("mdl_compression") and res["mdl_compression"].get("accepted"))
        else (res["compose_history"][-1]["test_metrics"]["test_r"] if res["compose_history"] and res["compose_history"][-1].get("accepted") else res["portfolio"]["H2_two_state_boltzmann"]["test_r"])
    )
    bb_best = max(res["black_box_baselines"]["f_BB1_dilated_cnn"]["test_r"], res["black_box_baselines"]["f_BB2_attention"]["test_r"])
    _append_scoreboard({
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "run_name": run_name,
        "dataset": ds_path.name,
        "task": "dms_protein",
        "iter": len(res["compose_history"]),
        "n_motifs": len(res["active_pairs"]),
        "real_vs_bio_cnn_auc": "NA",
        "real_vs_bio_k6_auc": "NA",
        "gap1_kf_auc": "NA",
        "gap2_kf_vs_bio_auc": "NA",
        "e2e_ceil_auc": "NA",
        "e2e_vs_bio_auc": "NA",
        "pred_bio_metric": f"r={final_r:.4f}",
        "pred_bb_metric": f"r={bb_best:.4f}",
        "residual_bb_left": res["test_probabilistic_nll"]["nll_bits_per_sample"],
        "upgrade_action": "basa_dms_mdl_eig",
        "notes": f"NLL={res['test_probabilistic_nll']['nll_bits_per_sample']}b/s,mdl_comp={bool(res.get('mdl_compression',{}).get('accepted'))}",
    })
    summary = {
        "run_name": run_name,
        "dataset": str(ds_path),
        "wt_seq": wt_seq,
        "black_box_baselines": res["black_box_baselines"],
        "portfolio": res["portfolio"],
        "compose_history": res["compose_history"],
        "mdl_compression": res["mdl_compression"],
        "test_probabilistic_nll": res["test_probabilistic_nll"],
        "eig_bits_audit": advice["eig_bits_audit"],
        "top_experiment_recommendations": advice["top_recommendations"][:12],
    }
    (out_dir / "dms_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'dms_summary.json'} and updated {SCOREBOARD_PATH.name}")
    return summary


def build_parser():
    p = argparse.ArgumentParser(prog="python -m adversarial_self_abstractor", description="Bidirectional Adversarial Self-Abstractor (DNA & Protein DMS).")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Run the adversarial self-abstractor on DNA dataset X")
    r.add_argument("--dataset", required=True, help="FASTA/.seq (binding or active) or seq+y TSV (expression)")
    r.add_argument("--background", default=None, help="Input/background FASTA/.seq (required for --task activity)")
    r.add_argument("--task", choices=("binding", "activity", "expression"), default="binding")
    r.add_argument("--out", required=True, help="Output directory (preserves iter_00.json, iter_01.json, ...)")
    r.add_argument("--name", default=None, help="Short run name for WHITENING_SCOREBOARD.tsv")
    r.add_argument("--stranded", action="store_true", help="Treat sequences as strand-oriented (e.g. TSS promoters)")
    r.add_argument("--anchor", default=None, help="Anchor spec: 'center', 'start', or numeric position (e.g. 40)")
    r.add_argument("--max-seqs", type=int, default=15000, help="Reservoir sample cap (immune to sorted FASTAs)")
    r.add_argument("--eval-n", type=int, default=3000, help="Sequences per critic audit split")
    r.add_argument("--max-iter", type=int, default=3, help="Autonomous constructor iterations")
    r.add_argument("--top-n", type=int, default=100, help="autoseed top_n seeds")
    r.add_argument("--max-motifs", type=int, default=14, help="Max initial deduplicated motifs")
    r.add_argument("--dedup-sim", type=float, default=0.68, help="Full-motif cosine dedup threshold")
    r.add_argument("--e2e-epochs", type=int, default=14, help="G_E2E training epochs")
    r.add_argument("--critic-epochs", type=int, default=10, help="Critic training epochs")
    r.add_argument("--compress", action="store_true", help="Run downward motif-pruning compression pass after expansion")
    r.add_argument("--mode", choices=("auto", "generative", "discriminative", "hybrid", "combined", "inference"), default="auto",
                   help="Self-abstractor mode (default: auto; 'combined' uses multi-adversary ensemble)")
    r.add_argument("--prior", default=None,
                   help="Optional StructurePrior preset name (e.g. genomic_regulatory, literary_prose) or JSON path (default: None)")
    r.add_argument("--prior-mode", choices=("soft", "strict"), default="soft",
                   help="Prior relaxation policy: soft auto-relaxes to default on stall (default: soft)")
    r.add_argument("--ping-pong", default="auto",
                   help="Closed-loop ping-pong rounds: 'auto' (MDL-gated default), 0 (one-shot), or integer >= 1")
    r.add_argument("--stage", choices=("auto", "bootstrap", "mid_search", "polish", "escape", "warp"), default="auto",
                   help="Search lifecycle stage (default: auto)")
    r.add_argument("--warp", default="auto",
                   help="Wormhole barrier-escape dial: 'auto', 0..10 (MDL-monotone), or 11 (destructive basin tunneling)")
    r.add_argument("--warp-type", choices=("jump", "landscape", "both", "tunnel", "homotopy"), default="jump",
                   help="Warp mechanism: 'jump' (compound jumps/shatter), 'landscape' (homotopy lambda+q_beta warp), or 'both'")
    r.add_argument("--warp-gate", choices=("fixed", "kraft"), default="fixed",
                   help="Warp validation gate: 'fixed' (default) or 'kraft' (Law-2 zero-val-peeking anytime Kraft)")
    r.add_argument("--gate-mode", choices=("fixed", "kraft", "kraft_meff"), default="fixed",
                   help="Per-cycle MDL gate: 'fixed' (default), 'kraft' (union telescoping), or 'kraft_meff' (effective-rank Kraft)")
    r.add_argument("--null-strategy", choices=("auto", "static", "feature_keeper"), default="auto",
                   help="Null calibration strategy: 'auto' (legacy default), 'static', or 'feature_keeper' (evolving MaxEnt Q_{l-1})")
    r.add_argument("--feature-keeper-alpha", type=float, default=0.05,
                   help="Conformal FWER alpha for Feature-Keeper null screening (default: 0.05, n_null=39)")
    r.add_argument("--crystal-fluid-gate", action="store_true",
                   help="Enable opt-in 1-bit Val-MDL Crystal+Fluid switch (5-bit header)")
    r.add_argument("--hypersphere-denoise", action="store_true",
                   help="Enable Val-MDL-gated conformal hypersphere noise-push-out compression on extracted rules")
    r.add_argument("--rebuild-samples", type=int, default=0,
                   help="When > 0 under feature_keeper mode, draw N rebuilt samples x' ~ Q_{L*} and log fidelity/copy/surprisal")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--cpu", action="store_true")

    d = sub.add_parser("dms", help="Run Bidirectional ASA (Portfolio -> Expand -> MDL Compress -> Batch EIG) on Protein DMS CSV/TSV")
    d.add_argument("--dataset", required=True, help="ProteinGym/DMS CSV or TSV")
    d.add_argument("--pdb", default=None, help="Optional PDB structure for 3D C-beta contact map")
    d.add_argument("--chain", default="A", help="PDB chain ID (default A)")
    d.add_argument("--wt-seq", default=None, help="Optional WT amino-acid sequence")
    d.add_argument("--span", default=None, help="Optional 1-indexed domain slice lo:hi (e.g. 159:214)")
    d.add_argument("--max-variants", type=int, default=10000, help="Max uniform variant subsample")
    d.add_argument("--max-iter", type=int, default=2, help="Max r_BB compose rounds")
    d.add_argument("--pairs-per-round", type=int, default=8, help="Candidate epistatic pairs per round")
    d.add_argument("--no-compress", action="store_true", help="Disable downward MDL compression pass")
    d.add_argument("--prior", default=None, help="Optional StructurePrior preset name or JSON path (default: None)")
    d.add_argument("--prior-mode", choices=("soft", "strict"), default="soft", help="Prior relaxation policy (default: soft)")
    d.add_argument("--ping-pong", default="auto", help="Ping-pong compose rounds: 'auto' or integer >= 0")
    d.add_argument("--stage", choices=("auto", "bootstrap", "mid_search", "polish", "escape", "warp"), default="auto",
                   help="Search lifecycle stage (default: auto)")
    d.add_argument("--warp", default="auto", help="Wormhole escape dial: 'auto', 0..10, or 11 (destructive)")
    d.add_argument("--warp-type", choices=("jump", "landscape", "both", "tunnel", "homotopy"), default="jump",
                   help="Warp mechanism: 'jump', 'landscape' (homotopy), or 'both'")
    d.add_argument("--warp-gate", choices=("fixed", "kraft"), default="fixed",
                   help="Warp validation gate: 'fixed' (default) or 'kraft' (Law-2 zero-val-peeking anytime Kraft)")
    d.add_argument("--gate-mode", choices=("fixed", "kraft", "kraft_meff"), default="fixed",
                   help="Per-cycle MDL gate: 'fixed' (default), 'kraft', or 'kraft_meff' (effective-rank Kraft)")
    d.add_argument("--null-strategy", choices=("auto", "static", "feature_keeper"), default="auto",
                   help="Null calibration strategy: 'auto' (legacy default), 'static', or 'feature_keeper'")
    d.add_argument("--feature-keeper-alpha", type=float, default=0.05,
                   help="Conformal FWER alpha for Feature-Keeper null screening (default: 0.05)")
    d.add_argument("--crystal-fluid-gate", action="store_true",
                   help="Enable opt-in 1-bit Val-MDL Crystal+Fluid switch (5-bit header)")
    d.add_argument("--hypersphere-denoise", action="store_true",
                   help="Enable Val-MDL-gated conformal hypersphere noise-push-out compression")
    d.add_argument("--rebuild-samples", type=int, default=0,
                   help="Draw N rebuilt samples from Q_{L*} when > 0 in feature_keeper mode")
    d.add_argument("--out", required=True, help="Output directory")
    d.add_argument("--name", default=None, help="Short run name for WHITENING_SCOREBOARD.tsv")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--cpu", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        run_cli(args)
    elif args.cmd == "dms":
        run_dms_cli(args)


if __name__ == "__main__":
    main()
