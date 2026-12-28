"""Untouched Cold Lockbox Verification: Real Human PSD95-PDZ3 (DLG4_HUMAN_Faure_2021, L=84).

Never touched during development or GB1 fix! Verifies with ZERO tuning that the two general
fixes (RMS-normalized DC-free SpectralFFT + SharedPairwisePotentialModule) generalize cleanly
without overfitting to GB1 test.

Saves full raw JSON to `adversarial_self_abstractor/runs/protein_dms_cold_pdz3_lockbox/summary.json`.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

_SAN_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_SAN_ROOT) not in sys.path:
    sys.path.insert(0, str(_SAN_ROOT))

from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction
from adversarial_self_abstractor.protein_dms.encoding import AA_ALPHABET, split_dms_mutational_order
from adversarial_self_abstractor.protein_dms.run_grb2_fqw_vs_eki import (
    encode_wt_delta_onehot,
    eval_test_metrics,
    train_delta_cnn,
)


def load_pdz3(csv_path: Path, span_1idx=(311, 394)):
    lo, hi = span_1idx
    singles, doubles = [], []
    wt_seq = None
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            full_s = row["mutated_sequence"].strip().upper()
            dom_s = full_s[lo - 1 : hi]
            if not (set(dom_s) <= set(AA_ALPHABET)):
                continue
            y = float(row["DMS_score"])
            muts = row["mutant"].split(":")
            if wt_seq is None:
                arr = list(full_s)
                for m in muts:
                    arr[int(m[1:-1]) - 1] = m[0]
                wt_seq = "".join(arr[lo - 1 : hi])
            if len(muts) == 1:
                singles.append((dom_s, y))
            elif len(muts) == 2:
                doubles.append((dom_s, y))
    return singles, doubles, wt_seq


def main():
    csv_path = Path("/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/DMS_ProteinGym_substitutions/DLG4_HUMAN_Faure_2021.csv")
    out_dir = _SAN_ROOT / "adversarial_self_abstractor/runs/protein_dms_cold_pdz3_lockbox"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42
    singles, doubles, wt_seq = load_pdz3(csv_path)
    seqs_main = [s for s, _ in singles] + [s for s, _ in doubles]
    y_main = np.array([v for _, v in singles] + [v for _, v in doubles], dtype=np.float64)
    splits = split_dms_mutational_order(seqs_main, y_main, wt_seq, double_train_frac=0.55, double_val_frac=0.15, seed=seed)
    tr_seqs, tr_y, _ = splits["train"]
    va_seqs, va_y, _ = splits["val"]
    te_seqs, te_y, _ = splits["test"]
    print(f"[UNTOUCHED COLD LOCKBOX: PSD95-PDZ3] L={len(wt_seq)} on {dev} | train={len(tr_seqs)}, val={len(va_seqs)}, test_unseen_doubles={len(te_seqs)}")

    X_tr = encode_wt_delta_onehot(tr_seqs, wt_seq, dev)
    X_va = encode_wt_delta_onehot(va_seqs, wt_seq, dev)
    X_te = encode_wt_delta_onehot(te_seqs, wt_seq, dev)
    y_tr_t = torch.from_numpy(tr_y.astype(np.float32)).to(dev)
    y_va_t = torch.from_numpy(va_y.astype(np.float32)).to(dev)

    t0 = time.perf_counter()
    bb_cnn = train_delta_cnn(X_tr, y_tr_t, X_va, y_va_t, epochs=35, batch_size=128, seed=seed)
    bb_time = round(time.perf_counter() - t0, 2)
    bb_params = int(sum(p.numel() for p in bb_cnn.parameters()))
    bb_test = eval_test_metrics(bb_cnn, X_te, te_y, k_eff=bb_params, n_train=len(tr_seqs))
    print(f"[0. Black-Box DeltaProteinCNN] test_r={bb_test['test_r']} | test_r2={bb_test['test_r2']} | nll={bb_test['test_nll_bits']} ({bb_time}s)")

    modes = [
        ("1_FQW_1round_simplest", ("simple", "fqw_jth"), "standard", False),
        ("2_MIXED_output_additive_blind", ("simple", "fqw_jth", "algo_eki"), "standard", False),
        ("3_MIXED_latent_energy_blind", ("simple", "fqw_jth", "algo_eki"), "standard", True),
    ]

    results = {
        "dataset": "DLG4_HUMAN_Faure_2021 (PSD95-PDZ3, L=84, C=20, UNTOUCHED COLD LOCKBOX)",
        "split_sizes": {"train": len(tr_seqs), "val": len(va_seqs), "test_unseen_doubles": len(te_seqs)},
        "black_box_delta_cnn": {"elapsed_s": bb_time, **bb_test},
        "modes": {},
    }
    for mode_name, sched, tier, use_lat in modes:
        print(f"\n--- Running {mode_name} | schedule={sched} | latent={use_lat} ---")
        out = run_mixed_self_abstraction(
            lambda x: bb_cnn(x),
            X_tr, y_tr_t, X_va, y_va_t,
            schedule=sched, fqw_tier=tier, compose_in_latent_energy=use_lat,
            local_w=6, min_mdl_gain_bits=0.005, max_round_seconds=45.0,
            compress_at_end=True, seed=seed,
        )
        tm = eval_test_metrics(out["model"], X_te, te_y, out["final_stats"]["k_eff"], len(tr_seqs))
        results["modes"][mode_name] = {
            "elapsed_s": out["total_elapsed_s"],
            "val_stats": out["final_stats"],
            "test_stats": tm,
            "term_provenance": out["term_provenance"],
            "history": out["history"],
        }
        print(
            f"  => test_r={tm['test_r']} | test_r2={tm['test_r2']} | test_nll={tm['test_nll_bits']} | "
            f"test_mdl={tm['test_mdl_bits']} | k_eff={tm['k_eff']} | time={out['total_elapsed_s']}s"
        )
        print(f"  => provenance: {[(m['source'], m['name'], m['k_eff'], m.get('composed_in_latent_energy', False)) for m in out['term_provenance']]}")

    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved cold PDZ3 lockbox results to {out_path}")


if __name__ == "__main__":
    main()
