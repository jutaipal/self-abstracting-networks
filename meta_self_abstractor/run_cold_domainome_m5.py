"""Track M5: Truly Untouched Cold Cross-Homolog Meta-Test (Domainome 1.0 PF00046 Human Homeodomains).

Evaluates B0_E2E_CNN vs A7_MultiScale_1Prim_pos vs A7_DegenPeel_1peel_pos completely COLD
on 6 completely unseen human homeodomain proteins (whole-domain split, zero overlap).
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meta_self_abstractor.benchmarks import AA_ALPHABET, AA_PROPS, AA_TO_IDX, evaluate_predictions
from meta_self_abstractor.models import train_b0_e2e_cnn
from meta_self_abstractor.models_a7 import train_a7_multiscale_san
from meta_self_abstractor.run_meta_round2_and_real import agg_rows, fmt_row


def _encode_protein_abs(seqs: list[str]) -> np.ndarray:
    n, L = len(seqs), len(seqs[0])
    lut = np.full(128, 0, dtype=np.int8)
    for ch, idx in AA_TO_IDX.items():
        lut[ord(ch)] = idx
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n, L)
    codes = lut[raw]
    oh = np.zeros((n, 20, L), dtype=np.float32)
    for a in range(20):
        oh[:, a, :] = (codes == a).astype(np.float32)
    phys = AA_PROPS[codes].transpose(0, 2, 1)
    return np.concatenate([oh, phys], axis=1).astype(np.float32)


def load_track_m5_domainome_pf00046(
    seed: int = 42,
    tsv_path: Path = Path(
        "/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/"
        "Extended_data_Table_2_fitness_scores_normalized_domainranks.txt"
    ),
) -> dict:
    by_dom = collections.defaultdict(list)
    with open(tsv_path, "r") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if "_PF00046_" not in row["domain_ID"] or row["STOP"] == "TRUE":
                continue
            seq = row["aa_seq"].strip().upper()
            if len(seq) != 56 or not (set(seq) <= set(AA_ALPHABET)):
                continue
            try:
                inp = float(row["mean_input_count"])
                fit = float(row["normalized_fitness"])
            except (ValueError, TypeError):
                continue
            if inp < 10.0 or not np.isfinite(fit):
                continue
            by_dom[row["domain_ID"]].append((seq, fit))

    dom_ids = sorted([d for d, items in by_dom.items() if len(items) >= 200])
    rng = np.random.default_rng(seed)
    rng.shuffle(dom_ids)
    tr_d, va_d, te_d = set(dom_ids[:19]), set(dom_ids[19:23]), set(dom_ids[23:])

    def _pack(dset):
        mut_s, wt_s, ys = [], [], []
        for did in sorted(dset):
            items = by_dom[did]
            seqs = [s for s, _ in items]
            wt = "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(56))
            for s, y in items:
                if s != wt:
                    mut_s.append(s)
                    wt_s.append(wt)
                    ys.append(y)
        fm = _encode_protein_abs(mut_s)
        fw = _encode_protein_abs(wt_s)
        x = np.concatenate([fm, fm - fw], axis=1).astype(np.float32)  # (N, 50, 56)
        return x, np.array(ys, dtype=np.float32), mut_s

    tr_x, tr_y, tr_s = _pack(tr_d)
    va_x, va_y, va_s = _pack(va_d)
    te_x, te_y, te_s = _pack(te_d)
    mu, sd = float(tr_y.mean()), float(tr_y.std() + 1e-6)
    tr_y = (tr_y - mu) / sd
    va_y = (va_y - mu) / sd
    te_y = (te_y - mu) / sd
    print(f"[M5 Cold Domainome PF00046] train={len(tr_y)} ({len(tr_d)} doms) | val={len(va_y)} ({len(va_d)} doms) | test={len(te_y)} ({len(te_d)} unseen doms)", flush=True)
    return {
        "name": "M5_cold_domainome_pf00046",
        "in_channels": 50,
        "seq_len": 56,
        "rc_equivariant": False,
        "noise_std": None,
        "train": (tr_x, tr_y, tr_s),
        "val": (va_x, va_y, va_s),
        "test": (te_x, te_y, te_s),
        "priors": None,
        "interventions": None,
    }


def main():
    torch.set_num_threads(8)
    dev = torch.device("cpu")
    trk = load_track_m5_domainome_pf00046(seed=42)
    models = [
        ("B0_E2E_CNN", lambda t, s, d: train_b0_e2e_cnn(t, epochs=24, seed=s, device=d)),
        ("A7_MultiScale_1Prim_pos", lambda t, s, d: train_a7_multiscale_san(
            t, epochs=45, n_peels=0, use_multiscale=True, use_pos_linear=True, name="A7_MultiScale_1Prim_pos", seed=s, device=d)),
        ("A7_DegenPeel_1peel_pos", lambda t, s, d: train_a7_multiscale_san(
            t, epochs=45, n_peels=1, use_multiscale=True, use_pos_linear=True, name="A7_DegenPeel_1peel_pos", seed=s, device=d)),
    ]
    res = {}
    for mname, fn in models:
        rows = []
        for s in (0, 1):
            out = fn(trk, s * 13 + 5, dev)
            rows.append(evaluate_predictions(out["predict"], trk, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        res[mname] = {"mean": agg, "seeds": rows}
        print(fmt_row(mname, agg), flush=True)

    out_path = ROOT / "meta_self_abstractor/runs/round4_cold_domainome_m5.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
