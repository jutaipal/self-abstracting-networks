"""Meta-Round 6: Decoupled Directional FQW Router Check (M3) + Two Untouched Cold Cross-Domain Tests (M6 PF00096 Zinc Fingers & M7 Human K562 lentiMPRA)."""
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

from meta_self_abstractor.benchmarks import AA_ALPHABET, evaluate_predictions, load_track_m3_dream_yeast, onehot_dna
from meta_self_abstractor.fqw_router import blind_fqw_route
from meta_self_abstractor.models import train_b0_e2e_cnn
from meta_self_abstractor.models_a8 import train_a8_fqw_routed
from meta_self_abstractor.run_cold_domainome_m5 import _encode_protein_abs
from meta_self_abstractor.run_meta_round2_and_real import agg_rows, fmt_row


def load_track_m6_cold_zinc_finger(
    seed: int = 42,
    tsv_path: Path = Path(
        "/home/agy/.gemini/antigravity-cli/brain/52369521-981c-41cd-83f7-2a4eb6c1c113/scratch/dms_data/"
        "Extended_data_Table_2_fitness_scores_normalized_domainranks.txt"
    ),
) -> dict:
    """Untouched cold fresh protein family: Domainome 1.0 PF00096 C2H2 Zinc Fingers (L=22, 22 human domains)."""
    by_dom = collections.defaultdict(list)
    with open(tsv_path, "r") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if "_PF00096_" not in row["domain_ID"] or row["STOP"] == "TRUE":
                continue
            seq = row["aa_seq"].strip().upper()
            if len(seq) != 22 or not (set(seq) <= set(AA_ALPHABET)):
                continue
            try:
                inp = float(row["mean_input_count"])
                fit = float(row["normalized_fitness"])
            except (ValueError, TypeError):
                continue
            if inp < 10.0 or not np.isfinite(fit):
                continue
            by_dom[row["domain_ID"]].append((seq, fit))

    dom_ids = sorted([d for d, items in by_dom.items() if len(items) >= 150])
    rng = np.random.default_rng(seed)
    rng.shuffle(dom_ids)
    n_tr = int(0.65 * len(dom_ids))
    n_va = max(2, int(0.15 * len(dom_ids)))
    tr_d, va_d, te_d = set(dom_ids[:n_tr]), set(dom_ids[n_tr : n_tr + n_va]), set(dom_ids[n_tr + n_va :])

    def _pack(dset):
        mut_s, wt_s, ys = [], [], []
        for did in sorted(dset):
            items = by_dom[did]
            seqs = [s for s, _ in items]
            wt = "".join(collections.Counter(s[i] for s in seqs).most_common(1)[0][0] for i in range(22))
            for s, y in items:
                if s != wt:
                    mut_s.append(s)
                    wt_s.append(wt)
                    ys.append(y)
        fm = _encode_protein_abs(mut_s)
        fw = _encode_protein_abs(wt_s)
        x = np.concatenate([fm, fm - fw], axis=1).astype(np.float32)  # (N, 50, 22)
        return x, np.array(ys, dtype=np.float32), mut_s

    tr_x, tr_y, tr_s = _pack(tr_d)
    va_x, va_y, va_s = _pack(va_d)
    te_x, te_y, te_s = _pack(te_d)
    mu, sd = float(tr_y.mean()), float(tr_y.std() + 1e-6)
    tr_y, va_y, te_y = (tr_y - mu) / sd, (va_y - mu) / sd, (te_y - mu) / sd
    print(f"[M6 Cold Domainome PF00096 Zinc Fingers] train={len(tr_y)} ({len(tr_d)} doms) | val={len(va_y)} ({len(va_d)} doms) | test={len(te_y)} ({len(te_d)} unseen doms)", flush=True)
    return {
        "name": "M6_cold_domainome_pf00096_zf",
        "in_channels": 50,
        "seq_len": 22,
        "rc_equivariant": False,
        "noise_std": None,
        "train": (tr_x, tr_y, tr_s),
        "val": (va_x, va_y, va_s),
        "test": (te_x, te_y, te_s),
        "priors": None,
        "interventions": None,
    }


def load_track_m7_cold_k562_lentimpra(
    n_train: int = 8000,
    n_val: int = 1500,
    n_test: int = 2500,
    seed: int = 42,
    tsv_path: Path = Path("/workspace/TFin3D/pfmc2/.lentimpra_data/K562_averaged.tsv"),
) -> dict:
    """Untouched cold real human enhancers: Agarwal et al. K562 lentiMPRA (official 10-fold split, 200-bp core)."""
    rng = np.random.default_rng(seed)
    tr_pool, va_pool, te_pool = [], [], []
    valid = set("ACGT")
    with open(tsv_path, "r") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("rev", "0").strip() != "0":
                continue
            s_full = row["seq"].strip().upper()
            # Strip 15-bp fixed adapters -> 200-bp variable human enhancer core
            s = s_full[15:215] if len(s_full) == 230 else s_full[:200]
            if len(s) != 200 or not (set(s) <= valid):
                continue
            y = float(row["mean_value"])
            fold = int(row["fold"])
            if fold <= 8:
                tr_pool.append((s, y))
            elif fold == 9:
                va_pool.append((s, y))
            else:
                te_pool.append((s, y))

    rng.shuffle(tr_pool)
    rng.shuffle(va_pool)
    rng.shuffle(te_pool)
    tr_rows = tr_pool[:n_train]
    va_rows = va_pool[:n_val]
    te_rows = te_pool[:n_test]

    def _pack(rows):
        seqs = [r[0] for r in rows]
        return onehot_dna(seqs), np.array([r[1] for r in rows], dtype=np.float32), seqs

    tr_x, tr_y, tr_s = _pack(tr_rows)
    va_x, va_y, va_s = _pack(va_rows)
    te_x, te_y, te_s = _pack(te_rows)
    mu, sd = float(tr_y.mean()), float(tr_y.std() + 1e-6)
    tr_y, va_y, te_y = (tr_y - mu) / sd, (va_y - mu) / sd, (te_y - mu) / sd
    print(f"[M7 Cold Human K562 lentiMPRA 200bp] train={len(tr_y)} (folds 1-8) | val={len(va_y)} (fold 9) | test={len(te_y)} (fold 10)", flush=True)
    return {
        "name": "M7_cold_human_k562_lentimpra",
        "in_channels": 4,
        "seq_len": 200,
        "rc_equivariant": True,  # Used ONLY by B0 baseline; A8 infers symmetry completely blindly!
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
    res = {}

    # 1. M3 DREAM Yeast re-verification with decoupled FQW router (rc_motifs vs directional_pos)
    print("\n================ M3_real_dream_yeast_N8k (Decoupled Blind FQW v2) ================", flush=True)
    trk_m3 = load_track_m3_dream_yeast(n_train=8000, n_val=1500, n_test=2500, seed=42)
    rinfo3 = blind_fqw_route(trk_m3["train"][0], trk_m3["train"][1], window_width=8, n_hess_samples=16, n_hess_pairs=10, seed=42, dev=dev)
    print(f"  [FQW M3 profile] {rinfo3['profile']} ({rinfo3['elapsed_s']}s)", flush=True)
    print(f"  [FQW M3 route  ] {rinfo3['route']}", flush=True)
    rows3 = []
    for s in (0, 1):
        out = train_a8_fqw_routed(trk_m3, epochs=60, route_info=rinfo3, name="A8_FQW_Routed_v2", seed=s * 13 + 5, device=dev)
        rows3.append(evaluate_predictions(out["predict"], trk_m3, out["model_stats"], out["loop_stats"]))
    agg3 = agg_rows(rows3)
    res["M3_real_dream_yeast_N8k"] = {"fqw": rinfo3, "A8_FQW_Routed_v2": {"mean": agg3, "seeds": rows3}}
    print(fmt_row("A8_FQW_Routed_v2", agg3), flush=True)

    # 2. M6 Untouched Cold Fresh Protein Family: Domainome PF00096 C2H2 Zinc Fingers (L=22)
    print("\n================ M6_cold_domainome_pf00096_zf (COLD Fresh Protein Family) ================", flush=True)
    trk_m6 = load_track_m6_cold_zinc_finger(seed=42)
    rinfo6 = blind_fqw_route(trk_m6["train"][0], trk_m6["train"][1], window_width=6, n_hess_samples=16, n_hess_pairs=10, seed=42, dev=dev)
    print(f"  [FQW M6 profile] {rinfo6['profile']} ({rinfo6['elapsed_s']}s)", flush=True)
    print(f"  [FQW M6 route  ] {rinfo6['route']}", flush=True)
    res["M6_cold_domainome_pf00096_zf"] = {"fqw": rinfo6}
    for mname, fn in [
        ("B0_E2E_CNN", lambda t, s, d: train_b0_e2e_cnn(t, epochs=32, seed=s, device=d)),
        ("A8_FQW_Routed_v2", lambda t, s, d: train_a8_fqw_routed(t, epochs=55, route_info=rinfo6, name="A8_FQW_Routed_v2", seed=s, device=d)),
    ]:
        rows = []
        for s in (0, 1):
            out = fn(trk_m6, s * 13 + 5, dev)
            rows.append(evaluate_predictions(out["predict"], trk_m6, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        res["M6_cold_domainome_pf00096_zf"][mname] = {"mean": agg, "seeds": rows}
        print(fmt_row(mname, agg), flush=True)

    # 3. M7 Untouched Cold Real Human Enhancers: Agarwal et al. K562 lentiMPRA (200-bp)
    print("\n================ M7_cold_human_k562_lentimpra (COLD Human Enhancers 200bp) ================", flush=True)
    trk_m7 = load_track_m7_cold_k562_lentimpra(n_train=8000, n_val=1500, n_test=2500, seed=42)
    rinfo7 = blind_fqw_route(trk_m7["train"][0], trk_m7["train"][1], window_width=8, n_hess_samples=16, n_hess_pairs=10, seed=42, dev=dev)
    print(f"  [FQW M7 profile] {rinfo7['profile']} ({rinfo7['elapsed_s']}s)", flush=True)
    print(f"  [FQW M7 route  ] {rinfo7['route']}", flush=True)
    res["M7_cold_human_k562_lentimpra"] = {"fqw": rinfo7}
    for mname, fn in [
        ("B0_E2E_CNN", lambda t, s, d: train_b0_e2e_cnn(t, epochs=28, seed=s, device=d)),
        ("A8_FQW_Routed_v2", lambda t, s, d: train_a8_fqw_routed(t, epochs=50, route_info=rinfo7, name="A8_FQW_Routed_v2", seed=s, device=d)),
    ]:
        rows = []
        for s in (0, 1):
            out = fn(trk_m7, s * 13 + 5, dev)
            rows.append(evaluate_predictions(out["predict"], trk_m7, out["model_stats"], out["loop_stats"]))
        agg = agg_rows(rows)
        res["M7_cold_human_k562_lentimpra"][mname] = {"mean": agg, "seeds": rows}
        print(fmt_row(mname, agg), flush=True)

    out_path = ROOT / "meta_self_abstractor/runs/round6_cold_verify.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
