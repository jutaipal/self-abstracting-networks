"""Fast Track 4A Verification: 100% Real Human GP5d Enhancers (Sahu 2022 STARR-seq)
after fixing length-invariant max-pooling in `VisionaryPMIBilinearModule`.

Tests Official IID Test AUROC AND Strict Real-Biology OOD High-GC Test AUROC
(Train GC <= 0.47 -> Official Test GC > 0.47), where a black-box Dilated CNN
suffers catastrophic GC-shortcut inversion!
"""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")

from autoseed_graph import kmer_nd
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction
from visionary_creativity.run_stage4_real_biology_sahu_and_tfin3d_ood import (
    SAHU_ROOT,
    OUT_DIR,
    DNA_MAP,
    read_fasta_reservoir,
    strings_to_onehot,
    gc_content,
    train_bio_cnn,
    plot_stage4,
)


def main():
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== TRACK 4A (LENGTH-INVARIANT FIX): REAL HUMAN GP5d ENHANCERS ON {dev} ===", flush=True)

    act_tr = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_train.fasta.gz", 3000, seed=101)
    inp_tr = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_train.fasta.gz", 3000, seed=102)
    act_va = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_val.fasta.gz", 1000, seed=103)
    inp_va = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_val.fasta.gz", 1000, seed=104)
    act_te = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_test.fasta.gz", 1200, seed=105)
    inp_te = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_test.fasta.gz", 1200, seed=106)

    def _to_ints_rc(sl):
        out = []
        for s in sl:
            a = np.array([DNA_MAP[c] for c in s], dtype=np.uint8)
            out.append(a); out.append((3 - a[::-1]).astype(np.uint8))
        return out
    c_act = kmer_nd.count_patches(_to_ints_rc(act_tr), shape=(6,))
    c_inp = kmer_nd.count_patches(_to_ints_rc(inp_tr), shape=(6,))
    pos_sc, neg_sc = {}, {}
    for k in set(c_act) | set(c_inp):
        ca, ci = c_act.get(k, 0), c_inp.get(k, 0)
        if ca + ci < 20: continue
        z = (ca - 0.5 * (ca + ci)) / math.sqrt(0.25 * (ca + ci) + 1.0)
        if z >= 3.5: pos_sc[k] = float(z)
        if z <= -3.5: neg_sc[k] = float(-z)
    top_act_peaks = [("".join("ACGT"[int(x)] for x in p), round(sc, 2)) for p, sc in kmer_nd.local_maxima(pos_sc, shape=(6,), min_score=3.5)[:8]]
    top_rep_holes = [("".join("ACGT"[int(x)] for x in p), round(sc, 2)) for p, sc in kmer_nd.local_maxima(neg_sc, shape=(6,), min_score=3.5)[:8]]

    def _eval(tr_s, tr_y, va_s, va_y, te_s, te_y, tag, seed=42):
        Xtr = torch.from_numpy(strings_to_onehot(tr_s)).to(dev)
        ytr = torch.from_numpy(np.asarray(tr_y, dtype=np.float32)).to(dev)
        Xva = torch.from_numpy(strings_to_onehot(va_s)).to(dev)
        yva = torch.from_numpy(np.asarray(va_y, dtype=np.float32)).to(dev)
        Xte = torch.from_numpy(strings_to_onehot(te_s)).to(dev)
        yte = np.asarray(te_y, dtype=np.float64)

        bb = train_bio_cnn(Xtr, ytr, Xva, yva, is_binary=True, epochs=36, seed=seed, device=dev)
        with torch.no_grad():
            bb_auc = float(roc_auc_score(yte, torch.sigmoid(bb(Xte)).cpu().numpy()))
        bb_prob = lambda x: torch.sigmoid(bb(x))

        res_std = run_mixed_self_abstraction(
            bb_prob, Xtr, ytr, Xva, yva,
            schedule=("simple", "fqw_jth", "fqw_jth"),
            fqw_tier="fast", local_w=6, min_mdl_gain_bits=0.0002, max_round_seconds=8.0, seed=seed,
        )
        with torch.no_grad():
            std_auc = float(roc_auc_score(yte, res_std["model"](Xte).cpu().numpy()))

        res_vis = run_mixed_self_abstraction(
            bb_prob, Xtr, ytr, Xva, yva,
            schedule=("simple", "visionary_ood_bio", "visionary_ood_bio", "visionary_ood_bio", "visionary_ood_bio", "visionary_ood_bio"),
            fqw_tier="fast", local_w=6, min_mdl_gain_bits=0.0002, max_round_seconds=8.0, seed=seed,
        )
        with torch.no_grad():
            vis_auc = float(roc_auc_score(yte, res_vis["model"](Xte).cpu().numpy()))

        print(f"  [{tag}] N_tr={len(tr_s)}, N_te={len(te_s)} | CNN AUC={bb_auc:.4f} | StdASA AUC={std_auc:.4f} | ASA+VisBio AUC={vis_auc:.4f} (MDL={res_vis['final_stats']['mdl_bits']:.4f}) | Terms={[m['name'] for m in res_vis['term_provenance']]}", flush=True)
        return dict(
            n_tr=len(tr_s), n_te=len(te_s),
            cnn_auc=round(bb_auc, 4),
            std_asa_auc=round(std_auc, 4),
            std_asa_mdl=round(float(res_std["final_stats"]["mdl_bits"]), 4),
            vis_asa_auc=round(vis_auc, 4),
            vis_asa_mdl=round(float(res_vis["final_stats"]["mdl_bits"]), 4),
            vis_terms=[m["name"] for m in res_vis["term_provenance"]],
        )

    all_tr_s = act_tr + inp_tr; all_tr_y = [1]*len(act_tr) + [0]*len(inp_tr)
    all_va_s = act_va + inp_va; all_va_y = [1]*len(act_va) + [0]*len(inp_va)
    all_te_s = act_te + inp_te; all_te_y = [1]*len(act_te) + [0]*len(inp_te)

    iid_res = _eval(all_tr_s, all_tr_y, all_va_s, all_va_y, all_te_s, all_te_y, "Sahu_Official_IID", seed=42)
    gc_tr = gc_content(all_tr_s); gc_va = gc_content(all_va_s); gc_te = gc_content(all_te_s)
    ood_res = _eval(
        [s for s, g in zip(all_tr_s, gc_tr) if g <= 0.47],
        [y for y, g in zip(all_tr_y, gc_tr) if g <= 0.47],
        [s for s, g in zip(all_va_s, gc_va) if g <= 0.47],
        [y for y, g in zip(all_va_y, gc_va) if g <= 0.47],
        [s for s, g in zip(all_te_s, gc_te) if g > 0.47],
        [y for y, g in zip(all_te_y, gc_te) if g > 0.47],
        "Sahu_Real_OOD_HighGC", seed=43
    )

    # Merge updated Track 4A with saved Track 4B JSON & re-plot Stage 4 figure!
    jpath = OUT_DIR / "stage4_real_biology_ood.json"
    prev = json.load(open(jpath))
    prev["track4a_sahu_human_enhancers"] = dict(
        top_activator_peaks=top_act_peaks,
        top_forbidden_holes=top_rep_holes,
        official_iid=iid_res,
        real_ood_high_gc=ood_res,
    )
    prev["track4a_runtime_sec"] = round(time.time() - t0, 2)
    with open(jpath, "w") as f:
        json.dump(prev, f, indent=2)
    plot_stage4(prev["track4a_sahu_human_enhancers"], prev["track4b_tfin3d_degenerate_pwms"], OUT_DIR / "stage4_real_biology_ood.png")
    print(f"Done in {time.time() - t0:.1f}s -> updated {jpath}", flush=True)


if __name__ == "__main__":
    main()
