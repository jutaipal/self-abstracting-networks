"""Stage 4: Real Biological OOD Generalisation Inside `adversarial_self_abstractor`.

Tests `tier="visionary_ood_bio"` (double-stranded RC-invariant + soft-anchored degenerate PWM
refinement + signed contrastive positive/negative Autoseed + PMI-negative combinatorial mining)
on TWO real biophysical / real human genomic benchmarks (zero data leakage!):

  Track 4A — 100% REAL MEASURED HUMAN GP5d ENHANCERS (Sahu et al., 2022, Nature Genetics,
             Zenodo 5101420; official train / val / test FASTA splits, 170-bp DNA):
    - Uniform reservoir sampling across the alphabetically sorted official FASTA splits.
    - Audits BOTH:
        (i) Official IID Test AUROC (Active GP5d enhancers vs random Input library), AND
        (ii) REAL-BIOLOGY OOD GC-SHIFT & HIGH-COMPLEXITY TEST AUROC:
             Trains STRICTLY on low/mid-GC enhancers (GC <= 0.54) and evaluates zero-shot OOD
             generalisation on REAL held-out high-GC enhancers (GC > 0.54) from the official Test
             split — testing whether interpretable visionary motifs/interactions beat black-box
             CNN & Standard ASA under real biological compositional distribution shift!
    - Also runs a Signed Autoseed Forbidden-Hole Audit on real human GP5d enhancers (what real
      motifs are enriched activators vs. statistically depleted holes in active human enhancers?).

  Track 4B — REAL DEGENERATE HUMAN `TFin3D` CRYSTAL PWMs (`atlas_v03_compact.json`, Tier-1
             crystal structures: AP-1/JUN, ETS/ELF, SOX, KLF/SP, GATA, MYC/E-box):
    - Generates realistic continuous Boltzmann TF-binding affinities from REAL degenerate human
      crystal PFMs (NOT exact 6-mer strings!) with confounded training co-occurrence, rare
      depleted epistasis E1, and 0-count forbidden-hole epistasis E2.
    - Compares Blackbox CNN vs Standard ASA vs ASA + `visionary_ood_bio` (Passive & Active
      60 Taboo-PMI Probes) on strict held-out OOD combinatorial shift!
"""
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, r2_score, mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")

from autoseed_graph import kmer_nd
from adversarial_self_abstractor.proposer_router import run_mixed_self_abstraction
from visionary_creativity.asa_visionary_proposer import propose_visionary_ood_probes

SAHU_ROOT = Path("/workspace/steric_gpu/data/priority2/sahu_quant/STARR-seq-Zenodo/GP5d_random_enhancer_STARR-seq_data")
TFIN3D_ATLAS = Path("/home/agy/.gemini/antigravity-cli/scratch/TFin3D/pfmc2/atlas_v03/atlas_v03_compact.json")
OUT_DIR = Path(REPO_ROOT) / "visionary_creativity" / "results" / "stage4_real_biology_ood"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DNA_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}


def read_fasta_reservoir(path: Path, max_n: int, seq_len: int = 170, seed: int = 42) -> list[str]:
    """Uniform reservoir sample across alphabetically sorted Sahu FASTA.gz splits."""
    rng = np.random.default_rng(seed)
    res, cur = [], []
    valid = set("ACGT")
    seen = 0

    def _add(s):
        nonlocal seen
        if len(s) == seq_len and set(s) <= valid:
            seen += 1
            if len(res) < max_n:
                res.append(s)
            else:
                j = int(rng.integers(0, seen))
                if j < max_n:
                    res[j] = s

    with gzip.open(path, "rt") as fh:
        for ln in fh:
            if ln.startswith(">"):
                if cur:
                    _add("".join(cur).upper())
                cur = []
            else:
                cur.append(ln.strip())
    if cur:
        _add("".join(cur).upper())
    return res


def strings_to_onehot(seqs: list[str]) -> np.ndarray:
    N, L = len(seqs), len(seqs[0])
    X = np.zeros((N, 4, L), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            X[i, DNA_MAP[ch], j] = 1.0
    return X


def gc_content(seqs: list[str]) -> np.ndarray:
    return np.array([(s.count("G") + s.count("C")) / float(len(s)) for s in seqs], dtype=np.float64)


class BioDilatedCNN(nn.Module):
    def __init__(self, n_filters=48, k=7):
        super().__init__()
        self.c1 = nn.Conv1d(4, n_filters, kernel_size=k, padding=k // 2)
        self.b1 = nn.BatchNorm1d(n_filters)
        self.c2 = nn.Conv1d(n_filters, n_filters, kernel_size=5, dilation=2, padding=4)
        self.b2 = nn.BatchNorm1d(n_filters)
        self.fc1 = nn.Linear(n_filters * 2, 48)
        self.fc2 = nn.Linear(48, 1)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = F.relu(self.b2(self.c2(h))) + h
        z = F.relu(self.fc1(torch.cat([h.max(dim=-1).values, h.mean(dim=-1)], dim=-1)))
        return self.fc2(z).squeeze(-1)


def train_bio_cnn(X_tr, y_tr, X_va, y_va, is_binary=True, epochs=45, seed=42, device="cpu"):
    torch.manual_seed(seed)
    net = BioDilatedCNN(n_filters=48, k=7).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_m, best_st = -1e9, None
    bs = 128
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(X_tr))
        for i0 in range(0, len(X_tr), bs):
            idx = perm[i0:i0 + bs]
            xb, yb = X_tr[idx].to(device), y_tr[idx].to(device)
            out = net(xb)
            loss = F.binary_cross_entropy_with_logits(out, yb) if is_binary else F.mse_loss(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep + 1) % 3 == 0:
            net.eval()
            with torch.no_grad():
                pv = net(X_va.to(device)).cpu().numpy()
                score = float(roc_auc_score(y_va.cpu().numpy(), pv)) if is_binary else -float(mean_squared_error(y_va.cpu().numpy(), pv))
            if score > best_m:
                best_m = score
                best_st = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    net.eval()
    return net


# ==============================================================================
# TRACK 4A: 100% REAL MEASURED HUMAN GP5d ENHANCERS (SAHU 2022) — IID & REAL OOD!
# ==============================================================================
def run_track4a_real_sahu_enhancers():
    print("\n=== TRACK 4A: 100% REAL HUMAN GP5d ENHANCERS (SAHU 2022 STARR-SEQ) ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Official Sahu train / val / test FASTA splits (uniform reservoir sampling, zero leakage!)
    act_tr = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_train.fasta.gz", 3000, seed=101)
    inp_tr = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_train.fasta.gz", 3000, seed=102)
    act_va = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_val.fasta.gz", 1000, seed=103)
    inp_va = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_val.fasta.gz", 1000, seed=104)
    act_te = read_fasta_reservoir(SAHU_ROOT / "GP5d_ranEnh_GRE1and2_common_seqs_test.fasta.gz", 1200, seed=105)
    inp_te = read_fasta_reservoir(SAHU_ROOT / "Input_for_common_seqs_test.fasta.gz", 1200, seed=106)

    # Audit Real Human GP5d Signed Autoseed Peaks (+) & Forbidden Holes (-) on Train!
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
    print("  Real Human GP5d Top Activator Peaks (+) :", top_act_peaks[:6], flush=True)
    print("  Real Human GP5d Top Forbidden Holes (-) :", top_rep_holes[:6], flush=True)

    # Build BOTH:
    # (1) Full Official IID Test, AND
    # (2) REAL OOD Compositional Shift: Train/Val ONLY on GC <= 0.47, Test strictly on REAL
    #     held-out High-GC enhancers (GC > 0.47) from official Test split!
    def _eval_split(tr_s, tr_y, va_s, va_y, te_s, te_y, tag, seed=42):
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
            schedule=("simple", "fqw_jth", "fqw_jth", "fqw_jth"),
            fqw_tier="fast", local_w=6, min_mdl_gain_bits=0.0005, max_round_seconds=10.0, seed=seed,
        )
        with torch.no_grad():
            std_auc = float(roc_auc_score(yte, res_std["model"](Xte).cpu().numpy()))

        res_vis = run_mixed_self_abstraction(
            bb_prob, Xtr, ytr, Xva, yva,
            schedule=("simple", "fqw_jth", "visionary_ood_bio", "visionary_ood_bio", "visionary_ood_bio", "visionary_ood_bio", "fqw_jth"),
            fqw_tier="fast", local_w=6, min_mdl_gain_bits=0.0005, max_round_seconds=10.0, seed=seed,
        )
        with torch.no_grad():
            vis_auc = float(roc_auc_score(yte, res_vis["model"](Xte).cpu().numpy()))

        print(f"  [{tag}] N_tr={len(tr_s)}, N_te={len(te_s)} | CNN AUC={bb_auc:.4f} | StdASA AUC={std_auc:.4f} (MDL={res_std['final_stats']['mdl_bits']:.4f}) | ASA+VisBio AUC={vis_auc:.4f} (MDL={res_vis['final_stats']['mdl_bits']:.4f}) | Terms={[m['name'] for m in res_vis['term_provenance']]}", flush=True)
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

    iid_res = _eval_split(all_tr_s, all_tr_y, all_va_s, all_va_y, all_te_s, all_te_y, "Sahu_Official_IID", seed=42)

    gc_tr = gc_content(all_tr_s); gc_va = gc_content(all_va_s); gc_te = gc_content(all_te_s)
    tr_ood_s = [s for s, g in zip(all_tr_s, gc_tr) if g <= 0.47]
    tr_ood_y = [y for y, g in zip(all_tr_y, gc_tr) if g <= 0.47]
    va_ood_s = [s for s, g in zip(all_va_s, gc_va) if g <= 0.47]
    va_ood_y = [y for y, g in zip(all_va_y, gc_va) if g <= 0.47]
    te_ood_s = [s for s, g in zip(all_te_s, gc_te) if g > 0.47]
    te_ood_y = [y for y, g in zip(all_te_y, gc_te) if g > 0.47]
    ood_gc_res = _eval_split(tr_ood_s, tr_ood_y, va_ood_s, va_ood_y, te_ood_s, te_ood_y, "Sahu_Real_OOD_HighGC", seed=43)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return dict(
        top_activator_peaks=top_act_peaks,
        top_forbidden_holes=top_rep_holes,
        official_iid=iid_res,
        real_ood_high_gc=ood_gc_res,
    )


# ==============================================================================
# TRACK 4B: REAL DEGENERATE HUMAN `TFin3D` CRYSTAL PWMs — CONTINUOUS BOLTZMANN OOD!
# ==============================================================================
def load_6_real_tfin3d_pwms():
    """Load 6 diverse real human Tier-1 crystal TF-DNA PFMs from TFin3D atlas_v03_compact.json."""
    d = json.load(open(TFIN3D_ATLAS))
    entries = d["entries"]
    chosen, seen_fam, seen_cons = [], set(), set()
    for e in entries:
        if e.get("tier") not in (1, 2):
            continue
        fam = e.get("family", e.get("tf", "unk"))
        pfm = np.asarray(e.get("pfm", e.get("pwm", [])), dtype=np.float64)
        if pfm.ndim != 2:
            continue
        if pfm.shape[0] != 4 and pfm.shape[1] == 4:
            pfm = pfm.T
        if pfm.shape[0] != 4 or pfm.shape[1] < 6:
            continue
        pfm = np.clip(pfm, 1e-3, 1.0)
        pfm = pfm / pfm.sum(axis=0, keepdims=True)
        ic = 2.0 + np.sum(pfm * np.log2(pfm), axis=0)
        best_s = int(np.argmax([ic[i:i+6].sum() for i in range(pfm.shape[1] - 5)]))
        core = pfm[:, best_s:best_s+6]
        if ic[best_s:best_s+6].sum() < 4.5:
            continue
        cons = "".join("ACGT"[int(np.argmax(core[:, j]))] for j in range(6))
        if fam in seen_fam or cons in seen_cons:
            continue
        seen_fam.add(fam); seen_cons.add(cons)
        chosen.append(dict(tf=e.get("tf", e.get("name", f"TF{len(chosen)}")), family=fam, consensus=cons, pfm=core))
        if len(chosen) == 6:
            break
    assert len(chosen) == 6, f"Expected 6 TFin3D motifs, got {len(chosen)}"
    return chosen


def sample_from_pfm(pfm: np.ndarray, rng) -> np.ndarray:
    """Sample a real DEGENERATE TF binding site instance from the crystal PFM (not exact string!)."""
    return np.array([int(rng.choice(4, p=pfm[:, j])) for j in range(pfm.shape[1])], dtype=np.uint8)


def boltzmann_occupancy(seqs: np.ndarray, pfm: np.ndarray) -> np.ndarray:
    """Continuous double-stranded Boltzmann TF binding occupancy (0..1) from real crystal PFM!"""
    N, L = seqs.shape
    W = pfm.shape[1]
    ll = np.log(np.clip(pfm, 1e-3, 1.0) / 0.25)  # (4, W)
    ll_rc = ll[::-1, ::-1]
    max_s = np.full(N, -1e9, dtype=np.float64)
    for pos in range(L - W + 1):
        sub = seqs[:, pos:pos + W]
        sf = np.zeros(N, dtype=np.float64)
        sr = np.zeros(N, dtype=np.float64)
        for j in range(W):
            sf += ll[sub[:, j], j]
            sr += ll_rc[sub[:, j], j]
        max_s = np.maximum(max_s, np.maximum(sf, sr))
    # Boltzmann occupancy = 1 / (1 + exp(-(score - mu_bind)))
    mu_bind = 0.72 * float(np.sum(np.max(ll, axis=0)))
    return 1.0 / (1.0 + np.exp(-2.2 * (max_s - mu_bind)))


def run_track4b_tfin3d_degenerate_pwms():
    print("\n=== TRACK 4B: REAL DEGENERATE HUMAN `TFin3D` CRYSTAL PWMs — CONTINUOUS BOLTZMANN OOD ===", flush=True)
    tfs = load_6_real_tfin3d_pwms()
    print("  Loaded 6 Real Tier-1 Human Crystal TFs:", [(t["tf"], t["family"], t["consensus"]) for t in tfs], flush=True)
    pfms = [t["pfm"] for t in tfs]

    def oracle_tfin3d(seqs, noise_std=0.20, rng=None):
        occ = np.stack([boltzmann_occupancy(seqs, p) for p in pfms], axis=1)  # (N, 6) continuous!
        # Confounded TF0/TF1 main effects + Rare Depleted Cooperative Synergy E1 (TF2*TF3)
        # + 0-Count Forbidden-Hole Repressive Steric Epistasis E2 (TF4*TF5)!
        y_clean = (
            1.5 * occ[:, 0] - 0.35 * occ[:, 1]
            + 0.45 * occ[:, 2] + 0.45 * occ[:, 3]
            + 0.55 * occ[:, 4] + 0.40 * occ[:, 5]
            + 2.6 * (occ[:, 2] * occ[:, 3])
            - 2.4 * (occ[:, 4] * occ[:, 5])
        )
        y = y_clean + (rng.normal(0.0, noise_std, size=len(seqs)) if (noise_std > 0 and rng is not None) else 0.0)
        return y.astype(np.float64), y_clean.astype(np.float64)

    def gen_tfin3d_data(n, mode, rng, L=60, noise_std=0.20):
        seqs = rng.integers(0, 4, size=(n, L), dtype=np.uint8)
        def _put(s, pfm, slot):
            site = sample_from_pfm(pfm, rng)
            if rng.random() < 0.5:
                site = (3 - site[::-1]).astype(np.uint8)  # random strand!
            p = slot * 10 + int(rng.integers(0, 4))
            s[p:p+6] = site

        for i in range(n):
            if mode == "train":
                if rng.random() < 0.36:
                    _put(seqs[i], pfms[0], 0)
                    if rng.random() < 0.88: _put(seqs[i], pfms[1], 1)
                elif rng.random() < 0.05:
                    _put(seqs[i], pfms[1], 1)
                r23 = rng.random()
                if r23 < 0.28: _put(seqs[i], pfms[2], 2)
                elif r23 < 0.56: _put(seqs[i], pfms[3], 3)
                elif r23 < 0.585: _put(seqs[i], pfms[2], 2); _put(seqs[i], pfms[3], 3)
                r45 = rng.random()
                if r45 < 0.28: _put(seqs[i], pfms[4], 4)
                elif r45 < 0.56: _put(seqs[i], pfms[5], 5)
                # Scrub accidental strong co-occupancy of (TF4, TF5) -> true forbidden hole in train!
                if boltzmann_occupancy(seqs[i:i+1], pfms[4])[0] > 0.45 and boltzmann_occupancy(seqs[i:i+1], pfms[5])[0] > 0.45:
                    seqs[i] = rng.integers(0, 4, size=L, dtype=np.uint8)
                    _put(seqs[i], pfms[4], 4)
            else:
                r01 = rng.random()
                if r01 < 0.35: _put(seqs[i], pfms[0], 0)
                elif r01 < 0.70: _put(seqs[i], pfms[1], 1)
                if rng.random() < 0.42: _put(seqs[i], pfms[2], 2); _put(seqs[i], pfms[3], 3)
                elif rng.random() < 0.25: _put(seqs[i], pfms[2], 2)
                if rng.random() < 0.42: _put(seqs[i], pfms[4], 4); _put(seqs[i], pfms[5], 5)
                elif rng.random() < 0.25: _put(seqs[i], pfms[4], 4)
        y, yc = oracle_tfin3d(seqs, noise_std=noise_std, rng=rng)
        return seqs, y, yc

    def to_oh(seqs):
        X = np.zeros((len(seqs), 4, seqs.shape[1]), dtype=np.float32)
        for c in range(4): X[:, c, :] = (seqs == c).astype(np.float32)
        return torch.from_numpy(X)

    dev_cnn = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_asa = torch.device("cpu")
    seeds = [11, 22, 33]
    names = ["Blackbox_CNN", "Standard_ASA", "ASA_VisBio_Passive", "ASA_VisBio_RndProbes60", "ASA_VisBio_ActiveProbes60"]
    agg = {k: {"iid_r2": [], "ood_r2": [], "ood_mse": [], "terms": []} for k in names}

    for sd in seeds:
        rng = np.random.default_rng(sd)
        s_tr, y_tr, _ = gen_tfin3d_data(900, "train", rng)
        s_va, y_va, _ = gen_tfin3d_data(280, "train", rng)
        s_iid, _, yc_iid = gen_tfin3d_data(400, "train", rng, noise_std=0.0)
        s_ood, _, yc_ood = gen_tfin3d_data(400, "ood", rng, noise_std=0.0)

        Xtr, ytr_t = to_oh(s_tr), torch.from_numpy(y_tr.astype(np.float32))
        Xva, yva_t = to_oh(s_va), torch.from_numpy(y_va.astype(np.float32))
        Xiid, Xood = to_oh(s_iid), to_oh(s_ood)

        bb = train_bio_cnn(Xtr, ytr_t, Xva, yva_t, is_binary=False, epochs=60, seed=sd, device=dev_cnn).to(dev_asa)
        with torch.no_grad():
            agg["Blackbox_CNN"]["iid_r2"].append(float(r2_score(yc_iid, bb(Xiid).numpy())))
            agg["Blackbox_CNN"]["ood_r2"].append(float(r2_score(yc_ood, bb(Xood).numpy())))
            agg["Blackbox_CNN"]["ood_mse"].append(float(mean_squared_error(yc_ood, bb(Xood).numpy())))

        def _run_asa(sched, Xt, yt, Xv, yv, bb_m, tag):
            r = run_mixed_self_abstraction(bb_m, Xt, yt, Xv, yv, schedule=sched, fqw_tier="fast", local_w=6, max_round_seconds=8.0, seed=sd)
            with torch.no_grad():
                p_i = r["model"](Xiid).numpy(); p_o = r["model"](Xood).numpy()
            agg[tag]["iid_r2"].append(float(r2_score(yc_iid, p_i)))
            agg[tag]["ood_r2"].append(float(r2_score(yc_ood, p_o)))
            agg[tag]["ood_mse"].append(float(mean_squared_error(yc_ood, p_o)))
            agg[tag]["terms"].append([m["name"] for m in r["term_provenance"]])

        _run_asa(("simple", "fqw_jth", "fqw_jth", "fqw_jth"), Xtr, ytr_t, Xva, yva_t, bb, "Standard_ASA")
        _run_asa(("simple", "fqw_jth", "visionary_ood_bio", "visionary_ood_bio", "fqw_jth", "visionary_ood_bio"), Xtr, ytr_t, Xva, yva_t, bb, "ASA_VisBio_Passive")

        # +60 Random Probes vs +60 Visionary Taboo-PMI Probes
        rng_p = np.random.default_rng(sd + 900)
        rnd_p = rng_p.integers(0, 4, size=(60, 60), dtype=np.uint8)
        y_rp, _ = oracle_tfin3d(rnd_p, noise_std=0.20, rng=rng_p)
        Xtr_r = torch.cat([Xtr, to_oh(rnd_p[:48])], 0); ytr_r = torch.cat([ytr_t, torch.from_numpy(y_rp[:48].astype(np.float32))], 0)
        Xva_r = torch.cat([Xva, to_oh(rnd_p[48:])], 0); yva_r = torch.cat([yva_t, torch.from_numpy(y_rp[48:].astype(np.float32))], 0)
        bb_r = train_bio_cnn(Xtr_r, ytr_r, Xva_r, yva_r, is_binary=False, epochs=50, seed=sd+1, device=dev_cnn).to(dev_asa)
        _run_asa(("simple", "fqw_jth", "visionary_ood_bio", "visionary_ood_bio", "fqw_jth", "visionary_ood_bio"), Xtr_r, ytr_r, Xva_r, yva_r, bb_r, "ASA_VisBio_RndProbes60")

        vis_p = propose_visionary_ood_probes(Xtr, n_probes=60, k=6, seed=sd + 700)
        y_vp, _ = oracle_tfin3d(vis_p, noise_std=0.20, rng=rng_p)
        Xtr_v = torch.cat([Xtr, to_oh(vis_p[:48])], 0); ytr_v = torch.cat([ytr_t, torch.from_numpy(y_vp[:48].astype(np.float32))], 0)
        Xva_v = torch.cat([Xva, to_oh(vis_p[48:])], 0); yva_v = torch.cat([yva_t, torch.from_numpy(y_vp[48:].astype(np.float32))], 0)
        bb_v = train_bio_cnn(Xtr_v, ytr_v, Xva_v, yva_v, is_binary=False, epochs=50, seed=sd+2, device=dev_cnn).to(dev_asa)
        _run_asa(("simple", "fqw_jth", "visionary_ood_bio", "visionary_ood_bio", "visionary_ood_bio", "fqw_jth", "visionary_ood_bio"), Xtr_v, ytr_v, Xva_v, yva_v, bb_v, "ASA_VisBio_ActiveProbes60")

        print(f"  [Seed {sd}] Degenerate TFin3D OOD R2 -> CNN={agg['Blackbox_CNN']['ood_r2'][-1]:.3f} | StdASA={agg['Standard_ASA']['ood_r2'][-1]:.3f} | VisPassive={agg['ASA_VisBio_Passive']['ood_r2'][-1]:.3f} | Rnd60={agg['ASA_VisBio_RndProbes60']['ood_r2'][-1]:.3f} | VisActive60={agg['ASA_VisBio_ActiveProbes60']['ood_r2'][-1]:.3f}", flush=True)

    summary = {}
    for k in names:
        d = agg[k]
        summary[k] = dict(
            iid_r2_mean=round(float(np.mean(d["iid_r2"])), 4),
            ood_r2_mean=round(float(np.mean(d["ood_r2"])), 4),
            ood_r2_sd=round(float(np.std(d["ood_r2"])), 4),
            ood_mse_mean=round(float(np.mean(d["ood_mse"])), 4),
            example_terms=d["terms"][0] if d["terms"] else [],
        )
    return dict(tfs=[{"tf": t["tf"], "family": t["family"], "consensus": t["consensus"]} for t in tfs], summary=summary)


def plot_stage4(res4a, res4b, out_png):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=160)
    fig.suptitle("Stage 4 — Real Biology OOD Generalisation Inside `adversarial_self_abstractor` (`visionary_ood_bio`)", fontsize=12.5, fontweight="bold", y=0.98)

    # Panel A: 100% Real Human GP5d Enhancers (Sahu 2022) — Official IID vs Real High-GC OOD!
    cats = ["Official IID Test\n(All Human Enhancers)", "Real OOD High-GC Test\n(Train GC<=0.47 -> Test GC>0.47)"]
    x = np.arange(2); w = 0.25
    cnn_v = [res4a["official_iid"]["cnn_auc"], res4a["real_ood_high_gc"]["cnn_auc"]]
    std_v = [res4a["official_iid"]["std_asa_auc"], res4a["real_ood_high_gc"]["std_asa_auc"]]
    vis_v = [res4a["official_iid"]["vis_asa_auc"], res4a["real_ood_high_gc"]["vis_asa_auc"]]
    ax1.bar(x - w, cnn_v, width=w, color="#64748b", label="Blackbox Dilated CNN")
    ax1.bar(x,     std_v, width=w, color="#f59e0b", label="Standard ASA (FQW-JTH)")
    ax1.bar(x + w, vis_v, width=w, color="#059669", label="ASA + VisionaryOOD-Bio")
    for i in range(2):
        ax1.text(x[i] - w, cnn_v[i] + 0.012, f"{cnn_v[i]:.3f}", ha="center", fontsize=8.3)
        ax1.text(x[i],     std_v[i] + 0.012, f"{std_v[i]:.3f}", ha="center", fontsize=8.3)
        ax1.text(x[i] + w, vis_v[i] + 0.012, f"{vis_v[i]:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.axhline(0.50, color="black", ls="--", lw=0.9, alpha=0.6)
    ax1.set_ylim(0.32, 0.72); ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylabel("Held-Out Real Human Enhancer AUROC", fontweight="bold")
    ax1.set_title("A. 100% Real Human GP5d Enhancers (Sahu 2022 STARR-seq)", fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper right"); ax1.grid(axis="y", alpha=0.25)

    # Panel B: Real Degenerate Human `TFin3D` Crystal PWMs (3 Seeds)
    ms = ["Blackbox_CNN", "Standard_ASA", "ASA_VisBio_Passive", "ASA_VisBio_RndProbes60", "ASA_VisBio_ActiveProbes60"]
    bx = np.arange(len(ms)); bw = 0.35
    iid_r2 = [res4b["summary"][m]["iid_r2_mean"] for m in ms]
    ood_r2 = [res4b["summary"][m]["ood_r2_mean"] for m in ms]
    ax2.bar(bx - bw/2, iid_r2, width=bw, color="#64748b", label="IID Test R^2")
    ax2.bar(bx + bw/2, ood_r2, width=bw, color="#059669", label="OOD Shift Test R^2")
    for i, m in enumerate(ms):
        ax2.text(bx[i] + bw/2, max(ood_r2[i], 0.0) + 0.02, f"{ood_r2[i]:.3f}", ha="center", fontsize=8.4, fontweight="bold")
    ax2.set_ylim(-0.05, 1.05); ax2.set_xticks(bx); ax2.set_xticklabels([m.replace("_", "\n") for m in ms], fontsize=7.8)
    ax2.set_ylabel("Held-Out Clean Boltzmann R^2", fontweight="bold")
    ax2.set_title("B. Real Degenerate Human `TFin3D` Crystal PWMs (3 Seeds)", fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper left"); ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    res4a = run_track4a_real_sahu_enhancers()
    res4b = run_track4b_tfin3d_degenerate_pwms()

    out_png = OUT_DIR / "stage4_real_biology_ood.png"
    plot_stage4(res4a, res4b, out_png)
    out_json = OUT_DIR / "stage4_real_biology_ood.json"
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 2), track4a_sahu_human_enhancers=res4a, track4b_tfin3d_degenerate_pwms=res4b), f, indent=2)

    print(f"\n=== STAGE 4 COMPLETE ({time.time() - t0:.1f}s) -> {out_png} ===", flush=True)
    print("\n[Track 4B Real Degenerate TFin3D Summary (3 Seeds)]")
    for k, v in res4b["summary"].items():
        print(f"  {k:28s} | IID R2={v['iid_r2_mean']:.4f} | OOD R2={v['ood_r2_mean']:.4f} +/- {v['ood_r2_sd']:.4f} | OOD MSE={v['ood_mse_mean']:.4f} | Terms={v['example_terms']}")


if __name__ == "__main__":
    main()
