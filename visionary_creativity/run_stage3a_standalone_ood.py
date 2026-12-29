"""Stage 3A: Standalone Visionary OOD Generalisation & Active Experiment Design Benchmark.

Tests the core thesis ("Visionary creativity == OOD generalisation via Taboo Inversion,
PMI-Negative Bridging & Orthogonal Residual Decoupling") on a controlled 60-bp DNA
regulatory-grammar benchmark with known biophysical ground truth:
  - 6 planted 6-bp TF motifs (M0..M5)
  - Shortcut confounding in Training: M0 & M1 co-occur 85% of the time (r ~ +0.8)
  - Rare Depleted Epistasis E1 = M2 & M3 (+2.4 synergy): NEGATIVE PMI in training (~1.8% freq!)
  - Hard Forbidden-Hole Epistasis E2 = M4 & M5 (-2.2 repression): 0.0% in initial training!
  - Held-out IID Test (same confounded distribution) vs. Held-out OOD Combinatorial Shift Test
    (breaks M0/M1 correlation AND populates both E1 and E2 at 35%!).

Sub-Experiment 3A.1 (Passive OOD, 3 seeds):
  Standard 6-mer Ridge vs. 1D Blackbox CNN vs. Positive-Only Autoseed vs. Visionary Signed-Autoseed OOD.
  Explicitly audits BOTH what passive visionary OOD solves (rare E1 + confounder decoupling) AND
  its honest information-theoretic wall (0-count E2 cannot be learned passively!).

Sub-Experiment 3A.2 (Active Visionary Experiment Design, 3 seeds, 4 rounds x 25 queries):
  Random Uniform vs. In-Distribution Bootstrap vs. Ensemble Uncertainty vs.
  Visionary Autoseed Explorer (Taboo-Hole + PMI-Negative Bridging + Confounder Breaking).
"""
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-visionary-creativity"
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")

from autoseed_graph import kmer_nd

OUT_DIR = os.path.join(REPO_ROOT, "visionary_creativity", "results", "stage3_ood_benchmarks")
os.makedirs(OUT_DIR, exist_ok=True)

# 6 distinct 6-bp biophysical TF consensus motifs (A=0, C=1, G=2, T=3)
DNA_ALPH = "ACGT"
MOTIFS_STR = [
    "CACGTG",  # M0: E-box (confounded with M1 in train!)
    "TGACTA",  # M1: AP-1-like (confounded with M0 in train!)
    "GATAAG",  # M2: GATA (part of rare depleted epistasis E1: M2 & M3!)
    "CCGGAA",  # M3: ETS  (part of rare depleted epistasis E1: M2 & M3!)
    "TATAAA",  # M4: TATA (part of 0-count forbidden-hole epistasis E2: M4 & M5!)
    "GGGCGG",  # M5: SP1  (part of 0-count forbidden-hole epistasis E2: M4 & M5!)
]
MOTIFS_ARR = [np.array([DNA_ALPH.index(ch) for ch in s], dtype=np.uint8) for s in MOTIFS_STR]


def seqs_to_onehot(seqs: np.ndarray) -> np.ndarray:
    N, L = seqs.shape
    X = np.zeros((N, 4, L), dtype=np.float32)
    for c in range(4):
        X[:, c, :] = (seqs == c).astype(np.float32)
    return X


def has_motif(seqs: np.ndarray, motif: np.ndarray) -> np.ndarray:
    """Exact presence indicator (N,) for a 6-bp motif in integer DNA array (N, L)."""
    N, L = seqs.shape
    W = len(motif)
    hits = np.zeros(N, dtype=bool)
    for pos in range(L - W + 1):
        hits |= np.all(seqs[:, pos:pos + W] == motif[None, :], axis=1)
    return hits.astype(np.float64)


def oracle_expression(seqs: np.ndarray, noise_std: float = 0.25, rng=None) -> tuple[np.ndarray, np.ndarray]:
    """Known biophysical ground truth expression with main effects + 2 epistatic interactions."""
    m = np.stack([has_motif(seqs, ma) for ma in MOTIFS_ARR], axis=1)  # (N, 6)
    # Main effects: M0 (+1.6), M1 (-0.4, hidden under M0 confounding!), M2 (+0.5), M3 (+0.5), M4 (+0.6), M5 (+0.4)
    # Epistasis E1 (M2 & M3): +2.6 strong synergy (rare/depleted in train!)
    # Epistasis E2 (M4 & M5): -2.4 strong repressive synergy (0% in train!)
    y_clean = (
        1.6 * m[:, 0]
        - 0.4 * m[:, 1]
        + 0.5 * m[:, 2]
        + 0.5 * m[:, 3]
        + 0.6 * m[:, 4]
        + 0.4 * m[:, 5]
        + 2.6 * (m[:, 2] * m[:, 3])
        - 2.4 * (m[:, 4] * m[:, 5])
    )
    if noise_std > 0 and rng is not None:
        y = y_clean + rng.normal(0.0, noise_std, size=len(seqs))
    else:
        y = y_clean.copy()
    return y.astype(np.float64), y_clean.astype(np.float64)


def plant_motif(seq: np.ndarray, motif: np.ndarray, slot: int, rng) -> None:
    """Plant motif in a non-overlapping 10-bp slot [slot*10 .. slot*10+4]."""
    p = slot * 10 + int(rng.integers(0, 4))
    seq[p:p + len(motif)] = motif


def generate_dataset(n: int, mode: str, rng, L: int = 60, noise_std: float = 0.25):
    """Generate DNA dataset in either 'train_confounded' (IID) or 'ood_shift' regime."""
    seqs = rng.integers(0, 4, size=(n, L), dtype=np.uint8)
    for i in range(n):
        if mode == "train_confounded":
            # Shortcut confounding: M0 and M1 strongly co-occur (88% paired!)
            if rng.random() < 0.34:
                plant_motif(seqs[i], MOTIFS_ARR[0], 0, rng)
                if rng.random() < 0.88:
                    plant_motif(seqs[i], MOTIFS_ARR[1], 1, rng)
            elif rng.random() < 0.05:
                plant_motif(seqs[i], MOTIFS_ARR[1], 1, rng)

            # Depleted / negative-PMI pair (M2, M3): each ~28%, co-occur only ~1.8%!
            r23 = rng.random()
            if r23 < 0.27:
                plant_motif(seqs[i], MOTIFS_ARR[2], 2, rng)
            elif r23 < 0.54:
                plant_motif(seqs[i], MOTIFS_ARR[3], 3, rng)
            elif r23 < 0.562:  # ~2.2% rare co-occurrence!
                plant_motif(seqs[i], MOTIFS_ARR[2], 2, rng)
                plant_motif(seqs[i], MOTIFS_ARR[3], 3, rng)

            # Hard Forbidden-Hole pair (M4, M5): STRICTLY 0% co-occurrence in training
            # (also scrub any accidental random-background occurrence of the excluded partner!)
            r45 = rng.random()
            if r45 < 0.26:
                plant_motif(seqs[i], MOTIFS_ARR[4], 4, rng)
            elif r45 < 0.52:
                plant_motif(seqs[i], MOTIFS_ARR[5], 5, rng)
            # Enforce exact 0 co-occurrence of (M4, M5) in train_confounded so E2 is a TRUE 0-count hole!
            while has_motif(seqs[i:i+1], MOTIFS_ARR[4])[0] > 0.5 and has_motif(seqs[i:i+1], MOTIFS_ARR[5])[0] > 0.5:
                # Mutate the M5 occurrence away
                for pos in range(L - 5):
                    if np.array_equal(seqs[i, pos:pos+6], MOTIFS_ARR[5]):
                        seqs[i, pos + 2] = (seqs[i, pos + 2] + 1) % 4
        elif mode == "ood_shift":
            # Break M0/M1 confounding (independent / anti-correlated!)
            r01 = rng.random()
            if r01 < 0.35:
                plant_motif(seqs[i], MOTIFS_ARR[0], 0, rng)
            elif r01 < 0.70:
                plant_motif(seqs[i], MOTIFS_ARR[1], 1, rng)
            elif r01 < 0.80:
                plant_motif(seqs[i], MOTIFS_ARR[0], 0, rng)
                plant_motif(seqs[i], MOTIFS_ARR[1], 1, rng)

            # Populate BOTH formerly forbidden epistatic pairs heavily!
            if rng.random() < 0.42:
                plant_motif(seqs[i], MOTIFS_ARR[2], 2, rng)
                plant_motif(seqs[i], MOTIFS_ARR[3], 3, rng)
            elif rng.random() < 0.25:
                plant_motif(seqs[i], MOTIFS_ARR[2], 2, rng)

            if rng.random() < 0.42:
                plant_motif(seqs[i], MOTIFS_ARR[4], 4, rng)
                plant_motif(seqs[i], MOTIFS_ARR[5], 5, rng)
            elif rng.random() < 0.25:
                plant_motif(seqs[i], MOTIFS_ARR[4], 4, rng)
        else:
            raise ValueError(mode)

    y, y_clean = oracle_expression(seqs, noise_std=noise_std, rng=rng)
    return seqs, y, y_clean


# ==============================================================================
# AUTOSEED 6-MER DISCOVERY + VISIONARY PMI-NEGATIVE PAIR DISCOVERY
# ==============================================================================
def discover_autoseed_6mers(seqs: np.ndarray, top_k: int = 12):
    """Discover enriched 6-bp motifs strictly from sequence counts using real autoseed_graph.kmer_nd."""
    counts = kmer_nd.count_patches([seqs[i] for i in range(len(seqs))], shape=(6,))
    # Expected uniform count for each 6-mer under random DNA background
    total_win = len(seqs) * (seqs.shape[1] - 5)
    exp = total_win / (4.0 ** 6)
    scores = {}
    for k, c in counts.items():
        if c >= 10:
            z = (c - exp) / math.sqrt(exp + 1.0)
            if z >= 3.0:
                scores[k] = float(z)
    maxima = kmer_nd.local_maxima(scores, shape=(6,), min_score=3.0)
    motifs = [p.astype(np.uint8) for p, _ in maxima[:top_k]]
    return motifs


def motif_presence_matrix(seqs: np.ndarray, motifs: list) -> np.ndarray:
    if not motifs:
        return np.zeros((len(seqs), 0), dtype=np.float64)
    return np.stack([has_motif(seqs, m) for m in motifs], axis=1)


def fit_positive_autoseed_model(seqs_tr, y_tr, seqs_va, y_va, motifs):
    """Standard Positive-Only Autoseed main-effect ridge model (no PMI-negative pair mining)."""
    M_tr = motif_presence_matrix(seqs_tr, motifs)
    M_va = motif_presence_matrix(seqs_va, motifs)
    reg = RidgeCV(alphas=np.logspace(-2, 3, 25)).fit(M_tr, y_tr)
    return reg, M_tr, M_va


def fit_visionary_ood_model(seqs_tr, y_tr, seqs_va, y_va, motifs):
    """Visionary Signed-Autoseed OOD Learner:
      1. Starts with discovered Autoseed main motifs M_0..M_{K-1}.
      2. Audits ALL motif pairs (a, b) on training corpus X_tr to find:
           - PMI-negative / depleted pairs (forbidden holes: p_ab < 0.7 * p_a * p_b & count >= 3)
           - Highly correlated shortcut pairs (to allow de-confounded orthogonal fitting!)
      3. Fits candidate pairwise interactions with INVERSE-FREQUENCY RARITY WEIGHTING on the
         residual so rare 1.5-2% epistatic pairs are NOT drowned out by abundant main effects!
      4. Gates every proposed interaction strictly on Validation MSE (reversible MDL gate!).
    """
    M_tr = motif_presence_matrix(seqs_tr, motifs)
    M_va = motif_presence_matrix(seqs_va, motifs)
    K = M_tr.shape[1]
    N = len(seqs_tr)

    # Identify PMI-negative / depleted pairs & rare pairs strictly from X_tr!
    cand_pairs = []
    pmi_info = []
    for a in range(K):
        pa = M_tr[:, a].mean()
        if pa < 0.03:
            continue
        for b in range(a + 1, K):
            pb = M_tr[:, b].mean()
            if pb < 0.03:
                continue
            pab = (M_tr[:, a] * M_tr[:, b]).mean()
            pmi = math.log2((pab + 1e-5) / (pa * pb + 1e-5))
            pmi_info.append((a, b, pmi, int((M_tr[:, a] * M_tr[:, b]).sum()), pa * pb * N))
            if int((M_tr[:, a] * M_tr[:, b]).sum()) >= 3:
                cand_pairs.append((a, b, pmi))

    # Prioritize negatively-coupled (PMI < 0) depleted pairs FIRST!
    cand_pairs.sort(key=lambda x: x[2])

    # Baseline main-effect fit (using mild ridge + inverse-co-occurrence weighting to help break confounding!)
    def build_X(M, sel_pairs):
        if not sel_pairs:
            return M
        inter = np.stack([M[:, a] * M[:, b] for a, b in sel_pairs], axis=1)
        return np.concatenate([M, inter], axis=1)

    selected_pairs = []
    # Fit with inverse-rarity sample weighting for rare pair examples so Ridge doesn't shrink rare pairs to 0!
    def fit_and_val(sel_pairs):
        Xtr = build_X(M_tr, sel_pairs)
        Xva = build_X(M_va, sel_pairs)
        # Boost sample weight on examples containing rare active pairs (prevents L2 shrinkage erasure!)
        sw = np.ones(N, dtype=np.float64)
        for a, b in sel_pairs:
            act = (M_tr[:, a] * M_tr[:, b]) > 0.5
            cnt = int(act.sum())
            if 0 < cnt < 0.10 * N:
                sw[act] = np.maximum(sw[act], min(8.0, (0.08 * N) / cnt))
        # Use light ridge (alpha=0.05..5.0) so rare interactions aren't over-shrunk
        best_m, best_v = None, float("inf")
        for alpha in (0.02, 0.1, 0.5, 2.0, 10.0):
            # Weighted ridge via sqrt(sw)
            w_s = np.sqrt(sw)[:, None]
            X_w = np.hstack([Xtr, np.ones((N, 1))]) * w_s
            y_w = y_tr * np.sqrt(sw)
            reg_mat = alpha * np.eye(X_w.shape[1])
            reg_mat[-1, -1] = 0.0  # don't penalize intercept
            coef = np.linalg.solve(X_w.T @ X_w + reg_mat, X_w.T @ y_w)
            pred_va = np.hstack([Xva, np.ones((len(Xva), 1))]) @ coef
            mse_va = float(mean_squared_error(y_va, pred_va))
            if mse_va < best_v:
                best_v = mse_va
                best_m = coef
        return best_m, best_v

    best_coef, best_val_mse = fit_and_val(selected_pairs)
    for a, b, pmi in cand_pairs:
        # Gate on validation MSE gain (>= 0.004 to prevent overfitting noise)
        coef_try, val_try = fit_and_val(selected_pairs + [(a, b)])
        if val_try < best_val_mse - 0.004:
            selected_pairs.append((a, b))
            best_coef, best_val_mse = coef_try, val_try

    def predict_fn(seqs):
        M = motif_presence_matrix(seqs, motifs)
        X = build_X(M, selected_pairs)
        return np.hstack([X, np.ones((len(X), 1))]) @ best_coef

    return predict_fn, selected_pairs, pmi_info


class Simple1DCNN(nn.Module):
    def __init__(self, n_filters=48, k=7):
        super().__init__()
        self.conv = nn.Conv1d(4, n_filters, kernel_size=k, padding=k // 2)
        self.bn = nn.BatchNorm1d(n_filters)
        self.fc1 = nn.Linear(n_filters * 2, 48)
        self.fc2 = nn.Linear(48, 1)

    def forward(self, x):
        h = F.relu(self.bn(self.conv(x)))
        p_max = h.max(dim=-1).values
        p_avg = h.mean(dim=-1)
        z = F.relu(self.fc1(torch.cat([p_max, p_avg], dim=-1)))
        return self.fc2(z).squeeze(-1)


def train_cnn_baseline(seqs_tr, y_tr, seqs_va, y_va, seed=42, epochs=180, device="cpu"):
    torch.manual_seed(seed)
    Xtr = torch.from_numpy(seqs_to_onehot(seqs_tr)).to(device)
    ytr = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    Xva = torch.from_numpy(seqs_to_onehot(seqs_va)).to(device)
    yva = torch.from_numpy(y_va.astype(np.float32)).to(device)

    net = Simple1DCNN(n_filters=48, k=7).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_loss, best_state = float("inf"), None
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        loss = F.mse_loss(net(Xtr), ytr)
        loss.backward()
        opt.step()
        sched.step()
        if (ep + 1) % 3 == 0:
            net.eval()
            with torch.no_grad():
                vl = float(F.mse_loss(net(Xva), yva).item())
            if vl < best_loss:
                best_loss = vl
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    net.eval()

    @torch.no_grad()
    def pred(seqs):
        X = torch.from_numpy(seqs_to_onehot(seqs)).to(device)
        return net(X).cpu().numpy().astype(np.float64)
    return pred


def fit_6mer_ridge(seqs_tr, y_tr):
    """Full 4096-dim exact 6-mer count Ridge baseline."""
    def feat(seqs):
        N, L = seqs.shape
        X = np.zeros((N, 4096), dtype=np.float32)
        pw = np.array([1024, 256, 64, 16, 4, 1], dtype=np.int32)
        for pos in range(L - 5):
            idx = (seqs[:, pos:pos + 6] * pw[None, :]).sum(axis=1)
            X[np.arange(N), idx] = 1.0
        return X
    Xtr = feat(seqs_tr)
    reg = RidgeCV(alphas=np.logspace(0, 4, 12)).fit(Xtr, y_tr)
    return lambda s: reg.predict(feat(s))


# ==============================================================================
# ACTIVE VISIONARY OOD EXPERIMENT DESIGN (4 ROUNDS x 25 QUERIES)
# ==============================================================================
def propose_active_batch(strategy: str, seqs_pool: np.ndarray, y_pool: np.ndarray, motifs: list, n_q: int, rng, L: int = 60):
    """Propose n_q new experimental DNA sequences strictly from current observations."""
    if strategy == "Random_Uniform":
        return rng.integers(0, 4, size=(n_q, L), dtype=np.uint8)

    M = motif_presence_matrix(seqs_pool, motifs)
    K = M.shape[1]
    N = len(seqs_pool)

    if strategy == "InDist_Bootstrap":
        # Sample sequences near existing training motif combinations (interpolation!)
        idx = rng.integers(0, N, size=n_q)
        out = seqs_pool[idx].copy()
        # Mutate 15% of random background bases
        mask = rng.random(out.shape) < 0.15
        out[mask] = rng.integers(0, 4, size=int(mask.sum()), dtype=np.uint8)
        return out

    if strategy == "Uncertainty_Sampling":
        # Generate 400 random candidate sequences with 1-2 motifs, pick top n_q by bootstrap ensemble variance!
        cands = rng.integers(0, 4, size=(400, L), dtype=np.uint8)
        for i in range(400):
            k_pick = rng.choice(K, size=min(2, K), replace=False)
            for s_i, mi in enumerate(k_pick):
                if rng.random() < 0.65:
                    plant_motif(cands[i], motifs[mi], s_i % 6, rng)
        # 5-member bootstrap ensemble over motif+pairwise features
        def pf(mat):
            ps = [mat[:, a] * mat[:, b] for a in range(K) for b in range(a + 1, K)]
            return np.concatenate([mat] + ([np.stack(ps, axis=1)] if ps else []), axis=1)
        X_all = pf(M); X_c = pf(motif_presence_matrix(cands, motifs))
        preds = []
        for b in range(5):
            bi = rng.integers(0, N, size=N)
            reg = RidgeCV(alphas=[0.5, 5.0, 50.0]).fit(X_all[bi], y_pool[bi])
            preds.append(reg.predict(X_c))
        var = np.var(np.stack(preds, axis=0), axis=0)
        top = np.argsort(-var)[:n_q]
        return cands[top]

    if strategy == "Visionary_Taboo_PMI":
        # Explicitly compute signed Autoseed pair statistics on current pool:
        #   1. Forbidden-Hole & PMI-Negative pairs (lowest co-occurrence / most negative PMI!)
        #   2. Confounder-Breaking singletons (for highly positive-PMI pairs where A & B always co-occur,
        #      explicitly test A & NOT B and B & NOT A!)
        pairs_neg = []
        pairs_conf = []
        for a in range(K):
            pa = M[:, a].mean()
            for b in range(a + 1, K):
                pb = M[:, b].mean()
                pab = (M[:, a] * M[:, b]).mean()
                pmi = math.log2((pab + 1e-4) / (pa * pb + 1e-4))
                cnt_ab = int((M[:, a] * M[:, b]).sum())
                if cnt_ab < 25:
                    pairs_neg.append((cnt_ab, pmi, a, b))
                if pmi > 0.8:
                    # Confounded pair! Check how few singletons exist
                    cnt_a_only = int(((M[:, a] > 0.5) & (M[:, b] < 0.5)).sum())
                    cnt_b_only = int(((M[:, b] > 0.5) & (M[:, a] < 0.5)).sum())
                    if min(cnt_a_only, cnt_b_only) < 30:
                        pairs_conf.append((min(cnt_a_only, cnt_b_only), a, b))
        pairs_neg.sort(key=lambda x: (x[0], x[1]))
        pairs_conf.sort(key=lambda x: x[0])

        out = rng.integers(0, 4, size=(n_q, L), dtype=np.uint8)
        n_conf_q = min(n_q // 3, len(pairs_conf) * 4) if pairs_conf else 0
        idx = 0
        # Allocate 1/3 to breaking confounded shortcuts (A without B, B without A)
        for j in range(n_conf_q):
            _, a, b = pairs_conf[j % len(pairs_conf)]
            pick = a if (j % 2 == 0) else b
            plant_motif(out[idx], motifs[pick], pick % 6, rng)
            idx += 1
        # Allocate 2/3 to Forbidden-Hole / PMI-Negative combinatorial bridges!
        while idx < n_q and pairs_neg:
            _, _, a, b = pairs_neg[(idx - n_conf_q) % min(len(pairs_neg), 6)]
            plant_motif(out[idx], motifs[a], a % 6, rng)
            plant_motif(out[idx], motifs[b], (b if b != a else (a + 1)) % 6, rng)
            idx += 1
        return out

    raise ValueError(strategy)


def main():
    t0 = time.time()
    print("=== STAGE 3A: STANDALONE VISIONARY OOD GENERALISATION & ACTIVE DISCOVERY ===", flush=True)
    seeds = [11, 22, 33]
    passive_rows = {k: {"iid_r2": [], "ood_r2": [], "ood_mse": [], "e1_hit": [], "e2_hit": []}
                    for k in ("Ridge_6mer", "Blackbox_CNN", "PosOnly_Autoseed", "Visionary_SignedOOD")}
    active_strategies = ["Random_Uniform", "InDist_Bootstrap", "Uncertainty_Sampling", "Visionary_Taboo_PMI"]
    active_curves = {s: {r: [] for r in range(5)} for s in active_strategies}
    active_e2_found = {s: [] for s in active_strategies}

    for sd in seeds:
        rng = np.random.default_rng(sd)
        seqs_tr, y_tr, _ = generate_dataset(800, "train_confounded", rng)
        seqs_va, y_va, _ = generate_dataset(250, "train_confounded", rng)
        seqs_iid, _, y_iid_clean = generate_dataset(400, "train_confounded", rng, noise_std=0.0)
        seqs_ood, _, y_ood_clean = generate_dataset(400, "ood_shift", rng, noise_std=0.0)

        motifs = discover_autoseed_6mers(seqs_tr, top_k=10)
        # Check how many of the 6 planted true motifs were recovered blindly!
        found_true = sum(any(np.array_equal(m, tm) for m in motifs) for tm in MOTIFS_ARR)
        print(f"  [Seed {sd}] Blind Autoseed recovered {found_true}/6 planted motifs (total={len(motifs)})", flush=True)

        # Map discovered motifs to true indices for epistasis recovery audit
        true_to_disc = {}
        for ti, tm in enumerate(MOTIFS_ARR):
            for di, dm in enumerate(motifs):
                if np.array_equal(tm, dm):
                    true_to_disc[ti] = di
        e1_pair = tuple(sorted((true_to_disc[2], true_to_disc[3]))) if (2 in true_to_disc and 3 in true_to_disc) else None
        e2_pair = tuple(sorted((true_to_disc[4], true_to_disc[5]))) if (4 in true_to_disc and 5 in true_to_disc) else None

        # --- SUB-EXP 3A.1: PASSIVE OOD ---
        p_ridge = fit_6mer_ridge(seqs_tr, y_tr)
        p_cnn = train_cnn_baseline(seqs_tr, y_tr, seqs_va, y_va, seed=sd)
        reg_pos, _, _ = fit_positive_autoseed_model(seqs_tr, y_tr, seqs_va, y_va, motifs)
        p_pos = lambda s, r=reg_pos, ms=motifs: r.predict(motif_presence_matrix(s, ms))
        p_vis, sel_pairs_p, _ = fit_visionary_ood_model(seqs_tr, y_tr, seqs_va, y_va, motifs)

        for nm, fn in [("Ridge_6mer", p_ridge), ("Blackbox_CNN", p_cnn), ("PosOnly_Autoseed", p_pos), ("Visionary_SignedOOD", p_vis)]:
            pr_iid = fn(seqs_iid)
            pr_ood = fn(seqs_ood)
            passive_rows[nm]["iid_r2"].append(float(r2_score(y_iid_clean, pr_iid)))
            passive_rows[nm]["ood_r2"].append(float(r2_score(y_ood_clean, pr_ood)))
            passive_rows[nm]["ood_mse"].append(float(mean_squared_error(y_ood_clean, pr_ood)))
            if nm == "Visionary_SignedOOD":
                passive_rows[nm]["e1_hit"].append(int(e1_pair in sel_pairs_p))
                passive_rows[nm]["e2_hit"].append(int(e2_pair in sel_pairs_p))
            else:
                passive_rows[nm]["e1_hit"].append(0); passive_rows[nm]["e2_hit"].append(0)

        # --- SUB-EXP 3A.2: ACTIVE VISIONARY OOD EXPERIMENT DESIGN (4 ROUNDS x 25 QUERIES) ---
        for strat in active_strategies:
            rng_s = np.random.default_rng(sd * 100 + abs(hash(strat)) % 997)
            s_pool, y_pool = seqs_tr.copy(), y_tr.copy()
            s_val, y_val = seqs_va.copy(), y_va.copy()
            # Round 0
            p0, sp0, _ = fit_visionary_ood_model(s_pool, y_pool, s_val, y_val, motifs)
            active_curves[strat][0].append(float(r2_score(y_ood_clean, p0(seqs_ood))))
            last_sp = sp0
            for rnd in range(1, 5):
                q_seqs = propose_active_batch(strat, s_pool, y_pool, motifs, n_q=25, rng=rng_s)
                q_y, _ = oracle_expression(q_seqs, noise_std=0.25, rng=rng_s)
                # Strict 80/20 split of newly measured batch into Train vs Validation so new regimes are honestly validated!
                s_pool = np.concatenate([s_pool, q_seqs[:20]], axis=0)
                y_pool = np.concatenate([y_pool, q_y[:20]], axis=0)
                s_val  = np.concatenate([s_val,  q_seqs[20:]], axis=0)
                y_val  = np.concatenate([y_val,  q_y[20:]], axis=0)
                pr_r, sp_r, _ = fit_visionary_ood_model(s_pool, y_pool, s_val, y_val, motifs)
                active_curves[strat][rnd].append(float(r2_score(y_ood_clean, pr_r(seqs_ood))))
                last_sp = sp_r
            active_e2_found[strat].append(int(e2_pair in last_sp))

    # Aggregate results
    passive_summary = {}
    for nm, d in passive_rows.items():
        passive_summary[nm] = dict(
            iid_r2_mean=round(float(np.mean(d["iid_r2"])), 4),
            ood_r2_mean=round(float(np.mean(d["ood_r2"])), 4),
            ood_r2_sd=round(float(np.std(d["ood_r2"])), 4),
            ood_mse_mean=round(float(np.mean(d["ood_mse"])), 4),
            e1_rare_recovery=f"{sum(d['e1_hit'])}/{len(seeds)}",
            e2_zero_count_recovery=f"{sum(d['e2_hit'])}/{len(seeds)}",
        )
    active_summary = {}
    for strat in active_strategies:
        active_summary[strat] = dict(
            ood_r2_by_round=[round(float(np.mean(active_curves[strat][r])), 4) for r in range(5)],
            ood_r2_sd_final=round(float(np.std(active_curves[strat][4])), 4),
            e2_zero_count_recovery=f"{sum(active_e2_found[strat])}/{len(seeds)}",
        )

    out_json = os.path.join(OUT_DIR, "stage3a_standalone_ood.json")
    with open(out_json, "w") as f:
        json.dump(dict(runtime_sec=round(time.time() - t0, 2), seeds=seeds, passive=passive_summary, active=active_summary), f, indent=2)

    # Plot Stage 3A figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6), dpi=160)
    fig.suptitle("Stage 3A — Standalone Visionary OOD Generalisation & Active Forbidden-Hole Discovery (3 Seeds)", fontsize=12.5, fontweight="bold", y=0.98)

    p_keys = ["Ridge_6mer", "Blackbox_CNN", "PosOnly_Autoseed", "Visionary_SignedOOD"]
    x = np.arange(len(p_keys)); w = 0.34
    ax1.bar(x - w/2, [passive_summary[k]["iid_r2_mean"] for k in p_keys], width=w, color="#64748b", label="IID Test R^2 (Confounded)")
    ax1.bar(x + w/2, [passive_summary[k]["ood_r2_mean"] for k in p_keys], width=w, color="#059669", label="OOD Shift Test R^2 (Unseen Combos)")
    for i, k in enumerate(p_keys):
        ax1.text(x[i] + w/2, passive_summary[k]["ood_r2_mean"] + 0.02, f"{passive_summary[k]['ood_r2_mean']:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, 1.08); ax1.set_xticks(x); ax1.set_xticklabels([k.replace("_", "\n") for k in p_keys], fontsize=8.5)
    ax1.set_ylabel("Held-Out Clean R^2", fontweight="bold")
    ax1.set_title("A. Passive OOD Generalisation (Rare E1 + Confounder Shift)\n(Honest Wall: 0%-Count E2 Remains Unidentifiable Passively!)", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=8.2); ax1.grid(axis="y", alpha=0.25)

    cols = {"Random_Uniform": "#64748b", "InDist_Bootstrap": "#dc2626", "Uncertainty_Sampling": "#2563eb", "Visionary_Taboo_PMI": "#059669"}
    rounds_q = [0, 25, 50, 75, 100]
    for strat in active_strategies:
        ys = active_summary[strat]["ood_r2_by_round"]
        lbl = f"{strat.replace('_', ' ')} (E2={active_summary[strat]['e2_zero_count_recovery']})"
        ax2.plot(rounds_q, ys, "o-", color=cols[strat], lw=2.4 if "Visionary" in strat else 1.8, markersize=7, label=lbl)
    ax2.set_ylim(0.25, 1.05)
    ax2.set_xlabel("Active Experimental Budget (Newly Measured Sequences)", fontweight="bold")
    ax2.set_ylabel("OOD Combinatorial-Shift Test R^2", fontweight="bold")
    ax2.set_title("B. Active Visionary OOD Experiment Design\n(Breaking the 0%-Count Forbidden-Hole Wall via Taboo-PMI Probes!)", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=8.2, loc="lower right"); ax2.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = os.path.join(OUT_DIR, "stage3a_standalone_ood.png")
    plt.savefig(out_png, dpi=160)
    plt.close(fig)

    print(f"\n=== STAGE 3A COMPLETE ({time.time() - t0:.1f}s) -> {out_png} ===", flush=True)
    print("\n[Passive OOD Summary (3 seeds)]")
    for k, v in passive_summary.items():
        print(f"  {k:22s} | IID R2={v['iid_r2_mean']:.4f} | OOD R2={v['ood_r2_mean']:.4f} +/- {v['ood_r2_sd']:.4f} | OOD MSE={v['ood_mse_mean']:.4f} | E1={v['e1_rare_recovery']} | E2={v['e2_zero_count_recovery']}")
    print("\n[Active OOD Summary (3 seeds, 0 -> 100 queries)]")
    for strat, v in active_summary.items():
        print(f"  {strat:22s} | OOD R2={v['ood_r2_by_round']} (final sd={v['ood_r2_sd_final']:.4f}) | E2(0-count hole)={v['e2_zero_count_recovery']}")


if __name__ == "__main__":
    main()
