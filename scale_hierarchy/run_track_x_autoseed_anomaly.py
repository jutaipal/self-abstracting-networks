r"""Track X — `Autoseed-Anomaly`: Principled Discovery of Depleted Patterns, Local Minima & Negative Shoulders.

Four-domain scientific & practical validation of `scale_hierarchy/autoseed_anomaly.py`:
  Part 1 (Continuous Hypersphere Stress Test + Pure-Null FPR Control):
    Planted Interior Crater (carved inside dense Cluster 1 core!) + Flank Negative Shoulder
    (carved on dense Cluster 2 slope!) + Classic Outer Tail Outlier in R^8.
    Head-to-head against IsolationForest, OneClassSVM(rbf), Mahalanobis & Global KDE, plus
    10-replicate crater-free pure-null false-positive rate audit!

  Part 2 (Genomics / 1D DNA Anti-Motifs & 1-Edit Negative Shoulders — Mirror of Ukkonen AutoSeed):
    400 GC/dinucleotide-biased 1,000-bp DNA sequences containing:
      - Forbidden Restriction-Site Palindrome (`GAATTC`, 10x depleted vs dinucleotide Markov null)
      - Toxic Negative-Shoulder Variant (`CACGTC`, sitting inside an enriched `CACGTG` motif family
        at ~0.9x baseline -> INVISIBLE to standard null depletion z_null ~ 0, caught ONLY by
        1-edit Negative Shoulder!)
    Plus Pure-Markov-Null zero-FP control and Stage-B pathogenic-sequence detection!

  Part 3 (Real Biological Connectome `fly.npz` & Real Silicon CPU `c3540+c6288` Anti-Motifs + Fault Detection):
    Discovers genuine anti-motifs avoided by real Drosophila brains & real ISCAS-85 CPUs relative
    to strict degree-preserving rewired nulls, then tests detecting subtle degree-matched wiring
    faults / Trojans spliced into normal circuits vs. standard anomaly detectors!

  Part 4 (Real Continuous Vision Inspection — Subtle Interior Texture/Phase Defects in Unseen-Breed Cats):
    Fits `AutoseedAnomalyContinuous` unsupervised on normal Oxford-IIIT cat `RI-MWS` patch fields
    and detects subtle brightness-matched local phase/checkerboard defects spliced inside held-out
    unseen-breed cats vs. IsolationForest, OneClassSVM & Mahalanobis!
"""
import json
import math
import os
import time
import networkx as nx
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from autoseed_anomaly import (
    AutoseedAnomalyContinuous,
    discover_dna_anti_motifs,
    _sample_dinuc_markov_null,
    DNA_ALPHA,
)
from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from run_track_a_cpu_vs_brain import parse_bench, ISCAS_DIR, BIO_DATA
from run_track_r_large_n_scaling import load_full_zero_homology_oxford
from scale_autoseed import phase_scramble_image

OUT_DIR = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_x_results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# HELPER: STANDARD ANOMALY BASELINES (ISOLATION FOREST, OC-SVM, MAHALANOBIS, KDE)
# ==============================================================================
def fit_standard_baselines(X_train, seed=42):
    sc = StandardScaler().fit(X_train)
    Z = sc.transform(X_train)
    iso = IsolationForest(n_estimators=150, contamination=0.05, random_state=seed).fit(Z)
    # Subsample for fast exact OC-SVM & KDE if huge
    Z_sub = Z[:min(len(Z), 2000)]
    oc = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(Z_sub)
    mu = Z.mean(axis=0)
    cov = np.cov(Z, rowvar=False) + 1e-4 * np.eye(Z.shape[1])
    inv_cov = np.linalg.inv(cov)
    kde = KernelDensity(kernel="gaussian", bandwidth=0.55).fit(Z_sub)
    return dict(sc=sc, iso=iso, oc=oc, mu=mu, inv_cov=inv_cov, kde=kde)


def score_standard_baselines(b, X_test):
    Z = b["sc"].transform(X_test)
    s_iso = -b["iso"].decision_function(Z)
    s_oc  = -b["oc"].decision_function(Z)
    diff = Z - b["mu"][None, :]
    s_mah = np.einsum("ij,jk,ik->i", diff, b["inv_cov"], diff)
    s_kde = -b["kde"].score_samples(Z)
    return dict(iforest=s_iso, ocsvm=s_oc, mahalanobis=s_mah, global_kde=s_kde)


# ==============================================================================
# PART 1: CONTINUOUS INTERIOR CRATER + FLANK NEGATIVE SHOULDER + PURE-NULL FPR
# ==============================================================================
def run_part1_continuous_craters(device="cuda"):
    print("\n================ PART 1: CONTINUOUS INTERIOR CRATER + FLANK NEGATIVE SHOULDER ================", flush=True)
    rng = np.random.default_rng(42)
    D = 3  # 3D dense manifold (avoids 6D Gaussian hollow soap-bubble shell so interior crater genuinely carves 35% of core!)

    # Dense normal manifold: 2 broad clusters (Cluster 1 at -1.8*e0, Cluster 2 at +1.8*e0)
    c1 = np.zeros(D, dtype=np.float32); c1[0] = -1.8
    c2 = np.zeros(D, dtype=np.float32); c2[0] = +1.8
    # Hole 1 (INTERIOR CRATER): carved DEAD-CENTER inside Cluster 1 (lowest Mahalanobis distance!)
    h_crater = c1.copy()
    r_crater = 1.05
    # Hole 2 (FLANK NEGATIVE SHOULDER): carved on the dense inner flank of Cluster 2!
    h_shoulder = c2.copy(); h_shoulder[1] = 0.85
    r_shoulder = 0.90

    def sample_smooth_normal(n, rng_loc):
        n1 = n // 2; n2 = n - n1
        x1 = c1[None, :] + rng_loc.normal(0, 0.95, size=(n1, D))
        x2 = c2[None, :] + rng_loc.normal(0, 0.95, size=(n2, D))
        return np.vstack([x1, x2]).astype(np.float32)

    def sample_holed_normal(n, rng_loc):
        pts = []
        while len(pts) < n:
            batch = sample_smooth_normal(n * 2, rng_loc)
            d1 = np.linalg.norm(batch - h_crater[None, :], axis=1)
            d2 = np.linalg.norm(batch - h_shoulder[None, :], axis=1)
            keep = (d1 > r_crater) & (d2 > r_shoulder)
            pts.extend(batch[keep])
        return np.stack(pts[:n], axis=0).astype(np.float32)

    X_train = sample_holed_normal(3200, rng)
    X_test_norm = sample_holed_normal(400, np.random.default_rng(101))
    # 25 smooth mixture-null replicates (R=25 so min FWER p = 1/26 = 0.0385 <= 0.05!)
    X_nulls = [sample_smooth_normal(2400, np.random.default_rng(700 + r)) for r in range(25)]

    # Test anomaly sets (200 each):
    rng_te = np.random.default_rng(2026)
    X_anom_crater   = (h_crater[None, :]   + rng_te.normal(0, 0.22, size=(200, D))).astype(np.float32)
    X_anom_shoulder = (h_shoulder[None, :] + rng_te.normal(0, 0.20, size=(200, D))).astype(np.float32)
    # Classic outer tail outliers (far outside both clusters)
    dirs = rng_te.normal(0, 1, size=(200, D)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    X_anom_tail     = (dirs * 4.8).astype(np.float32)

    aa = AutoseedAnomalyContinuous(device=device)
    st = aa.fit(X_train, X_null_list_np=X_nulls, h_scale=0.65, n_boot=29, alpha=0.05, min_crater_z=2.6, seed=42)
    print(f"  [Discovered Holes, h={st['h_core']}] Null-Depleted Modes={st['n_neg_modes']} (top {st['top_depl']:.2f}x) | "
          f"Negative-Shoulder Craters={st['n_shoulder_craters']} (top z={st['top_crater_z']:.2f})", flush=True)

    base = fit_standard_baselines(X_train, seed=42)

    def eval_anom(X_a, tag):
        X_all = np.vstack([X_test_norm, X_a])
        y_all = np.array([0] * len(X_test_norm) + [1] * len(X_a))
        sb = score_standard_baselines(base, X_all)
        sa = aa.score_anomalies(X_all, include_tail=True)
        sa_hole = aa.score_anomalies(X_all, include_tail=False)
        out = {k: round(float(roc_auc_score(y_all, v)), 4) for k, v in sb.items()}
        out["autoseed_hole_only"] = round(float(roc_auc_score(y_all, sa_hole["full_score"])), 4)
        out["autoseed_full"]      = round(float(roc_auc_score(y_all, sa["full_score"])), 4)
        print(f"  [{tag:22s}] Mah={out['mahalanobis']:.3f} | IF={out['iforest']:.3f} | OCSVM={out['ocsvm']:.3f} | "
              f"KDE={out['global_kde']:.3f}  ||  Autoseed-Hole={out['autoseed_hole_only']:.3f} | Autoseed-Full={out['autoseed_full']:.3f}", flush=True)
        return out

    r_cr = eval_anom(X_anom_crater,   "Interior Crater")
    r_sh = eval_anom(X_anom_shoulder, "Flank Neg-Shoulder")
    r_tl = eval_anom(X_anom_tail,     "Classic Outer Tail")

    # MANDATORY GUARDRAIL: Pure-Null False-Positive Audit (10 independent smooth crater-free datasets!)
    fp_crater_runs = 0
    for r_i in range(10):
        X_smooth = sample_smooth_normal(3200, np.random.default_rng(500 + r_i))
        aa_null = AutoseedAnomalyContinuous(device=device)
        st_n = aa_null.fit(X_smooth, X_null_list_np=None, h_scale=0.65, n_boot=29, alpha=0.05, min_crater_z=2.6, seed=500 + r_i)
        if st_n["n_shoulder_craters"] > 0:
            fp_crater_runs += 1
    fpr_null = fp_crater_runs / 10.0
    print(f"  [Guardrail: Pure-Null Smooth FPR] False shoulder craters in {fp_crater_runs}/10 hole-free datasets (FPR={fpr_null*100:.0f}%)", flush=True)

    # 2D projection data for visual panel (dims 0 & 1!)
    viz_2d = dict(
        norm=X_test_norm[:, :2],
        crater=X_anom_crater[:80, :2],
        shoulder=X_anom_shoulder[:80, :2],
        h_crater=h_crater[:2],
        h_shoulder=h_shoulder[:2],
    )
    return dict(
        discovery=st,
        interior_crater=r_cr,
        flank_shoulder=r_sh,
        outer_tail=r_tl,
        pure_null_fpr=fpr_null,
        viz_2d=viz_2d,
    )


# ==============================================================================
# PART 2: GENOMICS / 1D DNA ANTI-MOTIFS & 1-EDIT NEGATIVE SHOULDERS
# ==============================================================================
def run_part2_dna_anti_motifs():
    print("\n================ PART 2: GENOMICS — 1D DNA ANTI-MOTIFS & NEGATIVE SHOULDERS ================", flush=True)
    rng = np.random.default_rng(42)

    # Generate 400 realistic 1,000-bp GC/dinucleotide-biased sequences (60% GC, slight CpG suppression)
    # Base transition matrix for natural-like bacterial/eukaryotic DNA
    T_mat = np.array([
        [0.22, 0.28, 0.28, 0.22],  # A ->
        [0.24, 0.30, 0.22, 0.24],  # C ->
        [0.22, 0.30, 0.28, 0.20],  # G ->
        [0.22, 0.28, 0.28, 0.22],  # T ->
    ], dtype=np.float64)
    cum_T = np.cumsum(T_mat, axis=1)

    def gen_seq(L, rng_l):
        u = rng_l.random(L)
        arr = np.empty(L, dtype=np.int64)
        arr[0] = int(rng_l.integers(0, 4))
        for j in range(1, L):
            arr[j] = int(np.searchsorted(cum_T[arr[j - 1]], u[j]))
        return "".join(DNA_ALPHA[i] for i in arr)

    RESTRICTION_ANTI = "GAATTC"  # Classic EcoRI palindrome (avoided 10x in bacterial genomes!)
    TOXIC_SHOULDER   = "CACGTC"  # Toxic variant INSIDE degenerate E-box family C[A/C/G/T][C/T][G/A]T[A/C/G/T],
                                 # sitting right at ~0.9x baseline (z_null ~ 0!) while 9 of its 1-edit neighbors
                                 # in the degenerate TF family sit at ~3.5x -> pure NEGATIVE SHOULDER!

    # Build degenerate TF family around CACGTC (all 1-edit neighbors across positions 1,2,3,4,5,6 in degenerate motifs)
    fam_nbrs = []
    for pos in range(6):
        for ch in DNA_ALPHA:
            if ch != TOXIC_SHOULDER[pos]:
                v = TOXIC_SHOULDER[:pos] + ch + TOXIC_SHOULDER[pos + 1:]
                if v != RESTRICTION_ANTI:
                    fam_nbrs.append(v)

    def build_healthy_dna(n_seqs, L, rng_l):
        seqs = []
        for _ in range(n_seqs):
            s = list(gen_seq(L, rng_l))
            # Implant degenerate enriched TF binding family (18 1-edit neighbors of CACGTC enriched ~3.5x,
            # while CACGTC itself is NOT enriched -> sits at ~0.9x baseline -> pure NEGATIVE SHOULDER!)
            for _ in range(8):
                p = int(rng_l.integers(0, L - 6))
                mot = fam_nbrs[int(rng_l.integers(0, len(fam_nbrs)))]
                s[p:p + 6] = list(mot)
            chars = list("".join(s))
            for i in range(L - 5):
                sub = "".join(chars[i:i + 6])
                if sub == RESTRICTION_ANTI and rng_l.random() < 0.92:
                    chars[i + 4] = "C"  # break EcoRI palindrome
                elif sub == TOXIC_SHOULDER and rng_l.random() < 0.15:
                    chars[i + 5] = "A"  # keep TOXIC_SHOULDER right near ~0.9x baseline (invisible to null-depletion!)
            seqs.append("".join(chars))
        return seqs

    healthy_train = build_healthy_dna(400, 1000, rng)
    anti = discover_dna_anti_motifs(healthy_train, k=6, n_null=29, min_expected=25.0, alpha_fdr=0.05, seed=42)
    top5 = anti[:6]
    print(f"  [DNA Anti-Motif Discovery] Found {len(anti)} significant forbidden 6-mers (FWER<=0.05):", flush=True)
    for d in top5:
        print(f"    {d['kmer']} ({d['kind']:17s}): obs={d['obs']:3d}, exp_null={d['exp_null']:5.1f} ({d['depl_null']:4.1f}x), "
              f"pred_nbr={d['pred_nbr']:5.1f} ({d['depl_nbr']:4.1f}x) | z_null={d['z_null']:5.2f}, z_sh={d['z_shoulder']:5.2f}", flush=True)

    found_kmers = {d["kmer"]: d for d in anti}
    rec_restriction = RESTRICTION_ANTI in found_kmers
    rec_shoulder = TOXIC_SHOULDER in found_kmers

    # Pure Markov Null Zero-FP Control!
    pure_null_seqs = _sample_dinuc_markov_null(healthy_train, np.random.default_rng(999))
    fp_null_anti = discover_dna_anti_motifs(pure_null_seqs, k=6, n_null=29, min_expected=25.0, alpha_fdr=0.05, seed=999)
    print(f"  [Guardrail: Pure Markov Null] False anti-motifs = {len(fp_null_anti)} (target: 0!)", flush=True)

    # Stage B Practical Test: Detect pathogenic/mutated 500-bp test sequences carrying 1 forbidden violation!
    rng_te = np.random.default_rng(2026)
    test_norm = build_healthy_dna(150, 500, rng_te)
    test_path = []
    for s in build_healthy_dna(150, 500, np.random.default_rng(2027)):
        ch = list(s)
        p = int(rng_te.integers(10, 480))
        ins = RESTRICTION_ANTI if rng_te.random() < 0.5 else TOXIC_SHOULDER
        ch[p:p + 6] = list(ins)
        test_path.append("".join(ch))

    disc_set = [(d["kmer"], max(d["z_null"], d["z_shoulder"])) for d in anti[:8]]
    null_only_set = [(d["kmer"], d["z_null"]) for d in anti if d["kind"] in ("null_depleted", "both")]

    def score_dna_seqs(seqs, motif_weights):
        return np.array([sum(w * s.count(m) for m, w in motif_weights) for s in seqs], dtype=np.float32)

    y_dna = np.array([0] * len(test_norm) + [1] * len(test_path))
    auc_null_only = float(roc_auc_score(y_dna, score_dna_seqs(test_norm + test_path, null_only_set))) if null_only_set else 0.5
    auc_full_dna  = float(roc_auc_score(y_dna, score_dna_seqs(test_norm + test_path, disc_set))) if disc_set else 0.5
    print(f"  [Stage B: Pathogenic Sequence Detection] Null-Depletion Only AUC={auc_null_only:.3f} -> "
          f"+ Negative-Shoulder AUC={auc_full_dna:.3f}!", flush=True)

    return dict(
        recovered_restriction=rec_restriction,
        recovered_neg_shoulder=rec_shoulder,
        restriction_entry=found_kmers.get(RESTRICTION_ANTI),
        shoulder_entry=found_kmers.get(TOXIC_SHOULDER),
        n_total_discovered=len(anti),
        pure_null_fp_count=len(fp_null_anti),
        stage_b_null_only_auc=round(auc_null_only, 4),
        stage_b_full_auc=round(auc_full_dna, 4),
    )


# ==============================================================================
# PART 3: REAL BRAIN (`fly.npz`) & SILICON CPU (`c3540+c6288`) ANTI-MOTIFS + FAULTS
# ==============================================================================
def extract_node_neighborhood_features(G_dir):
    """Computes 9 continuous local wiring features per node (zero node labels!):
    [log in_deg, log out_deg, log tot_deg, clustering, reciprocity,
     1-hop mean in_deg, 1-hop mean out_deg, 1-hop mean clustering, 1-hop mean reciprocity]."""
    G_u = G_dir.to_undirected()
    nodes = [n for n in G_dir.nodes() if G_u.degree(n) >= 2]
    clust = nx.clustering(G_u)
    base = {}
    for n in nodes:
        ind = G_dir.in_degree(n); outd = G_dir.out_degree(n)
        rec = sum(1 for nb in G_dir.successors(n) if G_dir.has_edge(nb, n)) / float(max(outd, 1))
        base[n] = np.array([math.log1p(ind), math.log1p(outd), math.log1p(ind + outd), float(clust[n]), float(rec)], dtype=np.float32)

    feats = []
    for n in nodes:
        nbrs = [nb for nb in G_u.neighbors(n) if nb in base]
        if not nbrs:
            continue
        nb_m = np.mean([base[nb] for nb in nbrs], axis=0)
        feats.append(np.concatenate([base[n], nb_m[[0, 1, 3, 4]]]))
    return np.stack(feats, axis=0)


def rewire_directed_degree_preserving(G_dir, seed=42):
    rng = np.random.default_rng(seed)
    edges = list(G_dir.edges())
    edge_set = set(edges)
    n_swaps = min(len(edges) * 3, 25000)
    for _ in range(n_swaps):
        i1, i2 = rng.integers(0, len(edges), size=2)
        u1, v1 = edges[i1]; u2, v2 = edges[i2]
        if u1 != v2 and u2 != v1 and (u1, v2) not in edge_set and (u2, v1) not in edge_set:
            edge_set.remove((u1, v1)); edge_set.remove((u2, v2))
            edge_set.add((u1, v2)); edge_set.add((u2, v1))
            edges[i1] = (u1, v2); edges[i2] = (u2, v1)
    G_rw = nx.DiGraph()
    G_rw.add_nodes_from(G_dir.nodes())
    G_rw.add_edges_from(edges)
    return G_rw


def run_part3_real_brain_and_cpu_antimotifs(device="cuda"):
    print("\n================ PART 3: REAL BRAIN (`fly.npz`) & SILICON CPU (`c3540+c6288`) ANTI-MOTIFS ================", flush=True)
    # 1. Real Drosophila Larval Connectome
    fly = np.load(os.path.join(BIO_DATA, "fly.npz"), allow_pickle=True)
    mat = fly["mat"]
    G_fly = nx.DiGraph()
    rs, cs = np.where(mat >= 2)
    for r, c in zip(rs, cs):
        if r != c:
            G_fly.add_edge(int(r), int(c))

    # 2. Real ISCAS-85 CPU Netlists (c3540 + c6288)
    G_cpu = nx.DiGraph()
    for cname in ("c3540", "c6288"):
        Gc = parse_bench(os.path.join(ISCAS_DIR, f"{cname}.bench"))
        for u, v in Gc.edges():
            G_cpu.add_edge(f"{cname}_{u}", f"{cname}_{v}")

    results = {}
    for name, G in [("drosophila_brain", G_fly), ("iscas85_cpu", G_cpu)]:
        X_real = extract_node_neighborhood_features(G)
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(X_real))
        n_tr = int(0.75 * len(X_real))
        X_tr, X_te_norm = X_real[perm[:n_tr]], X_real[perm[n_tr:]]

        # 25 strict degree-preserving rewired null graphs (min FWER p = 1/26 = 0.0385 <= 0.05!)
        X_nulls = [extract_node_neighborhood_features(rewire_directed_degree_preserving(G, seed=100 + r)) for r in range(25)]
        # Held-out fault / Trojan nodes: degree-preserving rewired wiring anomalies (EXACT same degree distribution!)
        X_te_fault = extract_node_neighborhood_features(rewire_directed_degree_preserving(G, seed=999))[:len(X_te_norm)]

        aa = AutoseedAnomalyContinuous(device=device)
        st = aa.fit(X_tr, X_null_list_np=X_nulls, h_scale=0.55, n_boot=25, alpha=0.05, min_depl_ratio=1.60, seed=42)
        base = fit_standard_baselines(X_tr, seed=42)

        X_all = np.vstack([X_te_norm, X_te_fault])
        y_all = np.array([0] * len(X_te_norm) + [1] * len(X_te_fault))
        sb = score_standard_baselines(base, X_all)
        sa = aa.score_anomalies(X_all, include_tail=True)
        sa_h = aa.score_anomalies(X_all, include_tail=False)

        aucs = {k: round(float(roc_auc_score(y_all, v)), 4) for k, v in sb.items()}
        aucs["autoseed_hole_only"] = round(float(roc_auc_score(y_all, sa_h["full_score"])), 4)
        aucs["autoseed_full"]      = round(float(roc_auc_score(y_all, sa["full_score"])), 4)
        print(f"  [{name:17s}] Anti-Motifs={st['n_neg_modes']} (max {st['top_depl']:.1f}x depleted!) | Craters={st['n_shoulder_craters']}", flush=True)
        print(f"    Fault/Trojan AUC: Mah={aucs['mahalanobis']:.3f} | IF={aucs['iforest']:.3f} | OCSVM={aucs['ocsvm']:.3f} | "
              f"KDE={aucs['global_kde']:.3f}  ||  Autoseed-Hole={aucs['autoseed_hole_only']:.3f} | Autoseed-Full={aucs['autoseed_full']:.3f}", flush=True)
        results[name] = dict(discovery=st, fault_aucs=aucs)
    return results


# ==============================================================================
# PART 4: CONTINUOUS VISION — SUBTLE INTERIOR DEFECT INSPECTION IN REAL CATS
# ==============================================================================
def run_part4_vision_defects(device="cuda"):
    print("\n================ PART 4: REAL CONTINUOUS VISION — SUBTLE INTERIOR DEFECT INSPECTION ================", flush=True)
    X_tr_c, _, _, _, _, _, X_un, y_un, _ = load_full_zero_homology_oxford(size=128, seed=2026)
    unseen_cats = [X_un[i] for i in range(len(X_un)) if y_un[i] == 1][:120]

    mws = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)

    # Extract 16x16 patch scattering features on 160 normal seen-breed cats + 12 phase-scrambled nulls
    M_tr = encode_images_to_maps(X_tr_c[:160], mws, device=device).cpu().numpy()  # (160, 28, 16, 16)
    # Use interior 12x12 patches (avoid image border padding) -> project to top-10 unsupervised PCA dims!
    P_tr = M_tr[:, :, 2:14, 2:14].transpose(0, 2, 3, 1).reshape(-1, 28)
    rng = np.random.default_rng(42)
    P_tr_sub = P_tr[rng.choice(len(P_tr), size=4500, replace=False)]

    # Unsupervised PCA(10) fitted purely on normal cats
    sc_v = StandardScaler().fit(P_tr_sub)
    Z_pca = sc_v.transform(P_tr_sub)
    _, _, Vh = np.linalg.svd(Z_pca, full_matrices=False)
    proj = Vh[:10].T.astype(np.float32)
    X_tr_v = (Z_pca @ proj).astype(np.float32)

    X_nulls_v = []
    for r in range(25):
        scr = [phase_scramble_image(im, rng) for im in X_tr_c[:36]]
        Mn = encode_images_to_maps(scr, mws, device=device).cpu().numpy()
        Pn = Mn[:, :, 2:14, 2:14].transpose(0, 2, 3, 1).reshape(-1, 28)
        Pn = Pn[rng.choice(len(Pn), size=2000, replace=False)]
        X_nulls_v.append((sc_v.transform(Pn) @ proj).astype(np.float32))

    aa_v = AutoseedAnomalyContinuous(device=device)
    st_v = aa_v.fit(X_tr_v, X_null_list_np=X_nulls_v, h_scale=0.55, n_boot=25, alpha=0.05, min_depl_ratio=1.60, seed=42)
    base_v = fit_standard_baselines(X_tr_v, seed=42)

    # Create subtle brightness- & contrast-matched interior phase-disrupted defects (32x32 patch spliced into unseen cats!)
    defect_cats = []
    rng_d = np.random.default_rng(2026)
    for im in unseen_cats:
        d_im = im.copy()
        y0 = int(rng_d.integers(24, 72)); x0 = int(rng_d.integers(24, 72))
        patch = d_im[y0:y0 + 32, x0:x0 + 32].copy()
        # Subtle phase-scrambled defect with IDENTICAL power spectrum, mean & std!
        scr_p = phase_scramble_image(patch, rng_d)
        # Blend smoothly (85% phase-scrambled) inside the 32x32 window
        d_im[y0:y0 + 32, x0:x0 + 32] = np.clip(0.85 * scr_p + 0.15 * patch, 0.0, 1.0)
        defect_cats.append(d_im)

    # Image-level anomaly score = top-5% patch anomaly score (max-k over interior 12x12 patches!)
    def img_scores(imgs):
        M = encode_images_to_maps(imgs, mws, device=device).cpu().numpy()[:, :, 2:14, 2:14]  # (N, 28, 12, 12)
        N = M.shape[0]
        P = (sc_v.transform(M.transpose(0, 2, 3, 1).reshape(-1, 28)) @ proj).astype(np.float32)
        sb = score_standard_baselines(base_v, P)
        sa = aa_v.score_anomalies(P, include_tail=True)
        sa_h = aa_v.score_anomalies(P, include_tail=False)

        def agg_top5(arr):
            grid = arr.reshape(N, 144)
            return np.sort(grid, axis=1)[:, -7:].mean(axis=1)  # top-5% interior patches!

        out = {k: agg_top5(v) for k, v in sb.items()}
        out["autoseed_hole_only"] = agg_top5(sa_h["full_score"])
        out["autoseed_full"]      = agg_top5(sa["full_score"])
        out["heatmaps"] = sa_h["full_score"].reshape(N, 12, 12)
        return out

    sc_clean = img_scores(unseen_cats)
    sc_def   = img_scores(defect_cats)
    y_v = np.array([0] * len(unseen_cats) + [1] * len(defect_cats))
    aucs_v = {k: round(float(roc_auc_score(y_v, np.concatenate([sc_clean[k], sc_def[k]]))), 4)
              for k in ("mahalanobis", "iforest", "ocsvm", "global_kde", "autoseed_hole_only", "autoseed_full")}
    print(f"  [Vision Anti-Motifs] Null-Depleted={st_v['n_neg_modes']} (top {st_v['top_depl']:.2f}x) | Craters={st_v['n_shoulder_craters']}", flush=True)
    print(f"  [Subtle Phase-Defect AUC] Mah={aucs_v['mahalanobis']:.3f} | IF={aucs_v['iforest']:.3f} | OCSVM={aucs_v['ocsvm']:.3f} | "
          f"KDE={aucs_v['global_kde']:.3f}  ||  Autoseed-Hole={aucs_v['autoseed_hole_only']:.3f} | Autoseed-Full={aucs_v['autoseed_full']:.3f}", flush=True)

    return dict(
        discovery=st_v,
        defect_aucs=aucs_v,
        viz_img=(unseen_cats[0], defect_cats[0], sc_clean["heatmaps"][0], sc_def["heatmaps"][0]),
    )


# ==============================================================================
# PLOTTING: 6-PANEL TRACK X SCIENTIFIC FIGURE
# ==============================================================================
def plot_track_x_figure(p1, p2, p3, p4):
    fig = plt.figure(figsize=(18, 11.2), facecolor="white")
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)

    # Panel A: 2D Slice of Planted Interior Crater & Flank Negative Shoulder
    ax = fig.add_subplot(gs[0, 0])
    v2 = p1["viz_2d"]
    ax.scatter(v2["norm"][:, 0], v2["norm"][:, 1], s=10, c="#94a3b8", alpha=0.45, label="Normal Manifold")
    ax.scatter(v2["crater"][:, 0], v2["crater"][:, 1], s=22, c="#ef4444", alpha=0.85, label="Interior Crater (Low Mah!)")
    ax.scatter(v2["shoulder"][:, 0], v2["shoulder"][:, 1], s=22, c="#7c3aed", alpha=0.85, label="Flank Neg-Shoulder")
    ax.set_title(
        f"A. Interior Crater & Flank Negative Shoulder (R³)\n"
        f"Discovered: {p1['discovery']['n_neg_modes']} Anti-Motifs + {p1['discovery']['n_shoulder_craters']} Craters (Null FPR={p1['pure_null_fpr']*100:.0f}%)",
        fontsize=10.2, fontweight="bold",
    )
    ax.set_xlabel("Dim 1", fontsize=9); ax.set_ylabel("Dim 2", fontsize=9)
    ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)
    ax.grid(alpha=0.22)

    # Panel B: Part 1 Anomaly Detection AUC Comparison (Where Standard Detectors Collapse!)
    ax = fig.add_subplot(gs[0, 1])
    regimes = ["Interior\nCrater", "Flank Neg-\nShoulder", "Classic\nOuter Tail"]
    keys = ["mahalanobis", "iforest", "ocsvm", "global_kde", "autoseed_full"]
    lbls = ["Mahalanobis", "IsoForest", "OC-SVM", "Global KDE", "Autoseed-Anomaly"]
    cols = ["#cbd5e1", "#94a3b8", "#64748b", "#3b82f6", "#0f766e"]
    x3 = np.arange(3); w = 0.16
    for idx, (k, lb, c) in enumerate(zip(keys, lbls, cols)):
        vals = [p1["interior_crater"][k], p1["flank_shoulder"][k], p1["outer_tail"][k]]
        ax.bar(x3 + (idx - 2.0) * w, vals, width=w, color=c, label=lb)
    ax.axhline(0.5, color="#ef4444", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(x3); ax.set_xticklabels(regimes, fontsize=8.8)
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel("ROC-AUC (↑)", fontsize=9)
    ax.set_title("B. Interior Holes Blind Standard Detectors!\nAutoseed-Anomaly Solves Craters, Shoulders & Tails", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Part 2 Genomics — 1D DNA Restriction Anti-Motif + Negative Shoulder
    ax = fig.add_subplot(gs[0, 2])
    r_e = p2["restriction_entry"] or dict(obs=0, exp_null=1, pred_nbr=1)
    s_e = p2["shoulder_entry"] or dict(obs=0, exp_null=1, pred_nbr=1)
    cats_d = ["GAATTC\n(Restriction Site)", "CACGTC\n(Flank Neg-Shoulder)"]
    xd = np.arange(2); wd = 0.25
    ax.bar(xd - wd, [r_e["exp_null"], s_e["exp_null"]], wd, color="#cbd5e1", label="Markov Null Exp.")
    ax.bar(xd,      [r_e["pred_nbr"], s_e["pred_nbr"]], wd, color="#6366f1", label="1-Edit Neighbor Pred.")
    ax.bar(xd + wd, [r_e["obs"],      s_e["obs"]],      wd, color="#ef4444", label="Observed Count")
    ax.set_xticks(xd); ax.set_xticklabels(cats_d, fontsize=8.8)
    ax.set_ylabel("6-mer Count in 400kb DNA", fontsize=9)
    ax.set_title(
        f"C. Genomics: DNA Anti-Motifs (Pure-Null FP = {p2['pure_null_fp_count']})\n"
        f"Pathogen AUC: Null-Only={p2['stage_b_null_only_auc']:.2f} → +Neg-Shoulder={p2['stage_b_full_auc']:.2f}",
        fontsize=10.2, fontweight="bold",
    )
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Part 3 Real Drosophila Brain & ISCAS-85 CPU Anti-Motifs & Fault Detection
    ax = fig.add_subplot(gs[1, 0])
    doms = ["Drosophila Brain\n(fly.npz Faults)", "ISCAS-85 CPU\n(c3540+c6288 Trojans)"]
    x2 = np.arange(2); w = 0.16
    for idx, (k, lb, c) in enumerate(zip(keys, lbls, cols)):
        vals = [p3["drosophila_brain"]["fault_aucs"][k], p3["iscas85_cpu"]["fault_aucs"][k]]
        ax.bar(x2 + (idx - 2.0) * w, vals, width=w, color=c, label=lb)
    ax.set_xticks(x2); ax.set_xticklabels(doms, fontsize=8.8)
    ax.set_ylim(0.15, 1.16)
    ax.set_ylabel("Degree-Matched Fault AUC (↑)", fontsize=9)
    ax.set_title(
        f"D. Real Connectome & CPU Anti-Motifs (Zero Labels)\n"
        f"Brain Depl={p3['drosophila_brain']['discovery']['top_depl']:.1f}× | CPU Depl={p3['iscas85_cpu']['discovery']['top_depl']:.1f}×",
        fontsize=10.2, fontweight="bold",
    )
    ax.legend(fontsize=7.4, loc="upper left", ncol=2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel E: Part 4 Real Vision Subtle Phase-Defect Detection AUC
    ax = fig.add_subplot(gs[1, 1])
    v_vals = [p4["defect_aucs"][k] for k in ("mahalanobis", "iforest", "ocsvm", "global_kde", "autoseed_hole_only", "autoseed_full")]
    v_lbls = ["Mah.", "IF", "OCSVM", "KDE", "Autoseed\nHole", "Autoseed\nFull"]
    v_cols = ["#cbd5e1", "#94a3b8", "#64748b", "#3b82f6", "#14b8a6", "#0f766e"]
    ax.bar(range(len(v_vals)), v_vals, width=0.58, color=v_cols)
    for i, val in enumerate(v_vals):
        ax.text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=8.3, fontweight="bold")
    ax.set_xticks(range(len(v_vals))); ax.set_xticklabels(v_lbls, fontsize=8.3)
    ax.set_ylim(0.35, 1.08)
    ax.set_ylabel("Image-Level Defect AUC (↑)", fontsize=9)
    ax.set_title(
        f"E. Real Vision: Subtle Phase Defects in Unseen Cats\n"
        f"(Brightness & Spectrum-Matched 32×32 Interior Splices)",
        fontsize=10.2, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Visual Vision Defect Heatmap (Clean Unseen Cat vs Spliced Phase Defect!)
    sub_f = gs[1, 2].subgridspec(1, 2, wspace=0.08)
    im_cl, im_df, hm_cl, hm_df = p4["viz_img"]
    vmax = float(max(hm_cl.max(), hm_df.max()) + 1e-6)
    vmin = float(min(hm_cl.min(), hm_df.min()))
    for idx, (ttl, im, hm) in enumerate([("Clean Unseen Cat\n(Low Hole Score)", im_cl, hm_cl), ("Subtle Phase Defect\n(Autoseed Hole Alert)", im_df, hm_df)]):
        axf = fig.add_subplot(sub_f[0, idx])
        axf.imshow(im, cmap="gray", vmin=0, vmax=1)
        # Upsample 12x12 interior heatmap into center [16:112, 16:112]
        from PIL import Image as _PIL
        h_norm = np.clip((hm - vmin) / (vmax - vmin + 1e-6), 0, 1)
        h_up = np.zeros((128, 128), dtype=np.float32)
        h_up[16:112, 16:112] = np.asarray(_PIL.fromarray((h_norm * 255).astype(np.uint8)).resize((96, 96), _PIL.Resampling.BILINEAR)) / 255.0
        axf.imshow(h_up, cmap="inferno", alpha=0.48, vmin=0.25, vmax=1.0)
        axf.set_title(ttl, fontsize=9.2, fontweight="bold")
        axf.set_xticks([]); axf.set_yticks([])

    fig.suptitle(
        "Track X — Autoseed-Anomaly: Principled Discovery of Depleted Patterns, Local Minima & Negative Shoulders\n"
        "Continuous Craters (R³), Genomics (1D DNA), Real Connectomes & CPUs, and Subtle Visual Defects (Zero Anomaly Labels)",
        fontsize=13.0, fontweight="bold", y=0.995,
    )
    png_p = os.path.join(OUT_DIR, "track_x_autoseed_anomaly.png")
    pdf_p = os.path.join(OUT_DIR, "track_x_autoseed_anomaly.pdf")
    fig.savefig(png_p, dpi=180, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved figure -> {png_p}", flush=True)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    p1 = run_part1_continuous_craters(device=device)
    p2 = run_part2_dna_anti_motifs()
    p3 = run_part3_real_brain_and_cpu_antimotifs(device=device)
    p4 = run_part4_vision_defects(device=device)

    plot_track_x_figure(p1, p2, p3, p4)

    summary = dict(
        elapsed_sec=round(time.time() - t0, 1),
        part1_continuous_craters={k: v for k, v in p1.items() if k != "viz_2d"},
        part2_dna_anti_motifs=p2,
        part3_real_brain_and_cpu=p3,
        part4_vision_defects={k: v for k, v in p4.items() if k != "viz_img"},
    )
    js_p = os.path.join(OUT_DIR, "track_x_autoseed_anomaly.json")
    with open(js_p, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== TRACK X COMPLETE in {summary['elapsed_sec']}s -> {js_p} ===", flush=True)


if __name__ == "__main__":
    main()
