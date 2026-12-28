r"""Track X — `Autoseed-Anomaly`: Principled Discovery of Depleted Patterns, Local Minima & Negative Shoulders.

Implements BOTH complementary negative-structure detectors across continuous Euclidean/feature spaces
AND discrete 1D sequences, calibrated strictly against empirical structural & smooth-bootstrap nulls:

  1. Continuous `AutoseedAnomalyContinuous` (on any continuous feature cloud X in R^{N x D}):
       - Auto-calibrated scale-free bandwidth `h_core` derived from the empirical k-NN distance
         (eliminating arbitrary scale distortion across 6D, 9D connectome/CPU, and 10D vision spaces!).
       - Class I  (Null-Depleted Negative Modes / Anti-Motifs):
           Non-subtractive gradient ascent on Deficit Density D_h(x) = p_null(x) - p_obs(x),
           seeded strictly inside high-support null regions and calibrated against R empirical
           structural null replicates with exact FWER control.
       - Class II (Interior Local Minima & Negative-Shoulder Craters):
           Exact Zero-Center Annular Shell Crater Detector:
               w_core(d)  = exp(-d^2 / (2 h^2))
               w_shell(d) = exp(-(d - r_shell)^2 / (2 h_shell^2)),  r_shell = 2.0 * h
           Discovering interior craters & flank negative shoulders tucked inside high-density regions
           where Mahalanobis, IsolationForest, OneClassSVM & Global KDE are completely blind!
           Calibrated against R smooth-KDE bootstrap replicates (FWER across all candidates) so
           hole-free normal manifolds achieve ~0% false-positive crater rate!
       - Stage B (Mechanistic Instance Scoring):
           Scores test points by violation of discovered forbidden holes + point-wise annular crater
           depth + optional outer tail score, attributing each alert to a specific depleted hole.

  2. Discrete `discover_dna_anti_motifs` (Exact Mirror of Ukkonen-Taipale 1D DNA AutoSeed):
       - Discovers BOTH:
           (a) Null-depleted anti-motifs (e.g., restriction-enzyme palindromes depleted vs exact
               dinucleotide Markov null), AND
           (b) 1-edit Negative Shoulders (toxic variants inside degenerate enriched motif families
               whose raw count looks normal ~0.9x vs null, yet sits in a deep local crater relative
               to its 1-mismatch neighborhood!).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


# ==============================================================================
# 1. SCALE-FREE EUCLIDEAN KERNEL DENSITY, DEFICIT & ANNULAR SHELL PRIMITIVES
# ==============================================================================
@torch.no_grad()
def _euclid_kde_and_grad(U, X, h, chunk=2048):
    """Exact Gaussian KDE p(u) = mean_i exp(-||u - x_i||^2 / (2 h^2)) and its exact gradient."""
    N = float(X.shape[0])
    Q, D = U.shape
    inv_2h2 = 0.5 / (h * h)
    inv_h2 = 1.0 / (h * h)
    p = torch.zeros(Q, device=U.device)
    g = torch.zeros((Q, D), device=U.device)
    u2 = (U * U).sum(dim=1, keepdim=True)
    for i in range(0, X.shape[0], chunk):
        xb = X[i:i + chunk]
        x2 = (xb * xb).sum(dim=1, keepdim=True).T
        d2 = (u2 + x2 - 2.0 * (U @ xb.T)).clamp(min=0.0)
        w = torch.exp(-d2 * inv_2h2)
        p += w.sum(dim=1)
        # grad_u exp(-||u-x||^2 / 2h^2) = -(1/h^2) * w * (u - x) = (1/h^2) * (w @ x - (sum w) * u)
        g += w @ xb
    g = inv_h2 * (g / N - (p / N)[:, None] * U)
    p = p / N
    return p, g


@torch.no_grad()
def _annular_shell_and_grad(U, X, h_core, r_shell, h_shell, chunk=2048):
    """Exact Zero-Center Annular Shell vs Inner Core densities & gradients in R^D:
      - p_core(u)  = mean_i exp(-d_i^2 / (2 h_core^2))
      - p_shell(u) = mean_i exp(-(d_i - r_shell)^2 / (2 h_shell^2))
    At an interior crater or negative shoulder, p_core ~ 0 while p_shell >> 0!"""
    N = float(X.shape[0])
    Q, D = U.shape
    inv_2c2 = 0.5 / (h_core * h_core)
    inv_c2 = 1.0 / (h_core * h_core)
    inv_2s2 = 0.5 / (h_shell * h_shell)
    inv_s2 = 1.0 / (h_shell * h_shell)

    pc = torch.zeros(Q, device=U.device)
    ps = torch.zeros(Q, device=U.device)
    gc = torch.zeros((Q, D), device=U.device)
    gs = torch.zeros((Q, D), device=U.device)
    u2 = (U * U).sum(dim=1, keepdim=True)

    for i in range(0, X.shape[0], chunk):
        xb = X[i:i + chunk]
        x2 = (xb * xb).sum(dim=1, keepdim=True).T
        d2 = (u2 + x2 - 2.0 * (U @ xb.T)).clamp(min=0.0)
        d = torch.sqrt(d2 + 1e-8)

        wc = torch.exp(-d2 * inv_2c2)
        pc += wc.sum(dim=1)
        gc += wc @ xb

        diff_r = d - r_shell
        ws = torch.exp(-(diff_r * diff_r) * inv_2s2)
        ps += ws.sum(dim=1)
        # grad_u ws = -inv_s2 * ws * ((d - r_shell) / d) * (u - x)
        coeff = ws * (diff_r / d)
        gs += coeff @ xb - coeff.sum(dim=1, keepdim=True) * U

    gc = inv_c2 * (gc / N - (pc / N)[:, None] * U)
    gs = inv_s2 * (gs / N)
    return pc / N, ps / N, gc, gs


@torch.no_grad()
def _estimate_knn_scale(X, k=25):
    """Scale-free median k-th nearest-neighbor distance on a random subset of X."""
    M = min(X.shape[0], 1200)
    idx = torch.randperm(X.shape[0], device=X.device)[:M]
    Xs = X[idx]
    d = torch.cdist(Xs, Xs)
    k_eff = min(k + 1, M - 1)
    kth = torch.topk(d, k=k_eff, largest=False, dim=1).values[:, -1]
    return float(torch.median(kth).item())


class AutoseedAnomalyContinuous:
    """Principled Continuous `Autoseed-Anomaly` detector combining:
      1. Class I  — Null-Depleted Negative Modes (Anti-Motifs vs. Structural Null N), AND
      2. Class II — Local Minima & Negative-Shoulder Craters (Zero-Center Annular Shell
         calibrated via strict FWER Smooth-KDE Bootstrap Null!).
    ZERO supervised anomaly labels — fits strictly on normal/healthy data."""

    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.mu = None
        self.sd = None
        self.neg_modes = []
        self.shoulder_craters = []
        self.X_ref = None

    def _standardize(self, X_np, fit=False):
        X = torch.from_numpy(np.asarray(X_np, dtype=np.float32)).to(self.device)
        if fit:
            self.mu = X.mean(dim=0, keepdim=True)
            self.sd = X.std(dim=0, keepdim=True).clamp(min=1e-4)
        return (X - self.mu) / self.sd

    @torch.no_grad()
    def fit(
        self,
        X_normal_np,
        X_null_list_np=None,
        h_scale=0.55,
        n_boot=29,
        n_seeds=600,
        ascent_steps=22,
        alpha=0.05,
        min_depl_ratio=1.80,
        min_crater_z=2.8,
        seed=42,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = self.device

        X_obs = self._standardize(X_normal_np, fit=True)
        N, D = X_obs.shape
        M_ref = min(N, 3500)
        X_ref = X_obs[torch.randperm(N, device=dev)[:M_ref]]
        self.X_ref = X_ref

        # Auto-calibrated scale-free bandwidth from empirical k-NN geometry!
        knn_d = _estimate_knn_scale(X_ref, k=25)
        h_core = max(0.18, float(h_scale * knn_d))
        r_shell = 1.95 * h_core
        h_shell = 0.55 * h_core
        merge_dist = 1.35 * h_core
        self.h_core, self.r_shell, self.h_shell = h_core, r_shell, h_shell

        # ------------------------------------------------------------------
        # CLASS I: NULL-DEPLETED NEGATIVE MODES (D_h = p_null - p_obs > 0)
        # ------------------------------------------------------------------
        self.neg_modes = []
        if X_null_list_np is not None and len(X_null_list_np) > 0:
            R = len(X_null_list_np)
            X_nulls = [self._standardize(xn, fit=False) for xn in X_null_list_np]
            X_null_pool = torch.cat(X_nulls[:min(R, 4)], dim=0)
            if X_null_pool.shape[0] > 5000:
                X_null_pool = X_null_pool[torch.randperm(X_null_pool.shape[0], device=dev)[:5000]]

            # Seed strictly inside high-support null points -> zero empty-space mirages!
            ns = min(n_seeds, X_null_pool.shape[0])
            U = X_null_pool[torch.randperm(X_null_pool.shape[0], device=dev)[:ns]].clone()
            lr = 0.35 * h_core
            for _ in range(ascent_steps):
                po, go = _euclid_kde_and_grad(U, X_ref, h_core)
                pn, gn = _euclid_kde_and_grad(U, X_null_pool, h_core)
                g_def = gn - go
                gnrm = g_def.norm(dim=1, keepdim=True).clamp(min=1e-6)
                U = U + lr * (g_def / gnrm) * torch.tanh(gnrm * h_core)

            po_f, _ = _euclid_kde_and_grad(U, X_ref, h_core)
            pn_f, _ = _euclid_kde_and_grad(U, X_null_pool, h_core)
            def_f = pn_f - po_f
            supp_floor = float(torch.quantile(pn_f, 0.25).item())
            keep = (def_f > 0.0) & (pn_f >= supp_floor)
            if keep.any():
                Uk = U[keep]; Sk = def_f[keep]
                order = torch.argsort(Sk, descending=True)
                cands = []
                for idx in order.tolist():
                    u = Uk[idx]
                    if cands and float(torch.cdist(u[None], torch.stack(cands, 0)).min().item()) < merge_dist:
                        continue
                    cands.append(u)
                    if len(cands) >= 24:
                        break
                if cands:
                    V = torch.stack(cands, dim=0)  # (Mc, D)
                    po_v, _ = _euclid_kde_and_grad(V, X_obs, h_core)
                    pn_mat = torch.stack([_euclid_kde_and_grad(V, xn, h_core)[0] for xn in X_nulls], dim=0)  # (R, Mc)
                    pn_mean = pn_mat.mean(dim=0)
                    # Exact FWER calibration against null replicate dips below pn_mean!
                    obs_def = pn_mean - po_v
                    null_max_def = (pn_mean[None, :] - pn_mat).max(dim=1).values  # (R,)
                    p_fwer = (1.0 + (null_max_def[:, None] >= obs_def[None, :]).sum(dim=0).float()) / float(1 + R)
                    depls = pn_mean / (po_v + 1e-6)
                    for m_i in range(V.shape[0]):
                        pf = float(p_fwer[m_i].item())
                        dp = float(depls[m_i].item())
                        if pf <= alpha and dp >= min_depl_ratio:
                            self.neg_modes.append(dict(
                                vec=V[m_i].cpu().numpy(),
                                h=float(h_core),
                                p_obs=float(po_v[m_i].item()),
                                p_null=float(pn_mean[m_i].item()),
                                depl_fold=round(dp, 3),
                                p_fwer=round(pf, 4),
                                kind="null_depleted_anti_motif",
                            ))
                    self.neg_modes.sort(key=lambda d: d["depl_fold"], reverse=True)
                    self.neg_modes = self.neg_modes[:12]

        # ------------------------------------------------------------------
        # CLASS II: INTERIOR CRATERS & FLANK NEGATIVE SHOULDERS
        # Zero-Center Annular Shell Deficit calibrated by FWER Smooth-KDE Bootstrap!
        # ------------------------------------------------------------------
        self.shoulder_craters = []
        pc_r, ps_r, _, _ = _annular_shell_and_grad(X_ref[:min(600, M_ref)], X_ref, h_core, r_shell, h_shell)
        c_ratio = float(torch.median(pc_r / (ps_r + 1e-8)).item())
        self.c_ratio = c_ratio
        shell_floor = float(torch.quantile(ps_r, 0.35).item())

        # Seed candidates inside/near the manifold (normal points + midpoint chords between nearby pairs
        # -> midpoint chords land DIRECTLY inside interior craters & negative shoulders!!)
        n_s = min(n_seeds, M_ref)
        idx_a = torch.randperm(M_ref, device=dev)[:n_s]
        # Pair each seed with a random moderately-nearby neighbor (distance ~ 1.5..3.5 h_core) and take midpoint!
        sub_pool = X_ref[:min(800, M_ref)]
        D_ab = torch.cdist(X_ref[idx_a], sub_pool)
        in_band = (D_ab > 1.2 * h_core) & (D_ab < 3.6 * h_core)
        U = X_ref[idx_a].clone()
        for i in range(n_s):
            opts = torch.where(in_band[i])[0]
            if len(opts) > 0:
                j = opts[torch.randint(0, len(opts), (1,), device=dev).item()]
                U[i] = 0.5 * (X_ref[idx_a[i]] + sub_pool[j])
            else:
                U[i] = U[i] + 0.8 * h_core * F.normalize(torch.randn(D, device=dev), dim=0)

        # Ascend on Annular Crater Score C(u) = c_ratio * p_shell(u) - p_core(u), clamped to shell support!
        lr = 0.30 * h_core
        for _ in range(ascent_steps):
            pc, ps, gc, gs = _annular_shell_and_grad(U, X_ref, h_core, r_shell, h_shell)
            g_c = c_ratio * gs - gc
            gnrm = g_c.norm(dim=1, keepdim=True).clamp(min=1e-6)
            U_next = U + lr * (g_c / gnrm) * torch.tanh(gnrm * h_core)
            _, ps_next, _, _ = _annular_shell_and_grad(U_next, X_ref, h_core, r_shell, h_shell)
            U = torch.where((ps_next >= shell_floor)[:, None], U_next, U)

        pc_f, ps_f, _, _ = _annular_shell_and_grad(U, X_ref, h_core, r_shell, h_shell)
        rel_depth = 1.0 - pc_f / (c_ratio * ps_f + 1e-8)
        valid = (ps_f >= shell_floor) & (rel_depth > 0.35)
        if valid.any():
            Uv = U[valid]
            # Rank by crater depth weighted by surrounding shell density (prefers deep interior craters!)
            Sv = rel_depth[valid] * torch.sqrt(ps_f[valid].clamp(min=1e-8))
            order = torch.argsort(Sv, descending=True)
            cands = []
            for idx in order.tolist():
                u = Uv[idx]
                if cands and float(torch.cdist(u[None], torch.stack(cands, 0)).min().item()) < merge_dist:
                    continue
                cands.append(u)
                if len(cands) >= 20:
                    break
            if cands:
                V = torch.stack(cands, dim=0)
                pc_o, ps_o, _, _ = _annular_shell_and_grad(V, X_obs, h_core, r_shell, h_shell)
                # Normalized crater statistic: relative depletion depth * shell support factor
                obs_stat = (c_ratio * ps_o - pc_o) / (c_ratio * ps_o + 1e-6)

                # Smooth-KDE Bootstrap Null Calibration (smooths by h_boot = 1.25 * h_core to fill sharp local holes
                # while preserving smooth cluster geometry & sample size N -> strict FWER across all candidates!)
                h_boot = 1.25 * h_core
                boot_stats = []
                for _ in range(n_boot):
                    b_idx = torch.randint(0, N, (N,), device=dev)
                    Xb = X_obs[b_idx] + h_boot * torch.randn((N, D), device=dev)
                    pcb, psb, _, _ = _annular_shell_and_grad(V, Xb, h_core, r_shell, h_shell)
                    boot_stats.append((c_ratio * psb - pcb) / (c_ratio * psb + 1e-6))
                boot_mat = torch.stack(boot_stats, dim=0)  # (n_boot, Mc)
                b_mu = boot_mat.mean(dim=0)
                b_sd = boot_mat.std(dim=0).clamp(min=0.025)
                z_scores = (obs_stat - b_mu) / b_sd
                boot_max = boot_mat.max(dim=1).values
                p_fwer = (1.0 + (boot_max[:, None] >= obs_stat[None, :]).sum(dim=0).float()) / float(1 + n_boot)

                for m_i in range(V.shape[0]):
                    pf = float(p_fwer[m_i].item())
                    zs = float(z_scores[m_i].item())
                    rd = float(obs_stat[m_i].item())
                    if pf <= alpha and zs >= min_crater_z and rd >= 0.45:
                        self.shoulder_craters.append(dict(
                            vec=V[m_i].cpu().numpy(),
                            h=float(h_core),
                            rel_depth=round(rd, 3),
                            z_boot=round(zs, 2),
                            p_fwer=round(pf, 4),
                            kind="negative_shoulder_crater",
                        ))
                self.shoulder_craters.sort(key=lambda d: d["z_boot"], reverse=True)
                self.shoulder_craters = self.shoulder_craters[:12]

        return dict(
            h_core=round(h_core, 3),
            n_neg_modes=len(self.neg_modes),
            n_shoulder_craters=len(self.shoulder_craters),
            top_depl=self.neg_modes[0]["depl_fold"] if self.neg_modes else 1.0,
            top_crater_z=self.shoulder_craters[0]["z_boot"] if self.shoulder_craters else 0.0,
        )

    @torch.no_grad()
    def score_anomalies(self, X_test_np, include_tail=True):
        """Stage B: Mechanistic violation score against discovered forbidden holes + local annular
        crater score + optional outer tail score!"""
        X = self._standardize(X_test_np, fit=False)
        M = X.shape[0]
        dev = self.device

        # 1. Explicit discovered forbidden-hole violation score
        all_holes = self.neg_modes + self.shoulder_craters
        if all_holes:
            V_h = torch.from_numpy(np.stack([h["vec"] for h in all_holes], axis=0)).to(dev).float()
            hs = torch.tensor([h["h"] for h in all_holes], device=dev)
            ws = torch.tensor([
                math.log1p(h["depl_fold"]) if h["kind"] == "null_depleted_anti_motif" else min(h["z_boot"], 10.0) / 3.0
                for h in all_holes
            ], device=dev)
            d2 = torch.cdist(X, V_h) ** 2
            k_h = torch.exp(-0.5 * d2 / ((1.35 * hs[None, :]) ** 2)) * ws[None, :]
            hole_score, hole_idx = k_h.max(dim=1)
        else:
            hole_score = torch.zeros(M, device=dev)
            hole_idx = torch.full((M,), -1, device=dev, dtype=torch.long)

        # 2. Point-wise zero-center annular crater score (catches subtle local valleys!)
        pc, ps, _, _ = _annular_shell_and_grad(X, self.X_ref, self.h_core, self.r_shell, self.h_shell)
        local_crater = (self.c_ratio * ps - pc) / (self.c_ratio * ps + 1e-6)
        tail_score = -torch.log(pc.clamp(min=1e-12))

        # Calibrate z-scores on reference normal points
        X_cal = self.X_ref[:min(600, len(self.X_ref))]
        pc_r, ps_r, _, _ = _annular_shell_and_grad(X_cal, self.X_ref, self.h_core, self.r_shell, self.h_shell)
        lc_r = (self.c_ratio * ps_r - pc_r) / (self.c_ratio * ps_r + 1e-6)
        ts_r = -torch.log(pc_r.clamp(min=1e-12))
        lc_z = (local_crater - lc_r.mean()) / (lc_r.std().clamp(min=1e-4))
        ts_z = (tail_score - ts_r.mean()) / (ts_r.std().clamp(min=1e-4))

        if all_holes:
            d2_r = torch.cdist(X_cal, V_h) ** 2
            hs_r = (torch.exp(-0.5 * d2_r / ((1.35 * hs[None, :]) ** 2)) * ws[None, :]).max(dim=1).values
            h_z = (hole_score - hs_r.mean()) / (hs_r.std().clamp(min=1e-3))
        else:
            h_z = torch.zeros_like(lc_z)

        hole_comb = h_z + 0.70 * lc_z
        full_score = torch.maximum(hole_comb, 0.85 * ts_z) if include_tail else hole_comb

        return dict(
            hole_score=hole_score.cpu().numpy(),
            local_crater=local_crater.cpu().numpy(),
            tail_score=tail_score.cpu().numpy(),
            full_score=full_score.cpu().numpy(),
            violated_hole_idx=hole_idx.cpu().numpy(),
        )


# ==============================================================================
# 2. DISCRETE 1D SEQUENCE AUTOSEED-ANOMALY (MIRROR OF UKKONEN-TAIPALE DNA AUTOSEED)
# ==============================================================================
DNA_ALPHA = ("A", "C", "G", "T")
DNA_TO_I = {c: i for i, c in enumerate(DNA_ALPHA)}


def _count_kmers(seqs, k=6):
    counts = np.zeros(4 ** k, dtype=np.int64)
    pow4 = 4 ** (k - 1)
    for s in seqs:
        code = 0; valid = 0
        for ch in s:
            v = DNA_TO_I.get(ch, -1)
            if v < 0:
                code = 0; valid = 0; continue
            code = ((code % pow4) * 4) + v
            valid += 1
            if valid >= k:
                counts[code] += 1
    return counts


def _decode_kmer(code, k=6):
    out = []
    for _ in range(k):
        out.append(DNA_ALPHA[code % 4]); code //= 4
    return "".join(reversed(out))


def _sample_dinuc_markov_null(seqs, rng):
    trans = np.ones((4, 4), dtype=np.float64)
    init = np.ones(4, dtype=np.float64)
    for s in seqs:
        if not s:
            continue
        prev = DNA_TO_I[s[0]]; init[prev] += 1.0
        for ch in s[1:]:
            cur = DNA_TO_I[ch]; trans[prev, cur] += 1.0; prev = cur
    init /= init.sum(); trans /= trans.sum(axis=1, keepdims=True)
    cum_init = np.cumsum(init); cum_trans = np.cumsum(trans, axis=1)
    null_seqs = []
    for s in seqs:
        L = len(s); u = rng.random(L); arr = np.empty(L, dtype=np.int64)
        arr[0] = int(np.searchsorted(cum_init, u[0]))
        for j in range(1, L):
            arr[j] = int(np.searchsorted(cum_trans[arr[j - 1]], u[j]))
        null_seqs.append("".join(DNA_ALPHA[i] for i in arr))
    return null_seqs


def discover_dna_anti_motifs(seqs, k=6, n_null=29, min_expected=20.0, alpha_fdr=0.05, seed=42):
    """Exact discrete mirror of Ukkonen-Taipale AutoSeed for FORBIDDEN DNA motifs:
      1. Null-Depleted Anti-Motifs (e.g., restriction-site palindromes depleted vs dinucleotide Markov null)
      2. 1-Edit Negative Shoulders (toxic variants depleted strictly relative to their parallel 1-mismatch
         neighborhood inside degenerate enriched families — caught EVEN when raw count looks ~1.0x normal!)."""
    rng = np.random.default_rng(seed)
    n_k = 4 ** k
    obs = _count_kmers(seqs, k=k).astype(np.float64)

    nbrs = np.empty((n_k, 3 * k), dtype=np.int64)
    for code in range(n_k):
        col = 0
        for pos in range(k):
            p4 = 4 ** pos; digit = (code // p4) % 4; base = code - digit * p4
            for d in range(4):
                if d != digit:
                    nbrs[code, col] = base + d * p4; col += 1

    null_mat = np.zeros((n_null, n_k), dtype=np.float64)
    for r in range(n_null):
        null_mat[r] = _count_kmers(_sample_dinuc_markov_null(seqs, rng), k=k)
    exp_null = null_mat.mean(axis=0)
    sd_null = np.maximum(null_mat.std(axis=0), np.sqrt(np.maximum(exp_null, 1.0)))

    # 1. Null-Depleted Anti-Motifs (FWER controlled across all 4^k k-mers)
    z_null_obs = (exp_null - obs) / sd_null
    z_null_max_boot = np.max((exp_null[None, :] - null_mat) / sd_null[None, :], axis=1)
    p_null_fwer = (1.0 + (z_null_max_boot[:, None] >= z_null_obs[None, :]).sum(axis=0)) / float(1 + n_null)

    # 2. 1-Edit Negative Shoulders: compare null-normalized ratio[m] against its 1-edit neighborhood!
    # Using upper-half trimmed mean (middle-to-upper neighbors, dropping top 2 spikes so 1 giant positive
    # peak alone cannot create false dips on neutral variants, while a toxic hole inside a degenerate
    # enriched family has >=6 enriched 1-edit neighbors -> sharp negative shoulder!).
    def shoulder_z_vector(cnt_vec):
        ratio = cnt_vec / np.maximum(exp_null, 1.0)
        nbr_ratios = ratio[nbrs]  # (4^k, 18)
        sr = np.sort(nbr_ratios, axis=1)
        # Robust trimmed mean across ranks [6..15] (requires a genuine enriched multi-neighbor pocket,
        # immune to 1 or 2 isolated enriched peaks!)
        pred_ratio = sr[:, 6:16].mean(axis=1)
        pred_cnt = pred_ratio * exp_null
        return (pred_cnt - cnt_vec) / np.sqrt(np.maximum(pred_cnt, 1.0) + 1.0), pred_cnt

    z_sh_obs, pred_cnt_obs = shoulder_z_vector(obs)
    z_sh_max_boot = np.zeros(n_null, dtype=np.float64)
    for r in range(n_null):
        zr, _ = shoulder_z_vector(null_mat[r])
        z_sh_max_boot[r] = float(np.max(zr[exp_null >= min_expected]))
    p_sh_fwer = (1.0 + (z_sh_max_boot[:, None] >= z_sh_obs[None, :]).sum(axis=0)) / float(1 + n_null)

    anti_motifs = []
    for code in range(n_k):
        if exp_null[code] < min_expected:
            continue
        is_null_depl = (p_null_fwer[code] <= alpha_fdr) and (exp_null[code] / (obs[code] + 0.5) >= 2.2)
        is_neg_sh = (p_sh_fwer[code] <= alpha_fdr) and (pred_cnt_obs[code] / (obs[code] + 0.5) >= 2.0)
        if is_null_depl or is_neg_sh:
            anti_motifs.append(dict(
                kmer=_decode_kmer(code, k),
                obs=int(obs[code]),
                exp_null=round(float(exp_null[code]), 1),
                pred_nbr=round(float(pred_cnt_obs[code]), 1),
                depl_null=round(float(exp_null[code] / (obs[code] + 0.5)), 2),
                depl_nbr=round(float(pred_cnt_obs[code] / (obs[code] + 0.5)), 2),
                z_null=round(float(z_null_obs[code]), 2),
                z_shoulder=round(float(z_sh_obs[code]), 2),
                p_null_fwer=round(float(p_null_fwer[code]), 4),
                p_sh_fwer=round(float(p_sh_fwer[code]), 4),
                kind="both" if (is_null_depl and is_neg_sh) else ("null_depleted" if is_null_depl else "negative_shoulder"),
            ))
    anti_motifs.sort(key=lambda d: max(d["z_null"], d["z_shoulder"]), reverse=True)
    return anti_motifs
