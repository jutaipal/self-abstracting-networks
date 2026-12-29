"""Complex Non-Additive Epistatic PWM500 Benchmark (Real JASPAR 2024 CORE Vertebrate PWMs).

Builds a genuinely NON-ADDITIVE, HIGH-DIMENSIONAL, MIXED-PHASE cis-regulatory benchmark
using **628 real distinct JASPAR 2024 CORE vertebrate PWMs** (widths 6-16 bp) planted in
128-bp DNA (GC 35-65%, 8 non-overlapping 16-bp bins, exact duplicate & reverse-complement-free
splits), testing BOTH:
  - **Track A1 (Raw 128-bp DNA, Zero Motif Priors -> `proposer_router.py`):**
      End-to-end discovery from raw one-hot DNA comparing `Additive_Oracle_Ceiling`,
      `Blackbox_CNN` (strand-tied Conv + Regional Multi-Head Attention), `Legacy_Router`,
      `Kraft_CrystalOnly` (`minloop_san` + `fqw_jth` + `hierarchical_fqw` Level-2 spacing syntax),
      `Kraft_FluidConv` (zero BB copy), `Kraft_FluidAuto`, online `ITSADeploymentWrapper`
      (OOD regime shift vs stationary IID null), and Label-Permuted Pure Null.
  - **Track A2 (Exact 628-PWM Scanned Epistatic `PWM500` Arm — same sequences!):**
      Scans all 628 real JASPAR PWMs across every 128-bp sequence and tests Problem-1 Anytime
      Telescoping Kraft Guard + Problem-2 Fluid-vs-Crystal MDL Switch over sparse main +
      pairwise epistatic interactions + 486-PWM polygenic tail, with explicit `Additive_628_Ridge`
      ceiling, decoy false-discovery audit, and Label-Permuted Pure Null!

Grammar (500 active real JASPAR 2024 PWMs + 128 inactive real JASPAR decoys):
  - 4 Strong Main-Effect TFs (high-IC real JASPAR vertebrate PWMs, IC >= 14.5 bits)
  - E1: 3 Spacing-Gated Cooperative AND-Dimers (|bin_A - bin_B| <= 2 -> +26, -24, +22;
        monomers planted equally in non-synergistic configurations so additive models fail!)
  - E2: 1 Proximal Steric-Repression Switch (activator +18 silenced if repressor within <= 2 bins)
  - E3: 1 Rare High-Leverage Catastrophic 2-TF Switch (~3.5% frequency, +30)
  - Polygenic Tail: 486 weak real JASPAR 2024 PWMs + 96 weak signed tail pairs (exact PWM500 tail!)
  - Decoys: 128 inactive real JASPAR 2024 PWMs (zero causal effect).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adversarial_self_abstractor.proposer_router import (
    ITSADeploymentWrapper,
    kraft_selection_bits,
    run_mixed_self_abstraction,
)

JASPAR_PATH = Path("/tmp/jaspar2024_core_vert.jaspar")
OUT_DIR = REPO_ROOT / "runs" / "complex_pwm500_music"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Real JASPAR 2024 PFM Loader & Mixed-Phase Epistatic PWM500 World
# ---------------------------------------------------------------------------
def load_jaspar_pfms(path: Path, min_w: int = 6, max_w: int = 16) -> List[Tuple[str, np.ndarray]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JASPAR 2024 file at {path}")
    pool: List[Tuple[str, np.ndarray]] = []
    name = None
    rows: Dict[str, List[float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None and len(rows) == 4:
                    mat = np.array([rows[b] for b in "ACGT"], dtype=np.float32)
                    if min_w <= mat.shape[1] <= max_w:
                        pool.append((name, mat))
                parts = line[1:].split()
                name = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else parts[0]
                rows = {}
            else:
                base = line[0].upper()
                if base in "ACGT" and "[" in line and "]" in line:
                    vals = [float(x) for x in line.split("[", 1)[1].split("]", 1)[0].split()]
                    rows[base] = vals
    if name is not None and len(rows) == 4:
        mat = np.array([rows[b] for b in "ACGT"], dtype=np.float32)
        if min_w <= mat.shape[1] <= max_w:
            pool.append((name, mat))
    return pool


def pfm_ic_bits(mat: np.ndarray) -> float:
    p = (mat + 0.01) / (mat.sum(axis=0, keepdims=True) + 0.04)
    return float(np.sum(2.0 + np.sum(p * np.log2(np.clip(p, 1e-9, 1.0)), axis=0)))


class EpistaticPWM500World:
    """Real-JASPAR2024 628-PWM mixed-phase non-additive DNA cis-regulatory generator."""

    def __init__(self, pool: List[Tuple[str, np.ndarray]], seed: int = 2026, L: int = 128, W: int = 16, sigma: float = 0.8):
        self.seed = int(seed)
        self.L = int(L)
        self.W = int(W)
        self.n_bins = self.L // self.W  # 8 non-overlapping 16-bp bins
        self.M = 628
        self.sigma = float(sigma)
        g = np.random.default_rng(seed)

        # Select 14 crisp high-IC real JASPAR vertebrate PWMs (IC >= 14.5 bits, width 10-15 bp)
        # for the core strong + epistatic syntax, and 614 real JASPAR PWMs for the 486-PWM polygenic
        # tail + 128 inactive decoys (628 distinct real JASPAR 2024 PWMs total!).
        hi_idx = [i for i, (_n, m) in enumerate(pool) if 10 <= m.shape[1] <= 15 and pfm_ic_bits(m) >= 14.5]
        core_sel = g.choice(hi_idx, size=14, replace=False)
        core_set = set(int(i) for i in core_sel)
        rem_idx = [i for i in range(len(pool)) if i not in core_set]
        rest_sel = g.choice(rem_idx, size=self.M - 14, replace=False)
        sel = np.concatenate([core_sel, rest_sel])

        self.names = [pool[i][0] for i in sel]
        self.mats = [pool[i][1] for i in sel]

        self.p = np.full((self.M, 4, self.W), 0.25, dtype=np.float32)
        self.valid = np.zeros((self.M, self.W), dtype=bool)
        for i, mat in enumerate(self.mats):
            wi = mat.shape[1]
            j0 = (self.W - wi) // 2
            self.p[i, :, j0 : j0 + wi] = (mat + 0.01) / (mat.sum(axis=0, keepdims=True) + 0.04)
            self.valid[i, j0 : j0 + wi] = True
        self.cdf = self.p.cumsum(axis=1)[:, :3, :]
        # Log-odds filters (M, 4, W) for exact PWM scanning in Track A2
        self.log_odds = np.log2(np.clip(self.p, 1e-4, 1.0) / 0.25).astype(np.float32)

        # Roles across 628 PWMs:
        #   0..3   : 4 Strong main-effect TFs
        #   4..9   : 3 E1 spacing-gated cooperative AND-dimers (4,5), (6,7), (8,9)
        #   10..11 : 1 E2 proximal steric-repression pair (10=activator, 11=repressor)
        #   12..13 : 1 E3 rare catastrophic 2-TF switch (~3.5% active)
        #   14..499: 486 Weak polygenic tail PWMs (+ 96 weak signed pairs -> 500 active PWMs!)
        #   500..627: 128 Inactive decoys
        self.strong_ids = np.arange(0, 4)
        self.strong_w = np.array([12.0, -11.0, 9.5, -8.5], dtype=np.float32)

        self.e1_pairs = [(4, 5, 26.0), (6, 7, -24.0), (8, 9, 22.0)]
        self.e2_pairs = [(10, 11, 18.0)]
        self.e3_rare_pairs = [(12, 13, 30.0)]

        self.tail_ids = np.arange(14, 500)  # 486 weak polygenic tail PWMs
        self.tail_w = (
            g.choice([-1.0, 1.0], size=len(self.tail_ids))
            * np.geomspace(4.5, 1.1, len(self.tail_ids))
        ).astype(np.float32)
        self.tail_pairs = g.choice(self.tail_ids, size=(96, 2), replace=False)
        self.tail_pair_w = g.choice([-3.5, 3.5], size=96).astype(np.float32)
        self.decoy_ids = np.arange(500, 628)

        bg_pool = np.concatenate([self.tail_ids, self.decoy_ids])
        bg_rates = np.concatenate([
            np.geomspace(2.2, 0.45, len(self.tail_ids)),
            np.full(len(self.decoy_ids), 0.85),
        ])
        self.bg_pool = bg_pool
        self.bg_probs = bg_rates / bg_rates.sum()

        self.true_add_w = np.zeros(self.M, dtype=np.float32)
        self.true_add_w[self.strong_ids] = self.strong_w
        for a, _r, w in self.e2_pairs:
            self.true_add_w[a] = w
        self.true_add_w[self.tail_ids] = self.tail_w

    def _fill_sites(self, x: np.ndarray, rows: np.ndarray, bins: np.ndarray, ids: np.ndarray, g: np.random.Generator):
        if len(rows) == 0:
            return
        rev = g.integers(2, size=len(ids), dtype=np.int8).astype(bool)
        widths = self.valid[ids].sum(axis=1)
        offset = g.integers(0, self.W - widths + 1)
        pos = np.arange(self.W)[None, :]
        rel = pos - offset[:, None]
        keep = (rel >= 0) & (rel < widths[:, None])
        col = np.where(rev[:, None], widths[:, None] - 1 - rel, rel) + (self.W - widths[:, None]) // 2
        cdf = self.cdf[ids[:, None], :, np.clip(col, 0, self.W - 1)]
        b = (g.random((*col.shape, 1)) > cdf).sum(axis=2).astype(np.uint8)
        b = np.where(rev[:, None], 3 - b, b)
        flat = x.reshape(-1, self.W)
        flat[rows * self.n_bins + bins] = np.where(keep, b, flat[rows * self.n_bins + bins])

    def _eval_grammar(self, bin_ids: np.ndarray, ood_shift: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        N = bin_ids.shape[0]
        counts = np.zeros((N, self.M), dtype=np.float32)
        rv, bv = np.where(bin_ids >= 0)
        np.add.at(counts, (rv, bin_ids[rv, bv]), 1.0)

        y_add = counts @ self.true_add_w

        # E1: Spacing-gated cooperative AND-dimers (|bin_A - bin_B| <= 2)
        y_e1 = np.zeros(N, dtype=np.float32)
        e1_active = np.zeros(N, dtype=bool)
        for a, b, w in self.e1_pairs:
            ma, mb = (bin_ids == a), (bin_ids == b)
            prox = np.zeros(N, dtype=bool)
            for d in (-2, -1, 1, 2):
                prox |= np.any(ma[:, :-d] & mb[:, d:], axis=1) if d > 0 else np.any(ma[:, -d:] & mb[:, :d], axis=1)
            y_e1 += (w * (1.20 if ood_shift else 1.0)) * prox.astype(np.float32)
            e1_active |= prox

        # E2: Proximal steric repression (activator silenced within <= 2 bins)
        y_e2_rep = np.zeros(N, dtype=np.float32)
        e2_repressed = np.zeros(N, dtype=bool)
        for act, rep, w in self.e2_pairs:
            ma, mr = (bin_ids == act), (bin_ids == rep)
            prox = np.zeros(N, dtype=bool)
            for d in (-2, -1, 1, 2):
                prox |= np.any(ma[:, :-d] & mr[:, d:], axis=1) if d > 0 else np.any(ma[:, -d:] & mr[:, :d], axis=1)
            y_e2_rep -= w * prox.astype(np.float32)
            e2_repressed |= prox

        # E3: Rare high-leverage catastrophic dimer switch (anywhere in enhancer)
        y_e3 = np.zeros(N, dtype=np.float32)
        e3_active = np.zeros(N, dtype=bool)
        for a, b, w in self.e3_rare_pairs:
            both = (counts[:, a] > 0) & (counts[:, b] > 0)
            y_e3 += (w * (1.30 if ood_shift else 1.0)) * both.astype(np.float32)
            e3_active |= both

        pi, pj = self.tail_pairs.T
        y_tp = ((counts[:, pi] > 0) & (counts[:, pj] > 0)).astype(np.float32) @ self.tail_pair_w

        y_clean = y_add + y_e1 + y_e2_rep + y_e3 + y_tp
        if ood_shift:
            y_clean = 1.32 * y_clean + 6.50

        return y_clean, {
            "counts": counts,
            "y_add": y_add,
            "y_epistatic": y_e1 + y_e2_rep + y_e3 + y_tp,
            "e1_active": e1_active,
            "e2_repressed": e2_repressed,
            "e3_rare_active": e3_active,
            "any_epistatic": e1_active | e2_repressed | e3_active,
        }

    def sample_dataset(self, n: int, stream_seed: int, ood_shift: bool = False) -> Dict[str, Any]:
        g = np.random.default_rng(stream_seed)
        gc = g.uniform(0.35, 0.65, size=(n, 1))
        u = g.random((n, self.L))
        x = ((u > (1.0 - gc) / 2.0).astype(np.uint8) + (u > 0.5).astype(np.uint8) + (u > (1.0 + gc) / 2.0).astype(np.uint8))
        bin_ids = np.full((n, self.n_bins), -1, dtype=np.int32)

        # 1. Background polygenic tail + decoys (~3.2 bins/seq)
        used_bg = g.random((n, self.n_bins)) < 0.40
        r_bg, c_bg = np.where(used_bg)
        bin_ids[r_bg, c_bg] = g.choice(self.bg_pool, size=len(r_bg), p=self.bg_probs)

        # 2. Strong main-effect TFs (~18% each)
        for sid in self.strong_ids:
            rows = np.where(g.random(n) < 0.18)[0]
            bin_ids[rows, g.integers(0, self.n_bins, size=len(rows))] = int(sid)

        # 3. E1 spacing-gated AND-dimers: balanced design so monomers alone CANNOT predict synergy!
        #    12% proximal A+B (ACTIVE), 12% distal A+B (|d|>=4, INACTIVE), 16% A-only, 16% B-only!
        for a, b, _w in self.e1_pairs:
            u_e = g.random(n)
            # Proximal A+B (active)
            for ri in np.where(u_e < 0.12)[0]:
                c0 = int(g.integers(0, self.n_bins))
                cc = [c for c in (c0 - 2, c0 - 1, c0 + 1, c0 + 2) if 0 <= c < self.n_bins]
                bin_ids[ri, c0] = a
                bin_ids[ri, int(g.choice(cc))] = b
            # Distal A+B (inactive -> breaks additive count-sum!)
            for ri in np.where((u_e >= 0.12) & (u_e < 0.24))[0]:
                c0 = int(g.choice([0, 1, 6, 7]))
                cc = [c for c in range(self.n_bins) if abs(c - c0) >= 4]
                bin_ids[ri, c0] = a
                bin_ids[ri, int(g.choice(cc))] = b
            # A-only (inactive)
            r_ao = np.where((u_e >= 0.24) & (u_e < 0.40))[0]
            bin_ids[r_ao, g.integers(0, self.n_bins, size=len(r_ao))] = a
            # B-only (inactive)
            r_bo = np.where((u_e >= 0.40) & (u_e < 0.56))[0]
            bin_ids[r_bo, g.integers(0, self.n_bins, size=len(r_bo))] = b

        # 4. E2 steric repression: 14% act-only, 12% act+prox_rep (SILENCED!), 12% act+dist_rep (ACTIVE!), 12% rep-only
        for act, rep, _w in self.e2_pairs:
            u_r = g.random(n)
            r1 = np.where(u_r < 0.14)[0]
            bin_ids[r1, g.integers(0, self.n_bins, size=len(r1))] = act
            for ri in np.where((u_r >= 0.14) & (u_r < 0.26))[0]:
                c0 = int(g.integers(0, self.n_bins))
                cc = [c for c in (c0 - 2, c0 - 1, c0 + 1, c0 + 2) if 0 <= c < self.n_bins]
                bin_ids[ri, c0] = act
                bin_ids[ri, int(g.choice(cc))] = rep
            for ri in np.where((u_r >= 0.26) & (u_r < 0.38))[0]:
                c0 = int(g.choice([0, 1, 6, 7]))
                cc = [c for c in range(self.n_bins) if abs(c - c0) >= 4]
                bin_ids[ri, c0] = act
                bin_ids[ri, int(g.choice(cc))] = rep
            r4 = np.where((u_r >= 0.38) & (u_r < 0.50))[0]
            bin_ids[r4, g.integers(0, self.n_bins, size=len(r4))] = rep

        # 5. E3 rare catastrophic switch (~3.5% active, 8% singletons each)
        for a, b, _w in self.e3_rare_pairs:
            u_3 = g.random(n)
            for ri in np.where(u_3 < 0.035)[0]:
                c1, c2 = g.choice(self.n_bins, size=2, replace=False)
                bin_ids[ri, int(c1)] = a
                bin_ids[ri, int(c2)] = b
            r3a = np.where((u_3 >= 0.035) & (u_3 < 0.115))[0]
            bin_ids[r3a, g.integers(0, self.n_bins, size=len(r3a))] = a
            r3b = np.where((u_3 >= 0.115) & (u_3 < 0.195))[0]
            bin_ids[r3b, g.integers(0, self.n_bins, size=len(r3b))] = b

        rf, cf = np.where(bin_ids >= 0)
        self._fill_sites(x, rf, cf, bin_ids[rf, cf], g)
        y_clean, strata = self._eval_grammar(bin_ids, ood_shift=ood_shift)
        y_noisy = y_clean + g.normal(0.0, self.sigma, size=n).astype(np.float32)
        return {"x_int": x, "bin_ids": bin_ids, "y_clean": y_clean, "y": y_noisy, "strata": strata}

    def sample_interventional_probes(self, n_per_group: int = 300, stream_seed: int = 505) -> Dict[str, Any]:
        g = np.random.default_rng(stream_seed)
        base = self.sample_dataset(n_per_group * 4, stream_seed=stream_seed + 1)
        x_bef, x_aft = base["x_int"].copy(), base["x_int"].copy()
        b_bef, b_aft = base["bin_ids"].copy(), base["bin_ids"].copy()
        groups = []
        idx = 0

        for _ in range(n_per_group):
            slot = int(g.integers(0, self.n_bins))
            mid = int(g.choice(self.strong_ids))
            b_aft[idx, slot] = mid
            self._fill_sites(x_aft, np.array([idx]), np.array([slot]), np.array([mid]), g)
            groups.append("strong")
            idx += 1

        for _ in range(n_per_group):
            a, b, _w = self.e1_pairs[int(g.integers(0, len(self.e1_pairs)))]
            c_a = int(g.integers(1, self.n_bins - 1))
            for cc in range(max(0, c_a - 2), min(self.n_bins, c_a + 3)):
                if b_bef[idx, cc] == b:
                    b_bef[idx, cc] = -1
                    b_aft[idx, cc] = -1
            b_bef[idx, c_a] = a
            b_aft[idx, c_a] = a
            self._fill_sites(x_bef, np.array([idx]), np.array([c_a]), np.array([a]), g)
            self._fill_sites(x_aft, np.array([idx]), np.array([c_a]), np.array([a]), g)
            b_aft[idx, c_a + 1] = b
            self._fill_sites(x_aft, np.array([idx]), np.array([c_a + 1]), np.array([b]), g)
            groups.append("epistatic_dimer")
            idx += 1

        for _ in range(n_per_group):
            slot = int(g.integers(0, self.n_bins))
            mid = int(g.choice(self.tail_ids))
            b_aft[idx, slot] = mid
            self._fill_sites(x_aft, np.array([idx]), np.array([slot]), np.array([mid]), g)
            groups.append("weak_tail")
            idx += 1

        for _ in range(n_per_group):
            emp = np.where(b_bef[idx] < 0)[0]
            slot = int(g.choice(emp)) if len(emp) > 0 else int(g.integers(0, self.n_bins))
            if b_bef[idx, slot] >= 0:
                b_bef[idx, slot] = -1
            mid = int(g.choice(self.decoy_ids))
            b_aft[idx, slot] = mid
            self._fill_sites(x_aft, np.array([idx]), np.array([slot]), np.array([mid]), g)
            groups.append("decoy")
            idx += 1

        yb, _ = self._eval_grammar(b_bef)
        ya, _ = self._eval_grammar(b_aft)
        return {"x_before": x_bef, "x_after": x_aft, "delta_true": ya - yb, "groups": np.array(groups)}

    def scan_all_628_pwms(self, X_oh: torch.Tensor, batch_size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        """Exact two-strand real-JASPAR 628-PWM log-odds scan on GPU:
        Returns:
          - global_occ: (N, 628) sigmoid-calibrated best-site occupancy across sequence
          - bin_occ   : (N, 628, 8) per-16bp-bin occupancy (for proximal spacing interaction discovery!)
        """
        dev = X_oh.device
        f_fwd = torch.from_numpy(self.log_odds).to(dev)  # (M, 4, W)
        f_rev = f_fwd.flip(dims=(1, 2))
        f_both = torch.cat([f_fwd, f_rev], dim=0)  # (2M, 4, W)
        # Per-motif max possible score threshold (0.68 * max_score, exact PWM500 scan calibration!)
        max_sc = f_fwd.amax(dim=1).sum(dim=1)  # (M,)
        thr = 0.68 * max_sc

        glob_parts = []
        bin_parts = []
        with torch.no_grad():
            for i in range(0, X_oh.shape[0], batch_size):
                xb = X_oh[i : i + batch_size]
                s = F.conv1d(xb, f_both, padding=self.W // 2)[:, :, : self.L]
                s = s.unflatten(1, (2, self.M)).amax(dim=1)  # (B, M, L)
                # Per-bin max score across 8 bins of 16 bp
                sb = s.reshape(xb.shape[0], self.M, self.n_bins, self.W).amax(dim=-1)  # (B, M, 8)
                ob = torch.sigmoid(1.5 * (sb - thr[None, :, None]))
                og = ob.amax(dim=-1)  # (B, M)
                glob_parts.append(og.cpu().numpy())
                bin_parts.append(ob.cpu().numpy())
        return np.concatenate(glob_parts, axis=0), np.concatenate(bin_parts, axis=0)


def check_unique_rc_free(*xs: np.ndarray) -> None:
    seen = set()
    for x in xs:
        keys = {min(r.tobytes(), (3 - r[::-1]).tobytes()) for r in x}
        if len(keys) != len(x) or not keys.isdisjoint(seen):
            raise ValueError("Duplicate or RC sequence found across splits!")
        seen.update(keys)


def onehot_dna(x_int: np.ndarray, device: torch.device) -> torch.Tensor:
    N, L = x_int.shape
    oh = np.zeros((N, 4, L), dtype=np.float32)
    oh[np.arange(N)[:, None], x_int, np.arange(L)[None, :]] = 1.0
    return torch.from_numpy(oh).to(device)


# ---------------------------------------------------------------------------
# 2. Batched Clean PWM500 Conv + Regional Attention Black-Box (GPU)
# ---------------------------------------------------------------------------
class CleanPWM500AttnNet(nn.Module):
    def __init__(self, nf: int = 80, kw: int = 13):
        super().__init__()
        self.c1 = nn.Conv1d(4, nf, kw, padding=kw // 2)
        self.b1 = nn.BatchNorm1d(nf)
        self.drop = nn.Dropout(0.20)
        self.lin_glob = nn.Linear(nf, 1)
        self.attn = nn.MultiheadAttention(nf, 4, dropout=0.15, batch_first=True)
        self.ln = nn.LayerNorm(nf)
        self.head = nn.Sequential(nn.Linear(2 * nf, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 1))

    def _enc_one(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.b1(self.c1(x)))  # (B, nf, L)
        g_max = h.amax(dim=-1)  # (B, nf)
        tok = F.adaptive_max_pool1d(h, 8).transpose(1, 2)  # (B, 8, nf)
        a, _ = self.attn(tok, tok, tok, need_weights=False)
        tok = self.ln(tok + self.drop(a))
        return g_max, torch.cat([tok.amax(dim=1), tok.mean(dim=1)], dim=-1)

    def _fwd_batch(self, x: torch.Tensor) -> torch.Tensor:
        g1, f1 = self._enc_one(x)
        g2, f2 = self._enc_one(torch.flip(x, dims=(1, 2)))
        return self.lin_glob(0.5 * (g1 + g2)).squeeze(-1) + self.head(0.5 * (f1 + f2)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] > 512:
            return torch.cat([self._fwd_batch(x[i : i + 512]) for i in range(0, x.shape[0], 512)], dim=0)
        return self._fwd_batch(x)


def train_blackbox_cnn(
    X_tr: torch.Tensor, y_tr: torch.Tensor,
    X_va: torch.Tensor, y_va: torch.Tensor,
    epochs: int = 38, batch_size: int = 128, seed: int = 42,
) -> Tuple[CleanPWM500AttnNet, float]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = CleanPWM500AttnNet(nf=80, kw=13).to(X_tr.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_mse = float("inf")
    best_state = None
    N = X_tr.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N, device=X_tr.device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vmse = float(F.mse_loss(model(X_va), y_va).item())
        if vmse < best_mse:
            best_mse = vmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, round(time.perf_counter() - t0, 2)


# ---------------------------------------------------------------------------
# 3. Track A2: Exact 628-PWM Scanned Epistatic Kraft + Fluid Switch Router!
# ---------------------------------------------------------------------------
def _proximal_pair_feat(bin_occ: np.ndarray, a: int, b: int) -> np.ndarray:
    """Proximal co-occupancy (|bin_a - bin_b| <= 2) between real JASPAR motifs a and b."""
    oa = bin_occ[:, a, :]  # (N, 8)
    ob = bin_occ[:, b, :]
    best = np.zeros(bin_occ.shape[0], dtype=np.float32)
    for d in (-2, -1, 1, 2):
        prod = (oa[:, :-d] * ob[:, d:]).max(axis=1) if d > 0 else (oa[:, -d:] * ob[:, :d]).max(axis=1)
        best = np.maximum(best, prod)
    return best


def run_628pwm_kraft_fluid_track(
    glob_tr: np.ndarray, bin_tr: np.ndarray, y_tr: np.ndarray,
    glob_va: np.ndarray, bin_va: np.ndarray, y_va: np.ndarray,
    glob_te: np.ndarray, bin_te: np.ndarray, y_te: np.ndarray,
    strata_te: Dict[str, np.ndarray],
    decoy_ids: np.ndarray,
    *,
    gate_mode: str = "kraft",  # "legacy_fixed" | "kraft"
    enable_fluid_switch: bool = False,
    max_rounds: int = 18,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Tests Problem 1 (Telescoping Kraft Guard) + Problem 2 (Fluid-vs-Crystal MDL Switch)
    directly in the exact 628 real-JASPAR PWM scan + pairwise spacing-epistasis space!

    Round loop:
      - Proposes the highest-residual-correlation main effect (from all 628 real JASPAR PWMs),
        global 2-TF co-occurrence pair (from top-40 active/screened PWMs -> 780 pairs), AND
        proximal spacing-gated dimer (|bin_a - bin_b| <= 2 -> 780 pairs) -> M_t = 628 + 1560!
      - Applies exact OLS/ridge update on TRAIN and validates TOTAL-BIT Gaussian LLR gain on VAL
        against either `legacy_fixed` (0.01 b/s heuristic) or `kraft` (exact Telescoping Kraft
        surcharge `log2(2*M_t / (alpha * w_t))` + param penalty)!
      - If `enable_fluid_switch=True`: tests Problem-2 exact MDL switch for an L2-shrunk Fluid
        Ridge adapter over all 628 PWM scans to absorb the 486-PWM weak polygenic tail!
    """
    t0 = time.perf_counter()
    N_tr, M = glob_tr.shape
    N_va = len(y_va)
    decoy_set = set(int(i) for i in decoy_ids)

    # Pre-screen top-40 candidate PWMs for pairwise interaction search (using train marginal + variance-split screening, ZERO test leakage!)
    # To catch pure XOR/AND dimers whose monomers have tiny marginal correlation, rank by BOTH |corr(x,y)| AND |corr(x, (y-mean)^2)|!
    yc = y_tr - y_tr.mean()
    y2c = (yc ** 2) - np.mean(yc ** 2)
    gc_tr = glob_tr - glob_tr.mean(axis=0, keepdims=True)
    g_sd = np.maximum(gc_tr.std(axis=0), 1e-6)
    c_lin = np.abs((gc_tr.T @ yc) / (N_tr * g_sd * max(yc.std(), 1e-6)))
    c_var = np.abs((gc_tr.T @ y2c) / (N_tr * g_sd * max(y2c.std(), 1e-6)))
    top_pair_pool = sorted(set(np.argsort(c_lin)[-28:].tolist()) | set(np.argsort(c_var)[-28:].tolist()))

    # Build active feature matrices (intercept first)
    F_tr = [np.ones(N_tr, dtype=np.float64)]
    F_va = [np.ones(N_va, dtype=np.float64)]
    F_te = [np.ones(len(y_te), dtype=np.float64)]
    accepted_meta: List[Dict[str, Any]] = []
    used_keys = set()

    def _fit_eval(ftr_list, fva_list):
        A_tr = np.column_stack(ftr_list)
        A_va = np.column_stack(fva_list)
        reg = 1e-3 * np.eye(A_tr.shape[1])
        reg[0, 0] = 0.0
        w = np.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ y_tr)
        p_tr = A_tr @ w
        p_va = A_va @ w
        rss_va = float(np.sum((y_va - p_va) ** 2))
        return w, p_tr, p_va, rss_va

    w_cur, ptr_cur, pva_cur, rss_cur = _fit_eval(F_tr, F_va)

    for r_idx in range(1, max_rounds + 1):
        res_tr = y_tr - ptr_cur
        res_c = res_tr - res_tr.mean()
        r_sd = max(float(res_c.std()), 1e-6)

        # 1. Screen all 628 main effects
        scores_m = np.abs((gc_tr.T @ res_c) / (N_tr * g_sd * r_sd))
        best_m_idx = -1
        best_m_sc = -1.0
        for j in np.argsort(scores_m)[::-1]:
            if ("main", int(j)) not in used_keys:
                best_m_idx = int(j)
                best_m_sc = float(scores_m[j])
                break

        # 2. Screen pairwise global AND proximal spacing interactions over top_pair_pool!
        best_p_key = None
        best_p_sc = -1.0
        best_p_tr = None
        n_pairs_checked = 0
        for idx_i, a in enumerate(top_pair_pool):
            ga = glob_tr[:, a]
            for b in top_pair_pool[idx_i + 1 :]:
                n_pairs_checked += 2
                # Global co-occurrence
                if ("gpair", a, b) not in used_keys:
                    fg = ga * glob_tr[:, b]
                    fgc = fg - fg.mean()
                    sdg = float(fgc.std())
                    if sdg > 1e-5:
                        sc = abs(float(np.dot(fgc, res_c)) / (N_tr * sdg * r_sd))
                        if sc > best_p_sc:
                            best_p_sc = sc
                            best_p_key = ("gpair", a, b)
                            best_p_tr = fg
                # Proximal spacing dimer (|bin_a - bin_b| <= 2)
                if ("ppair", a, b) not in used_keys:
                    fp = _proximal_pair_feat(bin_tr, a, b)
                    fpc = fp - fp.mean()
                    sdp = float(fpc.std())
                    if sdp > 1e-5:
                        sc = abs(float(np.dot(fpc, res_c)) / (N_tr * sdp * r_sd))
                        if sc > best_p_sc:
                            best_p_sc = sc
                            best_p_key = ("ppair", a, b)
                            best_p_tr = fp

        # Evaluate top main and top pair on VAL, pick strictly better
        cands = []
        if best_m_idx >= 0:
            cands.append((("main", best_m_idx), glob_tr[:, best_m_idx], glob_va[:, best_m_idx], glob_te[:, best_m_idx]))
        if best_p_key is not None:
            kind_p, pa, pb = best_p_key
            if kind_p == "gpair":
                fva_p = glob_va[:, pa] * glob_va[:, pb]
                fte_p = glob_te[:, pa] * glob_te[:, pb]
            else:
                fva_p = _proximal_pair_feat(bin_va, pa, pb)
                fte_p = _proximal_pair_feat(bin_te, pa, pb)
            cands.append((best_p_key, best_p_tr, fva_p, fte_p))

        best_trial = None
        for key, ftr_c, fva_c, fte_c in cands:
            wt, pt, pv, rsst = _fit_eval(F_tr + [ftr_c], F_va + [fva_c])
            gain_bits = 0.5 * float(N_va) * math.log2(max(rss_cur, 1e-12) / max(rsst, 1e-12))
            if best_trial is None or gain_bits > best_trial[0]:
                best_trial = (gain_bits, key, ftr_c, fva_c, fte_c, wt, pt, pv, rsst)

        if best_trial is None:
            break
        gain_bits, key, ftr_c, fva_c, fte_c, wt, pt, pv, rsst = best_trial
        M_t = M + max(n_pairs_checked, 1)
        if gate_mode == "legacy_fixed":
            req_bits = 0.005 * float(N_va)  # legacy fixed 0.005 bits/sample heuristic
        else:
            req_bits = kraft_selection_bits(M_t, r_idx, alpha=alpha) + 0.5 * math.log2(max(N_va, 2))

        if gain_bits > req_bits:
            used_keys.add(key)
            F_tr.append(ftr_c)
            F_va.append(fva_c)
            F_te.append(fte_c)
            w_cur, ptr_cur, pva_cur, rss_cur = wt, pt, pv, rsst
            is_decoy = (key[0] == "main" and key[1] in decoy_set) or (key[0] != "main" and (key[1] in decoy_set or key[2] in decoy_set))
            accepted_meta.append({"round": r_idx, "key": str(key), "gain_bits": round(gain_bits, 2), "is_decoy": bool(is_decoy)})
        else:
            break

    pte_cur = np.column_stack(F_te) @ w_cur
    k_eff = len(F_tr)

    # Problem 2 Fluid-vs-Crystal MDL Switch: test L2-shrunk Fluid Ridge over all 628 PWMs on remaining residual!
    fluid_unlocked = False
    fluid_gain_bits = 0.0
    if enable_fluid_switch:
        res_tr_fl = y_tr - ptr_cur
        # Cross-validated L2 Ridge strictly on TRAIN residual!
        ridge = RidgeCV(alphas=np.logspace(1, 5, 17))
        ridge.fit(glob_tr, res_tr_fl)
        va_fl = pva_cur + ridge.predict(glob_va)
        rss_fl = float(np.sum((y_va - va_fl) ** 2))
        fluid_gain_bits = 0.5 * float(N_va) * math.log2(max(rss_cur, 1e-12) / max(rss_fl, 1e-12))
        # Exact effective degrees of freedom df(lambda) = sum(s_i^2 / (s_i^2 + lambda)) of Fluid Ridge!
        svals = np.linalg.svd(glob_tr - glob_tr.mean(0), compute_uv=False)
        lam = float(ridge.alpha_)
        df_fl = float(np.sum((svals ** 2) / (svals ** 2 + lam)))
        req_fl_bits = 2.0 + kraft_selection_bits(17, max_rounds + 1, alpha=alpha) + 0.5 * df_fl * (float(N_va) / float(N_tr))
        if fluid_gain_bits > req_fl_bits:
            fluid_unlocked = True
            pte_cur = pte_cur + ridge.predict(glob_te)
            k_eff += int(round(df_fl))

    m = compute_f45_metrics(y_te, pte_cur, strata_te)
    m["k_eff"] = int(k_eff)
    m["n_crystal_terms"] = len(accepted_meta)
    m["n_epistatic_terms"] = sum(1 for a in accepted_meta if not a["key"].startswith("('main'"))
    m["n_decoy_fp"] = sum(1 for a in accepted_meta if a["is_decoy"])
    m["fluid_unlocked"] = bool(fluid_unlocked)
    m["fluid_gain_bits"] = round(float(fluid_gain_bits), 2)
    m["elapsed_s"] = round(time.perf_counter() - t0, 2)
    m["terms"] = accepted_meta[:12]
    return m


# ---------------------------------------------------------------------------
# 4. Shared F45 Metrics, Interventions & ITSA Helpers
# ---------------------------------------------------------------------------
def compute_f45_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    strata: Dict[str, np.ndarray],
    cat_thresh: float = 0.65,
) -> Dict[str, float]:
    err = y_true - y_pred
    abs_err = np.abs(err)
    mse = float(np.mean(err ** 2))
    var = max(float(np.var(y_true)), 1e-9)
    r2 = 1.0 - mse / var
    r = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-9 else 0.0
    nll_bits = 0.5 * math.log2(2.0 * math.pi * math.e * max(mse, 1e-9))

    m_epi = strata["any_epistatic"]
    m_e1 = strata["e1_active"]
    m_e2 = strata["e2_repressed"]
    m_rare = strata["e3_rare_active"]
    return {
        "r2": round(r2, 4),
        "pearson_r": round(r, 4),
        "rmse": round(math.sqrt(mse), 4),
        "nll_bits": round(nll_bits, 4),
        "epistatic_rmse": round(float(np.sqrt(np.mean(err[m_epi] ** 2))), 4) if m_epi.any() else 0.0,
        "e1_dimer_rmse": round(float(np.sqrt(np.mean(err[m_e1] ** 2))), 4) if m_e1.any() else 0.0,
        "e2_repress_rmse": round(float(np.sqrt(np.mean(err[m_e2] ** 2))), 4) if m_e2.any() else 0.0,
        "rare_switch_rmse": round(float(np.sqrt(np.mean(err[m_rare] ** 2))), 4) if m_rare.any() else 0.0,
        "cat_err_rate": round(float(np.mean(abs_err > cat_thresh)), 4),
        "q99_abs_err": round(float(np.quantile(abs_err, 0.99)), 4),
    }


def eval_interventions(pred_fn, X_bef: torch.Tensor, X_aft: torch.Tensor, delta_true: np.ndarray, groups: np.ndarray) -> Dict[str, float]:
    with torch.no_grad():
        pb = pred_fn(X_bef).detach().cpu().numpy()
        pa = pred_fn(X_aft).detach().cpu().numpy()
    dp = pa - pb
    out: Dict[str, float] = {}
    for gname in ("strong", "epistatic_dimer", "weak_tail", "decoy"):
        m = groups == gname
        dt, dh = delta_true[m], dp[m]
        out[f"vep_{gname}_rmse"] = round(float(np.sqrt(np.mean((dt - dh) ** 2))), 4)
        if gname != "decoy":
            r = float(np.corrcoef(dt, dh)[0, 1]) if (np.std(dh) > 1e-9 and np.std(dt) > 1e-9) else 0.0
            out[f"vep_{gname}_r"] = round(r, 4)
        else:
            out["vep_decoy_false_exceed_0p05"] = round(float(np.mean(np.abs(dh) > 0.05)), 4)
    return out


def eval_itsa_stream(model: nn.Module, X_stream: torch.Tensor, y_stream: np.ndarray, base_sigma: float, alpha: float = 0.05) -> Dict[str, Any]:
    wrap = ITSADeploymentWrapper(model, base_sigma=base_sigma, alpha=alpha, check_interval=16, min_support=16)
    with torch.no_grad():
        frozen_all = model(X_stream).detach().cpu().numpy()
    pi = np.zeros(len(y_stream), dtype=np.float64)
    for i in range(len(y_stream)):
        mu, _ = wrap.predict_one(X_stream[i])
        pi[i] = mu
        wrap.observe(X_stream[i], float(y_stream[i]))
    var = max(float(np.var(y_stream)), 1e-9)
    return {
        "frozen_r2": round(float(1.0 - np.mean((y_stream - frozen_all) ** 2) / var), 4),
        "frozen_rmse": round(float(np.sqrt(np.mean((y_stream - frozen_all) ** 2))), 4),
        "itsa_r2": round(float(1.0 - np.mean((y_stream - pi) ** 2) / var), 4),
        "itsa_rmse": round(float(np.sqrt(np.mean((y_stream - pi) ** 2))), 4),
        "n_promotions": int(wrap.n_promotions),
        "active_recal": bool(wrap.active_recal),
        "final_scale": round(float(wrap.scale), 3),
        "final_offset": round(float(wrap.offset), 3),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PWM500-Epistatic] Device: {device}", flush=True)
    pool = load_jaspar_pfms(JASPAR_PATH)
    world = EpistaticPWM500World(pool, seed=2026, L=128, W=16, sigma=0.8)

    ds_tr = world.sample_dataset(10000, stream_seed=101, ood_shift=False)
    ds_va = world.sample_dataset(2500, stream_seed=202, ood_shift=False)
    ds_te = world.sample_dataset(3000, stream_seed=303, ood_shift=False)
    ds_ood = world.sample_dataset(400, stream_seed=404, ood_shift=True)
    probes = world.sample_interventional_probes(n_per_group=300, stream_seed=505)
    check_unique_rc_free(ds_tr["x_int"], ds_va["x_int"], ds_te["x_int"], ds_ood["x_int"])

    # Standardize strictly on TRAIN mean/std (exact PWM500 protocol)
    y_mu = float(np.mean(ds_tr["y"]))
    y_sd = max(float(np.std(ds_tr["y"])), 1e-6)
    y_tr_np = ((ds_tr["y"] - y_mu) / y_sd).astype(np.float32)
    y_va_np = ((ds_va["y"] - y_mu) / y_sd).astype(np.float32)
    y_te_np = ((ds_te["y"] - y_mu) / y_sd).astype(np.float32)
    y_ood_np = ((ds_ood["y"] - y_mu) / y_sd).astype(np.float32)
    probes["delta_true"] = (probes["delta_true"] / y_sd).astype(np.float32)

    var_tot = float(np.var(ds_te["y_clean"]))
    var_add = float(np.var(ds_te["strata"]["y_add"]))
    var_epi = float(np.var(ds_te["strata"]["y_epistatic"]))
    print(
        f"[PWM500-Epistatic] 628 real JASPAR PWMs (128bp) | AddVar={100*var_add/var_tot:.1f}% "
        f"| EpiVar={100*var_epi/var_tot:.1f}% | RareE3={100*ds_te['strata']['e3_rare_active'].mean():.2f}%",
        flush=True,
    )

    # 1. Explicit Additive Oracle Ceiling (exact true counts of all 628 PWMs, zero interactions!)
    add_oracle = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(ds_tr["strata"]["counts"], y_tr_np)
    pred_add_te = add_oracle.predict(ds_te["strata"]["counts"])
    add_metrics = compute_f45_metrics(y_te_np, pred_add_te, ds_te["strata"])
    add_metrics["k_eff"] = 628
    print(
        f"  [Additive_Oracle_Ceiling] test_R2={add_metrics['r2']:.4f} | epi_RMSE={add_metrics['epistatic_rmse']:.3f} "
        f"| rare_RMSE={add_metrics['rare_switch_rmse']:.3f} | cat={100*add_metrics['cat_err_rate']:.1f}%",
        flush=True,
    )

    X_tr = onehot_dna(ds_tr["x_int"], device)
    X_va = onehot_dna(ds_va["x_int"], device)
    X_te = onehot_dna(ds_te["x_int"], device)
    X_ood = onehot_dna(ds_ood["x_int"], device)
    X_pb = onehot_dna(probes["x_before"], device)
    X_pa = onehot_dna(probes["x_after"], device)
    y_tr = torch.from_numpy(y_tr_np).to(device)
    y_va = torch.from_numpy(y_va_np).to(device)

    # =========================================================================
    # TRACK A1: Raw 128-bp DNA -> De Novo Blackbox & `proposer_router.py`
    # =========================================================================
    print("\n=== TRACK A1: Raw 128-bp DNA (Zero Motif Priors) ===", flush=True)
    bb_model, bb_time = train_blackbox_cnn(X_tr, y_tr, X_va, y_va, epochs=38, batch_size=128, seed=42)
    bb_params = int(sum(p.numel() for p in bb_model.parameters()))
    with torch.no_grad():
        pred_bb_te = bb_model(X_te).cpu().numpy()
    bb_metrics = compute_f45_metrics(y_te_np, pred_bb_te, ds_te["strata"])
    bb_metrics.update(eval_interventions(bb_model, X_pb, X_pa, probes["delta_true"], probes["groups"]))
    bb_metrics["k_eff"] = bb_params
    bb_metrics["elapsed_s"] = bb_time
    print(
        f"  [Blackbox_CNN] params={bb_params} | test_R2={bb_metrics['r2']:.4f} | epi_RMSE={bb_metrics['epistatic_rmse']:.3f} "
        f"| rare_RMSE={bb_metrics['rare_switch_rmse']:.3f} | vep_epi_r={bb_metrics['vep_epistatic_dimer_r']:.3f} ({bb_time:.1f}s)",
        flush=True,
    )

    schedule = ("simple", "minloop_san", "minloop_san", "minloop_san", "fqw_jth", "hierarchical_fqw", "fqw_jth", "hierarchical_fqw")
    a1_models: Dict[str, Any] = {"Additive_Oracle_Ceiling": add_metrics, "Blackbox_CNN": bb_metrics}
    trained_a1: Dict[str, nn.Module] = {}

    for name, kw in [
        ("Legacy_Router", dict(gate_mode="legacy", enable_fluid_switch=False)),
        ("Kraft_CrystalOnly", dict(gate_mode="kraft", enable_fluid_switch=False)),
        ("Kraft_FluidConv", dict(gate_mode="kraft", enable_fluid_switch=True, fluid_source="polygenic_conv", fluid_steps=260)),
        ("Kraft_FluidAuto", dict(gate_mode="kraft", enable_fluid_switch=True, fluid_source="auto", fluid_steps=260)),
    ]:
        res = run_mixed_self_abstraction(
            bb_model, X_tr, y_tr, X_va, y_va,
            schedule=schedule, fqw_tier="fast", pool_stride_l2=8, local_w=10,
            kraft_alpha=0.05, sigma_noise=None, fluid_rc_equivariant=True,
            compress_at_end=True, seed=2026, **kw,
        )
        mod = res["model"]
        mod.eval()
        trained_a1[name] = mod
        with torch.no_grad():
            pred_te = mod(X_te).cpu().numpy()
        m = compute_f45_metrics(y_te_np, pred_te, ds_te["strata"])
        m.update(eval_interventions(mod, X_pb, X_pa, probes["delta_true"], probes["groups"]))
        m["k_eff"] = int(mod.total_k_eff())
        m["n_accepted_terms"] = int(res["n_accepted_terms"])
        m["fluid_unlocked"] = bool(res["fluid_unlocked"])
        m["fluid_gain_bits"] = float(res["fluid_gain_bits"])
        m["controller_action"] = str(res["controller_action"])
        m["elapsed_s"] = float(res["total_elapsed_s"])
        m["term_names"] = [t["name"] for t in res["term_provenance"]]
        a1_models[name] = m
        print(
            f"  [{name}] terms={m['n_accepted_terms']} fl={m['fluid_unlocked']} k_eff={m['k_eff']} "
            f"| test_R2={m['r2']:.4f} | epi_RMSE={m['epistatic_rmse']:.3f} | rare_RMSE={m['rare_switch_rmse']:.3f} "
            f"| vep_epi_r={m['vep_epistatic_dimer_r']:.3f} | decoy_rmse={m['vep_decoy_rmse']:.3f} ({m['elapsed_s']:.1f}s)",
            flush=True,
        )

    # Online ITSA Deployment on Raw DNA (OOD Epistatic Shift vs Stationary IID Null)
    itsa_a1 = {}
    for mname in ("Kraft_CrystalOnly", "Kraft_FluidConv", "Kraft_FluidAuto"):
        bsig = float(a1_models[mname]["rmse"])
        itsa_a1[mname] = {
            "ood_shift": eval_itsa_stream(trained_a1[mname], X_ood, y_ood_np, base_sigma=bsig, alpha=0.05),
            "stationary_null_iid": eval_itsa_stream(trained_a1[mname], X_te[:400], y_te_np[:400], base_sigma=bsig, alpha=0.05),
        }
        ro, rn = itsa_a1[mname]["ood_shift"], itsa_a1[mname]["stationary_null_iid"]
        print(
            f"  [ITSA:{mname}] OOD R2 {ro['frozen_r2']:.4f}->{ro['itsa_r2']:.4f} (prom={ro['n_promotions']}) "
            f"| Stationary-IID R2 {rn['frozen_r2']:.4f}->{rn['itsa_r2']:.4f} (false_prom={rn['n_promotions']})",
            flush=True,
        )

    # Label-Permuted Pure Null on Track A1
    rng_n = np.random.default_rng(7777)
    y_tr_perm = torch.from_numpy(rng_n.permutation(y_tr_np)).to(device)
    y_va_perm = torch.from_numpy(rng_n.permutation(y_va_np)).to(device)
    zero_bb = lambda x: 0.0 * x.sum(dim=(1, 2))
    a1_null = {}
    for name, kw in [
        ("Legacy_Router_Null", dict(gate_mode="legacy", enable_fluid_switch=False)),
        ("Kraft_CrystalOnly_Null", dict(gate_mode="kraft", enable_fluid_switch=False)),
        ("Kraft_FluidConv_Null", dict(gate_mode="kraft", enable_fluid_switch=True, fluid_source="polygenic_conv", fluid_steps=160)),
    ]:
        rn_res = run_mixed_self_abstraction(
            zero_bb, X_tr, y_tr_perm, X_va, y_va_perm,
            schedule=("simple", "minloop_san", "fqw_jth", "hierarchical_fqw"),
            fqw_tier="fast", pool_stride_l2=8, local_w=10, kraft_alpha=0.05,
            fluid_rc_equivariant=True, compress_at_end=True, seed=777, **kw,
        )
        a1_null[name] = {"n_accepted_terms": int(rn_res["n_accepted_terms"]), "fluid_unlocked": bool(rn_res["fluid_unlocked"])}
        print(f"  [A1-NULL:{name}] terms={rn_res['n_accepted_terms']} fl={rn_res['fluid_unlocked']}", flush=True)

    # =========================================================================
    # TRACK A2: Exact 628-PWM Scanned Epistatic PWM500 (same 128-bp sequences!)
    # =========================================================================
    print("\n=== TRACK A2: Exact 628-PWM Scanned Epistatic PWM500 (500 Active + 128 Decoys) ===", flush=True)
    g_tr, b_tr = world.scan_all_628_pwms(X_tr)
    g_va, b_va = world.scan_all_628_pwms(X_va)
    g_te, b_te = world.scan_all_628_pwms(X_te)

    # Additive 628-PWM Ridge ceiling (using actual scanned PWM affinities)
    add_scan = RidgeCV(alphas=np.logspace(-1, 4, 21)).fit(g_tr, y_tr_np)
    a2_add = compute_f45_metrics(y_te_np, add_scan.predict(g_te), ds_te["strata"])
    a2_add["k_eff"] = 628
    print(f"  [Additive_628Scan_Ridge] test_R2={a2_add['r2']:.4f} | epi_RMSE={a2_add['epistatic_rmse']:.3f} | rare_RMSE={a2_add['rare_switch_rmse']:.3f} | cat={100*a2_add['cat_err_rate']:.1f}%", flush=True)

    a2_models: Dict[str, Any] = {"Additive_628Scan_Ridge": a2_add}
    for name, gmode, fl_sw in [
        ("Legacy_Fixed_Epistatic", "legacy_fixed", False),
        ("Kraft_Crystal_Epistatic", "kraft", False),
        ("Kraft_Crystal_Plus_FluidRidge", "kraft", True),
    ]:
        m2 = run_628pwm_kraft_fluid_track(
            g_tr, b_tr, y_tr_np, g_va, b_va, y_va_np, g_te, b_te, y_te_np,
            ds_te["strata"], world.decoy_ids,
            gate_mode=gmode, enable_fluid_switch=fl_sw, max_rounds=18, alpha=0.05,
        )
        a2_models[name] = m2
        print(
            f"  [{name}] terms={m2['n_crystal_terms']} (epi={m2['n_epistatic_terms']}, decoy_fp={m2['n_decoy_fp']}) "
            f"fl={m2['fluid_unlocked']} k_eff={m2['k_eff']} | test_R2={m2['r2']:.4f} "
            f"| epi_RMSE={m2['epistatic_rmse']:.3f} | rare_RMSE={m2['rare_switch_rmse']:.3f} | cat={100*m2['cat_err_rate']:.1f}% ({m2['elapsed_s']:.1f}s)",
            flush=True,
        )

    # Track A2 Label-Permuted Pure Null (compare Legacy_Fixed vs Kraft_Crystal_Plus_FluidRidge!)
    y_tr_p2 = rng_n.permutation(y_tr_np)
    y_va_p2 = rng_n.permutation(y_va_np)
    a2_null = {}
    for name, gmode, fl_sw in [
        ("Legacy_Fixed_Null", "legacy_fixed", False),
        ("Kraft_Crystal_Plus_FluidRidge_Null", "kraft", True),
    ]:
        mn2 = run_628pwm_kraft_fluid_track(
            g_tr, b_tr, y_tr_p2, g_va, b_va, y_va_p2, g_te, b_te, y_te_np,
            ds_te["strata"], world.decoy_ids,
            gate_mode=gmode, enable_fluid_switch=fl_sw, max_rounds=10, alpha=0.05,
        )
        a2_null[name] = {
            "n_crystal_terms": int(mn2["n_crystal_terms"]),
            "n_decoy_fp": int(mn2["n_decoy_fp"]),
            "fluid_unlocked": bool(mn2["fluid_unlocked"]),
        }
        print(f"  [A2-NULL:{name}] terms={mn2['n_crystal_terms']} decoy_fp={mn2['n_decoy_fp']} fl={mn2['fluid_unlocked']}", flush=True)

    results = {
        "benchmark": "Epistatic_PWM500_Real_JASPAR2024",
        "n_jaspar_pool": len(pool),
        "n_pwms": world.M,
        "seq_len": world.L,
        "n_train": len(y_tr_np),
        "n_val": len(y_va_np),
        "n_test": len(y_te_np),
        "variance_decomposition": {
            "clean_total_var": round(var_tot, 4),
            "additive_frac": round(var_add / var_tot, 4),
            "epistatic_frac": round(var_epi / var_tot, 4),
            "e1_rate": round(float(ds_te["strata"]["e1_active"].mean()), 4),
            "e2_repress_rate": round(float(ds_te["strata"]["e2_repressed"].mean()), 4),
            "e3_rare_rate": round(float(ds_te["strata"]["e3_rare_active"].mean()), 4),
        },
        "track_a1_raw_dna": {
            "models": a1_models,
            "itsa_deployment": itsa_a1,
            "label_permuted_null": a1_null,
        },
        "track_a2_628pwm_scan": {
            "models": a2_models,
            "label_permuted_null": a2_null,
        },
    }
    out_json = OUT_DIR / "pwm500_epistatic_kraft_fluid_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[PWM500-Epistatic] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
