#!/usr/bin/env python3
"""
Causal Leave-One-Out Feature Attribution for `PrixFixeLegNetStatMechV2` on Real Yeast Promoters
(Vaishnav et al. 2022 Panel 1, N=2,675, 1634/513/528 zero-overlap split, seeds=(42,43), 32 epochs).

Isolates the exact individual contribution of each of the 4 components bundled in StatMechV2:
  0. `full_statmech_v2`   — All 4 components ON (7-ch bio + O(L) StatMech + pos-LSE + 20-dim bio skip)
  1. `no_statmech`        — Removes `ThermodynamicStericLayer` (keeps 7-ch bio + pos-LSE + 20-dim bio skip)
  2. `no_pos_lse`         — Replaces positional-LSE with standard avg+max pooling (keeps StatMech + bio)
  3. `no_bio_skip`        — Removes 20-dim global dinuc/polyAT skip (keeps 7-ch bio + StatMech + pos-LSE)
  4. `no_bio_channels`    — Removes per-base polyAT/GC input channels (5-ch DNA+pos + StatMech + pos-LSE + bio skip)
  5. `statmech_only`      — Pure 5-ch DNA+pos + StrandEquivariantStem + O(L) StatMech ONLY (no bio ch, no bio skip, standard avg+max pool)
  6. `base_directional`   — Pure 5-ch DNA+pos + StrandEquivariantStem ONLY (all 4 OFF)
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ALGO_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "algo_eval_ic50"))
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, ALGO_DIR)

from eval_ic50 import set_seed  # noqa: E402
from practice1_real_yeast_game import RealYeastGameEvaluator, load_real_yeast_splits  # noqa: E402
from practice1_speculative_yeast import poly_at_and_dinuc_features  # noqa: E402
from models import LegNetBlock, encode_dna_and_pos_channels  # noqa: E402
from models_v2 import StrandEquivariantStem, ThermodynamicStericLayer  # noqa: E402


class ConfigurableStatMechV2(nn.Module):
    def __init__(
        self,
        use_bio_channels: bool = True,
        use_statmech: bool = True,
        use_pos_lse: bool = True,
        use_bio_skip: bool = True,
        bio_dim: int = 20,
        channels: int = 48,
        n_blocks: int = 2,
        kernel_size: int = 7,
        n_bins: int = 4,
        n_statmech_species: int = 24,
        footprint: int = 8,
    ):
        super().__init__()
        self.use_bio_channels = use_bio_channels
        self.use_statmech = use_statmech
        self.use_pos_lse = use_pos_lse
        self.use_bio_skip = use_bio_skip
        self.n_bins = n_bins

        aux_ch = 3 if use_bio_channels else 1
        self.stem = StrandEquivariantStem(
            n_motifs=n_statmech_species,
            aux_channels=aux_ch,
            out_channels=channels,
            kernel_size=9,
        )
        if use_statmech:
            self.statmech = ThermodynamicStericLayer(n_species=n_statmech_species, footprint=footprint)
            self.occ_proj = nn.Sequential(
                nn.Conv1d(n_statmech_species + 1, channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(channels),
                nn.SiLU(),
            )
        self.blocks = nn.ModuleList([LegNetBlock(channels, kernel_size=kernel_size) for _ in range(n_blocks)])
        if use_pos_lse:
            self.log_beta = nn.Parameter(torch.zeros(channels))

        pool_dim = channels * (n_bins + 2) if use_pos_lse else channels * (n_bins + 1)
        sm_dim = (n_statmech_species + 2) if use_statmech else 0
        bs_dim = bio_dim if use_bio_skip else 0
        head_in = pool_dim + sm_dim + bs_dim
        self.head_norm = nn.LayerNorm(head_in)
        self.head = nn.Sequential(
            nn.Linear(head_in, channels),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(channels, 1),
        )

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        if not self.use_pos_lse:
            binned = F.adaptive_avg_pool1d(h, self.n_bins).flatten(1)
            gmax = h.max(dim=2).values
            return torch.cat([binned, gmax], dim=1)
        N, C, L = h.shape
        beta = torch.exp(self.log_beta).clamp(0.3, 4.0)[None, :, None]
        g_lse = torch.logsumexp(beta * h, dim=2) / beta.squeeze(2)
        g_mean = h.mean(dim=2)
        bin_w = L // self.n_bins
        bins = []
        for b in range(self.n_bins):
            s = b * bin_w
            e = L if b == self.n_bins - 1 else (b + 1) * bin_w
            sub = h[:, :, s:e]
            bins.append(torch.logsumexp(beta * sub, dim=2) / beta.squeeze(2))
        return torch.cat(bins + [g_lse, g_mean], dim=1)

    def forward(self, x: torch.Tensor, x_bio: torch.Tensor | None = None) -> torch.Tensor:
        h, s_inv = self.stem(x)
        extras = []
        if self.use_statmech:
            occ, p_free, log_z_norm = self.statmech(s_inv)
            h = h + self.occ_proj(torch.cat([occ, p_free], dim=1))
            extras.extend([occ.sum(dim=2), p_free.mean(dim=2), log_z_norm])
        for blk in self.blocks:
            h = blk(h)
        feats = [self._pool(h)] + extras
        if self.use_bio_skip:
            assert x_bio is not None
            feats.append(x_bio)
        return self.head(self.head_norm(torch.cat(feats, dim=1))).squeeze(-1)


def run_variant(
    name: str,
    cfg: dict,
    tr_dna: List[str],
    y_tr: np.ndarray,
    va_dna: List[str],
    y_va: np.ndarray,
    te_dna: List[str],
    evaluator: RealYeastGameEvaluator,
    seeds: Tuple[int, ...] = (42, 43),
    epochs: int = 24,
):
    use_bio_ch = cfg["use_bio_channels"]
    use_bio_skip = cfg["use_bio_skip"]
    x_tr = encode_dna_and_pos_channels(tr_dna, include_biophys=use_bio_ch)
    x_va = encode_dna_and_pos_channels(va_dna, include_biophys=use_bio_ch)
    x_te = encode_dna_and_pos_channels(te_dna, include_biophys=use_bio_ch)
    bio_tr = torch.from_numpy(poly_at_and_dinuc_features(tr_dna)) if use_bio_skip else None
    bio_va = torch.from_numpy(poly_at_and_dinuc_features(va_dna)) if use_bio_skip else None
    bio_te = torch.from_numpy(poly_at_and_dinuc_features(te_dna)) if use_bio_skip else None

    y_mean = float(np.mean(y_tr))
    y_std = float(np.std(y_tr)) + 1e-8
    y_tr_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))
    y_va_t = torch.from_numpy(((y_va - y_mean) / y_std).astype(np.float32))
    n_tr = len(y_tr)

    t0 = time.perf_counter()
    preds_te = []
    n_params = 0
    for s in seeds:
        set_seed(s)
        m = ConfigurableStatMechV2(**cfg)
        n_params = sum(p.numel() for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=3.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_va, best_state = 1e18, None
        bs = 256
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(n_tr)
            for st in range(0, n_tr, bs):
                idx = perm[st : st + bs]
                opt.zero_grad()
                pred = m(x_tr[idx], bio_tr[idx] if bio_tr is not None else None)
                loss = F.mse_loss(pred, y_tr_t[idx])
                loss.backward()
                opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                pred_va = m(x_va, bio_va)
                va_mse = float(F.mse_loss(pred_va, y_va_t).item())
            if va_mse < best_va:
                best_va = va_mse
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        assert best_state is not None
        m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            p = m(x_te, bio_te).numpy().astype(np.float64) * y_std + y_mean
            preds_te.append(p)
    dt = time.perf_counter() - t0
    ens_pred = np.mean(preds_te, axis=0)
    res = evaluator.evaluate(lambda _: ens_pred)
    print(
        f"{name:<22s} ({n_params//1000:2d}k) | R2={res['test_r2']:+.4f} | r={res['pearson_r']:+.4f} | "
        f"rho={res['spearman_rho']:+.4f} | MSE={res['test_mse']:.4f} | {dt:.1f}s",
        flush=True,
    )
    return {**res, "params": n_params, "seconds": round(dt, 1), "config": cfg}


def main() -> None:
    tr_dna, y_tr, va_dna, y_va, te_dna, y_te = load_real_yeast_splits()
    evaluator = RealYeastGameEvaluator(te_dna, y_te)
    print("=" * 94, flush=True)
    print("Causal Leave-One-Out Attribution of PrixFixeLegNetStatMechV2 (Panel 1, N=1634/513/528)", flush=True)
    print("=" * 94, flush=True)

    variants = [
        ("0. full_statmech_v2", dict(use_bio_channels=True,  use_statmech=True,  use_pos_lse=True,  use_bio_skip=True)),
        ("1. -statmech_layer",  dict(use_bio_channels=True,  use_statmech=False, use_pos_lse=True,  use_bio_skip=True)),
        ("2. -pos_lse_pool",    dict(use_bio_channels=True,  use_statmech=True,  use_pos_lse=False, use_bio_skip=True)),
        ("3. -bio_skip_20d",    dict(use_bio_channels=True,  use_statmech=True,  use_pos_lse=True,  use_bio_skip=False)),
        ("4. -bio_channels_2d", dict(use_bio_channels=False, use_statmech=True,  use_pos_lse=True,  use_bio_skip=True)),
        ("5. statmech_ONLY",    dict(use_bio_channels=False, use_statmech=True,  use_pos_lse=False, use_bio_skip=False)),
        ("6. base_directional", dict(use_bio_channels=False, use_statmech=False, use_pos_lse=False, use_bio_skip=False)),
    ]

    results = {}
    for name, cfg in variants:
        results[name] = run_variant(name, cfg, tr_dna, y_tr, va_dna, y_va, te_dna, evaluator)

    full_r2 = results["0. full_statmech_v2"]["test_r2"]
    base_r2 = results["6. base_directional"]["test_r2"]
    print("-" * 94, flush=True)
    print(f"Total gain (full - base_directional): {full_r2 - base_r2:+.4f} R2", flush=True)
    for k in ("1. -statmech_layer", "2. -pos_lse_pool", "3. -bio_skip_20d", "4. -bio_channels_2d"):
        drop = full_r2 - results[k]["test_r2"]
        print(f"  Leave-one-out drop when removing {k[3:]:<18s}: {drop:+.4f} R2", flush=True)
    sm_only_gain = results["5. statmech_ONLY"]["test_r2"] - base_r2
    print(f"  Pure StatMech-ONLY gain over base_directional   : {sm_only_gain:+.4f} R2", flush=True)

    out_path = os.path.join(THIS_DIR, "results", "ablate_statmech_v2_features_panel1.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
