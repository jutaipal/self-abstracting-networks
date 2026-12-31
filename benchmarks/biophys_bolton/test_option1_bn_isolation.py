#!/usr/bin/env python3
"""CPU unit test for Option 1 late-epoch pair_warmup_epochs BN isolation and freeze_bn_stats invariants."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from human_statmech_foundation_c176_173tf_gpu_game import (
    freeze_bn_stats,
    sample_gc_matched_null_dna,
    train_foundation_c176_173tf,
)


class _TinyPairedBNModel(nn.Module):
    """Lightweight mock matching JointCondStatMech173TF's train_foundation_c176_173tf interface."""

    def __init__(self, channels: int = 16, bio_dim: int = 20):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(7, channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
        )
        self.cell_emb = nn.Embedding(2, channels)
        self.head = nn.Linear(channels + bio_dim, 1)

    def _encode(self, x7: torch.Tensor, bio: torch.Tensor, c_id: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x7)).mean(dim=-1) + self.cell_emb(c_id)
        return self.head(torch.cat([h, bio], dim=-1)).squeeze(-1)

    def forward(self, x7: torch.Tensor, bio: torch.Tensor, c_id: torch.Tensor) -> torch.Tensor:
        return self._encode(x7, bio, c_id)

    def forward_paired_delta(self, x7: torch.Tensor, bio: torch.Tensor) -> torch.Tensor:
        n = x7.shape[0]
        c0 = torch.zeros(n, dtype=torch.long, device=x7.device)
        c1 = torch.ones(n, dtype=torch.long, device=x7.device)
        return self._encode(x7, bio, c0) - self._encode(x7, bio, c1)

    def regularization_loss(self) -> torch.Tensor:
        return torch.zeros(())


class TestOption1LatePairBNIsolation(unittest.TestCase):
    def test_freeze_bn_stats_preserves_running_stats_and_enables_gradients(self):
        torch.manual_seed(0)
        m = _TinyPairedBNModel(channels=8, bio_dim=4)
        m.train()
        x = torch.randn(16, 7, 32)
        bio = torch.randn(16, 4)
        bn = m.stem[1]
        rm_before = bn.running_mean.clone()
        rv_before = bn.running_var.clone()

        with freeze_bn_stats(m):
            self.assertFalse(bn.training)
            out = m.forward_paired_delta(x, bio)
            out.pow(2).mean().backward()

        self.assertTrue(bn.training)
        self.assertTrue(torch.equal(bn.running_mean, rm_before))
        self.assertTrue(torch.equal(bn.running_var, rv_before))
        self.assertIsNotNone(m.stem[0].weight.grad)

    def test_pair_warmup_epochs_schedule_activates_only_after_warmup(self):
        torch.manual_seed(7)
        n_tr, n_va, n_pair = 48, 16, 16
        x7_tr = torch.randn(n_tr, 7, 32)
        bio_tr = torch.randn(n_tr, 20)
        c_tr = torch.randint(0, 2, (n_tr,))
        y_tr = torch.randn(n_tr)

        x7_va = torch.randn(n_va, 7, 32)
        bio_va = torch.randn(n_va, 20)
        c_va = torch.randint(0, 2, (n_va,))
        y_va = torch.randn(n_va)

        x7_p = torch.randn(n_pair, 7, 32)
        bio_p = torch.randn(n_pair, 20)
        dy_p = torch.randn(n_pair)

        m = _TinyPairedBNModel(channels=8, bio_dim=20)
        _, log = train_foundation_c176_173tf(
            m,
            x7_tr, bio_tr, c_tr, y_tr,
            x7_va, bio_va, c_va, y_va,
            x7_p, bio_p, dy_p,
            epochs=5,
            bs=16,
            bs_pair=8,
            lr=2e-3,
            pair_lam=0.05,
            pair_warmup_epochs=3,
            c0_lam=0.0,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(log), 5)
        self.assertEqual([r["pair_active"] for r in log], [False, False, False, True, True])
        self.assertTrue(all(r["val_mse"] >= 0.0 for r in log))

        # Verify isolate mode (pair_lam=0.0) never activates paired supervision
        m2 = _TinyPairedBNModel(channels=8, bio_dim=20)
        _, log_iso = train_foundation_c176_173tf(
            m2,
            x7_tr, bio_tr, c_tr, y_tr,
            x7_va, bio_va, c_va, y_va,
            x7_p, bio_p, dy_p,
            epochs=4,
            bs=16,
            bs_pair=8,
            lr=2e-3,
            pair_lam=0.0,
            pair_warmup_epochs=1,
            c0_lam=0.0,
            device=torch.device("cpu"),
        )
        self.assertEqual([r["pair_active"] for r in log_iso], [False, False, False, False])

    def test_sample_gc_matched_null_dna_preserves_exact_base_composition(self):
        torch.manual_seed(11)
        B, L = 8, 50
        idx = torch.randint(0, 4, (B, L))
        x = torch.zeros(B, 4, L)
        x.scatter_(1, idx.unsqueeze(1), 1.0)
        x_null = sample_gc_matched_null_dna(x)
        self.assertTrue(torch.equal(x.sum(dim=-1), x_null.sum(dim=-1)))
        self.assertTrue(torch.equal(x_null.sum(dim=1), torch.ones(B, L)))


if __name__ == "__main__":
    unittest.main()
