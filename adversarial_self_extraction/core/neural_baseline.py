"""Baseline E: Compact GPU-trained Neural Autoregressive Generator (Transformer/Causal-CNN)
and Baseline B: Simple Statistical Markov Baseline for discrete sequences/grids.

Both conform to the exact `GenerativeModel` interface so they are evaluated identically
under the common evaluation harness (including exact model_bits L(M) and test NLL!).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, List, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .discriminators import get_device
from .interfaces import GenerativeModel, Rule


class MarkovStatisticalModel(GenerativeModel):
    """Baseline B: Simple order-1 (or order-2) Laplace-smoothed Markov chain."""

    def __init__(self, vocab_size: int, seq_len: int, order: int = 1, alpha: float = 0.5):
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.order = int(order)
        self.alpha = float(alpha)
        self.init_probs = np.ones(self.vocab_size) / self.vocab_size
        self.trans: dict = {}
        self._n_params = 0

    def fit(self, train_samples: Sequence[np.ndarray]) -> "MarkovStatisticalModel":
        V = self.vocab_size
        c0 = np.ones(V, dtype=np.float64) * self.alpha
        counts = defaultdict(lambda: np.ones(V, dtype=np.float64) * self.alpha)
        for s in train_samples:
            sa = np.asarray(s, dtype=np.int64)
            c0[sa[0]] += 1.0
            for t in range(1, len(sa)):
                ctx = tuple(int(x) for x in sa[max(0, t - self.order): t])
                counts[ctx][sa[t]] += 1.0
        self.init_probs = c0 / np.sum(c0)
        self.trans = {ctx: arr / np.sum(arr) for ctx, arr in counts.items()}
        self._n_params = (V - 1) + len(self.trans) * (V - 1)
        return self

    def get_rules(self) -> List[Rule]:
        return []

    def model_bits(self) -> float:
        # 6 bits per quantized transition probability parameter + header
        return float(16.0 + 6.0 * self._n_params)

    def log_prob_bits(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        out = np.zeros(len(samples), dtype=np.float64)
        V = self.vocab_size
        unif = np.ones(V) / V
        for i, s in enumerate(samples):
            sa = np.asarray(s, dtype=np.int64)
            p0 = max(1e-12, float(self.init_probs[sa[0]]))
            bits = -math.log2(p0)
            for t in range(1, len(sa)):
                ctx = tuple(int(x) for x in sa[max(0, t - self.order): t])
                probs = self.trans.get(ctx, unif)
                bits += -math.log2(max(1e-12, float(probs[sa[t]])))
            out[i] = bits
        return out

    def sample(self, n: int, rng: np.random.Generator) -> List[np.ndarray]:
        V = self.vocab_size
        L = self.seq_len
        unif = np.ones(V) / V
        out = []
        for _ in range(n):
            seq = np.zeros(L, dtype=np.int64)
            seq[0] = int(rng.choice(V, p=self.init_probs))
            for t in range(1, L):
                ctx = tuple(int(x) for x in seq[max(0, t - self.order): t])
                probs = self.trans.get(ctx, unif)
                seq[t] = int(rng.choice(V, p=probs))
            out.append(seq)
        return out


class _CausalTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, seq_len: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.bos_id = vocab_size
        self.tok_emb = nn.Embedding(vocab_size + 1, d_model)
        self.pos_emb = nn.Embedding(seq_len + 1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        B, T = inp.shape
        pos = torch.arange(T, device=inp.device).unsqueeze(0)
        h = self.tok_emb(inp) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(T, T, device=inp.device, dtype=torch.bool), diagonal=1)
        h = self.tr(h, mask=mask)
        return self.head(self.ln(h))


class NeuralAutoregressiveBaseline(GenerativeModel):
    """Baseline E: Compact GPU-trained Causal Transformer LM with exact NLL & parameter bit cost."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        d_model: int = 64,
        n_layers: int = 2,
        epochs: int = 35,
        lr: float = 2e-3,
        seed: int = 0,
        prefer_gpu: bool = True,
    ):
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = get_device(prefer_gpu)
        self.net = _CausalTransformerLM(vocab_size, seq_len, d_model=d_model, n_layers=n_layers).to(self.device)

    def fit(self, train_samples: Sequence[np.ndarray], val_samples: Optional[Sequence[np.ndarray]] = None) -> "NeuralAutoregressiveBaseline":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        arr = np.stack([np.asarray(s, dtype=np.int64) for s in train_samples], axis=0)
        N, L = arr.shape
        bos = np.full((N, 1), self.vocab_size, dtype=np.int64)
        inp_all = np.concatenate([bos, arr[:, :-1]], axis=1)

        if val_samples is not None and len(val_samples) > 0:
            va_arr = np.stack([np.asarray(s, dtype=np.int64) for s in val_samples], axis=0)
            va_bos = np.full((len(va_arr), 1), self.vocab_size, dtype=np.int64)
            va_inp = torch.as_tensor(np.concatenate([va_bos, va_arr[:, :-1]], axis=1), dtype=torch.long, device=self.device)
            va_tgt = torch.as_tensor(va_arr, dtype=torch.long, device=self.device)
        else:
            va_inp = va_tgt = None

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
        rng = np.random.default_rng(self.seed)
        best_state = None
        best_val = float("inf")

        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(N)
            for i in range(0, N, 128):
                idx = perm[i:i + 128]
                xb = torch.as_tensor(inp_all[idx], dtype=torch.long, device=self.device)
                yb = torch.as_tensor(arr[idx], dtype=torch.long, device=self.device)
                opt.zero_grad(set_to_none=True)
                logits = self.net(xb)
                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.5)
                opt.step()
            sched.step()

            if va_inp is not None:
                self.net.eval()
                with torch.no_grad():
                    vloss = float(F.cross_entropy(self.net(va_inp).reshape(-1, self.vocab_size), va_tgt.reshape(-1)).item())
                if vloss < best_val:
                    best_val = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        return self

    def get_rules(self) -> List[Rule]:
        return []

    def model_bits(self) -> float:
        # Honest parameter encoding cost: 8 bits/param (int8 quantized weights)
        n_params = sum(p.numel() for p in self.net.parameters())
        return float(8.0 * n_params)

    @torch.no_grad()
    def log_prob_bits(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        self.net.eval()
        arr = np.stack([np.asarray(s, dtype=np.int64) for s in samples], axis=0)
        N, L = arr.shape
        bos = np.full((N, 1), self.vocab_size, dtype=np.int64)
        inp = np.concatenate([bos, arr[:, :-1]], axis=1)
        out = []
        inv_ln2 = 1.0 / math.log(2.0)
        for i in range(0, N, 256):
            xb = torch.as_tensor(inp[i:i + 256], dtype=torch.long, device=self.device)
            yb = torch.as_tensor(arr[i:i + 256], dtype=torch.long, device=self.device)
            logits = self.net(xb)
            nll = F.cross_entropy(logits.reshape(-1, self.vocab_size), yb.reshape(-1), reduction="none")
            out.append((nll.reshape(len(xb), L).sum(dim=1) * inv_ln2).cpu().numpy())
        return np.concatenate(out, axis=0)

    @torch.no_grad()
    def sample(self, n: int, rng: np.random.Generator) -> List[np.ndarray]:
        self.net.eval()
        torch.manual_seed(int(rng.integers(0, 2**31 - 1)))
        seqs = torch.full((n, 1), self.vocab_size, dtype=torch.long, device=self.device)
        for _ in range(self.seq_len):
            logits = self.net(seqs)[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            seqs = torch.cat([seqs, nxt], dim=1)
        arr = seqs[:, 1:].cpu().numpy()
        return [arr[i].copy() for i in range(n)]
