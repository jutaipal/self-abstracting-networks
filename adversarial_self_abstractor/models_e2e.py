"""End-to-end neural models (PyTorch GPU) for the Adversarial Self-Abstractor.

Implements the black-box side of the triad:
  1. AutoregressiveDNAGenerator (G_E2E): causal dilated residual 1D-CNN DNA language model
     trained on real training sequences; generates the E2E sequence feed to the adversarial
     constructor without touching held-out real validation/test splits.
  2. DilatedSequenceCritic (D_AI): reverse-complement-aware (or stranded) dilated ResNet
     binary critic with gradient x input attributions to localize real-vs-fake / E2E-vs-bio errors.
  3. KmerLogisticCritic (D_kmer): fast L2-regularized 6-mer logistic critic (diverse black-box #2).
  4. ExpressionPredictorCNN (f_BB1) & MultiScaleExpressionNet (f_BB2): two diverse black-box
     sequence-to-expression predictors for 2-black-box epistemic triage (coding vs. experiment).
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate("ACGT"):
    _BASE_LUT[ord(_c)] = _i
    _BASE_LUT[ord(_c.lower())] = _i


def encode_onehot(seqs):
    """List of ACGT strings (equal length L) -> float32 array (N, 4, L)."""
    N = len(seqs)
    L = len(seqs[0])
    out = np.zeros((N, 4, L), dtype=np.float32)
    for i, s in enumerate(seqs):
        codes = _BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
        valid = codes < 4
        pos = np.flatnonzero(valid)
        out[i, codes[valid], pos] = 1.0
    return out


def encode_indices(seqs):
    """List of ACGT strings (equal length L) -> int64 array (N, L) with 0..3 (N mapped to 0)."""
    N = len(seqs)
    L = len(seqs[0])
    out = np.zeros((N, L), dtype=np.int64)
    for i, s in enumerate(seqs):
        codes = _BASE_LUT[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
        out[i] = np.where(codes < 4, codes, 0)
    return out


def decode_indices(arr):
    lut = np.frombuffer(b"ACGT", dtype=np.uint8)
    return [lut[np.clip(row, 0, 3)].tobytes().decode("ascii") for row in arr]


def auroc_score(y_true, y_score):
    """Exact AUROC via rank statistic (pure NumPy, zero sklearn dependency)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    # Handle ties with average ranks
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pearson_r(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------- 1. Autoregressive DNA Generator (G_E2E)

class _CausalDilatedBlock(nn.Module):
    """Strictly causal dilated residual block using per-timestep LayerNorm (zero future leakage!)."""
    def __init__(self, ch, kernel_size=5, dilation=1, dropout=0.05):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(ch, ch, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 1)
        self.norm = nn.LayerNorm(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, C, L)
        h = F.pad(x, (self.pad, 0))
        h = self.conv1(h)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(h)
        h = self.drop(self.conv2(h))
        return x + h


class AutoregressiveDNAGenerator(nn.Module):
    """Causal dilated residual 1D-CNN DNA language model G_E2E.

    Learns P(x_t | x_<t, t) directly from real training sequences (with sinusoidal position
    encoding so it can also learn TSS / anchor-specific positioning!). Receptive field > 60 bp.
    """
    def __init__(self, hidden=64, max_len=256):
        super().__init__()
        self.emb = nn.Embedding(5, hidden)  # 0..3 = A,C,G,T; 4 = BOS
        self.pos_emb = nn.Embedding(max_len + 2, hidden)
        self.blocks = nn.ModuleList([
            _CausalDilatedBlock(hidden, kernel_size=5, dilation=d)
            for d in (1, 2, 4, 8, 16)
        ])
        self.head = nn.Conv1d(hidden, 4, 1)

    def forward(self, x_in):
        # x_in: (B, L) long tensor with BOS=4 at pos 0, then x_0..x_{L-2}
        B, L = x_in.shape
        pos = torch.arange(L, device=x_in.device).unsqueeze(0)
        h = self.emb(x_in) + self.pos_emb(pos)
        h = h.transpose(1, 2)  # (B, C, L)
        for blk in self.blocks:
            h = blk(h)
        logits = self.head(h).transpose(1, 2)  # (B, L, 4)
        return logits

    @torch.no_grad()
    def sample(self, n, length, seed=0, batch_size=512, temperature=1.0, device=None):
        self.eval()
        dev = device or next(self.parameters()).device
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        all_out = []
        rem = int(n)
        while rem > 0:
            bs = min(batch_size, rem)
            seq = torch.full((bs, length + 1), 4, dtype=torch.long, device=dev)
            for t in range(length):
                logits = self.forward(seq[:, : t + 1])[:, -1, :] / max(float(temperature), 1e-3)
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                seq[:, t + 1] = nxt
            all_out.append(seq[:, 1:].cpu().numpy())
            rem -= bs
        arr = np.concatenate(all_out, axis=0)
        return decode_indices(arr)


def train_e2e_generator(
    train_seqs,
    val_seqs,
    hidden=64,
    epochs=18,
    batch_size=128,
    lr=3e-3,
    seed=0,
    device=None,
):
    """Train G_E2E on train_seqs with early-stopped best checkpoint on val_seqs."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    tr_idx = encode_indices(train_seqs)
    va_idx = encode_indices(val_seqs)
    L = tr_idx.shape[1]

    def _make_xy(arr):
        bos = np.full((len(arr), 1), 4, dtype=np.int64)
        xin = np.concatenate([bos, arr[:, :-1]], axis=1)
        return torch.from_numpy(xin), torch.from_numpy(arr)

    x_tr, y_tr = _make_xy(tr_idx)
    x_va, y_va = _make_xy(va_idx)

    model = AutoregressiveDNAGenerator(hidden=hidden, max_len=L + 4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_loss = float("inf")
    best_state = None
    N = len(x_tr)
    rng = np.random.default_rng(seed)

    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        for a in range(0, N, batch_size):
            idx = perm[a : a + batch_size]
            xb = x_tr[idx].to(dev)
            yb = y_tr[idx].to(dev)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, 4), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_losses = []
            for a in range(0, len(x_va), batch_size):
                xb = x_va[a : a + batch_size].to(dev)
                yb = y_va[a : a + batch_size].to(dev)
                va_losses.append(float(F.cross_entropy(model(xb).reshape(-1, 4), yb.reshape(-1)).item()))
            va_loss = float(np.mean(va_losses))
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {"val_nll_nats": best_loss, "val_bits_per_bp": best_loss / math.log(2.0)}


# --------------------------------------------------------------------------- 2. Dilated Sequence Critic (D_AI)

class _DilatedResBlock(nn.Module):
    def __init__(self, ch, kernel_size=5, dilation=1, dropout=0.1):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, ch)
        self.norm2 = nn.GroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = F.gelu(self.norm2(self.conv2(h)))
        return x + h


class DilatedSequenceNet(nn.Module):
    """Dilated residual 1D-CNN for both binary discrimination (D_AI) and regression (f_BB1).

    When stranded=False, applies exact reverse-complement averaging.
    When stranded=True, includes normalized positional coordinate channel so TSS/anchor offsets
    are directly visible.
    """
    def __init__(self, hidden=48, stranded=False, dropout=0.1):
        super().__init__()
        self.stranded = bool(stranded)
        in_ch = 5 if self.stranded else 4
        self.stem = nn.Conv1d(in_ch, hidden, kernel_size=11, padding=5)
        self.blocks = nn.ModuleList([
            _DilatedResBlock(hidden, kernel_size=5, dilation=d, dropout=dropout)
            for d in (1, 2, 4, 8)
        ])
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def _forward_one(self, x):
        # x: (B, 4, L)
        if self.stranded:
            B, _, L = x.shape
            pos = torch.linspace(-1.0, 1.0, L, device=x.device, dtype=x.dtype).view(1, 1, L).expand(B, 1, L)
            h = torch.cat([x, pos], dim=1)
        else:
            h = x
        h = F.gelu(self.stem(h))
        for blk in self.blocks:
            h = blk(h)
        pooled = torch.cat([h.mean(dim=-1), h.max(dim=-1).values], dim=-1)
        return self.head(pooled).squeeze(-1)

    def forward(self, x):
        if self.stranded:
            return self._forward_one(x)
        x_rc = torch.flip(x, dims=[1, 2])
        return 0.5 * (self._forward_one(x) + self._forward_one(x_rc))


class MultiScaleExpressionNet(nn.Module):
    """Second diverse black-box sequence-to-expression architecture (f_BB2) for 2-BB triage.

    Uses multi-scale parallel motif filters (k=5, 9, 15) + soft attention pooling + pairwise
    channel interaction MLP (distinct inductive bias from dilated ResNet f_BB1).
    """
    def __init__(self, hidden=36, stranded=False, dropout=0.1):
        super().__init__()
        self.stranded = bool(stranded)
        in_ch = 5 if self.stranded else 4
        self.c5 = nn.Conv1d(in_ch, hidden, 5, padding=2)
        self.c9 = nn.Conv1d(in_ch, hidden, 9, padding=4)
        self.c15 = nn.Conv1d(in_ch, hidden, 15, padding=7)
        tot = hidden * 3
        self.mix = nn.Sequential(
            nn.Conv1d(tot, hidden * 2, 3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden * 2, hidden * 2, 5, padding=4, dilation=2),
            nn.GELU(),
        )
        self.attn = nn.Conv1d(hidden * 2, 1, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden * 4, hidden * 2),
            nn.GELU(),
            nn.Linear(hidden * 2, 1),
        )

    def _forward_one(self, x):
        if self.stranded:
            B, _, L = x.shape
            pos = torch.linspace(-1.0, 1.0, L, device=x.device, dtype=x.dtype).view(1, 1, L).expand(B, 1, L)
            h_in = torch.cat([x, pos], dim=1)
        else:
            h_in = x
        h = torch.cat([F.gelu(self.c5(h_in)), F.gelu(self.c9(h_in)), F.gelu(self.c15(h_in))], dim=1)
        h = self.mix(h)
        w = F.softmax(self.attn(h), dim=-1)
        p_attn = (h * w).sum(dim=-1)
        p_max = h.max(dim=-1).values
        return self.head(torch.cat([p_attn, p_max], dim=-1)).squeeze(-1)

    def forward(self, x):
        if self.stranded:
            return self._forward_one(x)
        x_rc = torch.flip(x, dims=[1, 2])
        return 0.5 * (self._forward_one(x) + self._forward_one(x_rc))


def train_critic(
    pos_train,
    neg_train,
    pos_val,
    neg_val,
    pos_test=None,
    neg_test=None,
    stranded=False,
    hidden=48,
    epochs=14,
    batch_size=128,
    lr=2e-3,
    seed=0,
    device=None,
):
    """Train DilatedSequenceNet critic (1 = pos / real / E2E, 0 = neg / bio)."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    def _pack(p_s, n_s):
        X = np.concatenate([encode_onehot(p_s), encode_onehot(n_s)], axis=0)
        y = np.concatenate([np.ones(len(p_s), dtype=np.float32), np.zeros(len(n_s), dtype=np.float32)])
        return torch.from_numpy(X), torch.from_numpy(y)

    x_tr, y_tr = _pack(pos_train, neg_train)
    x_va, y_va = _pack(pos_val, neg_val)

    model = DilatedSequenceNet(hidden=hidden, stranded=stranded).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_auc = -1.0
    best_state = None
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def _eval_scores(X_t):
        model.eval()
        out = []
        for a in range(0, len(X_t), 256):
            out.append(torch.sigmoid(model(X_t[a : a + 256].to(dev))).cpu().numpy())
        return np.concatenate(out)

    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(len(x_tr))
        for a in range(0, len(x_tr), batch_size):
            idx = perm[a : a + batch_size]
            xb, yb = x_tr[idx].to(dev), y_tr[idx].to(dev)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        va_sc = _eval_scores(x_va)
        va_auc = auroc_score(y_va.numpy(), va_sc)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()

    info = {"val_auroc": float(best_auc)}
    if pos_test is not None and neg_test is not None:
        x_te, y_te = _pack(pos_test, neg_test)
        te_sc = _eval_scores(x_te)
        info["test_auroc"] = float(auroc_score(y_te.numpy(), te_sc))
    return model, info


def critic_attributions(model, seqs, batch_size=128, device=None):
    """Compute signed per-position (gradient * input) attributions and probabilities from D_AI.

    Returns (probs (N,), attr_4xL (N, 4, L), pos_importance (N, L)).
    """
    dev = torch.device(device or next(model.parameters()).device)
    model.eval()
    X = encode_onehot(seqs)
    probs_all, attr_all = [], []
    for a in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[a : a + batch_size]).to(dev).requires_grad_(True)
        logits = model(xb)
        probs = torch.sigmoid(logits)
        logits.sum().backward()
        # Mean-centered gradient * input (simplex-invariant attribution)
        grad = xb.grad - xb.grad.mean(dim=1, keepdim=True)
        att = (grad * xb).detach().cpu().numpy()
        probs_all.append(probs.detach().cpu().numpy())
        attr_all.append(att)
    probs = np.concatenate(probs_all)
    attr = np.concatenate(attr_all, axis=0)
    pos_imp = attr.sum(axis=1)  # signed importance at actual base per position
    return probs, attr, pos_imp


# --------------------------------------------------------------------------- 3. Fast 6-mer Logistic Critic (D_kmer)

def _kmer_matrix(seqs, k=6, stranded=False):
    idx = encode_indices(seqs)
    N, L = idx.shape
    dim = 4 ** k
    mult = 4 ** np.arange(k - 1, -1, -1, dtype=np.int64)
    X = np.zeros((N, dim), dtype=np.float32)
    win = np.lib.stride_tricks.sliding_window_view(idx, k, axis=1)  # (N, L-k+1, k)
    codes = (win * mult[None, None, :]).sum(axis=2)  # (N, W_n)
    rows = np.repeat(np.arange(N), codes.shape[1])
    np.add.at(X, (rows, codes.ravel()), 1.0)
    if not stranded:
        rc = 3 - idx[:, ::-1]
        win_rc = np.lib.stride_tricks.sliding_window_view(rc, k, axis=1)
        codes_rc = (win_rc * mult[None, None, :]).sum(axis=2)
        np.add.at(X, (rows, codes_rc.ravel()), 1.0)
    # Normalize per sequence
    X /= max(L - k + 1, 1)
    return X


def evaluate_kmer_critic(pos_train, neg_train, pos_test, neg_test, k=6, stranded=False, l2=1.0, steps=120):
    """Fast GPU/CPU L2-regularized k-mer logistic critic returning test AUROC & top enriched k-mers."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr = np.concatenate([_kmer_matrix(pos_train, k, stranded), _kmer_matrix(neg_train, k, stranded)], axis=0)
    y_tr = np.concatenate([np.ones(len(pos_train), dtype=np.float32), np.zeros(len(neg_train), dtype=np.float32)])
    X_te = np.concatenate([_kmer_matrix(pos_test, k, stranded), _kmer_matrix(neg_test, k, stranded)], axis=0)
    y_te = np.concatenate([np.ones(len(pos_test), dtype=np.float32), np.zeros(len(neg_test), dtype=np.float32)])

    # Standardize columns on train split only
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd

    xt = torch.from_numpy(X_tr).to(dev)
    yt = torch.from_numpy(y_tr).to(dev)
    w = nn.Parameter(torch.zeros(X_tr.shape[1], device=dev))
    b = nn.Parameter(torch.zeros(1, device=dev))
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        logits = xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt) + 0.5 * (l2 / len(xt)) * (w * w).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        te_sc = torch.sigmoid(torch.from_numpy(X_te).to(dev) @ w + b).cpu().numpy()
        w_np = w.detach().cpu().numpy()
    auc = auroc_score(y_te, te_sc)
    top_idx = np.argsort(-w_np)[:10]
    top_kmers = [
        ("".join("ACGT"[(int(i) >> (2 * (k - 1 - j))) & 3] for j in range(k)), float(w_np[i]))
        for i in top_idx
    ]
    return {"test_auroc": float(auc), "top_pos_kmers": top_kmers}


# --------------------------------------------------------------------------- 4. Expression Predictors (f_BB1 & f_BB2)

def train_expression_model(
    model,
    train_seqs,
    train_y,
    val_seqs,
    val_y,
    epochs=20,
    batch_size=128,
    lr=2.5e-3,
    seed=0,
    device=None,
):
    """Train a sequence-to-expression neural network (MSE loss) with val early stopping."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = model.to(dev)

    x_tr = torch.from_numpy(encode_onehot(train_seqs))
    y_tr = torch.from_numpy(np.asarray(train_y, dtype=np.float32))
    x_va = torch.from_numpy(encode_onehot(val_seqs))
    y_va = np.asarray(val_y, dtype=np.float64)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)

    best_mse = float("inf")
    best_state = None
    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(len(x_tr))
        for a in range(0, len(x_tr), batch_size):
            idx = perm[a : a + batch_size]
            xb, yb = x_tr[idx].to(dev), y_tr[idx].to(dev)
            loss = F.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        pred_va = predict_expression(model, val_seqs, device=dev)
        mse = float(np.mean((pred_va - y_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return model, {"val_mse": best_mse, "val_r": pearson_r(y_va, predict_expression(model, val_seqs, device=dev))}


@torch.no_grad()
def predict_expression(model, seqs, batch_size=256, device=None):
    dev = torch.device(device or next(model.parameters()).device)
    model.eval()
    X = encode_onehot(seqs)
    preds = []
    for a in range(0, len(X), batch_size):
        preds.append(model(torch.from_numpy(X[a : a + batch_size]).to(dev)).cpu().numpy())
    return np.concatenate(preds).astype(np.float64)


# --------------------------------------------------------------------------- 5. Residual Black-Box Hunter (r_BB)

def train_residual_hunter(
    train_seqs,
    train_y,
    bio_train_pred,
    val_seqs,
    val_y,
    bio_val_pred,
    test_seqs,
    test_y,
    bio_test_pred,
    binary=False,
    stranded=False,
    hidden=48,
    epochs=14,
    batch_size=128,
    lr=2e-3,
    seed=0,
    device=None,
):
    """Black-Box Residual Hunter r_BB(X): directly measures whether the black box is EMPTY.

    - Regression (binary=False): trains DilatedSequenceNet r_BB(X) to predict residual
      `y - f_bio(X)` on train split (early-stopped on val residual MSE). Reports:
        * residual_test_r2: R^2(y_test - f_bio(X_test), r_BB(X_test)) -> 0.0 when black box is empty!
        * residual_test_r:  Pearson r of residual predictions
        * bio_only_test_r vs bio_plus_residual_test_r
    - Binary (binary=True): trains r_BB(X) as an additive logit residual on top of frozen
      biophysical logits `logit(f_bio(X))` under BCEWithLogitsLoss. Reports:
        * residual_delta_auroc: AUROC(bio_logit + r_BB) - AUROC(bio_logit) -> 0.0 when empty!
        * bio_only_test_auroc vs bio_plus_residual_test_auroc

    Returns (r_bb_model, metrics_dict).
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    model = DilatedSequenceNet(hidden=hidden, stranded=stranded).to(dev)
    x_tr = torch.from_numpy(encode_onehot(train_seqs))
    x_va = torch.from_numpy(encode_onehot(val_seqs))
    x_te = torch.from_numpy(encode_onehot(test_seqs))
    y_tr = np.asarray(train_y, dtype=np.float64)
    y_va = np.asarray(val_y, dtype=np.float64)
    y_te = np.asarray(test_y, dtype=np.float64)
    b_tr = np.asarray(bio_train_pred, dtype=np.float64)
    b_va = np.asarray(bio_val_pred, dtype=np.float64)
    b_te = np.asarray(bio_test_pred, dtype=np.float64)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)

    def _safe_logit(p):
        p = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(p / (1.0 - p))

    if not binary:
        res_tr = torch.from_numpy((y_tr - b_tr).astype(np.float32))
        res_va = y_va - b_va
        res_te = y_te - b_te
        best_val = float("inf")
        best_state = None
        for _ in range(epochs):
            model.train()
            perm = rng.permutation(len(x_tr))
            for a in range(0, len(x_tr), batch_size):
                idx = perm[a : a + batch_size]
                loss = F.mse_loss(model(x_tr[idx].to(dev)), res_tr[idx].to(dev))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            va_p = predict_expression(model, val_seqs, device=dev)
            mse = float(np.mean((va_p - res_va) ** 2))
            if mse < best_val:
                best_val = mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        model.eval()
        te_res_pred = predict_expression(model, test_seqs, device=dev)
        var_res = float(np.var(res_te))
        res_r2 = 1.0 - float(np.mean((res_te - te_res_pred) ** 2) / max(var_res, 1e-12)) if var_res > 1e-12 else 0.0
        # Fraction of TOTAL target variance still captured by black-box residual
        total_var = float(np.var(y_te))
        bio_mse = float(np.mean((y_te - b_te) ** 2))
        joint_mse = float(np.mean((y_te - (b_te + te_res_pred)) ** 2))
        frac_var_left = max(0.0, (bio_mse - joint_mse) / max(total_var, 1e-12))
        return model, {
            "task": "regression",
            "residual_test_r2": round(res_r2, 4),
            "residual_test_r": round(pearson_r(res_te, te_res_pred), 4),
            "blackbox_var_fraction_remaining": round(frac_var_left, 4),
            "bio_only_test_r": round(pearson_r(y_te, b_te), 4),
            "bio_plus_residual_test_r": round(pearson_r(y_te, b_te + te_res_pred), 4),
        }
    else:
        log_tr = torch.from_numpy(_safe_logit(b_tr).astype(np.float32))
        log_va = _safe_logit(b_va)
        log_te = _safe_logit(b_te)
        y_tr_t = torch.from_numpy(y_tr.astype(np.float32))
        best_auc = -1.0
        best_state = None
        for _ in range(epochs):
            model.train()
            perm = rng.permutation(len(x_tr))
            for a in range(0, len(x_tr), batch_size):
                idx = perm[a : a + batch_size]
                logits = log_tr[idx].to(dev) + model(x_tr[idx].to(dev))
                loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[idx].to(dev))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            va_delta = predict_expression(model, val_seqs, device=dev)
            auc = auroc_score(y_va, 1.0 / (1.0 + np.exp(-np.clip(log_va + va_delta, -30, 30))))
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        model.eval()
        te_delta = predict_expression(model, test_seqs, device=dev)
        bio_auc = auroc_score(y_te, b_te)
        joint_auc = auroc_score(y_te, 1.0 / (1.0 + np.exp(-np.clip(log_te + te_delta, -30, 30))))
        return model, {
            "task": "binary",
            "bio_only_test_auroc": round(bio_auc, 4),
            "bio_plus_residual_test_auroc": round(joint_auc, 4),
            "residual_delta_auroc": round(joint_auc - bio_auc, 4),
        }
