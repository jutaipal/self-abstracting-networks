"""Resumable deterministic training loop applying reversible feedback to detector gradients.

Reuses Net('A', ...) from benchmarks/pwm500/models.py (pure learned convolutional detectors,
no supplied PWM weights) and atomic/tensor/batches utilities from benchmarks/pwm500/fit.py.
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PWM500_DIR = HERE.parent.parent
if str(PWM500_DIR) not in sys.path:
    sys.path.insert(0, str(PWM500_DIR))

from data import M, C, W  # noqa: E402
from fit import atomic, batches, tensor  # noqa: E402
from models import Net, onehot  # noqa: E402

from feedback_op import DetectorGradientFeedback, FeedbackConfig  # noqa: E402


@torch.no_grad()
def encode_all(model: Net, x: np.ndarray, bs: int, device: torch.device) -> torch.Tensor:
    """Compute frozen detector activations Z in R^{N x M}."""
    parts = []
    for chunk in batches(x, bs):
        z, _ = model.encode(onehot(tensor(chunk, device)))
        parts.append(z)
    return torch.cat(parts, dim=0)


def train_with_feedback(
    job: Path,
    config: dict,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    seed: int,
    fb_cfg: FeedbackConfig,
    device: torch.device,
    observe: Callable[[Net, torch.Tensor, int], None],
    wiring_lambda: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Train learned convolutional detectors with optional reversible gradient feedback.

    All arms share identical initialization (torch.manual_seed(seed + 500)), identical
    per-epoch mini-batch shuffling, identical AdamW(lr=0.002) optimizer, identical gradient
    clipping (5.0), and identical epoch budgets.

    Two-hit confirmation for feedback uses the two disjoint halves (Q1, Q2) of train_x/train_y
    with cross-fitted residuals; validation, held-out confirmation (Q3, Q4), test, and probes
    never enter detector training or feedback updates.
    """
    bs = int(config['batch'])
    epochs = int(config['epochs'])
    n = len(train_x)
    half = n // 2
    if half < 2 or n - half < 2:
        raise ValueError(f'Training split too small for two disjoint feedback partitions: n={n}')

    start = time.perf_counter()
    torch.manual_seed(seed + 500)
    # Zero dummy filters ensure Net('A', ...) receives no motif prior whatsoever.
    dummy_filters = torch.zeros((2 * M, 4, W), device=device, dtype=torch.float32)
    anchor = onehot(tensor(train_x[:min(32, n)], device))
    model = Net('A', dummy_filters, anchor).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    feedback = DetectorGradientFeedback(
        num_detectors=M, channels=4, width=W, cfg=fb_cfg, device=device, dtype=torch.float32
    )

    y = tensor(train_y, device).float()
    vy = tensor(val_y, device).float()

    ck = job / 'checkpoint.pt'
    history: list[dict] = []
    fb_trace: list[dict] = []
    first_epoch = 0
    best_val = float('inf')
    best_model = copy.deepcopy(model.state_dict())
    epoch_best = 0
    spent = 0.0
    feedback_s = 0.0

    if ck.exists():
        state = torch.load(ck, map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        feedback.load_state_dict(state['feedback'])
        first_epoch = int(state['epoch'])
        history = list(state['history'])
        fb_trace = list(state['fb_trace'])
        best_val = float(state['val'])
        best_model = state['best']
        epoch_best = int(state['best_epoch'])
        spent = float(state['spent'])
        feedback_s = float(state['feedback_s'])
        print(f'  resume epoch {first_epoch}/{epochs}', flush=True)

    mid_epoch = max(1, epochs // 2)

    for epoch in range(first_epoch, epochs):
        model.train()
        order = np.random.default_rng([seed, epoch, 912]).permutation(n)
        losses = []
        suppressed_fracs = []
        raw_norms = []
        mod_norms = []

        for idx in batches(order, bs):
            opt.zero_grad(set_to_none=True)
            pred, _, _ = model(onehot(tensor(train_x[idx], device)))
            loss = F.mse_loss(pred, y[idx])
            if wiring_lambda > 0.0:
                loss = loss + wiring_lambda * model.head.weight.abs().mean()
            loss.backward()

            # Apply reversible matrix feedback to detector gradients BEFORE clipping/step.
            t_fb = time.perf_counter()
            gstat = feedback.apply_to_conv_grad(model.conv.weight)
            feedback_s += time.perf_counter() - t_fb
            suppressed_fracs.append(gstat['suppressed_frac'])
            raw_norms.append(gstat['raw_norm'])
            mod_norms.append(gstat['mod_norm'])

            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach() * len(idx))

        model.eval()
        with torch.no_grad():
            b = model.effective()
            val_pred = torch.cat([model(onehot(tensor(t, device)), b)[0] for t in batches(val_x, bs)])
            val = float(((vy - val_pred) ** 2).mean().item())
        if not np.isfinite(val):
            raise FloatingPointError('nonfinite validation loss')

        # Update feedback operator on disjoint halves (Q1, Q2) of the training split.
        t_fb = time.perf_counter()
        z_train = encode_all(model, train_x, bs, device)
        fb_stat = feedback.update_from_partitions(
            model.conv.weight,
            model.head.weight,
            z_train[:half],
            y[:half],
            z_train[half:],
            y[half:],
            active=(epoch + 1 >= fb_cfg.warmup_epochs),
        )
        feedback_s += time.perf_counter() - t_fb
        fb_stat.update(
            epoch=epoch + 1,
            mean_suppressed_frac=float(np.mean(suppressed_fracs)) if suppressed_fracs else 0.0,
            mean_raw_grad_norm=float(np.mean(raw_norms)) if raw_norms else 0.0,
            mean_mod_grad_norm=float(np.mean(mod_norms)) if mod_norms else 0.0,
        )
        fb_trace.append(fb_stat)

        history.append(dict(
            epoch=epoch + 1,
            train_objective=float((torch.stack(losses).sum() / n).item()),
            val=val,
            suppressed_frac=fb_stat['mean_suppressed_frac'],
            q_trace=fb_stat['q_trace'],
            confirmed_count=fb_stat['confirmed_count'],
            protected_count=fb_stat['protected_count'],
        ))

        if epoch + 1 in {mid_epoch, epochs}:
            observe(model, b, epoch + 1)
            tag = 'mid' if epoch + 1 == mid_epoch and mid_epoch != epochs else 'final'
            atomic(job / f'model_{tag}.pt', lambda p: torch.save(model.state_dict(), p))

        if val < best_val:
            best_val = val
            best_model = copy.deepcopy(model.state_dict())
            epoch_best = epoch + 1

        elapsed = time.perf_counter() - start + spent
        print(
            f'  epoch {epoch + 1}/{epochs} val {val:.5g} best {best_val:.5g} '
            f'Q_tr {fb_stat["q_trace"]:.3f} conf {int(fb_stat["confirmed_count"])} '
            f'prot {int(fb_stat["protected_count"])} sup {fb_stat["mean_suppressed_frac"]:.3f} '
            f'fit {elapsed:.1f}s',
            flush=True,
        )

        state = dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            feedback=feedback.state_dict(),
            epoch=epoch + 1,
            history=history,
            fb_trace=fb_trace,
            val=best_val,
            best=best_model,
            best_epoch=epoch_best,
            spent=elapsed,
            feedback_s=feedback_s,
        )
        atomic(ck, lambda p: torch.save(state, p))

    total_fit_s = time.perf_counter() - start + spent
    info = dict(
        val=best_val,
        final_val=history[-1]['val'] if history else best_val,
        fit_s=total_fit_s,
        feedback_s=feedback_s,
        params=sum(t.numel() for t in model.parameters()),
        best_epoch=epoch_best,
        steps=epochs * ((n + bs - 1) // bs),
        epochs=epochs,
        history=history,
        feedback_mode=fb_cfg.mode,
    )
    return info, fb_trace
