"""Training loop with detector-gradient feedback. Resumable, one writer per job.

The loop mirrors fit.train so the existing runner stays untouched, and adds three
things it cannot express: a suppression operator between backward and the optimizer
step, two-hit evidence from two fixed independent partitions of the training half,
and checkpointed feedback state so a long run resumes exactly where it stopped.
"""
import time
import copy
import numpy as np
import torch
from data import M, C
from models import Net, objective, onehot
from fit import tensor, batches, atomic
from feedback import Feedback, evidence, two_hit, D


@torch.no_grad()
def activations(model, x, bs, device):
    """Detector activations only, in evaluation mode."""
    out = []
    for part in batches(x, bs):
        out.append(model(onehot(tensor(part, device)))[1])
    return torch.cat(out)


@torch.no_grad()
def confirm(model, x, y, halves, bs, device):
    """Two-hit evidence. The two partitions are disjoint blocks of the training
    half, fixed before training, so confirmation never reuses the same rows."""
    stats = []
    acts = []
    for i, sl in enumerate(halves):
        z = activations(model, x[sl], bs, device)
        acts.append(z)
        stats.append(evidence(z.double(), y[sl].double(), seed=9301 + i))
    e, r = two_hit(*stats)
    return e.float(), r.float(), [tuple(t.float() for t in s) for s in stats], acts[0]


def train_feedback(job, method, cfg, arm, train_x, train_y, val_x, val_y,
                   filters, seed, observe, *, confirm_x, confirm_y,
                   lam=None, rho=.9, warm=None):
    """Fit one arm. train_y, val_y and confirm_y are already standardised.

    confirm_x and confirm_y are labelled rows the weights are never fitted to.
    They are required, with no default, because confirming on the fitting rows
    lets detectors that memorised label noise look confirmed: on permuted labels
    that confirmed about 7% of detectors where calibration allows about 0.1%.
    The two confirmation partitions are the two halves of these rows.

    Returns (effective effects b, permission gates, info). The permission gates
    are evidence only; they do not alter the fitted weights.
    """
    device = filters.device
    bs = cfg['batch']
    n = len(train_x)
    epochs = cfg['epochs']
    if lam is None:
        lam = arm['lam']
    if warm is None:
        warm = epochs // 2
    start = time.perf_counter()
    torch.manual_seed(seed + 500)
    anchor = onehot(tensor(train_x[:32], device))
    model = Net(method, filters, anchor).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    fb = Feedback(lam=lam, rho=rho, source=arm['source'], device=device)
    y = tensor(train_y, device)
    vy = tensor(val_y, device)
    # Fixed disjoint confirmation partitions of rows outside the fitting set,
    # decided before any fitting.
    m = len(confirm_x)
    if m < 2:
        raise ValueError('need at least two confirmation rows')
    cy = tensor(confirm_y, device)
    halves = (slice(0, m // 2), slice(m // 2, m))
    ck = job / 'checkpoint.pt'
    history = []
    first = 0
    best = float('inf')
    epoch_best = 0
    spent = 0.
    permission = dict(confirmed=torch.zeros(M, device=device),
                      independent=torch.zeros(M, device=device))
    if ck.exists():
        state = torch.load(ck, map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        fb.load_state_dict(state['feedback'])
        first = state['epoch']
        history = state['history']
        best = state['val']
        best_model = state['best']
        epoch_best = state['best_epoch']
        spent = state['spent']
        permission = {k: v.to(device) for k, v in state['permission'].items()}
        print('resume epoch', first, flush=True)
    for epoch in range(first, epochs):
        model.train()
        order = np.random.default_rng([seed, epoch, 912]).permutation(n)
        teach_stats = []
        losses = []
        active = epoch >= warm
        for it, idx in enumerate(batches(order, bs)):
            step = epoch * ((n + bs - 1) // bs) + it
            weight = min(1., max(0., epoch - epochs // 2 + (it + 1) / ((n + bs - 1) // bs)))
            opt.zero_grad(set_to_none=True)
            loss, stat = objective(model, onehot(tensor(train_x[idx], device)), y[idx],
                                   filters, weight, step)
            loss.backward()
            if active and fb.enabled:
                g = model.conv.weight.grad
                g.reshape(M, D).copy_(fb.apply(g.reshape(M, D)))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach() * len(idx))
            if stat is not None:
                teach_stats.append(stat)
        model.eval()
        with torch.no_grad():
            b = model.effective()
            pred = torch.cat([model(onehot(tensor(t, device)), b)[0] for t in batches(val_x, bs)])
            val = float(((vy - pred) ** 2).mean())
        if not np.isfinite(val):
            raise FloatingPointError('nonfinite validation loss')
        # Evidence and memory refresh. Every arm pays this cost so budgets match.
        e, r, parts, z = confirm(model, confirm_x, cy, halves, bs, device)
        fb.observe(z.double(), b.double(), e.double(), r.double())
        permission = dict(confirmed=e, independent=r)
        stats = torch.stack(teach_stats).mean(0).tolist() if teach_stats else [None, None]
        history.append(dict(epoch=epoch + 1, train_objective=float(sum(losses) / n), val=val,
                            profile=stats[0], hit_fraction=stats[1],
                            suppressed=active and fb.enabled,
                            confirmed=float((e > .5).sum()), independent=float((r > .5).sum()),
                            removed_fraction=fb.report()['removed_fraction']))
        if epoch + 1 in {max(1, epochs // 2), epochs}:
            observe(model, b, epoch + 1, permission)
        if val < best:
            best = val
            best_model = copy.deepcopy(model.state_dict())
            epoch_best = epoch + 1
        elapsed = time.perf_counter() - start + spent
        print(f'  epoch {epoch + 1}/{epochs} val {val:.5g} best {best:.5g} '
              f'conf {int((e > .5).sum())} ind {int((r > .5).sum())} fit {elapsed:.1f}s', flush=True)
        state = dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch + 1,
                     history=history, val=best, best=best_model, best_epoch=epoch_best,
                     spent=elapsed, feedback=fb.state_dict(),
                     permission={k: v.cpu() for k, v in permission.items()})
        atomic(ck, lambda p: torch.save(state, p))
    model.load_state_dict(best_model)
    model.eval()
    with torch.no_grad():
        b = model.effective().detach()
    info = dict(val=best, fit_s=time.perf_counter() - start + spent,
                params=sum(t.numel() for t in model.parameters()),
                best_epoch=epoch_best, history=history, steps=epochs * ((n + bs - 1) // bs),
                feedback=fb.report(),
                partition_evidence=[[float(t.mean()) for t in s] for s in parts])
    return model, b, permission, fb, info
