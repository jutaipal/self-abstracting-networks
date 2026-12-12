"""Toy closed-network abstraction: local circuit distillation and MDL selection.
Run: python dream_rewire.py. Requires numpy and torch.
"""
import math
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)

def run(seed=7):
    torch.manual_seed(seed)
    d, m, n = 12, 8, 64
    # Synthetic ground truth: two shared latent variables, unknown to learner.
    u = torch.linalg.qr(torch.randn(d, 2)).Q
    v = torch.randn(2, m) * 0.9
    truth = lambda x: torch.tanh(x @ u @ v)
    x = torch.randn(n, d)
    y = truth(x) + .12 * torch.randn(n, m)
    old = nn.Linear(d, m, bias=False)
    opt = torch.optim.Adam(old.parameters(), lr=.035)
    for _ in range(500):
        loss = (old(x).tanh() - y).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    old.requires_grad_(False)
    # Disconnect external observations. Only the frozen local circuit is read.
    del x, y
    # Gaussian noise injected at boundary neurons; independent dream validation.
    dream = torch.randn(4096, d)
    probe = torch.randn(4096, d)
    target = old(dream).tanh()
    ref = old(probe).tanh()
    # Approximate two-part MDL: 8 bits per weight, 8 per active neuron,
    # Gaussian residual code on a fixed budget of 64 dream observations.
    # sigma and sample budget are explicit hyperparameters, not fitted to test data.
    sigma, budget = .12, 64
    def score(pred, weights, neurons):
        mse = (pred-ref).square().mean().item()
        return 8*(weights+neurons) + budget*m*mse/(2*sigma**2*math.log(2)), mse
    base = score(ref, d*m, 0)[0]
    rows = [(0, d*m, 0, base, 0., None)]
    for r in range(1, min(d,m)+1):
        # Recruit reserve neurons with random weights; no SVD or true latent factors.
        candidate = nn.Sequential(nn.Linear(d,r,bias=False),nn.Linear(r,m,bias=False))
        optimizer = torch.optim.Adam(candidate.parameters(), lr=.025)
        for step in range(650):
            ids = torch.randint(len(dream),(256,))
            loss = (candidate(dream[ids]).tanh()-target[ids]).square().mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        candidate.requires_grad_(False)
        cost, mse = score(candidate(probe).tanh(), r*(d+m), r)
        rows.append((r,r*(d+m),r,cost,mse,candidate))
    winner = min(rows,key=lambda row: row[3])
    # Only now use independent external test sequences, for evaluation only.
    test = torch.randn(20000,d)
    actual = truth(test)
    original = old(test).tanh()
    new = original if winner[-1] is None else winner[-1](test).tanh()
    print('rank  weights  new_nodes  MDL_bits  dream_RMSE')
    for r,w,h,c,e,_ in rows: print(f'{r:4d} {w:8d} {h:10d} {c:9.1f} {e**.5:11.4f}')
    print(f'Selected rank: {winner[0]} (0 = original)')
    print(f'Test RMSE vs truth: original {(original-actual).square().mean().sqrt():.5f}; compressed {(new-actual).square().mean().sqrt():.5f}')
    print('Crossfade (alpha, dream RMSE vs old):')
    if winner[-1] is not None:
        for a in np.linspace(0,1,5):
            out=(1-a)*ref+a*winner[-1](probe).tanh()
            print(f'{a:.2f} {(out-ref).square().mean().sqrt():.5f}')
    return winner[0], (original-actual).square().mean().sqrt().item(), (new-actual).square().mean().sqrt().item()

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 7)
