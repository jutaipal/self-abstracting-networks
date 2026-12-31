"""Finite-sample moment check in the intrinsic coordinates. No clustering."""
import math
import numpy as np

TRIALS = 512
M = 48
SEED = 70109
rng = np.random.default_rng(SEED)
print("d  mean(d H)   observed_sd   exact_sd   median(1/H)")
for d in (2, 8, 32, 128):
    u = rng.standard_normal((TRIALS, M, d))
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    gram = u @ u.transpose(0, 2, 1)
    i, j = np.triu_indices(M, 1)
    h = np.mean(gram[:, i, j]**2, axis=1)
    sd = np.sqrt(2*(d-1)/((d+2)*math.comb(M, 2)))
    print(f"{d:3d} {np.mean(d*h):10.6f} {np.std(d*h, ddof=1):12.6f} {sd:10.6f} {np.median(1/h):12.6f}")
    # Fixed, broad smoke checks on sample moments, not inferential intervals.
    assert abs(np.mean(d*h)-1) < 5*sd/np.sqrt(TRIALS)
    assert .8 < np.std(d*h, ddof=1)/sd < 1.2
