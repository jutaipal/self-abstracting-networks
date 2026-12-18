# MR-TRAP v2

[New learned contrast tests, results and reproduction](CONTRASTS.md)

The published v1 benchmark capped 17 possible insertions at eight. Exact
enumeration (python check_legacy.py) gives 6.21% overflow and P(R | A) =
0.486664. The original results below are descriptive for v1 only. Its
exact-balance and asymptotic claims are withdrawn.

Version 2 uses 17 slots of eight bases, 136 bases total. Latent insertion
indicators are independent and the signs balance in population. For each
child its sign is independent of its presence and has mean zero. Other
terms do not induce covariance with that child, including the A1-dependent
B terms because R is fair. This statement concerns independent latent
indicators. Observed words can also occur incidentally, and sampling
fluctuations remain. The changed length also changes the incidental match
rate and CNN positional parameters. Do not combine the two versions.

Run python trap.py 71001 24000 and python models.py 71001 24000 for v2.
Outputs use a v2_ prefix. Selected identities in models.py are not
intervention recoveries. The screen diagnostic uses supplied context
masks, while the conditional model searches for them.

## Historical v1 results and original interpretation (superseded)

# MR-TRAP: a staircase benchmark, and what it actually traps

MR001's difficulty is signal strength, so the gap closes with more data. A benchmark that tests
*structure* instead needs terms that stay invisible to marginal screening at any sample size while
remaining learnable in principle. MR-TRAP plants balanced gates:

| level | motifs | contribution | marginal correlation |
|---|---|---|---|
| 0 | R | `beta_R * R` | visible |
| 1 | A1..A4 | `gamma_j * A_j * (2R - 1)` | exactly zero |
| 2 | B1..B4 | `delta_k * B_k * (2(R XOR A1) - 1)` | exactly zero, and still zero inside R=1 |
| control | C1..C4 | ordinary main effects | visible |
| null | Z1..Z4 | none | false-positive check |

`trap.py` reports each identity's rank among all 8192 canonical 7-mers under four views
(`screening_SEED.tsv`). Seed 71001, n=24000:

| view | R | A1..A4 | B1..B4 | C1..C4 | Z1..Z4 |
|---|---|---|---|---|---|
| marginal | 0 | 229, 2229, 853, 1555 | 707, 1338, 2549, 4950 | 2, 3, 4, 1 | 2980, 1831, 5589, 4298 |
| residual on R | 8001 | 194, 4929, 1741, 3302 | 2205, 3108, 5425, 6412 | 0, 2, 3, 1 | 3868, 2530, 6954, 2655 |
| condition R=1 | - | 0, 8, 10, 5 | 568, 820, 436, 1483 | 12, 14, 17, 13 | 1037, 532, 6424, 5073 |
| condition R=1, A1=0 | - | - | 5, 4, 2, 6 | 8, 9, 10, 7 | 6110, 7631, 487, 989 |

A and B are indistinguishable from the nulls both marginally and after residualising on R: a
balanced gate keeps its +/- symmetry, so residual screening never sees the child. Conditioning on
the parent puts them in the top ten. Each level therefore requires the level above it to be used as
a *context*, not merely subtracted — the distinction between recursive discovery on residuals and
abstraction that revises the context it searches in.

## What it traps (`models.py`, seed 71001)

| method | excess MSE 24000 | 48000 | A /4 | B /4 | Z /4 |
|---|---|---|---|---|---|
| recursive64 (residual screening) | 36.31 | 36.72 | 1 | 0, then 1 | 0 |
| conditional (context-splitting prototype) | 1.13 | 1.20 | 4 | 4 | 0 |
| mini_ag (end-to-end network) | 1.25 | **0.91** | - | - | - |

Total signal variance is 43.3 and noise variance 4, so recursive residual screening explains almost
nothing beyond R and the controls, and doubling the data does not help it: the barrier is structural,
as intended. **But the end-to-end network solves the staircase**, and at 48000 beats the conditional
prototype. Balanced gating is what end-to-end learning is good at, so MR-TRAP is a trap for residual
screening rather than for holistic learning.

The useful reading is that the two failure modes are disjoint. Gradient descent fails on weak
marginal signal at small n (`../mini_ag/diagnostics/`); marginal and residual screening fail on
zero-marginal interactions at any n. A benchmark that defeats both would need rarity *and* gating
together — a gate present in a few percent of sequences, so the conditioned subpopulation is small
and the interaction is out of gradient reach — or a depth-3 staircase with no marginally visible
root to climb from.

Caveats: one seed; the conditional prototype selects about 1600 terms against recursive64's 64, so
capacity is not matched; its depth-3 search is tuned to this generator and does poorly on MR001's
pure main effects (10 to 12 of 40, see `../leakage/`).
