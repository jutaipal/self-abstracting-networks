# Honest Self-Audit & Remaining Open Frontier Walls (Reasoning-Blocked Discovery)

## Honest Self-Audit: Prior Pilot vs. Real Reasoning Walls
- **Were our earlier `HSS-GraphLang` Exp. 1–6 benchmarks hidden behind Turing or Gödel?** **No.** They were clean architectural verifications of signed nerve graphs, linear-in-rate diffusion, and 2-reaction SIR. Classical undecidability did not block them; the only genuine failure modes uncovered there were the zero-noise RK4 discretization trap (`sigma = 0`) and ambient high-$d$ collapse (`F33`).
- **What IS genuinely blocked by `reasoning_helper` failure modes (`F43` Reasoning Walls, NOT Turing/Gödel and NOT Information Walls)?** Our new 3-challenge suite demonstrates concrete regimes where standard ML, naive nonlinear-first pipelines, post-transform debiasing, OFAT residual screeners, global interaction regressions, Gaussian OLS, and uniform active sampling **fail severely or collapse to `R^2 ≈ 0`**, while removing the exact `reasoning_helper` error (`F46`, `F06+F34+F45`, `F44+F47`) unlocks recovery with `0/5` null false positives.

## Honest Remaining Frontier Walls
1. **BBP Phase-Transition Information Wall in F46 (True Information Wall vs. Reasoning Wall, `F43`):**
   - In Challenge 1 (`F46`), raw-space Marchenko–Pastur background hypersphere subtraction recovers `R^2 = 0.887` at `d = 512` (vs `-0.002` naive, `0.066` post-debias, `0.259` MLP) *because* the rank-3 signal singular values exceed the Baik–Ben Arous–Péché (BBP) spectral threshold $\sigma(\sqrt{N} + \sqrt{d})$.
   - **Honest limit:** When signal singular values fall *below* the BBP edge (as we saw on our very first test run where a weak 3rd coordinate dropped below the MP edge at `d = 256`!), NO unsupervised spectral estimator on $X$ alone can separate it without cross-graph anchors or additional samples — a genuine **Information Wall (`F43`)** rather than a reasoning error.
2. **Non-Euclidean / Nonlinear Background Noise Manifolds (`F46` Beyond Isotropic Shells):**
   - Our Gavish–Donoho MP subtraction handles isotropic Gaussian background hyperspheres $\eta \sim \mathcal{N}(0, \sigma^2 I_d)$. Correlated / heteroscedastic colored noise requires whitening against a matched empty/blank-control covariance (`F03` blank-plate calibration) before raw subtraction.
3. **Higher-Order ($k \ge 3$) & Non-Axis-Aligned Rare Pockets (`F06 + F34`):**
   - Challenge 2 screens all $\binom{p}{2}$ 2D localization subspaces and $\binom{p}{2}$ pairwise interactions (paying the full F11 multiplicity tax $\log(\binom{p}{2}^2)$). Scaling to $k \ge 3$-way interactions or rotated latent pockets in high $p$ requires wide balanced experimental designs (`F41`) or contrastive subspace discovery.
4. **Consecutive Burst Glitches in F44 Heavy-Tail Trajectories:**
   - Our 3-point temporal median despiker eliminates isolated heavy-tailed glitches before $1/\Delta t$ differentiation (`37.8% → 3.14%` error). Multi-step consecutive sensor blackouts/bursts require wider Hampel / Kalman-Student-$t$ smoothers.
5. **Cold-Start Discovery of Tiny Support (`p < 0.01`) in F47:**
   - F47's 50/50 boundary targeting (`0.976` bits/query, `4×` sample efficiency) requires the initial wide pilot screen (`F41`) to land at least ~3–5 hits inside the rare region first; before the first hit, space-filling low-discrepancy / Latin-hypercube designs are strictly required.
