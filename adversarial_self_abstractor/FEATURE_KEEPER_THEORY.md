# Feature-Keeper Self-Abstraction: Theory & Integration Blueprint

> **Machine-checked proofs:** Part 7 of [`particular/music_demo/proofs/WormholeTheory.lean`](particular/music_demo/proofs/WormholeTheory.lean) (`28` constructive Lean 4.16.0 theorems total, `-DwarningAsError=true`, `0` errors, `0` warnings, `0` `sorry`, constructive axioms `[propext, Quot.sound]` only).
> **Implementation:** [`feature_keeper.py`](feature_keeper.py) · **Unit tests:** [`test_feature_keeper.py`](test_feature_keeper.py) · **Real-world benchmark:** [`exp_feature_keeper_cases.py`](particular/music_demo/exp_feature_keeper_cases.py).

---

## 1. Core Principle: MaxEnt Feature-Keeper as the Dual of Model Subtraction

In supervised prediction ($Y \mid X$), subtracting $M_l(x)$ from scalar $y$ isolates orthogonal residuals. In **unsupervised self-abstraction** of structured objects $x \sim P$ (DNA genomes, music scores, images), literal subtraction $x - \hat{x}$ breaks domain validity and creates misaligned "anti-cat" dipole ghosts.

The **Feature-Keeper** replaces subtraction with **Maximum-Entropy (MaxEnt) I-projection**. Given the Crystal features $\mathcal{F}_l = \{\phi_1, \dots, \phi_k\}$ extracted in Layers $1 \dots l$, define the Layer-$l$ Feature-Keeper null $Q_l$ as:

$$Q_l = \arg\max_{Q} H(Q) \quad \text{subject to} \quad \mathbb{E}_Q[\phi_j] = \mathbb{E}_P[\phi_j] \;\; (\forall j \in \mathcal{F}_l)$$

Its unique solution is the exponential-family (Gibbs) distribution:

$$Q_l(x) = \frac{1}{Z(\theta^{(l)})} \exp\!\left(\sum_{j \in \mathcal{F}_l} \theta_j^{(l)} \phi_j(x)\right)$$

where $\theta^{(l)} = \arg\min_\theta D_{\text{KL}}(P \,\|\, Q_\theta)$ is **identical to the convex Joint Back-Solve across Layers $1 \dots l$**.

---

## 2. Five Formal Guarantees (Machine-Checked in `WormholeTheory.lean` Part 7)

1. **Pythagorean KL Decomposition (`feature_keeper_pythagorean_decomposition`):** Adding feature $\psi$ ($\mathcal{F}_{l+1} = \mathcal{F}_l \cup \{\psi\}$) decomposes remaining structure without distortion:
   $$D_{\text{KL}}(P \,\|\, Q_l) = D_{\text{KL}}(P \,\|\, Q_{l+1}) + D_{\text{KL}}(Q_{l+1} \,\|\, Q_l)$$
   Every sample $x' \sim Q_l$ is a valid object in the original domain (legal DNA bases, legal notes, valid states), and Autoseed excess $E_l(\psi) = \mathbb{E}_P[\psi] - \mathbb{E}_{Q_l}[\psi]$ gives the exact 1-step Fisher/MDL bit gain $N \cdot E_l(\psi)^2 / (2 \ln 2 \cdot \operatorname{Var}_{Q_l}(\psi \mid \mathcal{F}_l))$.
2. **Automatic Shadow Cancellation (`feature_keeper_shadow_cancellation`):** Any affine shadow $\psi = a \phi + b$ of a kept feature $\phi \in \mathcal{F}_l$ automatically has $\mathbb{E}_P[\psi] - \mathbb{E}_{Q_l}[\psi] = 0$ without destructive masking.
3. **Independent-Pair Cancellation & Epistasis Certification (`feature_keeper_independent_pair_zero_excess`):** If $A, B \in \mathcal{F}_1$ act independently, they co-occur at the exact same rate in $Q_1$ as in $P$ ($\text{excess} = 0$). Non-zero pair excess over $Q_1$ **certifies genuine epistasis** ($\operatorname{Cov}_P(A, B) \ne 0$). Type-II pure XOR dimers (zero marginal effects) remain absent from $Q_1$ and show full excess on Layer 2.
4. **Entropy–Generativity Tradeoff (`feature_keeper_entropy_generativity_tradeoff`):** Every accepted layer consumes generative entropy $H(Q_{l+1}) = H(Q_l) - D_{\text{KL}}(Q_{l+1} \,\|\, Q_l)$. Stopping at the conformal MDL floor preserves maximal generative entropy $H(Q_{L^*})$ so $x' \sim Q_{L^*}$ rebuilds genuinely **new similar pieces** ($2^{H(Q_{L^*})}$ typical members) rather than freezing onto exact copies of the training data.
5. **Kolmogorov Minimal Sufficient Statistic Stopping (`feature_keeper_stopping_certifies_indistinguishability`):** Halting when no candidate in class $\mathcal{C}$ exceeds the conformal FWER + MDL threshold $\tau$ certifies $Q_{L^*}$ as $\tau$-indistinguishable from $P$ across $\mathcal{C}$. Pointwise deviation $-\log_2 Q_{L^*}(x) - H(Q_{L^*})$ and feature $z$-scores isolate what makes a specific work $x$ individually special.

---

## 3. How Feature-Keeper Integrates into `adversarial_self_abstractor`

`feature_keeper.py` provides three clean integration layers with zero duplication of existing routers:

1. **Unsupervised 1D Sequence Self-Abstraction (`CausalFeatureKeeper`):**
   - Uses an **exact causal autoregressive Feature-Keeper** $Q_l(x_t \mid x_{<t})$ ($Z = 1$ per token, exact $O(N)$ ancestral sampling, **zero MCMC mixing traps!**).
   - Peels contiguous and dyadic-gapped sequence laws layer-by-layer by scoring excess against $R$ sampled Feature-Keeper corpora $X^{(1..R)} \sim Q_{l-1}$ using exact finite-sample conformal FWER + telescoping Kraft round tax + Val-MDL stopping.
   - Exposes `.rebuild(n_samples, length)` to generate novel pieces in the learned equivalence class and `.score_individuality(seq)` to measure what makes any held-out piece uniquely special.
2. **Unsupervised Non-Sequential / Epistatic Worlds (`MaxEntFeatureKeeper`):**
   - Fits exact MaxEnt Boltzmann distributions $Q_l(z) \propto \exp(\sum \theta_j \phi_j(z))$ over discrete feature/motif states (exact partition function for $d \le 14$, monitored Gibbs MCMC for larger $d$).
   - Peels Level-1 marginals $\to$ Level-2 epistatic pairs (automatically cancelling independent pairs!) $\to$ higher-order interactions, stopping strictly at the conformal Feature-Keeper floor.
3. **Drop-In Supervised Integration with `proposer_router.py` (`FeatureKeeperProposerBridge`):**
   - Wraps **any** current interpretable predictor $G^{(l)}$ from `proposer_router.py`, `fqw_engine.py`, or `minloop_san_solver.py` as an exact $O(N)$ conditional Feature-Keeper null:
     - *Regression:* residual-permutation Feature-Keeper $Y^* = \hat{y}_G + \pi(y - \hat{y}_G)$.
     - *Classification:* exact parametric `model_score` Feature-Keeper $Y^* \sim \text{Bernoulli}(p_G)$ / $\text{Categorical}(p_G)$.
   - Acts as a fast **Tier-0.5 statistical gate & stopping oracle**: screens candidate features/proposals before expensive gradient refinement, rejecting noise (`L = 0` on permuted nulls) while passing true residual signal into the router's reversible Val-MDL gate.
