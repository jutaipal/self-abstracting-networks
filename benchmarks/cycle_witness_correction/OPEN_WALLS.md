# Negative Results, Counterexamples, and Open Walls

We preserve every negative finding, adversarial counterexample, and structural scope limit encountered in this study.

## 1. Counterexample: Uncalibrated Deterministic Cycle Witness Over-Splits Under Noise (`R4b_high_noise_counterexample`)
- **Finding:** When true compressed state labels (`[0,0,1,1,2,2]`) are observed under high i.i.d. Gaussian noise ($\sigma = 0.70$, $n=3$ repeats per edge), random noise realizations create positive empirical cycles even on the exact true abstraction.
- **Measured Failure:** Without statistical noise calibration, `CycleWitness_NaiveZeroTol` committed **5/5 false splits** (raising OOD RMSE from `0.1425` to `0.1968` and bloating MDL from `13.5b` to `18.0b`), matching `Residual_Only`'s failure (`0.2142`, 5/5 false splits).
- **Mitigation & Residual Limit:** Calibrating tolerance with the Empirical Bernstein radius (Maurer–Pontil 2009 / `FiniteHASA.pdf` p. 6) plus an untouched `val_confirm` gate eliminated **all 5/5 false splits** (`0.1425`, 0 false splits). However, on seed `22072` of `R4b`, random noise still slightly exceeded the finite-sample radius (`eps_merged_excess = 0.10`), showing that finite-sample cycle calibration remains inherently probabilistic and requires conservative `val_confirm` gating.

## 2. Zero-Shot Cross-Domain Meta-Policy Failure from Spurious Source Collinearity (Track III)
- **Finding:** When SAN learned symbolic failure-correction laws strictly on Track I difference-potential episodes (`n=30`) and transferred **zero-shot** to unseen Track II computational graphs (`n=30`), it achieved **25/30 (83.3%)**, missing all 5 `CG1_aliased_mask_split` episodes (while getting 25/25 = 100% on `CG2–CG6`).
- **Root Cause:** On Track I, 1 noisy `R4b` seed (`22072`) had `eps_merged_excess = 0.10` and `split_drop_ratio = 0.506`, making the 1-term spurious correlate `I(wide_interval_excess > 0)` achieve slightly higher 1-term simplicity than the 2-term causal law `+0.98*I(has_glued_junction>0) - 0.97*I(noise_dominated>0)` (both $R^2 \ge 0.999$ on Track I).
- **Connection to FiniteHASA Theorem 4 (`zero_shot_lower`):** This is a direct empirical instantiation of Astra's zero-shot impossibility theorem at the *meta-policy* level. Preserving both near-tied rival meta-laws and executing **1 paired target audit episode** (Theorem 4) immediately falsified the spurious correlate and raised held-out cross-domain accuracy on the remaining 29 unseen computational-graph episodes to **29/29 (100.0%)**.

## 3. Information-Theoretic 1-Query Floor on Multi-World Ambiguity (`R3a_multiworld_triangle_ambig`)
- **Finding:** On the generalized 3-world triangle counterexample (Astra `FiniteHASA.pdf` p. 1), `CycleWitness_SAN` and `Oracle_Exhaustive_Tiny` both achieved `0.3467 ± 0.4236` OOD RMSE under a strict `max_queries = 1` budget (down from `1.0673` for `Residual_Only` and `No_Edit_Baseline`), rather than `0.0000`.
- **Cause:** Every triangle edge takes only two distinct values across the three worlds (`+1` in two worlds, `-2` in one world). Whenever the single active query observes `+1`, two rival worlds remain completely indistinguishable — proving that preserving competing explanations (and either abstaining from commitment or budgeting 2 queries) is information-theoretically unavoidable.

## 4. Boundaries of Generalization to Arbitrary Computational Graphs
- **Where the generalization IS mathematically justified:**
  1. **Quotient Fiber Obstruction (Lean Thms 3A–3B):** Holds for *any* computational graph $G = h \circ \phi$ whenever concrete inputs or marginal state attributions can be probed for fiber collisions $|y(x_1) - y(x_2)| > 2\varepsilon$.
  2. **$\mathbb{Z}_2$ / Abelian-Group Cycle Holonomy (Lean Thm 4):** Holds whenever transitions compose along closed walks in an Abelian group (parity $\mathbb{Z}_2$, additive differences $\mathbb{R}$, log-ratios $\mathbb{R}_{>0}$, or vector potentials $\mathbb{R}^d$).
  3. **Red Plenty Joint Quadratic Pricing (Lean Thms 6A–6C):** Exact for any linear combination of arbitrary nonlinear computational-graph sub-programs under weighted squared loss.
- **Where the generalization does NOT directly apply (Open Walls):**
  - **Non-Abelian / highly nonlinear hidden-layer compositions** where intermediate representations lack a known finite concrete state quotient or additive/group cocycle structure; there, exact cycle witnesses cannot be formed without first constructing a local surrogate or probing behavioral fibers (which can scale poorly with high-dimensional continuous inputs).
  - **Exact subset search in Red Plenty quadratic pricing:** Our exact $2^m$ subset search is exact for $m \le 12$ overlapping rules; for large libraries ($m \gg 12$), pairwise/greedy quadratic approximations can miss higher-order ($k \ge 3$) synergistic dark-valley tuples.
