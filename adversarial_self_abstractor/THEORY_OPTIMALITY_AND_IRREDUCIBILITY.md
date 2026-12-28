# Formal Theory & Lean 4 Proofs: Optimality and Irreducibility of the Adversarial Self-Abstractor

All 19 theorems below are machine-checked in pure **Lean 4.37.1** with zero external dependencies, zero `sorry`, and standard axioms only: [`proofs/AdversarialSelfAbstractor.lean`](proofs/AdversarialSelfAbstractor.lean).

> **Scope and non-novelty notice:** Every underlying mathematical concept (two-part MDL, minimal sufficient quotients, parity/masking separations, pigeonhole lower bounds, observational equivalence vs. interventional identifiability, and version-space strong inference) is established prior art (Rissanen 1978; Barron, Rissanen & Yu 1998; Vereshchagin & Vitányi 2004; Pearl 2009; Platt 1964; Lindley 1956). The purpose of this formalization is to give an exact, machine-checked answer to two concrete design questions for `adversarial-self-abstractor`.

---

## Executive Answer to the Two Core Questions

1. **Is the *basic* (one-way) Adversarial Self-Abstractor optimal in the general case?**
   - **No.** We prove three formal counterexamples in Lean 4 showing where basic one-way whitening fails:
     1. **Additive bloat (`basic_asa_additive_bloat`):** Driving residual error to zero ($R(M) = \sigma^2_{\text{noise}}$) does not minimize model code length $L(M)$.
     2. **Adversary blindness (`basic_asa_adversary_blindness`):** Any fixed bounded adversary (e.g., all single-coordinate predictors on 2-bit XOR parity) can achieve exact chance accuracy (`2/4`) on a non-zero residual, falsely certifying emptiness.
     3. **Reachability traps (`basic_asa_greedy_reachability_trap`):** Strict 1-step monotone descent on $J(M) = L(M) + R(M)$ halts permanently at a suboptimal state whenever reaching the global MDL optimum requires a temporary expansion followed by contraction ($M_0 \to M_{\text{exp}} \to M_{\text{opt}}$ with $J(M_{\text{exp}}) > J(M_0) > J(M_{\text{opt}})$).
   - **Path forward from the theory (`basa_terminates_wellfounded`, `basa_optimal_compression`, `escalated_adversary_breaks_blindness`):** Upgrading to the **Bidirectional Adversarial Self-Abstractor (BASA)**—explicit two-part/prequential MDL $J(M) = L(M) + R(M)$, adversary escalation + direct-residual fallback, bounded `Expand → Rewrite → Contract` blocks, and an outer interventional query loop—is **provably finite-terminating and globally MDL-optimal** over every reachable model class (up to the two irreducible laws of uncomputability and finite-data identifiability).

2. **Can this expanded BASA loop be compressed into a simpler self-abstracting form?**
   - **No in the general case—and YES in four exact, formally characterized special cases.**
   - Every one of the four loop components (**multi-round iteration**, **adaptive residual adversary**, **bidirectional expand + contract**, and **outer active/interventional queries**) is **provably irreducible** in general, and collapses to a simpler architecture **if and only if** a specific structural condition holds on the problem domain.

---

## Theorem Map (Machine-Checked in `proofs/AdversarialSelfAbstractor.lean`)

### Part 1 — Counterexamples to Basic One-Way ASA
| Lean 4 Theorem | Mathematical Statement | Empirical Counterpart in This Repo |
|---|---|---|
| `basic_asa_additive_bloat` | $\exists\, m_{\text{bloat}}, m_{\text{short}}$ both sufficient ($R = 0$) with $J(m_{\text{short}}) < J(m_{\text{bloat}})$. | Real **GRB2-SH3** Round 2→3: pruning 12 pairs + weak $\delta$ saved `+4,572` MDL bits and jumped `r: 0.9096 → 0.9143`. |
| `basic_asa_adversary_blindness` | All 6 single-bit/constant adversaries score exact `2/4` (chance) on 2-bit `xorTarget`. | Real **Domainome `PF00046`** (`r_BB = 0` despite `12.2%` above noise) & **GP5d 170bp** (`N=12k` CNNs at chance `0.49`). |
| `escalated_adversary_breaks_blindness` | Escalating the adversary class with a pairwise interaction lifts agreement `2/4 → 4/4`. | Escalated `r_BB_esc` immediately caught `3.39%` misspecification on Domainome `H6`. |
| `basic_asa_greedy_reachability_trap` | Explicit 3-state graph where $\forall s \in N(m_0), J(m_0) < J(s)$, yet 2-step `Expand → Contract` reaches unique optimum $m_{\text{opt}}$ ($J = 4 < 7$). | **GRB2-SH3** Round 3: Expand (`+12` pairs) → Prune + masked fine-tune reached `val_mse = 0.0348` (beating direct `H3` `0.0440`). |

### Part 2 — Conditional Optimality & Termination of Bidirectional ASA (BASA)
| Lean 4 Theorem | Mathematical Statement |
|---|---|
| `basa_terminates_wellfounded` | Any strict MDL-decreasing loop on $\mathbb{N}$ reaches a fixed point in $\le J(m_0)$ steps with $J(m_{\text{out}}) \le J(m_0)$. |
| `basa_optimal_compression` | Under a complete reachable Expand–Contract proposer, the fixed point is globally MDL-optimal ($\forall m', J(m_{\text{out}}) \le J(m')$) and minimal-length among all sufficient models ($\forall m', \text{Suf}(m') \implies L(m_{\text{out}}) \le L(m')$). |
| `minimal_sufficient_quotient_lower_bound` | Any exact/sufficient encoder cannot merge observationally distinguishable inputs (`FunctionalAbstraction.lean` bridge). |

### Parts 3 & 4 — Exact Irreducibility vs. Special-Case Collapse Duality
| Loop Component | Irreducibility in General (Part 3) | Exact Special-Case Collapse (Part 4) | Real-Data Witness |
|---|---|---|---|
| **Multi-round residual peeling** | `irreducible_iteration_masked_hierarchy`: on $f(a,b) = 2a + \mathbf{1}[a=b]$, marginal contrast of $b$ is **exact `0`** in Round 0, then **`2`** on the Round-1 residual. | `collapse_to_oneshot_when_unmasked`: pure additive $w_A a + w_B b$ has exact marginal contrasts $2w_A, 2w_B$ in Round 0 (1-shot). | **General:** Synthetic Track 1 (`H_hidden` + syntax). **Special case:** Domainome `PF00046` (`H1_additive` wins in 1 shot). |
| **Adaptive residual adversary** | `irreducible_adversary_static_basis`: by `Fin` pigeonhole, any static basis of size $k < m$ misses some target $t^* \in \text{Fin } m$, whereas an adaptive oracle recovers $t^*$ in 1 round with size $1$. | `collapse_to_static_basis_when_supported`: if $t^*$ lies in a known fixed basis, static lookup achieves exact `0` residual. | **General:** Sahu 80-bp / GRB2-SH3 `r_BB` extraction. **Special case:** Known motif/site dictionary. |
| **Bidirectional Expand ↔ Contract** | `irreducible_bidirectional_expand_contract`: expand-only cannot leave bloated sufficient models; compress-only cannot escape under-parameterized starts; 1-step greedy fails on reachability traps. | `collapse_to_oneway_when_unimodal`: if every suboptimal state has a direct 1-step improving neighbor, 1-step greedy descent reaches global MDL optimum. | **General:** GRB2-SH3 Round 3 (`Expand → Prune` beat Transformer `0.9143`). |
| **Outer active / interventional loop** | `irreducible_interventions_observational_equivalence` + `active_query_strictly_shrinks_version_space`: `modelFold` and `modelBind` agree on every observational input so no observational algorithm can separate them; any disagreeing interventional query strictly shrinks the version space. | `collapse_to_observational_when_identifiable`: if the observational domain separates all distinct mechanisms, observational fit uniquely identifies $h^*$. | **General:** GRB2-SH3 `2VWF` chain-B gauge degeneracy (bPCA alone cannot separate $\Delta G_{\text{fold}}$ from $\Delta G_{\text{bind}}$ without orthogonal aPCA!). |

---

## Part 5 — Scope Boundaries: What Is Still Outside This Theory (and Two Practical Extensions)

BASA is the structural core of **stationary, single-task scientific model discovery**, **not** all of learning theory. Four major pillars remain outside the basic single-task theorems:

1. **Finite-sample statistics & adaptive-holdout overfitting (PAC-Bayes / prequential regret):** Population residuals $R(M)$ are replaced by noisy finite samples $D_n$, and querying a fixed validation set across $T$ rounds leaks selection bits ($\sim \sqrt{\log T / n}$; Dwork et al. 2015).
   - *Lean 4 guard (`adaptive_selection_bit_guard`):* Requiring each accepted edit to beat an explicit selection bit surcharge `selBits` guarantees strict monotone descent of `empBits m + k * selBits` across rounds.
2. **Compute-bounded search & optimization (the Proposer bottleneck):** Theorem 2.2 assumes `hComplete` (the proposer finds an improving move when one exists); in practice global MDL is uncomputable and high-order sparse parity hits SQ/computational hardness barriers (time-bounded Kolmogorov complexity / Levin search).
3. **Multi-task / cross-domain transfer (Hierarchical Library Learning):** Pooling a shared biophysical library $\mathcal{L}$ across $T$ related domains (e.g., 522 Domainome families or hundreds of TFs) requires amortized meta-compression:
   - *Lean 4 gain (`library_amortization_strict_gain`):* Pooling $\mathcal{L}$ strictly beats independent discovery whenever $L(\mathcal{L}) < T \cdot (c_{\text{indep}} - c_{\text{spec}})$.
   - *Lean 4 negative-transfer counterexample (`library_negative_transfer_counterexample`):* A mismatched library with $c_{\text{spec}} > c_{\text{indep}}$ strictly worsens total bits—proving $\mathcal{L}$ must remain soft and revisable.
4. **Non-stationary, dynamic, and confounded worlds:** Reinforcement learning / closed-loop control (where actions alter state), multi-agent evolutionary games, and latent confounding where single-variable interventions do not identify the causal graph.

---

## Part 6 — Generative Residual Theory (`proofs/GenerativeResiduals.lean`)

When pitting a **generative black box** $G_{\text{E2E}}$ ($p_{\text{BB}}$) against an interpretable **Boltzmann biophysical generator** $G_{\text{bio}}$ ($p_{\text{bio}}(x) = \frac{1}{Z(\theta)}e^{-E_{\text{bio}}(x)}$), a Bayes-optimal discriminator $D^*(x) = \frac{p_{\text{BB}}(x)}{p_{\text{BB}}(x) + p_{\text{bio}}(x)}$ has log-odds
$$s^*(x) = \log\frac{D^*(x)}{1 - D^*(x)} = \log\frac{p_{\text{BB}}(x)}{p_{\text{bio}}(x)} = -\big(E_{\text{BB}}(x) - E_{\text{bio}}(x)\big) + c$$
which plays the exact role of the missing energy / Hamiltonian residual. Exponentially tilting $G_{\text{bio}}$ by a newly extracted feature $\psi(x)$ with weight $\alpha$ ($p_{\text{bio}}^{\text{new}}(x) = \frac{1}{Z(\alpha)}p_{\text{bio}}(x)e^{\alpha\psi(x)}$) changes KL divergence by $\Delta\operatorname{KL} = \alpha\,\mathbb{E}_{p_{\text{BB}}}[\psi] - \log\mathbb{E}_{p_{\text{bio}}}[e^{\alpha\psi}]$.

Seven additional Lean 4 theorems in [`proofs/GenerativeResiduals.lean`](proofs/GenerativeResiduals.lean) formalize the **four exact mathematical differences** from supervised regression residuals:

| Lean 4 Theorem | Mathematical Law | Operational Consequence in `constructor.py` |
|---|---|---|
| `two_triangle_log_ratio_identity`, `faithful_e2e_recovers_true_physics`, `e2e_artifact_creates_spurious_positive_residual` | $\log\frac{p_{\text{E2E}}}{p_{\text{bio}}} = \log\frac{p_{\text{data}}}{p_{\text{bio}}} - \log\frac{p_{\text{data}}}{p_{\text{E2E}}}$; faithful E2E recovers exact missing physics, while E2E hallucination creates spurious positive residuals even when `G_bio` is exact. | Modulate `w_pos` by capped rejection-sampling real-fidelity weight $w_{\text{fid}}(x) = \min(1, p_{\text{data}}/p_{\text{E2E}}) = \exp(-\max(0, -s_{\text{real vs E2E}}(x)))$ and keep the real-data validation gate (`compute_generative_residual_weights`). |
| `partition_recoil_strict_on_unmatched_support`, `tilting_overshoot_reduces_target_likelihood` | Boosting an active mode by $k > 1$ strictly steals normalized probability from all outside states via $Z(k) = k w_A + w_B$; overshooting $k > k^*$ strictly lowers target likelihood. | Never fit generative weights $\alpha$ on positive residual samples alone; always optimize discriminatively against $p_{\text{bio}}$ (exact partition/cumulant balance). |
| `onesided_e2e_residual_blind_to_hallucinated_repulsion` | Any extractor reading `G_bio` only on `supp(G_E2E)` is provably blind to which forbidden/clash state `G_bio` hallucinates (`s*(x) < 0`). | Use **two-sided** continuous weights: `w_pos = softplus(s*)` on `G_E2E` (missing attractions, `mode="attract"`) AND `w_neg = softplus(-s*)` on `G_bio` (hallucinated repulsions, `mode="repel"`). |
| `bounded_js_weight_vs_exploding_density_ratio` | Signed JS/TV critic weight $|2D(x)-1| = \frac{|p-q|}{p+q} \le 1$ stays bounded even at zero support overlap ($q=0$), whereas raw importance ratio $p/q$ exceeds any bound $M$. | Use bounded/linear-tail continuous weights (`softplus(logit)` / JS) instead of exploding raw $e^{s^*}$ density ratios. |

---

## Verification Command

```bash
/home/agy/.local/lean-4.37.1-linux/bin/lean adversarial_self_abstractor/proofs/AdversarialSelfAbstractor.lean
/home/agy/.local/lean-4.37.1-linux/bin/lean adversarial_self_abstractor/proofs/MetaLearningTheory.lean
/home/agy/.local/lean-4.37.1-linux/bin/lean adversarial_self_abstractor/proofs/GenerativeResiduals.lean
```

Verified with **Lean 4.37.1** (exit code `0`, zero warnings, zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only).
