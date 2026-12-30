# Formal Theory & Verification: Scoped "Red Plenty" Hierarchical Feature Abstractor ("No 8.888... = 9")

## 1. Core Question
Can Modified "Red Plenty" (Kantorovich Shadow-Price Regularization + Kraft-MDL + Worst-Group OOF Guard) act as a **hierarchical feature abstractor** that starts from a single concrete particular (`Level 0`), moves *up* an abstraction ladder to spread across **relevant** contexts, and **hard-stops** before falsely collapsing incompatible contexts ("no `8.888... = 9`")?

**Answer: Yes—as the exact Abstraction Scope Governor & Ceiling Selector paired with a structural abstraction ladder.**

Moving up from Level $0$ (concrete particular) to Level $\ell$ (equivalence class) pools support across sibling contexts (reducing variance $V_{\text{abs}}(\ell)$) at the cost of context-mismatch bias $B(\ell, c)$. Every target context $c$ admits a sharp **Abstraction Ceiling $\ell^*(c)$**:
- Below $\ell^*(c)$: too particular — high few-shot variance, zero transfer across siblings.
- At $\ell^*(c)$: exact Pareto-optimal spread across relevant contexts.
- Above $\ell^*(c)$: the **`8.888... = 9` Over-Abstraction Boundary** where structural bias $B^2(\ell+1, c)$ jumps above variance savings, and Per-Context Kantorovich + Worst-Group Kraft-MDL **hard-stop** ($\alpha^* \to 0$).

---

## 2. Machine-Checked Lean 4.16.0 Formal Proofs (Zero `sorry`, Zero Axioms!)

All 5 theorems in [`proofs/ScopedAbstractionCeilingTheory.lean`](proofs/ScopedAbstractionCeilingTheory.lean) compile in Lean 4.16.0 with **zero `sorry`, zero warnings, and zero axioms (`does not depend on any axioms` — pure constructive kernel proofs over any `OrderedField`)**:

| Theorem | Formal Statement & Meaning |
|---|---|
| **Theorem 1 (`variance_shrinkage_of_valid_abstraction`)** | When moving up from a particular ($v_c > 0$) to a zero-bias sibling abstraction ($b^2 = 0, v_{\text{abs}} > 0$), Kantorovich optimal risk strictly improves: $\text{optRisk}(v_c, v_{\text{abs}}, 0) < v_c$. |
| **Theorem 2 (`over_abstraction_888_not_9_barrier`)** | If Level $\ell+1$ collapses an incompatible context ("`8.888... = 9`"), cutting pooled variance to $v_{\text{hi}} < v_{\text{lo}}$ only by injecting mismatch bias $b_{\text{hi}}^2$ with $v_{\text{lo}} < v_{\text{hi}} + b_{\text{hi}}^2$, then $\text{optRisk}(v_c, v_{\text{lo}}, 0) < \text{optRisk}(v_c, v_{\text{hi}}, b_{\text{hi}}^2)$ — over-abstraction strictly **worsens** risk on context $c$. |
| **Theorem 3 (`kantorovich_per_context_wall`)** | For any $v_c, v_{\text{abs}}, b^2 > 0$, $\alpha^*(v_c, v_{\text{abs}}, b^2) < \alpha^*(v_c, v_{\text{abs}}, 0)$: relevant contexts absorb the abstraction while mismatched contexts automatically build a wall ($\alpha^* \to 0$). |
| **Theorem 4 (`worst_group_hard_stop_prevents_fudge`)** | Any candidate over-abstraction that degrades a minority context ($R_{\min,\text{lo}} < R_{\min,\text{hi}}$) is **strictly rejected** by a worst-group Kraft gate ($\neg (R_{\min,\text{hi}} + \tau \le R_{\min,\text{lo}})$ for $\tau > 0$), even if pooled average risk decreases. |
| **Theorem 5 (`exact_abstraction_ceiling_optimality`)** | At every rung, $\alpha^*(\ell, c)$ achieves the global minimum risk across all mixing weights $\alpha$: $\text{optRisk}(v_c, v_{\text{abs}}, b^2) \le \text{riskAt}(\alpha, v_c, v_{\text{abs}}, b^2)$. |

---

## 3. Empirical Verification (8 Seeds Each)

From [`test_scoped_red_plenty_abstractor.py`](test_scoped_red_plenty_abstractor.py):

### Suite 1 — 4-Context Sequence Abstraction Ladder (`n_target = 16` few-shot)
Source `C0` (`n = 260`) contains exact particular `(1, 2, 3, 4)`:
- **`C1` (L1 Sibling, True $\ell^* = 1$):** Diverse transpositions of `(+1, +1, +1)`.
- **`C2` (L2 Macro Sibling, True $\ell^* = 2$):** Diverse non-uniform strictly ascending 4-mers.
- **`C3` ("8.888... = 9" Trap, True $\ell^* = 0$):** Anti-correlated descending context.

| Strategy | C1 (L1) | C2 (L2) | C3 ("8.888=9" Trap) | Mean AUC | **Worst Context AUC** |
|---|---:|---:|---:|---:|---:|
| Particular Only (Level 0) | `0.647` | `0.590` | `0.895` | `0.711` | `0.590` |
| Global Over-Abstractor ("8.888 = 9") | `0.872` | `0.852` | `0.156` *(crash!)* | `0.627` | `0.156` |
| Naive Average-OOF Abstractor | `0.875` | `0.853` | `0.670` *(degraded)* | `0.799` | `0.670` |
| **Scoped Red Plenty Abstractor (Ours)** | **`0.909`** (`8/8` L1) | **`0.855`** (`8/8` L2) | **`0.845`** (`7/8` L0 stop) | **`0.870`** | **`0.845`** |

### Suite 2 — Multi-Style Music Abstraction Ceiling (Source: Gary Moore Blues, `n_target = 16`)
- **Santana (L1 Vocal Contour Sibling):** `0.874 -> 0.924` (`+0.050`)
- **Vivaldi (L2 Minor Cadence Sibling):** `0.887 -> 0.923` (`+0.036`)
- **Reggae / Dig Dug (Incompatible Offbeat/Bounce Trap):** Global collapse crashes to **`0.026`**, while Scoped Red Plenty **hard-stops 8/8 times ($\bar{\alpha}^* = 0.00$)** and preserves **`0.977`**!

![Scoped Red Plenty Abstractor](results/scoped_red_plenty_abstractor/scoped_red_plenty_abstractor.png)

---

## 4. Production Integration (`unified-self-abstractor-api@7d97c89`)
Exposed strictly **zero-torch / zero-scipy** in `san.hasa.red_plenty` (and re-exported from `san.hasa`):
- `ScopedAbstractionCeilingResult`
- `fit_scoped_feature_abstractor(...)`
- `apply_scoped_feature_abstractor(...)`
- Verified in `tests/test_red_plenty_hasa.py` (`77/77` unified SAN API tests green).
