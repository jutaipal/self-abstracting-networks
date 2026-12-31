# Mission — Self-Abstracting Recursive Graph Programming Language

## Invariants vs. Crutches (With Replacement Triggers)

### Hard Scientific Invariants (Keep)
1. **Graphs as first-class primitives, recursively & reversibly:** Every promoted `GraphPrimitive` stores its exact `GraphProgram` body; `inline_expand()` and `demote()` preserve bit-for-bit numerical equivalence (`max|diff| = 0.00e+00`).
2. **Strict anti-leakage splits:** Graph instances are disjoint across `train`, `val_screen`, `val_confirm`, and `test`, and transfer tasks (`U1`–`U6`) use unseen larger topologies ($V=48\text{--}64$) never seen during language or policy learning.
3. **Graph Hypersphere Subtraction:** Every parallel GPU batch strips the Laurent–Massart noise+multiplicity shell $\tau_{\text{graph}} = \gamma\sigma\sqrt{1 + 2\ln(B_{\text{tot}}/\delta)}$ before screening/confirmation.
4. **Controlled factorial scoreboard:** Separates Language (`LearnedLang_Uniform`), Search Strategy (`FixedLang_LearnedSearch`), Compute (`FixedLang_HighCompute_6x`), Joint (`HASA_Full`), and Hypersphere (`Abl_NoHypersphere`).

### Current Crutches & Replacement Triggers (Tear Down When Ready)
1. **Round-robin cross-primitive pairing (`cross_pool[:24]`):**
   - *Why used today:* Zero-overhead GPU enumeration (`< 0.01s`).
   - *Replacement trigger:* Replace with Neural Pioneer / 2nd-order Hessian-guided cross-primitive pairing to crack `U3_unseen_masked_wave_cross` (`OPEN_WALLS.md` Wall 1).
2. **Unconditional promoted-macro allocation on Round 1:**
   - *Why used today:* Simple fixed batch template.
   - *Replacement trigger:* Add automatic Round-1 fallback to Level-0 ops whenever promoted primitives produce 0 hypersphere survivors (eliminates the `+4%` alien vocabulary tax on `U6`, `OPEN_WALLS.md` Wall 2).
3. **Fixed internal thresholds (`STEP` at `0.5`):**
   - *Why used today:* Keeps GPU batched evaluation pure forward-pass without inner backprop.
   - *Replacement trigger:* Add differentiable scalar leashes inside `GraphPrimitive` optimized via batched GPU Adam/Gauss–Newton (`OPEN_WALLS.md` Wall 3).
