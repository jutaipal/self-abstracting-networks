# Mission: Visionary Creativity & Out-of-Distribution Generalisation (`visionary-creativity`)

**Branch:** `visionary-creativity` (branched from `signed-recursive-autoseed@91f9c63`; `main` untouched)  
**Core Hypothesis:** *Visionary creativity* (finding genuinely new features, inverting taboos, combining familiar features across negative-PMI gaps, or rebalancing salient features vs. "what remains") is mathematically dual to **generalising outside the training corpus (OOD extrapolation)** and escaping reachability traps.

---

## 1. Scientific Objectives

1. **Stage 1 — Visionary Visual & Short Musical Pieces + Quantitative Domain Exhaustion:**
   - Replace closed-world softmax and naive centroid metrics with an **Open-World Anti-Fog Visionary Frontier Auditor** (open-world $k$-NN / signed-NLL OOD novelty $\times$ multi-scale MDL/contrast coherence that strictly rejects both *white noise* and *muddy centroid fog*).
   - Quantify **Domain Exhaustion** via Heaps' law saturation curves, realizable forbidden-hole capacity, and inter-generation collision rates across 24 generated visionary candidates.
2. **Stage 2 — Zero-Leakage Historical Retrodiction & Era Exhaustion:**
   - Train strictly on past eras (pre-1800 / pre-1860 music; pre-1860 literature) with **zero exposure** to future eras.
   - Test whether the 4 Visionary Operators align significantly better with unseen future visionary styles (Debussy/Sibelius; Hemingway) than matched isotropic perturbations, centroid drift, and linear era extrapolation — and test whether historical eras **exhaust** or **expand** the adjacent possible.
3. **Stage 3 — OOD Generalisation: Standalone & Inside `adversarial-self-abstractor`:**
   - Benchmark standalone Visionary OOD discovery & active OOD experimental design on confounded/withheld-combination regulatory sequence grammars.
   - Integrate `tier="visionary_ood"` directly into `adversarial_self_abstractor/proposer_router.py` and run head-to-head multi-seed ablations (`Blackbox CNN` vs. `Standard ASA` vs. `ASA + Visionary OOD`) on IID and strict OOD combinatorial-shift splits.

## 2. Mandatory Negative Controls & Honest Surrender Criteria
- **Negative Controls:** White/pink noise, muddy centroid interpolation, verbatim corpus copies, and 50 matched isotropic random perturbations for retrodiction $p$-values.
- **Surrender Criteria:** If any domain is demonstrably exhausted (marginal novelty flattening or decoder collapse), if retrodiction fails to beat matched isotropic perturbations ($p > 0.05$), or if `tier="visionary_ood"` fails to improve OOD test MSE/R² inside `adversarial_self_abstractor`, report the exact failure boundary quantitatively without cherry-picking.
