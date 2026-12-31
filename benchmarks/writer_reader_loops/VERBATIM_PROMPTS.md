# Verbatim User Prompts Log (`writer-reader-math-graph-loops` & Full Session Archive)

Extracted programmatically, byte-for-byte, from `transcript_full.jsonl` with **zero abbreviation, zero paraphrasing, and zero omission**.

---

## Part A — All Verbatim Prompts on Branch `writer-reader-math-graph-loops`

### Prompt B1 (`2026-12-31T14:45:08Z`, step 1305, 477 chars)

```text
can you debug the writer and reader with loops. from math to graph and back? play with it for a while, changing models, say 2 hours, then fix if you find bugs. Identify parts that are lost and think if they are relevant, and how the math relates to the initial math in that space. Is there a pattern, does it help the writer. it is bit like the Wolfram thing. if a piece is missing, write that first. commit in the end, regardless of success (negatives are good also to record)
```

### Prompt B2 (`2026-12-31T15:15:20Z`, step 1374, 12 chars)

```text
please go on
```

### Prompt B3 (`2026-12-31T15:42:21Z`, step 1493, 70 chars)

```text
can you test with different types of noise, then go on with the theory
```

### Prompt B4 (`2026-12-31T15:47:58Z`, step 1529, 156 chars)

```text
do we need systematic representation error allowance also? since the representations are not equivalent, or are they? I do not want infinites, like 0.333...
```

### Prompt B5 (`2026-12-31T16:20:42Z`, step 1621, 101 chars)

```text
OK, record the prompts, do you do that always, verbatim? some prompts seem abbreviated in the records
```

---

## Part B — Complete Chronological Verbatim Archive of All Session Prompts

### Session Prompt 1 (`2026-12-31T00:36:16Z`, step 0, 3965 chars)

```text
MISSION — Zero-Shot Protein Folding Stability Discovery with H-ASA (v0.5.0)

Repository: jutaipal/self-abstracting-networks
Starting branch / tag: h-asa-recursive-director (tag: hasa-v0.5.0, commit: 2ae6d79)
Create your own isolated working branch from hasa-v0.5.0 before committing any new work.

BLINDNESS & LEAKAGE GUARDRAILS (STRICT)

- Do NOT read prior chat transcripts, prior mission reports/PDFs, or external prediction repositories/directories outside the raw benchmark datasets.
- Do NOT load pre-computed ensemble predictions or reference model outputs as training/validation features.
- Enforce strict homology-cluster-disjoint splits across train, val_screen, val_confirm, and locked test vaults. Zero experimental measurements from any validation or test protein may ever enter training or feature scaling.
- Preserve all existing SAN / H-ASA tests (95/95 green) and default API compatibility.

SCIENTIFIC OBJECTIVE

Determine whether Hierarchical Adversarial Self-Abstraction (H-ASA v0.5.0) improves zero-shot prediction of individual amino-acid substitution effects (ΔΔG, kcal/mol) on protein folding stability in previously unseen proteins, without experimental measurements from the target protein.

Use the published MegaScale and MGnify Stability datasets from the Rocklin laboratory, and evaluate cross-assay zero-shot transfer on Domainome 1.0 abundance measurements from the Lehner laboratory as a separate auxiliary endpoint (zero Domainome training labels).

REQUIREMENTS

1. Full H-ASA v0.5.0 participation & locked ablations:
   - Ensure the actual H-ASA v0.5.0 stack participates end-to-end (Tier 0 Gatekeeper with standard GIGO/shadow defaults, Tier 1 StrategicMetaAuditor, Tier 2 SymbolicASAWorker / ParallelEKIScoutWorker / Symmetry / Visionary workers, Tier 3 CrystalFluidConsolidator, and ExperimentalDirectionHead for Future Directions).
   - Use WT-identity-free state potentials, residual assay-nuisance factorization, Law-of-Total-Variance uncertainty, and Red Plenty / Kantorovich–Novozhilov components wherever empirically justified on val_screen / val_confirm.
   - Run locked ablations isolating which components actually contribute (including H-ASA Full vs. ParallelEKI_Only_NoASA, Crystal Cold-Start vs. Warm-Start, flat mutation-row vs. state-potential symmetry, and naive vs. nuisance-factorized cross-assay transfer).

2. Rigorous evaluation (F45 + Overfit/Memorization Detector):
   - Distinguish absolute stability prediction (ΔG) from single-mutation effect prediction (ΔΔG).
   - Report per-protein MAE (kcal/mol) and Spearman ρ with homology-cluster-level bootstrap 95% CIs, pooled R², Gaussian NLL (bits), catastrophic error rate (|e| > 2.0 kcal/mol) and detection AUROC, stabilizing-mutation recall (ΔΔG > +0.5 kcal/mol), physical symmetry checks (WT self-mutation bias and forward/reverse antisymmetry), residual structure (r_BB), and wall-clock compute.
   - Compare honestly against strong published zero-shot / pretrained predictors, simple baselines, and the same predictor without self-abstraction. Check whether H-ASA adds orthogonal predictive value.
   - Preserve negative results and unresolved walls honestly.

3. Execution & Deliverables:
   - Start with inexpensive reproducible pilots; continue autonomously within local CPU/GPU resources (no paid API escalation).
   - Commit intermediate code, seeds, configurations, and numerical results to your research branch (do not modify main).
   - Deliver a four-page Nature-style scientific report (PDF) following `REPORT_STYLE_GUIDE.md` in the repository — accessible to general scientific readers and technically precise for protein biophysicists — citing primary literature carefully, including a mandatory **Future Directions** section backed by H-ASA's `ExperimentalDirectionHead`, and appending this prompt verbatim.
   - Make no novelty or breakthrough claims. Submit the strongest findings and remaining uncertainties for independent evaluation.
```

### Session Prompt 2 (`2026-12-31T03:12:18Z`, step 196, 1890 chars)

```text
here from Astra

Continue from `learn-abstraction-granularity@ca780e48`.

**Mission: Learn which abstractions are worth preserving for future problems, including those that provide little immediate compression or predictive benefit.**

Investigate whether SAN can learn the granularity, composition and retention of abstractions from experience across problems. Consider hierarchical composition, reversible decomposition, dormant abstractions and expected future utility. Use SAN itself to learn these decisions where advantageous.

Address the independent review findings:

- Fresh seeds 18071 and 22072 exposed a sum-versus-mean ambiguity on G9. Preserving both explanations and making one active query reduced RMSE from ~1.25 to <0.005. Generalize this principle to observationally equivalent algorithms.
- Correct the whole-program comparison. Preserve recursion, support arbitrary reasonable input arity and match computational budgets.
- Correct fixed-point certification. Empirical convergence on sampled graphs does not establish contraction. Test oscillation and batch independence.
- Distinguish actual description length from heuristic search incentives.

Attempt to overcome G11 and G12 through learned hierarchical composition without supplying their solutions. Include unfamiliar problem families, fresh seeds, null controls, strong baselines and ablations.

Prioritize rapid discovery and inexpensive falsification. Preserve promising alternatives under uncertainty. Distinguish exploration from acceptance.

Develop the mathematics where useful, formalize substantive results in Lean 4, and report limitations honestly. Preserve prompts verbatim, code, seeds, intermediate results and negative findings. Commit to a new research branch. Leave main unchanged.

You have freedom to choose the approach and to discover better objectives or methods consistent with the mission.
```

### Session Prompt 3 (`2026-12-31T09:46:25Z`, step 493, 12 chars)

```text
did you stop
```

### Session Prompt 4 (`2026-12-31T09:54:32Z`, step 495, 1262 chars)

```text
OK, can you check the new proofs from Astra?
Read commit 79d9bd4d on finite-hasa-certificates, including FiniteHASA.pdf and the Lean proofs.

Mission: Develop SAN's ability to recognize when its own abstractions are wrong, determine why, and autonomously correct them.

Investigate whether the cycle-witness theorem can guide reversible feature merging, splitting, representation invention and active data acquisition. Generalize the underlying principle beyond scalar state potentials to computational graphs wherever mathematically justified.

Can SAN learn which distinctions must be preserved, which can safely be forgotten, and which require additional observations? Can it learn these decisions from previous failures across domains?

Connect this to the ongoing granularity research, Layer Cake, adversarial critics and Red Plenty. Preserve competing explanations when evidence is insufficient.

Prioritize inexpensive discriminating experiments, matched computational budgets and counterexamples. Establish whether the new mathematics improves actual discovery and transfer. Formalize substantive extensions in Lean 4.

You have freedom to choose the approach. Preserve negative results, prompts and reproducibility. Commit on a separate research branch.
```

### Session Prompt 5 (`2026-12-31T10:14:48Z`, step 613, 12 chars)

```text
did it help?
```

### Session Prompt 6 (`2026-12-31T10:42:38Z`, step 615, 851 chars)

```text
can you continue along [c5880e20 — Initial experiments and negative results](https://github.com/jutaipal/self-abstracting-networks/commit/c5880e207184e12802b52a024d0b8a69e815b517?utm_source=chatgpt.com)
[357766bc — Results and reversible abstraction](https://github.com/jutaipal/self-abstracting-networks/tree/357766bc3439126253da78ad32c8b9105218819c/benchmarks/granularity_abstraction/finite_hasa/resource_geometry/mixed_dimension/residual_pilot?utm_source=chatgpt.com)
[Graph programming research direction](https://github.com/jutaipal/self-abstracting-networks/blob/357766bc3439126253da78ad32c8b9105218819c/benchmarks/granularity_abstraction/GRAPH_PROGRAM_SYNTHESIS.md?utm_source=chatgpt.com)
[ef88986a — Verbatim prompts](https://github.com/jutaipal/self-abstracting-networks/commit/ef88986a5948357f52afc9ea63dc5fd15ce14fee?utm_source=chatgpt.com)
```

### Session Prompt 7 (`2026-12-31T11:23:14Z`, step 819, 13 chars)

```text
does it work?
```

### Session Prompt 8 (`2026-12-31T11:24:41Z`, step 821, 240 chars)

```text
OK, can you develop it into a programming language with graph primitives (or using the generalisation of primitive to graphs)? and then build it using HASA recursion? tell me if this makes sense, and if does, work independently for 3 hours.
```

### Session Prompt 9 (`2026-12-31T12:12:53Z`, step 971, 34 chars)

```text
please verify with lean4 and go on
```

### Session Prompt 10 (`2026-12-31T14:04:29Z`, step 1056, 198 chars)

```text
Can you think how to transform interpretable math models to graphs and back with it? remember noise, and finite structure of real world things. do not stop because Gödel or Turing or someone says so
```

### Session Prompt 11 (`2026-12-31T14:04:54Z`, step 1058, 27 chars)

```text
so hypersphere subtraction!
```

### Session Prompt 12 (`2026-12-31T14:07:36Z`, step 1060, 16 chars)

```text
OK, go on please
```

### Session Prompt 13 (`2026-12-31T14:09:16Z`, step 1167, 180 chars)

```text
are these discoveries hidden behind Turing and Gödel, or trivial? I want to find something that is blocked by reasoning errors (see reasoning helper). If not, lets still keep going
```

### Session Prompt 14 (`2026-12-31T14:39:17Z`, step 1236, 59 chars)

```text
does the SAHA already have the reasoning helper primitives?
```

### Session Prompt 15 (`2026-12-31T14:40:32Z`, step 1244, 77 chars)

```text
OK, port them and ship, if they do not hurt performance, add at correct level
```

### Session Prompt 16 (`2026-12-31T14:45:08Z`, step 1305, 477 chars)

```text
can you debug the writer and reader with loops. from math to graph and back? play with it for a while, changing models, say 2 hours, then fix if you find bugs. Identify parts that are lost and think if they are relevant, and how the math relates to the initial math in that space. Is there a pattern, does it help the writer. it is bit like the Wolfram thing. if a piece is missing, write that first. commit in the end, regardless of success (negatives are good also to record)
```

### Session Prompt 17 (`2026-12-31T15:15:20Z`, step 1374, 12 chars)

```text
please go on
```

### Session Prompt 18 (`2026-12-31T15:42:21Z`, step 1493, 70 chars)

```text
can you test with different types of noise, then go on with the theory
```

### Session Prompt 19 (`2026-12-31T15:47:58Z`, step 1529, 156 chars)

```text
do we need systematic representation error allowance also? since the representations are not equivalent, or are they? I do not want infinites, like 0.333...
```

### Session Prompt 20 (`2026-12-31T16:20:42Z`, step 1621, 101 chars)

```text
OK, record the prompts, do you do that always, verbatim? some prompts seem abbreviated in the records
```
