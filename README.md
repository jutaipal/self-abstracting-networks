Under construction, AI generated repo with concept-level guidance from J. Taipale.

Data quality, model capacity and the search procedure can each limit what a system learns from a fixed sample. This repo is an attempt to use AI to design better models that use "feature first" learning (close to the scientific approach used by humans), or "self-abstraction", which is intermediate between "feature first" and the holistic "end-to-end" learning used by AI. Self-abstraction can learn the features either during training or post hoc from the graph. In other words, the "feature first" is the human approach which separates algorithm and parameters, whereas the holistic "end-to-end" approach treats both as weights in a graph. Self-abstraction reorganises the features themselves — pooling, splitting or extending them — by discrete reversible edits that gradient descent on a fixed graph does not reliably reach: effectively a metaprogram that modifies the algorithm but fits the data. The repo contains "mechanism aware" benchmarks, code and math that is formalised.

If successful, the program would improve predictive modelling, but also enable development of architectures that effectively combine prior knowledge with end-to-end learning, and learn from fewer examples – making the bitter lesson a bit less bitter. Practically, our laboratory is interested in improved sequence-to-expression models that would effectively combine "reductionist" features derived from in vitro experiments with "holistic" cell-based measurements. My contribution here is entirely conceptual and based on our experience in sequence modelling and feature extraction. The CS and math skills of the consumer level Gemini, Claude and ChatGPT models used here greatly exceed mine. These two paragraphs, and the prompts are the only text or code in this repo that are written by me.

# Self-abstracting networks

**Commander's Intent (*Auftragstaktik*):** Read [MISSION.md](MISSION.md) and [LEADERBOARD.tsv](LEADERBOARD.tsv) first. **Nothing is sacred except predictive performance**—all current architectures (Hasse lattices, wake–sleep, discrete graph edits) are expendable working hypotheses. See also [`reasoning_helper/THEORY_OF_EXPERIMENTAL_SCIENCE.md`](https://github.com/jutaipal/reasoning_helper/blob/main/THEORY_OF_EXPERIMENTAL_SCIENCE.md) and the mandatory [research provenance and prompt-logging instructions](AGENTS.md).

## Objective

Turn biology into a quantitative, predictive hard science by developing learning systems that discover and quantitatively learn **many genuine mechanisms, including rare ones**, avoid fitting sampling noise, and require fewer computations and examples. The main biological target is sequence-to-expression and tissue-specific gene regulation, but the question is general. We seek compact predictive representations containing general rules and statistically supported particulars.

The project is exploratory. Its objectives are intended to guide research beyond the current generation of models; none is assumed to be solved by the present prototypes.

### What is in this repository (active research tracks)

- **Self-abstraction, feature-first discovery & matrix revision** (`formal-fog-theory`, `matrix-feature-revision`, `recurrent-abstraction`, `mechanism-resolved-benchmarks`): identifiability/reachability theory, reversible graph edits, and rare-mechanism recovery benchmarks.
- **Variant-effect prediction (VEP) vs. sequence-level scoring & GAME interoperability** (`vep-game-benchmarks`, `feature-keeping`, `variant-clutter-evaluation`): four-cell VEP scorecards separating aggregate sequence accuracy from 1-bp SNV calibration, neutral-background/flank clutter, CLT cancellation, and real-background Sahu/DREAM tasks (native + localhost GAME HTTP verified identical).
- **3D steric filter-overlap rules & `TFin3D` `PFMC2` integration** (`vep-3d-steric-clutter`): tests whether unphysical overlapping filter superpositions drive flank clutter and SNV compression, comparing unconstrained, naive 1D, and 3D B-DNA helical steric occupancy using [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D) structural priors and de novo learned 3D poses.
- **In vitro priors, motif teaching & real-sequence benchmarks** (`pwm500`, `dream-*`, `homology_leakage`): combining in vitro PWM/structural priors with end-to-end learning on simulated 500-PWM tasks and measured yeast/human regulatory sequences.
- **Adversarial self-abstraction & compression-principle audit** (`adversarial-self-abstractor`): closed-loop distillation from end-to-end critics (`D_AI`, `r_BB`) into interpretable biophysical models (regulatory DNA and protein DMS) plus active design; [`GENERAL_LEARNING_PRINCIPLE.md`](https://github.com/jutaipal/self-abstracting-networks/blob/adversarial-self-abstractor/adversarial_self_abstractor/GENERAL_LEARNING_PRINCIPLE.md) audits why adversarial emptiness alone is not yet sufficient for optimal compression/prediction and outlines the established prior-art extensions needed (MDL $L(M)+L(D\mid M)$ with downward refactoring, direct data-residual discovery & noise-floor checks against black-box blindness, **asymmetric divergence distillation** via signed AI-Advantage residuals $\Delta_{\text{AI-win}}$ so structured models incorporate what black boxes get right without copying their false positives/overfitting, **zero-peeking exact marginal likelihood** with multi-scale critics for latent spatial models, proper NLL + interventional gating, library reuse, and Batch EIG; no novelty claims).
- **Minimal-loop internal self-abstractors & blind FQW routing** (`meta-self-abstractor`): turns the discovery loop onto network design itself to compress the *loop* ($L(\mathcal{A})$) down to a single continuous pass (`A7`/`A8`, guided once by Cycle-0 blind Jacobian/Hessian FQW routing; no novelty claims). Sweeps 5/5 core DNA and real protein tracks (M1–M5: synthetic Zipf DNA, imperfect-prior injection, real DREAM yeast $R^2=0.353$, real human GRB2-SH3 $r=0.921$ without a PDB, and 6 unseen Domainome homeodomains $R^2=0.548$) with 15×–119× fewer active parameters, while untouched cold stress tests expose two clean boundaries (unpruned Hessian pairs overfit 14 short zinc-finger domains on M6; 1-layer 36-slot banks underfit 50+ TFs on 200-bp human K562 enhancers on M7). See [`Meta_Self_Abstractor_Report.pdf`](https://github.com/jutaipal/self-abstracting-networks/blob/meta-self-abstractor/meta_self_abstractor/Meta_Self_Abstractor_Report.pdf).
- **Inference-time self-abstraction (ITSA)** (`inference-time-self-abstraction`): extends self-abstraction and signed `Autoseed-Anomaly` from offline training to online inference via 42 machine-checked Lean 4.37.1 theorems ([`THEORY.md`](https://github.com/jutaipal/self-abstracting-networks/blob/inference-time-self-abstraction/inference_self_abstraction/THEORY.md) & [`MATH_PROBLEMS_SOLVED.md`](https://github.com/jutaipal/self-abstracting-networks/blob/inference-time-self-abstraction/inference_self_abstraction/MATH_PROBLEMS_SOLVED.md): anytime telescoping-Kraft ping-pong stopping rule `0.6%` 500-null FWER and closed-form Fluid-vs-Crystal MDL phase boundary `29/30` Monte Carlo agreement; zero `sorry`, standard axioms only; no standalone novelty claims) and a 3-timescale engine separating ephemeral anchor-preserving local de-abstraction from MDL-guarded collective promotion. Validated across controlled synthetic shifts (zero-label Statistical CEGAR at 4.1× lower compute; zero-label negative-shoulder AUROC `1.000` vs `0.673` marginal; online epistatic shift $R^2=0.875$–$0.892$ vs `0.519` Continuous TTT and `0.0%` 200-null FWER vs `100%` greedy $n=1$) and strictly causal real biological/sequential streams (`GRB2-SH3` 62k unseen doubles $R^2=-0.008 \to 0.855$ vs `0.714` TTT, `0%` null FWER, while an honest `2VWF.pdb` audit reveals non-contact 3-state hubs at pos 27/49; `Domainome` `PF00046`/`PF00096` and 124 untouched Mozart/Haydn quartet movements expose the sparse-vs-dense shift boundary and show a 1-bit MDL-gated hybrid adapter matches/beats TTT with near-zero null degradation). See [`inference_self_abstraction/README.md`](https://github.com/jutaipal/self-abstracting-networks/blob/inference-time-self-abstraction/inference_self_abstraction/README.md) and [`OPEN_WALLS.md`](https://github.com/jutaipal/self-abstracting-networks/blob/inference-time-self-abstraction/inference_self_abstraction/OPEN_WALLS.md).

## Scientific scope

This repository investigates statistical learning theory, neural network architectures and computational modelling. Gene regulatory sequence and expression datasets provide real-world benchmarks for evaluating predictive accuracy, statistical sensitivity, mechanism recovery and sample efficiency.

The biological sequence analyses are intended for understanding existing biological data and testing computational methods, not for designing, generating or engineering organisms or proteins. Synthetic sequences used in benchmarks serve as controlled computational test cases with known ground truth.

Feature discovery, graph reconstruction and functional evaluation refer to computational operations and assessment of predictive models.

## Theory: identifiability versus reachability

The two strands answer different questions.

### A. Identifiability — what can be learned?

Given the observations and assumptions, which mechanisms are distinguishable at controlled error? Information-theoretic bounds are properties of the statistical experiment, not of the learning algorithm. No abstraction creates information absent from the observations. Sparse structure and reuse of earlier evidence can reduce estimation complexity or increase the power of particular discovery tests, but they cannot evade the bound for the same information and model class.

[Statistical identifiability and discovery power](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/STATISTICAL_IDENTIFIABILITY.md).

### B. Reachability — how does learning get there?

**This is the central research hypothesis.** A generalisable representation may be statistically supported and expressible by the model but difficult to reach through conventional local updates. In systems with a long-tailed distribution of mechanism importance, strong effects can mask weaker ones. Along an inadequate learning path, a learner may fit sampling noise while genuine mechanisms remain unlearned (the *fog of war*).

We propose **self-abstraction**: interleave quantitative fitting, feature discovery and reversible reconstruction of the representation. Pool supported computations, remove unnecessary degrees of freedom, and restore distinctions when evidence warrants them. Coordinated changes, sometimes involving temporary expansion followed by contraction, can open alternative paths. The aim is not merely faster minimisation of training loss, but a path towards better generalisation.

**When should a network add a feature instead of revising an existing one?** A learner should be able to improve a strong feature without losing a weaker one that overlaps it. Our [matrix revision experiments](https://github.com/jutaipal/self-abstracting-networks/tree/matrix-feature-revision/benchmarks/matrix_revision) use patterns of co-activation associated with prediction errors to propose new features alongside existing ones. The network refits them jointly and can revert an unsupported addition. In a synthetic test, limiting feature movement alone hurt prediction, while allowing a related feature to emerge improved prediction and preserved more of the weaker effect. Whether this transfers to measured gene expression remains open.

Reachability has four separately testable objectives:

| Objective | Evidence required |
|---|---|
| **B1. Mechanism recovery** | Recover more genuine mechanisms and interactions, including rare ones, measured by independent functional interventions. |
| **B2. Resistance to overfitting** | Fit less sampling noise and fewer unsupported effects at comparable genuine mechanism recovery; evaluate local variant effects independently of aggregate sequence loss. |
| **B3. Computational efficiency** | Reduce actual discovery, training and inference time, arithmetic and memory at comparable predictive and mechanism recovery performance. |
| **B4. Sample efficiency** | Require fewer initial or new-task examples to attain prespecified prediction and mechanism-recovery targets, including unseen combinations. |

Compare the same data and available prior information, and where possible the same hypothesis class and budget. Measure prediction alongside all four objectives; distinguish training from inference cost and source from target sample cost. Use known-truth and oracle controls, replicated noise, extended training and strong joint, sparse, constructive and transfer baselines. Ablate discovery, abstraction and revision separately. Human learning motivates the hypothesis but does not prove it. Neither low-dimensionality nor the existence of a better endpoint establishes that a particular algorithm can reach it.

[Reachability and optimisation](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/OPTIMISATION_TRACTABILITY.md) · [Efficiency and transfer](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/EFFICIENCY_TRANSFER.md).

### Can the learner detect what it is missing?

Track the **deployed model**, **training search** and **adversary** separately. A useful injected feature can make a good solution reachable without increasing its final description length. A hard feature filter can also exclude the only useful interaction. Keep joint inputs available for a parallel check, and require fresh evidence before a proposed feature changes predictions.

- [Size, feature injection and search barriers](https://github.com/jutaipal/self-abstracting-networks/blob/9c084fa6c7f1d0a5196913fd5146d97a84cebb47/adversarial_self_abstractor/particular/landscape/README.md) gives a finite example where a linear size penalty skips a feasible 11-bit solution. A structural hint helped when aligned and hurt when misleading. See [Kolmogorov (1965)](https://www.mathnet.ru/rus/ppi68), [Levin (1973)](https://www.mathnet.ru/rus/ppi914) and the [annotated sources](https://github.com/jutaipal/self-abstracting-networks/blob/9c084fa6c7f1d0a5196913fd5146d97a84cebb47/adversarial_self_abstractor/particular/landscape/SOURCES.md).
- [Critic capacity and visibility](https://github.com/jutaipal/self-abstracting-networks/blob/9c084fa6c7f1d0a5196913fd5146d97a84cebb47/adversarial_self_abstractor/particular/critics/README.md) tests the same synthetic interaction under column permutations. The arena's residual critic averaged .671 test AUROC within its explicit triple search and .500 outside. In a separate test, choosing specialists or a generalist on validation helped within groups but lost to a single network of equal total width on cross-group interactions. Four ReLU units can already represent the correct decision in this example. A failed search alone cannot establish that more units or data are needed.

A chance score limits what the tested critics found. Check an injected positive control, change the feature grouping, then compare longer fitting and greater width at recorded cost. If all observable variables have the same **joint** law under competing explanations, identifying which is right needs additional information. See [classifier two-sample tests](https://arxiv.org/abs/1610.06545), [limited discriminators](https://proceedings.mlr.press/v70/arora17a.html), [multiple views](https://arxiv.org/abs/1705.07831) and the [adversarial mission](https://github.com/jutaipal/self-abstracting-networks/blob/adversarial-self-abstractor/adversarial_self_abstractor/MISSION.md#before-declaring-a-critic-exhausted).

## Current results at a glance

The comparisons below are restricted experiments or analytical results, not claims of a universally superior learning algorithm.

| Strand/objective | Current evidence | Outstanding question |
|---|---|---|
| A. Identifiability | Exact conditional detection boundaries, transfer bias–variance identities and compositional identifiability results under supplied models. | Unknown overlapping biological mechanisms and valid adaptive inference. |
| B. Learning path | Exact strict-local-minimum trap: 0/100 deliberately trapped starts reach the global optimum with 4000 gradient steps; a paired rewrite plus the same number of gradient steps succeeds in 100/100. | Find useful coordinated rewrites in unknown large models. |
| B1. Mechanisms | Exact-motif sequence benchmark: 40/40 recovered versus mean 4/40 for a small convolution/attention network on two datasets. Fresh degenerate-PWM pilot: pooled learner 44/113 active motif–context effects versus 4/113 for a CNN trained through 192 epochs. | Robust rare PWM and interaction discovery across strong CNNs, seeds and real perturbation data. |
| B2. Noise | In the same PWM pilot, training-noise tracking .342 versus .459 and null-intervention MSE .381 versus 1.155 for the validation-selected extended CNN; test excess MSE 1.237 vs 3.592. | Replicate at matched mechanism recovery, with varied sample size and noise; early underfitting CNN has lower noise tracking. |
| B3. Compute | PWM pilot: pooled discovery/fit 1.45 s vs 18.06 s for 48-epoch CNN budget; compiled exact-word lookup 6.1x faster at batch256 on one CPU, unchanged pooled predictions. | True continuous PWM execution, matched costs, tuned hardware/compiler controls and peak memory. |
| B4. Samples | Shared linear transfer reaches a prespecified error with 32 vs 128 target examples; ordinary PCA ties. Partial revision improves zero-shot/few-shot risk in restricted changed-rule examples. | Distinct sample-count gains over equally informed strong transfer controls; negative transfer with private mechanisms. |

**Real expression:** in a small yeast promoter resplit, fixed position-tolerant affinities reduce mean test MSE by 3.1% vs exact recursive discovery and 4.5% vs full 6-mer ridge. Learned matrix revisions do not improve on fixed affinities. This is not evidence of real mechanism recovery or superiority over a trained CNN.

[Detailed experimental results](#detailed-experimental-results) · [Mathematical framework](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/README.md) · [Mechanism-resolved benchmark catalogue](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks).

**Homology leakage and a more realistic reachability trap:** a new three-seed synthetic PWM experiment supplies the genuine motif affinities alongside a high-dimensional sequence-family memorisation pathway. Strong implicit preference for memorisation permits zero training error with 0/20 mechanisms recovered (mean rare effect ratio 2.6% with shared family nuisance); homologous test error can nevertheless look much better than novel-family error. The same rare-mechanism failure occurs without correlated family nuisance. Contaminated validation did NOT consistently select worse mechanisms in this pilot; causal damage from leakage is not established. An exhaustive local-alignment subset audit using pinned upstream hashFrag filtering modules removed 100/100 injected homologues and retained 100/100 novel sequences. Full BLAST-based hashFrag audit and matched CNN shortcut comparison remain incomplete. [Protocol, results, actual hashFrag integration and limitations](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/homology_leakage).

## Minimal adversarial example: a reachability trap

All four target entries of a 2-by-2 matrix are +1, with diagonal measurements weighted four times more than cross measurements. The model is rank one, P = uv^T, with the same squared loss and ridge penalty throughout. The truth is identifiable and representable.

```text
Observed truth      Trapped prediction      After coordinated rewrite + refit
[ 1   1 ]           [ +.5625  -.5625 ]      [ .9625  .9625 ]
[ 1   1 ]           [ -.5625  +.5625 ]      [ .9625  .9625 ]
                    Loss = .85449           Loss = .09199 (certified global optimum)
```

The trapped solution is a strict nonzero local minimum. Reversing either of two factor signs alone increases loss. Reversing both together preserves the strong diagonal computations and decreases loss, after which local descent reaches the exact regularized optimum. Temporary rank-two expansion offers an alternative anchor-preserving continuous route back to rank one. No extra data or permanent parameters are needed.

From 100 deliberately perturbed trap starts, ordinary descent succeeds 0/100 after 4000 steps; the same gradient-step budget with one evaluated paired rewrite succeeds 100/100. Ordinary uniform random starts succeed 81/100, and a favourable positive start succeeds. This is a counterexample to reliable reachability by a specified local path, not an impossibility theorem for all holistic learning. The rewrite proposal is supplied in this toy problem.

[Exact mathematical proof](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/REACHABILITY_TRAP.md) · [Reproducible numerical experiment](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/reachability_trap) · [Anchor-preserving expansion](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/ANCHOR_PATHS.md).

## The learning spectrum

- **Features-first:** discover supported computational identities, then jointly fit their contributions.
- **Holistic climbing:** jointly optimise feature identities and weights in a fixed representation.
- **Self-abstraction:** the middle ground. Interleave learning, feature extraction, and coordinated graph reconstruction, during training or post hoc.

Learning generates its own guardrails. New features can strengthen, polish, extend (buff), chip away, fragment or reassemble old features. A statistically supported counterexample (*ick*) triggers reconsideration, not automatic deletion. Even the core of an established feature must remain revisable.

## Proposed mechanism

1. Discover supported features; jointly fit their contributions.
2. Reassess residual evidence, including inside established feature boundaries.
3. Propose reversible abstraction or particularisation; temporarily expand the graph if necessary to preserve existing computations while changing representation.
4. Confirm edits on independent or otherwise valid evidence; retain genuine particulars and remove unsupported distinctions.
5. Store broader statistical evidence separately from the executable graph, including dormant hypotheses and the conditioning context of rejected edits. Query it through low-dimensional bottlenecks; avoid repeating the same noise-driven changes.
6. Repeat: correct abstractions can enable discovery of previously inaccessible features.

Post-hoc model extraction reveals what is already encoded; residual discovery can recover what the graph missed if sufficient evidence remains.

## Detailed experimental results

### Conventional neural training misses rare mechanisms in the tested benchmark

On MR001, the learner sees noisy quantitative expression from random 80-bp sequences containing 40 genuine motifs and 8 null controls at long-tailed frequencies. Held-out matched sequence interventions test whether it predicts the effect of each individual motif.

| Method (same two MR001 datasets) | Functionally recovered / 40 (mean) | Rarest 10 active mechanisms recovered (two seeds) | IID excess MSE |
|---|---:|---:|---:|
| Miniature reverse-complement convolution/attention network | **4** | **0/10, 0/10** | 6.843 |
| Network + recursive residual discovery | 37 | 9/10, 8/10 | 2.933 |
| Recursive exact-motif discovery + joint regression | **40** | **10/10, 10/10** | 0.118 |
| Oracle (true motif identities) | 40 | — | 0.0366 |

Functional recovery requires the mean signed intervention effect to be between 50% and 150% of the true effect. The network recovered only 5/40 and 3/40 mechanisms; the recursive learner recovered 40/40 on both datasets. The network's mean rarest-quartile effect ratio was 0.066 versus 0.926 for recursive discovery. Training the first network to 36 rather than 12 epochs did not improve its validation-selected checkpoint.

A separate conventional CNN pilot on the first dataset likewise predicted only **2.1% of the true signed effect magnitude on average in the rarest rank quartile** (2.8% after ordinary continuation); motifscan exact-seed discovery plus joint ridge recovered 46.8%. These are functional prediction failures, not direct proof that no internal detector exists.

[Conventional CNN results](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/RESULTS_MR001.md) · [Convolution/attention comparison and extended training](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/mini_ag).

The exact-word generator favours the exact-motif representation. These are small synthetic experiments with specific architectures, training schedules and two independent datasets, not a claim that CNNs inherently cannot learn rare motifs or an evaluation of pretrained AlphaGenome.

| Experiment | Demonstrated result |
|---|---|
| [Rare motif discovery (MR002)](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/RESULTS_MR002_REVISION.md) | **All 40 active motifs recovered on all six seeds.** Recursive discovery with validation-selected bank size reduces excess MSE from 1.379 (one-pass, 64 features) to 0.0437; oracle 0.0383. |
| [Selective motif abstraction (MR004)](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/revisable_pooling) | **37.7% lower IID excess MSE** and **1.97× rarest-quartile intervention skill** versus recursive exact discovery at 96 feature channels, improving all four frequency bins on each of three seeds. Broad mismatch pooling worsens prediction. |
| [Interleaved learning under signal masking](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/masked_interactions) | **56% lower population excess MSE** than broad one-pass discovery plus joint fitting (0.186 vs 0.423); wins on 7/8 seeds at the same final width under strong masking. Beats the tested three-restart holistic control on 8/8 seeds. |
| [Revisable and overlapping rules](https://github.com/jutaipal/self-abstracting-networks/tree/recursive-discovery-pilot/theory/experiments/abstraction_enables_discovery) | In a three-stage interaction experiment, the original abstraction detects the deliberately masked third-order effect on 0/40 seeds; the revised abstraction on 39/40. Continuous low-rank estimation also detects it, but the revised representation has lower prediction error. |
| [Quantitative sequence expression](https://github.com/jutaipal/self-abstracting-networks/tree/recursive-discovery-pilot/theory/experiments/raw_expression_recursive) | From combined noisy expression measurements, revised groups reduce excess MSE by 35% versus the tested continuous representation and beat variant-level shrinkage on 8/8 fresh seeds in the aligned condition. Known sequence sites and interaction language. |
| [Sparse matrix interactions](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/matrix_interactions/JOINT_REVISIT.md) | All 40 main effects and three interactions recovered on 8/8 enriched seeds. Joint revisitation uses 9% fewer main channels than bulk conditional expansion at similar error; under natural sampling, low-support revisitation recovers the intermediate interaction on 8/8 rather than 5/8 seeds. |

### Newer results: PWM mechanisms, computation and transfer

| Experiment | Demonstrated result and limitation |
|---|---|
| [PWM CNN controls](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/cnn_pwm_controls) | Fresh MR004 main-effect seed: random CNN 2/113 (24 epochs), 4/113 (best checkpoint through 192); same architecture with feature initialization 23/113 (24); recursive pooling 44/113; known-PWM oracle 105/113. Pooled recovers only 1/28 rarest active strata, so rare recovery is far from solved. One dataset/initialization, no systematic CNN tuning. |
| [PWM noise and measured execution](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/cnn_pwm_controls/README.md) | In that pilot, the extended CNN's best validation epoch is 46. Pooled training noise tracking .342 vs .459 for selected CNN, null intervention error .381 vs 1.155; 1.445s vs 18.056s fit through epoch48. Compiled dictionary gives identical pooled predictions (max difference 8.2e-7), batch256 .476 vs 2.890ms CNN raw input path. Naive Python scan is slower. Not a GPU or continuous-PWM execution result. |
| [Conditional motif boundary revision](https://github.com/jutaipal/self-abstracting-networks/blob/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved/revisable_pooling/CONDITIONAL_42005.md) | Negative fresh-seed result: frozen pooled excess MSE 1.200, marginal revision 1.217, conditional revision 1.228; all corrections 1.330. More precise local fitting alone does not solve generalisation. |
| [Conditional reconstruction of interaction rules](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/experiments/nonlinear_composition/CONDITIONAL_RESULTS.md) · [same-evidence control](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/experiments/nonlinear_composition/SAME_EVIDENCE_RESULTS.md) | In 16 changed-span seeds, conditional proposals plus endpoint validation reduce held-out excess MSE 27% vs joint ridge (30% with soft residuals). Eight further seeds: partial revision 31% below tested same-evidence continuous regularization, wins 6/8, tie 1. Supplied favorable old/new subspaces and polynomial language; no improved target sample threshold against strongest controls. |
| [Few-shot and exact low-rank execution](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/efficiency_transfer) | Shared targets: 32 vs 128 examples for target-only ridge at the fixed threshold; ordinary PCA identical, fixed abstraction fails for large private effects. Selected factored computation 7.1x fewer MACs, 5.7x lower CPU latency; small workloads slower. |
| [Real yeast promoter pilot](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/real_expression/yeast_random_pilot) | 3330 measured reporter sequences. First splits: exact recursive discovery mean R² .618 vs .602 for full 6-mer ridge, but pooling/revision worse. Fresh shuffles with wider ridge grid: fixed affinity R² .646, exact .635, learned PWM .639, full 6-mer .629, short words .636. Overlapping splits of one library; no strong CNN comparison or known biological truth. |
| [3D steric filter overlap & VEP clutter](https://github.com/jutaipal/self-abstracting-networks/blob/vep-3d-steric-clutter/benchmarks/vep_game/steric/RESULTS.md) | Track 1 (`PFMC2-3D-VEP`, 3 seeds, [`TFin3D`](https://github.com/jutaipal/TFin3D) geometry): exact-PWM 3D steric cuts flank-clash SNV clutter 64–65% vs unconstrained and naive 1D; de novo learned 3D + `SAN` matrix revision beats 2-layer overlapping `short_kmer_cnn` (+20.6% `snv_r`, −41.8% neutral clutter, 9/16 vs 0/16 high-fidelity PWMs). Track 2 (`M=48` non-steric `feature_kept` Sahu/DREAM): learned 3D + dinucleotide composition beats `short_kmer_cnn` (+1.5% to +12.1% `snv_r`, −20% to −26% clutter). Limitations: requires `within_max` warmup (cold-start steric fails); weak de novo cross-TF 3D angle recovery (r ≈ .07); single-layer `M=48` still trails 2-layer CNN on raw yeast (−9.5%) and 628-motif `PWM500` (−38%, GPU `M=128–628` pending). |
| [`genint-PFMC2` & `.admc2` CNN recovery](https://github.com/jutaipal/self-abstracting-networks/blob/genint-pfmc2-cnn-recovery/genint_pfmc2/RESULTS.md) | Generative 3D Boltzmann simulator extending [`jutaipal/genint`](https://github.com/jutaipal/genint) to 8 real [`TFin3D`](https://github.com/jutaipal/TFin3D) Tier-1 crystal motifs: from a black-box dilated CNN (`test r = .972`, zero motif/3D priors), de novo attributions + 2nd-order spacing–orientation epistasis recover `8/8` PFMs (`r = .962`), hidden TFs' 3D poses (`0.32 bp`, `12.5°`, `1.6 Å` MAE; zero `180°` flips), and downstream 3D steric clashes (`AUROC = .998`), while a post-fit coherence gate (`fit_r >= 0.50`) rejects matched additive CNNs (`fit_r = .105`) to `ND`. Denoised `.admc2` (v0.4) beats mono `.pfmc2` and unfiltered dense `.adm` on finite-sample counts (`100%` sens/spec) and CNN 2-bp ISM (`AUROC = 1.000`, coupled-TF `r = .944` vs `.655`). Track 2 on real biological CNNs remains pending. |

**What has not worked:** naive motif pooling; some neural graph-rewrite and post-hoc attribution reinforcement pilots; conservative individual boundary edits with little evidence; local edits that lose to conventional tree reconstruction; cold-start cross-filter steric competition without motif-sharpening warmup. Under weak masking, joint/one-pass controls can win. The rarest independent matrix interaction remains undetectable when joint observations are absent or extremely sparse. MR004 pair discovery remains weak.

**Scope:** these are benchmark-specific comparisons, not universal superiority or demonstrated improvement on real tissue-specific expression prediction. Equal feature-channel count or final width does not imply equal total description length or compute. The current positive results also admit classical statistical explanations (conditional residual fitting, pooling and shrinkage).

## Mathematical evidence and priorities

[Signal masking](https://github.com/jutaipal/self-abstracting-networks/tree/formal-fog-theory/theory/experiments/masked_interactions): interleaved fitting and residual discovery beats tested broad one-pass and restarted holistic methods under strong masking, but not consistently under weak masking. [Anchor-preserving paths](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/ANCHOR_PATHS.md): exact expansion paths for restricted factorised models. [Revisable guardrails](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/REVERSIBLE_GUARDRAILS.md) and [recursive counterexamples](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/RECURSIVE_ICK.md): conditional revision recovers genuine corrections and avoids permanent rejection; conservative editing can lose rare effects.

Next: benchmark the four reachability objectives jointly, with independent perturbation tests, repeated noise draws, power-law PWM and interaction mechanisms, sample-size and compute sweeps, and strong CNN controls at matched function class where possible. Learn overlapping motif affinities and context-dependent interactions from quantitative sequence-to-expression data; evaluate real perturbations and context transfer. Then improve the mathematical construction of coordinated edits for unknown features. Preserve negative results. Neither aggregate prediction nor compression alone is success.

## Start here

| Resource | Contents |
|---|---|
| [Theory and Lean](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/README.md) | Proofs, derivations and recent benchmarks |
| [Learning spectrum](https://github.com/jutaipal/self-abstracting-networks/blob/formal-fog-theory/theory/LEARNING_SPECTRUM.md) | Features-first, holistic and post-hoc comparisons |
| [Integration](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration) · [benchmark catalogue](https://github.com/jutaipal/self-abstracting-networks/blob/research-integration/benchmarks/README.md) | Organised workstreams and source provenance |
| [Features-first](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) | Rare-feature discovery, memory, attention |
| [Graph learning](https://github.com/jutaipal/self-abstracting-networks/tree/grokking-testbed) · [rewrite experiments](https://github.com/jutaipal/self-abstracting-networks/tree/self-abstraction-rewrite) | Structural learning and biological pilots |
| [Mechanism-resolved sequence benchmarks](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/mechanism_resolved) · [matrix benchmarks](https://github.com/jutaipal/self-abstracting-networks/tree/mechanism-resolved-benchmarks/benchmarks/matrix_interactions) | Per-mechanism intervention metrics and rare-effect recovery |
| [Four-cell VEP & GAME benchmarks](https://github.com/jutaipal/self-abstracting-networks/tree/vep-game-benchmarks/benchmarks/vep_game) · [3D steric filter overlap](https://github.com/jutaipal/self-abstracting-networks/tree/vep-3d-steric-clutter/benchmarks/vep_game/steric) · [TFin3D](https://github.com/jutaipal/TFin3D) | Sequence vs. 1-bp SNV scorecards, CLT clutter diagnostics, and 3D steric competition |
| [`genint-PFMC2` & `.admc2` recovery](https://github.com/jutaipal/self-abstracting-networks/tree/genint-pfmc2-cnn-recovery/genint_pfmc2) | 3D Boltzmann generative simulator, CNN attribution-to-PFMC2/ADMC2 inversion, and denoised dinucleotide overfitting tests |
| [Recursive discovery](https://github.com/jutaipal/self-abstracting-networks/tree/recursive-discovery-pilot) · [motif shoulders](https://github.com/jutaipal/self-abstracting-networks/tree/motifscan-shoulder-pilot) | Recursive and overlapping-feature tests |
| [Connectome motif discovery](https://github.com/jutaipal/self-abstracting-networks/tree/connectome-extension/connectome) · [slides](https://github.com/jutaipal/self-abstracting-networks/blob/connectome-extension/connectome/run/v017_large_circuits/connectome_motifs_slides.pdf) · [validation](https://github.com/jutaipal/self-abstracting-networks/blob/connectome-extension/connectome/run/v017_validation/VALIDATION_REPORT.md) | Graph-PWM circuit discovery across *C. elegans*, larval/adult *Drosophila* (FlyWire v783) and matched RNNs |
| [Adversarial self-abstractor](https://github.com/jutaipal/self-abstracting-networks/tree/adversarial-self-abstractor/adversarial_self_abstractor) · [mission](https://github.com/jutaipal/self-abstracting-networks/blob/adversarial-self-abstractor/adversarial_self_abstractor/MISSION.md) · [general-principle audit](https://github.com/jutaipal/self-abstracting-networks/blob/adversarial-self-abstractor/adversarial_self_abstractor/GENERAL_LEARNING_PRINCIPLE.md) | Closed-loop black-box whitening (DNA & protein DMS) and prior-art audit of extensions required for optimal compression/prediction (MDL, direct residual discovery, NLL + interventional sufficiency, Batch EIG; no novelty claims) |
| [Meta-self-abstractor](https://github.com/jutaipal/self-abstracting-networks/tree/meta-self-abstractor/meta_self_abstractor) · [4-page PDF brief](https://github.com/jutaipal/self-abstracting-networks/blob/meta-self-abstractor/meta_self_abstractor/Meta_Self_Abstractor_Report.pdf) · [scoreboard](https://github.com/jutaipal/self-abstracting-networks/blob/meta-self-abstractor/meta_self_abstractor/SCOREBOARD.tsv) | Single-pass minimal-loop self-abstracting networks (`A7`/`A8`, blind Cycle-0 FQW routing + local Boltzmann competition + non-destructive peeling): 5/5 wins on M1–M5 (DNA, yeast, GRB2-SH3, Domainome) at 15×–119× compression, plus honest cold M6/M7 limits (no novelty claims) |
| [Eight-slide review](https://github.com/jutaipal/self-abstracting-networks/tree/research-integration/docs/ai_ml_review) | Research overview |

## Related repositories and references

- [`jutaipal/TFin3D`](https://github.com/jutaipal/TFin3D) — B-DNA cylindrical TF–DNA coordinate atlas (`PFMC2` v0.2/v0.3, `ADMC2` v0.4 denoised adjacent dinucleotides, pure-NumPy 3D steric kernel, and HT-SELEX → `motifscan` → `.admc2` pipeline).
- [`jutaipal/motifscan`](https://github.com/jutaipal/motifscan) (`tss_motif`) — C/Python motif scanning, `autoseed` de novo PWM & ADM discovery, and MODER2 `.adm`/`.pfm` I/O.
- [`jutaipal/autoseed_graph`](https://github.com/jutaipal/autoseed_graph) — C/OpenMP graph motif discovery (parallel-slope shoulders, vertical-shard pruning, grouped reciprocal nulls, and fuzzy `grow_pwm`).
- [`jutaipal/genint`](https://github.com/jutaipal/genint) — probabilistic PWM sequence generator (`genint-PWM`), extended to 3D `genint-PFMC2` / `genint-ADMC2`.
- [`jutaipal/motifteach`](https://github.com/jutaipal/motifteach) — fine-tuning sequence CNNs on known TF motifs.
- [`MariaOsmala/TFBS`](https://github.com/MariaOsmala/TFBS) — representative human HT-SELEX motif collection (Jolma et al., *Cell* 2013, PMID [23332764](https://pubmed.ncbi.nlm.nih.gov/23332764/); Jolma et al., *Nature* 2015, DOI [10.1038/nature15518](https://doi.org/10.1038/nature15518); Yin et al., *Science* 2017, DOI [10.1126/science.aaj2239](https://doi.org/10.1126/science.aaj2239)).
- [`jttoivon/moder2`](https://github.com/jttoivon/moder2) — MODER2 `.adm` format (Toivonen et al., *Bioinformatics* 2020, DOI [10.1093/bioinformatics/btaa045](https://doi.org/10.1093/bioinformatics/btaa045)).
- [`RubeGroup/ProBound`](https://github.com/RubeGroup/ProBound), [`BussemakerLab/PyProBound`](https://github.com/BussemakerLab/PyProBound) & [MotifCentral](https://motifcentral.org/) — biophysical multi-round SELEX/ChIP binding free-energy (`-ΔΔG/RT`) framework (Rube et al., *Nature Biotechnology* 2022, DOI [10.1038/s41587-022-01307-0](https://doi.org/10.1038/s41587-022-01307-0), PMID [35606422](https://pubmed.ncbi.nlm.nih.gov/35606422/); Li, Melo & Bussemaker, *Genome Biology* 2024, DOI [10.1186/s13059-024-03424-2](https://doi.org/10.1186/s13059-024-03424-2), Zenodo DOI [10.5281/zenodo.13937673](https://doi.org/10.5281/zenodo.13937673)); informs our forward Boltzmann free-energy 2-bp ISM and opt-in SELEX energy calibration.
- [`de-Boer-Lab/Genomic-API-for-Model-Evaluation`](https://github.com/de-Boer-Lab/Genomic-API-for-Model-Evaluation) (GAME) — portable benchmark evaluation API.
- **DNAproDB** (Rohs lab, <https://dnaprodb.usc.edu/>; Sagendorf et al., *NAR* 2020, [PMC7145614](https://pmc.ncbi.nlm.nih.gov/articles/PMC7145614/); Mitra et al., *NAR* 2025, DOI [10.1093/nar/gkae970](https://doi.org/10.1093/nar/gkae970)) and **AlphaFold 3** (Abramson et al., *Nature* 2024, DOI [10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w)).

[Third-party data, source references and licence notices](THIRD_PARTY_DATA.md).

Exploratory research; positive and negative results retained. No general advantage over strong joint optimisation or existing constructive methods is established. Private; institutional IP and licence review pending.

[Previous detailed README](README_DETAILED.md) retains branch-specific reproduction instructions, history and limitations. Run individual experiments in separate checkouts; scripts may overwrite outputs.
