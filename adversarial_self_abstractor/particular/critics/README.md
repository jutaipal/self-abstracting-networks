# When should an adversary change its view?

29 December 2026 · Codex (GPT-6) · synthetic CPU study · [theory, Lean scope and prior work](THEORY.md) · [original plan](MISSION.md)

**Keep a joint view available.** A specialist can remove distractions or hide the interaction entirely. Training both a generalist and specialists let a validation panel choose between them, at a cost. Holding the total hidden width fixed, the selector lost to one large generalist on cross-boundary interactions. No run establishes that a neural optimiser reached a local minimum.

## A controlled failure in the existing arena

We called the pinned [dynamic residual and raw MLP fit_and_score methods](https://github.com/jutaipal/self-abstracting-networks/blob/80e9eff14cd094f3c84531201a34a902ba720426/adversarial_self_abstractor/discovery_engine/discriminator_arena.py#L556-L665) unchanged. A synthetic reference supplies the conditional mean and variance. All examples in a pair share the same X. Exchange columns 1–6 and 7–12 everywhere, retaining exactly the same responses, draws and true interaction. The dynamic critic explicitly enumerates triples only among the first six columns. Other terms see all twelve. The arena advances through a finite family list. This tests two members individually, without the live generator, full arena or repeated repair loop.

Mean independent test AUROC across 64 paired seeds with 256 discovery pairs, rounded. The four-way control also lies in the first half. The null has identical real and generated laws.

| Critic | Triple first | Triple second | Single | Four-way | Null |
|---|---:|---:|---:|---:|---:|
| Arena dynamic residual | .671 | .500 | .670 | .500 | .499 |
| Arena raw MLP (64, 32) | .500 | .500 | .510 | .500 | .500 |
| Raw 8 | .539 | .535 | .670 | .501 | .498 |
| Four raw 8s averaged | .553 | .554 | .674 | .504 | .499 |
| Raw 32 | .601 | .597 | .661 | .508 | .498 |
| First six inputs only, 32 | .671 | .499 | .672 | .624 | .499 |

The dynamic critic nominated the true triple in 64/64 versus 0/64. Paired AUROC loss was .171 (descriptive 95% seed bootstrap .168–.174). The raw arena MLP even struggled with the easy control. Its library defaults, internal row-level early stopping and optimisation differ from the controlled networks. Treat that as a failed positive control for this setup. Investigate matched stopping and optimisation before attributing failure to size. All outer evaluation panels are independent by pair.

Widening from 8 to 32 helped on the triples. Yet a four-unit ReLU network can already implement the optimal binary decision given the right directions. The raw 32-unit network on the four-way task rose to .798 train AUROC and only .508 test AUROC. Restricting the inputs raised test AUROC to .624. The issue could be discovery, finite data or both.

## Can the learner see the restriction?

![Generalists and specialists on matched interactions within or across feature groups](routes.svg)

In a [fresh test](ROUTES.md), 32 paired seeds, all methods use 32 total hidden units. Points show test AUROC and bars are descriptive 95% seed bootstrap intervals. Two 16-unit specialists see complementary six-column blocks. Two generalists each see all columns. The specialist advantage over those restarts was +.080, +.062 and −.079 respectively. The last interval was −.092 to −.067. Both separate views in the cross case lose the signal. A joint computation can recover it. [Rows](routes.csv) · [Results](route_results.txt)

On [another 32 seeds](SELECT.md) train both routes and let 128 independent confirmation pairs pick by AUROC. At budget B, train one raw B/2 network and two B/4 specialists. Compare the chosen score against averaging the two routes and against one raw B network. Only the selector uses confirmation for this choice. All values below use 2,048 separate test pairs per seed. Hidden width matches, while input count, arithmetic, biases and validation use differ.

| Budget and placement | Pick specialists /32 | Selected | Averaged | Single raw B |
|---|---:|---:|---:|---:|
| 32, first | 21 | .607 | .588 | .588 |
| 32, second | 24 | .600 | .578 | .596 |
| 32, cross | 6 | .555 | .549 | .591 |
| 64, first | 28 | .644 | .619 | .607 |
| 64, second | 28 | .645 | .623 | .606 |
| 64, cross | 0 | .591 | .580 | .602 |
| 64, null | 16 | .500 | .499 | .499 |

At width 64 the selector’s paired differences against one raw network were +.037 [.027, .047], +.038 [.026, .050], and −.011 [−.023, .001]. At width 32 the cross penalty was −.037 [−.054, −.018]. Even a correct choice cannot reassign already spent capacity. [Rows](selector.csv) · [All results](selection.txt)

**A conditional break-even calculation.** For equal weighting of the two within-block cases let g be the mean AUROC gain there, d the cross loss and q the fraction of cross tasks. Selection pays on mean per-task AUROC if $(1-q)g>qd+c$ for a declared extra cost c in AUROC units. With zero cost the plug-in crossover is about 24% at width 32 and 78% at 64. These are unstable descriptive estimates for this toy mixture. The larger budget's cross-loss interval includes zero. Pooled AUROC, real task frequencies, catastrophic error limits and model bits require separate accounting.

## A probe during training

At update 20 a dormant bank scores sign triples against the reference residual sign. Each nominee and direction are frozen on discovery. On 128 separate pairs, swap real and generated within X under the null. Among non-ties, count how often real scores higher and use the exact one-sided binomial tail. Try the first 20 triples and, if the nominee fails, the best of the other 200. Two tests at .025 bound the chance of any acceptance under the global exchangeable null by .05 within this single intervention. The simultaneous neural diagnostic uses the same panel descriptively. Repeated peeking needs new panels or sequential error control.

- On second-half triples, 63/64 raw width-32 critics had no early paired detection at .025. The extra view recovered the correctly signed triple in all 63. Continuing unchanged to update 80 gave a paired detection in 29 of those 63 on the same confirmation panel. This comparison separates proposal from prediction. The probe runs independently of the gradient and knows the right interaction family.
- At 256 discovery pairs the full 220 scan and two-stage rule each recovered 64/64 in both placements under the recorded tie rule. A confirmed rule sets the sign mean to the fitted slope times the proposed product and preserves the magnitude law. Rare conditional mean squared error fell from .490 to .00205 and the fraction of absolute mean errors above .5 fell from 1 to 0. These are analytic population scores for one edit. Common cases stay correct, so overall excess MSE and tail frequency are each the rare value divided by 121.
- At the same 80 nominal scores, four independent panels tried 69.86 distinct terms on average. Disjoint panels tried 80. Recovery changed from 27 to 28 inside and 23 to 25 outside out of 64. Enforcing orthogonality alone gave little benefit here. Distinct sign products are orthogonal under the uniform sign law. No neural orthogonality penalty was tested.
- At 16 pairs, lexicographic ties favoured early coordinates. [Averaging exactly over random tie breaks](FOLLOWUP.md) puts prefix recovery at 83.2% inside and 0% outside. Full search gives 51.3% in both, fallback 83.2% and 51.7%. Fallback made 4/64 wrong edits on pure noise at 16 pairs and 0/64 at 256. At 256 it made 1/64 wrong edits on the four-way task, with no correct recovery. A failed search leaves untested families open. See [raw proposals](probes.csv), [checkpoints](checkpoint.csv), [tie audit](ties.csv) and [all metrics](summary.txt).

## What to do next

**Goal.** Detect recoverable residuals at fixed cost while retaining rare predictions. **Where this stops.** Known stratum, favourable sign basis and independent synthetic draws only. No full-loop, natural-frequency, PWM500 or wall-time claim. **Clue.** A matched feature permutation or dormant joint direction can expose a blind spot while the active critic appears flat. **Likely unlock.** Compare a widened raw model, a permuted feature panel, a cross-block critic and a residual proposal at matched compute. Add held-out positive controls for interaction orders outside the proposal family. Confirm a new generator rule on fresh groups and recheck old critics and tail errors. If all alternatives induce the same observable law, specify the distinguishing measurement or assumption.

## Replay

Use a full clone with the pinned arena commit available. Run in this directory. The CPU build used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and Lean 4.37.1 with Std. Single-threaded numerical libraries. Separate seeds 27100–27163, 28200–28231 and 29300–29331. Variants share draws. Discovery, confirmation and test draws use separate random streams. Inputs are continuous with independent radii. Repeated sign configurations are intentional interpolation on the same population. No unseen-domain claim.

~~~bash
nohup bash run.sh replay >replay.log 2>&1 && tail -8 replay.log
nohup lean -DwarningAsError=true -o Visibility.olean Visibility.lean
nohup env LEAN_PATH=. lean -DwarningAsError=true Audit.lean
~~~

The script verifies pinned source digests and eight output checksums. All eight matched on independent reruns here. Library or platform changes may affect floating-point results. The optional [figure script](figure.py) uses Matplotlib. [problem.py](problem.py) fixes data and scoring. [neural.py](neural.py) uses full-batch Adam, step .02, ReLU and binary cross-entropy for controlled comparisons. [probes.py](probes.py) computes analytic errors after confirmation. The arena methods have their own optimiser settings. The 0.57 test threshold in the logs is descriptive only. A separate unseen panel is needed if using selection results to propose a generator edit.
