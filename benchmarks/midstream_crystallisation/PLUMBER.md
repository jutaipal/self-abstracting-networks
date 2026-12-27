# Alternating analytical injection and local graph repair

27 December 2026 · Synthetic optimisation pilot, 24 worlds followed by 32 fresh worlds.

**Repeated injection is worth keeping as an early accelerator.** Curvature repair rescues a deliberately dormant path. The combination helped on strong rare interactions early, with little remaining advantage over one early injection by step 1000. A correct external prior was the most useful intervention for weak interactions. Routine repairs after prior release sometimes undid that advantage.

## Replication

Mean RMSE on held-out pairs in the planted rare interaction, lower is better. The overall column includes all unseen pairs in the strong case. Null is overall RMSE when the interaction is absent. Both are at step 316.

| Method | Strong 316 | Strong 1000 | Weak 316 | Weak 1000 | Overall | Null |
|---|---:|---:|---:|---:|---:|---:|
| End-to-end GD | .929 | .558 | .557 | .523 | .413 | .316 |
| Momentum | .638 | .637 | .550 | .543 | .356 | .332 |
| One injection at 56 | .699 | .483 | .551 | .544 | .375 | .308 |
| Alternating injection | .511 | .478 | .477 | .500 | .333 | .319 |
| Plumber | .547 | .532 | .524 | .533 | .342 | .353 |
| Hybrid | .482 | .475 | .482 | .505 | .330 | .324 |
| Temporary related prior | .523 | .507 | .358 | .383 | .342 | .291 |
| Prior then injection | .551 | .516 | .380 | .418 | .347 | .301 |
| Prior then plumber | .508 | .513 | .394 | .427 | .346 | .319 |
| Shuffled prior | 1.323 | .734 | .566 | .535 | .503 | .297 |

- The hybrid beat one early injection on strong rare pairs in 30/32 worlds at 316. Mean paired change −.216 (95% interval −.301 to −.140). At 1000 the change was −.008 (−.019 to +.001). Against momentum at 316 the change was −.156 (−.380 to +.007), 18/32 wins. A general advantage over tuned optimisers is unproven.
- The hybrid improved on repeated injection by .028 at 316 on the replication (change −.045 to −.014), but by only .008 in the initial screen (−.024 to +.010). In the initial strong-signal hybrid log across 240 visits, injection won 54 times and the damped step won 184 times. No negative-curvature proposal won, and two visits made no change. The useful combination appears to be rebuilding a path and then refining it. Calling this evidence of repeated saddle escapes would overstate the result.
- In the first screen, weak rare RMSE at 316 was .559 for GD, .580 for repeated injection and .556 for the plumber. The improvement in the fresh sample is inconsistent across stages. Against the related prior alone, adding the plumber raised weak RMSE by .036 (+.011 to +.067) on the replication. That loss matters even when training error falls. Future tests should let a repair compete with the unrepaired trajectory on independent, mechanism-relevant examples.
- The positive control set one incoming/outgoing pair exactly to zero. At 316 its strong rare RMSE fell from 1.588 for GD to .572 with the plumber, .579 with alternating injection and 1.243 with random line searches. On ordinary strong worlds the plumber improved .623 for negative curvature alone to .556 with conditioning repair. Randomly initialised analytical refits reached .630 against .565 for spectral injection. Permuting labels left all methods with rare RMSE above 3 at 316.

## What was tested

The [research summary](../../RESEARCH_SUMMARY.md) describes earlier alternating training and structural edits. The [previous pilot](README.md) inserted a branch once. Here a rank-three bilinear network with row and column offsets changes an existing hidden path repeatedly without growing. This is a controlled test of two specific variants, with no novelty claim.

All ordinary arms start identically. For a paired hidden representation U,V the unit eigenvector z of UᵀU + VᵀV with smallest eigenvalue selects the lowest-energy hidden direction. Set u = Uz, v = Vz. Replacing u,v changes the product by the difference of two outer products, preserving orthogonal hidden directions. Let W be the training mask times 32/512 and g the elementwise product of W and the current residual. The training objective is half weighted squared error plus half the ridge penalty with coefficient λ = .012.

1. **Alternating injection.** Remove that component analytically. Use the leading singular direction of the resulting masked residual to initialise two alternating ridge solves, balance the factor norms and inject both fitted vectors. Resume full-network gradient updates. Controls use the original vector or a random initial direction with the same solves.
2. **Plumber.** Inspect the exact 64-dimensional block Hessian. Its diagonal blocks are diag(W v² + λ) and diag(Wᵀ u² + λ), with elementwise squares. Its cross block is W ⊙ (uvᵀ) − g. Below a minimum eigenvalue of −0.00001, search the most negative direction. Otherwise if the minimum is below 5% of the maximum and the gradient norm exceeds 0.00001, search a damped Newton direction. The line objective is quartic. Compare the real stationary points with zero. A control substitutes a random direction whenever its own diagnosis triggers.
3. **Hybrid.** Choose the larger immediate training objective reduction between the two proposals. All repair arms reject gains at or below 1e−10. Checks occur at 56, 100, 140, 178, 230, 280, 400, 500, 680 and 840. Metrics are recorded before any same-step edit. Diagnostics, line searches and acceptance use training data only.

At a dormant path u = v = 0 the block gradient vanishes and the minimum eigenvalue is λ − σmax(g). The [controlled test](check_plumber.py) crosses this stability boundary and checks the exact new product in a fully observed example. It also checks finite-difference Hessian products, line stationarity and actual objective gains. Ordinary runs can have negative curvature with a nonzero gradient. Their logs do not establish a stationary saddle or a bifurcation of the entire graph.

## Evidence and costs

- [Pilot](plumber.py) uses seeds 79101–79124. A faster GD arm doubles the .09 learning rate. The pilot single injection occurs at 178. [Replication](plumber_replicate.py) uses seeds 80101–80132 and adds the matched first visit at 56, plus heavy-ball momentum .9 and step .045. Prior arms reserve one dormant path until 178, then use the training-only [proposal](component.py) and pull for 36 updates. Subsequent repairs begin at 230. The prior provides extra information and a different warm-up. Only compare its incremental repairs within that family.
- The [simulator](run.py) uses 512 training pairs, leaves 192 confirmation pairs unused, and tests 320 unseen combinations of familiar identities. Strong and weak effects are ±1.6 and ±.5 in a 7 by 7 submatrix. The matched null retains the dense background. Label shuffling is an additional gross diagnostic. Conditions and checkpoints within each world are paired. The [tables](repairs/) include raw trajectories and visit logs, [means](repairs/means.tsv) and [paired contrasts](repairs/paired.tsv). Intervals are descriptive percentile bootstraps of 10,000 paired world resamples with no multiplicity adjustment.
- Signed recovery requires the predicted excess above the true background in the correct direction to reach half the effect. The false-positive fraction uses that magnitude outside the block. Null and permuted arms use the strong threshold. The pilot also records per-world fractions above 1.6 absolute error and mean excess beyond it, and retention of previously recovered pairs within half-effect absolute error. Truth only enters scoring. The [checks](repairs/check.log) include exact first-seed replays with nontraining labels replaced by NaNs in every condition.
- At 316 updates, median unbatched CPU times over eight extra worlds were 16.3 ms for GD, 20.6 ms for injection, 24.8 ms for the plumber and 26.3 ms for the hybrid. Timing is noisy and these are matched step counts, not equal compute. The dense block Hessian scales poorly with width. Testing nonlinear networks, matrix-free curvature estimates and PWM500 remains open. This is no change to the project leaderboard.

## Reproduce

Run from this directory with Python 3.12 and NumPy 2.3.5. The commands regenerate tracked tables. Timing varies.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python plumber.py && python plumber_replicate.py && python check_plumber.py > repairs/check.log && python summarise_plumber.py' > plumber-run.log 2>&1 &
```
