# Which stalled computations should we repair?

[Follow-up to the single-rule sign trap](FOG_ESCAPE.md), 27 December 2026. Small CPU experiment with two shared latent factors. The strongest simple rule was to **realign the context with the largest cross-context training error**. Graph mining located useful interventions but did not establish incremental value over that rule.

## Results

Mean cross-context RMSE on untouched pairs at step 1778, lower is better. All methods start from the same randomly initialised gradient descent checkpoint at step 562 in each world. Evaluate all worlds, including easy ones. Columns are disjoint seed cohorts. Dashes indicate ideas introduced after the first comparison.

| Intervention | 64 worlds | 48 new worlds |
|---|---:|---:|
| Continue gradient descent | 1.162 | 1.215 |
| Out-of-phase flow wave | 1.162 | 1.214 |
| Scalar catapult wave | 1.134 | 1.179 |
| Original local curvature plumber | 1.162 | 1.215 |
| Plumber with temporary third path | 1.115 | 1.056 |
| Temporary plumber plus flow wave | 1.107 | 1.074 |
| Analytical refit of weakest direction | .991 | 1.007 |
| Realign uniformly random site, exact expectation | 1.060 | 1.110 |
| Realign by enriched triangle and calibrated role | 1.109 | 1.122 |
| Realign by peak of measured intervention benefit | — | 1.124 |
| Realign by all calibrated motif scores | — | .852 |
| Realign by number of high-error incident edges | .834 | .852 |
| Realign by total incident squared error | **.798** | **.830** |

- In the replication, largest-residual targeting reduced RMSE by .385 relative to continuing (paired 95% interval .219–.564 improvement) and by .281 relative to the same edit at a random site (.154–.415). Overall RMSE fell from 1.209 to .830, within-context RMSE from 1.027 to .794 and absolute errors above 1.6 from 8.43% to 4.31%. It still lost on 11 of 48 worlds versus continuing, with six ties at saved precision.
- Temporary curvature repair beat the out-of-phase wave by .157 (.061–.273) in the replication. In the initial cohort the difference was only .046 (−.004 to .107). The combined wave and repair changed order across samples. The local curvature rule barely moved the endpoint.
- The enriched triangle triggered in 22/64 and 13/48 worlds. Its initial advantage over random targeting **on the same triggered worlds**, averaged across the entire cohort with zeros elsewhere, was .014 (−.028 to .064). The fresh treatment peak triggered in just 6/48 worlds, improved five versus continuing, and selected the largest-residual site in all six. Using all calibrated motifs instead of strict peaks reached .852 on 26 interventions in 48 worlds. Its difference from always choosing the largest residual was +.022 (−.014 to +.081). Sparse intervention is promising if edits are expensive. No savings in actual runtime have been established.
- In the scrambled control, fresh cross errors were 2.084 for continuing, 2.073 for the wave, 2.088 for temporary plumber, 2.057 for all calibrated motifs and 2.035 for residual targeting. The small residual gain under corruption is worth retaining as a caveat. Predictions remained poor. This control independently flips the sign of each ordered cross-block in training and confirmation, preserving local anchors and block structure while disrupting consistency with intact test truth.

## What is causal here?

The graph has four supplied context nodes. A directed edge i → j records training RMSE from rows in i to columns in j, thresholded at .8. Each edge has eight observations. Within a given checkpoint, fork **all four** interventions and the unedited continuation with identical subsequent dynamics. This measures the effect of moving each site in the simulator. Enrichment alone cannot establish that the motif caused the stall. Sites are context groups provided by the simulator. Discovering equivalent groups inside an unlabelled neural graph remains open.

For factors U and V of the prediction UVᵀ, right-multiply the rows of both factors in one group by the same orthogonal matrix Q. All within-group products and the ridge norm are invariant at the edit. Compute H = Uᵢᵀ Mᵢⱼ Vⱼ + Vᵢᵀ Mⱼᵢᵀ Uⱼ with j denoting all other groups and M the weighted training targets. For H = AΣBᵀ, Q = ABᵀ maximises the cross-target inner product. With missing observations that need not minimise squared error. This is a coordinated change of basis, including possible reflection. No true signs are provided. All four sites have identical structural degree. Random targeting is the average of four RMSEs, without ensembling predictions.

## Discovery and falsification

1. **Mine, seeds 87101–87148.** After a smoke check on the first 12 discovery seeds, call a state slow if its penalised training loss fell by at most 5% between 316 and 562. Of 44 slow states, 35 had confirmation MSE above .8 and nine were below or equal. These are operational plateaus, without a mathematical stationarity guarantee. Use [autoseed_graph](https://github.com/jutaipal/autoseed_graph/blob/08460c38b4cc6fc7565bd2eaf9342581ef7e904d/autoseed_graph/graph_motifs.py) to count connected induced directed triangles. The initial rooted screen returned no usable peak because equivalent roots tied. [Preserved screen](logjams/motifs.tsv). Pool rootings and select strict local maxima of high-minus-low mean counts. A single hot directed edge among six was observed in 21 worlds, 1.029 triangles per high-error graph vs zero in the low-error graphs. Descriptive one-sided max-statistic permutation p=.025 over unrooted motifs, permuting whole worlds 1,999 times (87400). The change to unrooted mining was exploratory.
2. **Calibrate, 87201–87248.** At 100 updates after the intervention, use confirmation MSE improvement relative to the mean across sites in that world. Sum contrasts weighted by rooted occurrences, divide by occurrences plus four, and keep positive scores on supported enriched peaks. Both ends of the hot edge scored positively. Its bystander scored negatively. Each rooted code lists edges 01, 02, 10, 12, 20, 21 in canonical node order with root 2. See [roles](logjams/roles.tsv) and [raw calibration data](logjams/discovery.tsv).
3. **Evaluate, 87301–87364.** Score each site by the sum of its motif weights and abstain without a positive score. A shared seeded permutation resolves ties. The earlier discovery labels and training progress filter are never required to trigger an edit. The optional guard compares noisy confirmation MSE to the matched continuation at 662. Test values enter reporting only.
4. **Replicate, 87501–87548.** After observing low coverage, also apply autoseed local maxima directly to the calibrated treatment contrasts (at least four discovery worlds and four calibration occurrences). Peak 000011 has two high-error edges leaving the root. The dense variant uses all supported signed scores and abstains unless the maximum is positive. Giving the peak a largest-residual fallback reproduced residual targeting exactly. All 48 runs are fresh. Intervals use 10,000 paired world bootstrap resamples (87601), descriptive without adjustment. Sampling four candidate interventions or repeated checkpoints does not multiply the number of independent worlds.

## Comparison details and reproduction

The 32 × 32 task retains [the balanced split](fog_escape.py), 288 training, 128 confirmation and 608 test cells with recurring identities. Factors are orthogonal within each of four groups, amplitudes 1 and .75, observation SD .35. The [flow schedules](https://github.com/jutaipal/self-abstracting-networks/blob/cc9282509847057d31f76a3772b5e71d702b9bdc/benchmarks/wormhole_flow_waves/run_wormhole_bakeoff.py) modulate U and V steps from the fork, independently mean-matched to .18 with ridge .012. All 1,216 rates per side match the reference. This compares schedules under the same full-batch GD, without the original AdamW, ReLU architecture or push-pull auxiliary penalties. The expanded arms add one path for 100 steps and compress by rank-two SVD. Final rank and update counts match. Hessian, SVD, branch memory and intervention costs differ. No equal-time or biological generalisation claim.

[Paired contrasts and metrics](logjams/summary.tsv) · [Primary scores](logjams/shared.tsv) · [Scrambled](logjams/scramble.tsv) · [Fresh replication](logjams/confirm.tsv) · [Checks](logjams/check.log)

From this directory use Python 3.12, NumPy 2.3.5 and NetworkX 3.4.2. Use the pinned autoseed_graph module linked above as graph_motifs.py beside logjam.py or install that revision. For schedule verification set WAVE_SOURCE to the original run_wormhole_bakeoff.py path. Only its schedule function is executed. Without that argument the remaining checks still run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python logjam.py && python jam_roles.py && python jam_eval.py && python jam_confirm.py && python jam_summary.py && python check_jam.py ${WAVE_SOURCE:+"$WAVE_SOURCE"}' > logjams-run.log 2>&1 &
```

The next discriminating test is to match candidate sites by incident error and hot degree, then test whether topology predicts extra benefit on new graphs. A four-node graph gives little room for topology to add information. PWM500 and discovery of the sites themselves remain deferred.
