# Eight contexts: transfer, repeated repair and a fallback

27 December 2026. On this synthetic problem, trying a spectral refit and switching to repeated local repairs if it fails its training check was the most promising combination. Neither the learned graph score nor a wave schedule consistently beat simpler targeting.

## Fresh test of the combination

After inspecting the initial cohorts, we fixed this rule at update 562. Try the analytical replacement of the weakest factor direction. If its reduction of penalised training loss exceeds 1e−10, keep the refit and continue training. Otherwise realign the context with the greatest incident training error at 562, 740 and 900, recalculating after each period of training. Only one trajectory needs to continue. No test or confirmation labels enter this choice.

| Method | Cross RMSE | Overall RMSE | Errors above 1.6 |
|---|---:|---:|---:|
| Continue gradient descent | .911 | .908 | 6.81% |
| Refit once if accepted | .430 | .431 | 1.31% |
| Three adaptive repairs | .415 | .415 | 1.20% |
| Refit or fall back to three repairs | **.312** | **.313** | **0.25%** |

[Fresh paired results](scale8/fresh.tsv) and [intervals](scale8/fresh.log). 32 independent two-factor worlds, seeds 88501–88532, test labels masked in fitting. Refit accepted in 23. At 1778, mean fallback minus baseline cross RMSE was −.599 (95% paired interval −.736 to −.454), versus refit −.118 (−.248 to −.012) and versus adaptive −.103 (−.221 to +.001). The last comparison remains uncertain. Bootstrap seed 88590, 10,000 draws. [Independent implementation](scale_validate.py) checked against the original first world. This is evidence for complementary effects in a small simulator. It does not establish transfer to deep networks or real sequences.

## Initial comparison

Mean RMSE on unseen cross-context pairs at 1778. [All checkpoints and paired contrasts](scale8/summary.tsv). Lower is better.

| Arm | Two factors, 48 worlds | Four factors, 32 worlds | Scrambled, 24 worlds |
|---|---:|---:|---:|
| Continue gradient descent | .933 | 1.233 | 1.871 |
| Out-of-phase flow wave | .943 | 1.254 | 1.865 |
| Scalar wave | .933 | 1.233 | 1.871 |
| Local curvature plumber | .935 | 1.232 | 1.871 |
| Temporary extra path, plumber | .622 | 1.234 | 1.862 |
| Temporary extra path, random | .923 | 1.233 | 1.867 |
| Spectral refit once | .443 | 1.233 | 1.871 |
| One transferred motif repair | .756 | 1.190 | 1.860 |
| One largest-residual repair | .722 | 1.171 | 1.860 |
| Three random sites | .740 | 1.150 | 1.872 |
| Three sites, initial ranking | .521 | 1.114 | 1.861 |
| Three adaptive repairs | .467 | 1.091 | 1.862 |
| Adaptive with rollback | .481 | 1.100 | 1.860 |
| Adaptive with wave | .465 | 1.105 | 1.860 |

- Three adaptive repairs beat one on both tasks (differences −.255 and −.079). Against three random sites the differences were −.273 and −.058. Against the initial ranking, both intervals included zero. Repeated intervention has more support here than the specific choice to rerank. Neither short confirmation rollback nor adding waves reliably helped.
- Four-factor adaptive repair beat ordinary training in 27/32 worlds (mean −.142, interval −.213 to −.081). On the corrupted control its gain was small and uncertain (−.009, interval −.038 to +.010). In the four-factor case [all 32 refit proposals](scale8/refit.tsv) failed the training gain criterion, compared with 13/48 failures in the two-factor case. The observed failure happened before adoption. The effect of forcing those proposals is unknown. The [exploratory replay](scale8/fallback.tsv) gave .390 and 1.091, motivating the fresh two-factor test. The fallback is identical to adaptive when every refit is rejected.
- **Graph transfer.** The dense four-context motif score beat a uniformly chosen site at matched coverage by .121 on the two-factor task but only .019 on four factors. Single-site residual targeting was numerically better in both. In the [degree and error matched comparison](scale8/matched.tsv), the higher motif score averaged .055 lower RMSE across 22 eligible two-factor worlds, with just 11 wins and a median near zero. The direction reversed on four factors (+.013, 7/23 wins). No reliable added value from topology at fixed error and degree. This tests transfer of old motif weights, leaving new mining on larger graphs open.
- **Scope.** This is a small study of an imposed context partition. We have not shown that the nodes can be discovered or that relative ranking generalises outside this model family. Further work should vary observation density independently of rank to distinguish lack of evidence from optimisation failure.

## Experimental record

[Code](jam_scale.py) extends the [four-context experiment](LOGJAM.md). Each world has eight supplied groups of eight identities per side. The noiseless 64 × 64 target has either two factors with amplitudes 1 and .75, or four with the same amplitudes repeated and divided by √2. Both sides have orthogonal columns within groups. Noise SD .35. Each row and column has six training observations within its own group, one in each of seven other groups and one confirmation observation per group. Weights are 4/31 within and 1/31 across. Train, confirmation and test contain 832, 512 and 2,752 pairs. These are unseen combinations of familiar identities. Extra factors double the raw fitted parameters from 256 to 512 at fixed sample count. Stronger within-group weighting than in the previous benchmark and the lower learning rate make this a new test, not a clean scaling law.

- Seeds 88101–88148 (two factors), 88201–88232 (four). The first 24 two-factor worlds also have a matched control that randomises relative signs by directed cross-block in training and confirmation. Test truth stays intact. These control runs are paired with the originals. No supplied rule dictionary.
- The excluded smoke seed 88999 exposed [numerical overflow](scale_initial.log) with the original .18 mean step. A [diagnostic replay](scale_probe.log) located it in the scalar wave, 87 updates into the schedule (zero-based). All arms then used .09 for warm-up and mean continuation step, with ridge .012. [Second smoke](scale_smoke.log). No averaging over failed runs. The out-of-phase and scalar rates use the previous schedule, mean matched per side over 1,216 updates. All start from the same step-562 checkpoint and end at 1,778. Checkpoints at 662 and 1,000 are repeated measures.
- Each local edit jointly rotates or reflects both factor matrices in one context by an orthogonal alignment estimated on cross-context training targets. Every within-context prediction is invariant at the instant of the edit. At 562, 740 and 900, adaptive selection recalculates the largest sum of incident mean squared training errors. It can revisit a site. Fixed order visits the three original highest sites, random visits three distinct sites. Guard runs a second, unedited copy for 100 updates per visit and restores it unless confirmation improves on a fresh disjoint fold. Site validation gains in the raw tables are diagnostics only.
- Refit, original curvature plumber and temporary rank expansion each intervene once at 562. Expansion adds one path for 100 steps and truncates by SVD. Equal update counts do not imply equal time or memory. The original calibrated motifs and direct treatment peak from [jam_confirm.py](jam_confirm.py) are used without relearning, with the same .8 edge RMSE threshold. Scores sum over 21 rooted triangles per site. Nonpositive maximum means abstention. A random one-site comparison averages the eight separate test RMSEs. No test-based site selection.
- [Pairs](scale8/pairs.tsv) compare the same edit made separately at two sites of equal high-error edge degree. The stricter comparison also requires larger incident error sum ≤1.10 times smaller. Tied motif scores give no ranking and are excluded. Average the higher-minus-lower motif score site's RMSE difference within a world first, then across eligible worlds. This tests whether the ranking predicts extra benefit. It cannot identify topology as its cause. [Summary code](jam_scale_summary.py) uses 10,000 world bootstrap resamples (88400 and 88401). Intervals are descriptive, unadjusted for multiple comparisons. Wins and ties in the main table use tolerance 1e−6.
- [Verification](scale8/verify.log) includes an independent count via autoseed_graph, schedule budgets, paired corruption, site order and guard decisions. The runner replays the first seed of each condition with test labels hidden and requires identical saved outputs. [Diagnostics](scale8/diagnostics.log) include coverage, rollbacks and distinct sites visited. Raw [scores, edit logs and per-site features](scale8/) retain negative controls.

Reproduce from this directory with Python 3.12, NumPy 2.3.5, NetworkX 3.4.2 and the pinned autoseed_graph module per [LOGJAM.md](LOGJAM.md). Keep the original logjams/motifs.tsv in place. Three CPU workers.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'python jam_scale.py && python jam_scale_summary.py && python check_jam_scale.py && python scale_refit.py && python scale_fallback.py && python scale_validate.py' > scale8-run.log 2>&1 &
```
