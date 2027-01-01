# The 0.35× screen already finds both signals

The proposed finite-sample floor does not hold for this supplied library. At the original budget the discovery shortlist's top two were exactly correct on all 128 new panels. The unchanged v0.5 admission rule kept both on only six. Restoring weak effects still leaves most variation irreducible. In absolute R² the change is small.

| Frozen procedure | Exact pair, no extra | Signed ≥¼ | Mean test R² | Any false edit, matched permutation | Any false edit, R5 |
|---|---:|---:|---:|---:|---:|
| Parent v0.5 | 6/128 | 11.8%* | −.00115 | 0/256 | 0/256 |
| Always first two | 128/128 | 95.2% | .01368 | 256/256 | 256/256 |
| Train-only Fisher | 122/128 | 94.5% | .01339 | 16/256 | 11/256 |
| Fresh Fisher | 98/128 | 84.7% | .01185 | 9/256 | 12/256 |
| Fresh signed projection | 118/128 | 92.2% | .01315 | 7/256 | 12/256 |
| Uniform joint gate | 120/128 | 69.1% | .00838 | 8/256 | 12/256 |
| Ranked joint gate | 126/128 | 75.6% | .00949 | 6/256 | 12/256 |

*The parent column uses its own R². For signed effects and other non-native metrics its chosen support is refit with the common slope estimator, as specified in [PROTOCOL.md](PROTOCOL.md). Support alone can overstate recovery. The signed comparison penalises conservative attenuation.

## Interpretation

Against the original solver the precommitted ranked rule improved exact support by 93.75 percentage points (paired 95% bootstrap interval 89.06–97.66), and R² by .01063 (.00981–.01143). The pure-null activation interval is 2.45–8.04% and the matched permutation interval 0.86–5.03%. The comparator is more conservative. No claim of improved power **at an identical false positive rate** follows. The signed check beats the ranked gate on R² and clean catastrophic error rate (0.122% vs 0.293% at absolute error above .35, conditional severity .409 vs .412). Discovery-only Fisher is competitive. These controls falsify a claim that the joint optimisation itself is necessary on this panel.

At 150/75, 300/150 and 600/300 the ranked rule achieved exact recovery in 3, 65 and 126 of 128 paired panels. At 0.20× with 600/300 it achieved 16/128 and negative R². Failure moved with the evidence budget. No information limit was identified. The next question is whether we can keep the same simultaneous lower bound positive while moving closer to the empirical optimum along accepted directions. Test on **fresh** panels.

## Reproduction

From the project root with the environment described in the main report, export PYTHONPATH=$PWD and set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1. In benchmarks/replicated_injection run

```sh
nohup python vc_trial.py results/confirm.tsv >vc.log 2>&1
nohup python vc_report.py >report.log 2>&1
gzip -dc results/confirm.tsv.gz | cmp - results/confirm.tsv
```

The original two-worker run took 103 s elapsed. Across workers, generation used 154 s, all proposals and ablations 21.6 s and the native baseline 18.8 s. Worker peak RSS reached 122 MiB. Raw decisions, costs and paired contrasts are under results. The .times file is machine-dependent.
