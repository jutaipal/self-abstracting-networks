# Which stage loses the weak effects?

1 January 2027 · Exploratory, before the new admission rule.

We start at `rsgl-v05-theory-and-real-graphs` commit `ffd200b8cf674f1500171689e3ce7d5d23054433`. The handoff's V5_M3 interprets low two-feature recovery at 0.35× as a finite-sample floor. A necessary diagnostic is whether train-only discovery can already rank both true inputs.

In **32 of 32** discovery panels, the two highest energy columns were exactly the two true features. The unmodified held-out MDL search retained both on **2/32**, one on **4/32** and neither on **26/32**. This localises the bottleneck to *admission*, conditional on the supplied feature library. The replicated screen is independent of test labels. These seeds were used to form a hypothesis and will not count towards confirmation.

From the repository root, with NumPy and one BLAS thread, run

```sh
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1
cd benchmarks/replicated_injection
nohup python audit_screen.py /tmp/screen.tsv > /tmp/screen.log 2>&1
cmp /tmp/screen.tsv results/exploration.tsv
```

The v0.5 simulator supplies exactly one product alongside 8 raw columns and 240 independent noise columns. Task signs are independently sampled and can accidentally agree. Its R5 control changes dimension and dictionary size. Neither balanced signs nor de novo interaction discovery follows from this benchmark. Preserve the R5 case and add matched permutations.

### What to change

Use training to write a complete directed change in predictions, including relative signs, then spend fresh labels to check that change. In a predictive test conditional on the fitted writer, one can test a scalar contrast for a frozen direction. It is still necessary to account for the number of directions tested on fresh labels, any selection using them and the overlap between simultaneous edits. Description length for sending a standalone fitted model is a different objective. This distinction bears on the 29 December feature-injection question.

### Connected work

- [RSGL v0.2](../rsgl_v02/rsgl_v02_lang.py) supplies typed, reversible interior edits. Check whole-program output changes at the proposed site.
- [RSGL v0.5](../rsgl_v05/variance_component_eb.py) supplies the unchanged discovery and baseline solver.
- [FHS × SGL](https://github.com/jutaipal/self-abstracting-networks/tree/ea245380a/benchmarks/self_abstracting_graph_language) uses independent replications to distinguish coherent effects from sampling noise. Here we condition on one replica and ask for positive gain from the learned direction on another.
- [Language v4](https://github.com/jutaipal/self-abstracting-networks/tree/4d0e91afd/benchmarks/self_abstracting_lang_v4) handles repeated search. A one-round confirmatory test cannot be recycled indefinitely.
- [PWM500](https://github.com/jutaipal/self-abstracting-networks/tree/0f199658c02a44c2a135f702a1a972b6b2ae68e2/benchmarks/pwm500) is the sequence track. Its eight simultaneous outputs on a shared sequence must stay together.
