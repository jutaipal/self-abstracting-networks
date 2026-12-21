# Conditional evidence motif teaching

Follow-up to the RTX 3060 pilot (c00c6f5e3fc1ad71fff845c23070521969dc848a). Its full residual teacher approximately preserved prediction with fewer orthogonal readout directions but cross-position teaching failed. Here we ask whether conditional predictive evidence selects better teacher motifs and whether their gradient is too strong.

## Experiment

Run from this directory with an existing CUDA PyTorch environment:
```bash
nohup bash run_gpu.sh runs/conditional_pilot > conditional.log 2>&1 &
tail -f conditional.log
```
Default 20k task rows, 5k validation, 3 seeds, 5 shared warm epochs + 6 fine epochs, seven arms. First run fetches the pinned data/teacher if needed. Return runs/conditional_pilot.zip. Resume identical arguments with --resume. To get partial results, use ../package_results.py manually. Results are validation-only to avoid repeated adaptive test-set use. Original score.py in parent directory can score frozen models later, but the previously inspected assay cannot provide new independent confirmation. Code retains existing model and checkpoint format.

- task: ordinary task MSE
- full_fixed: original full-motif residual profile objective, lambda .2
- full_weak: same teacher with gradient ratio capped at .02
- evidence_weak: reliability weighted full teacher, cap .02
- evidence_medium: reliability weighted full teacher, cap .1
- shuffled_weights: identical fold weight distribution but motif assignment permuted, cap .02
- decoy_weak: column-shuffled teacher catalogue (real initialization unchanged), cap .02

No hyperparameter is chosen based on the test set. Compare validation MSE at matched task steps and wall time; log active teacher gradients, cosine, hit counts and final vs best epoch. The ratio cap limits raw gradient before global clipping and AdamW; it is not a bound on parameter update ratio. Because gating selectivity varies, cap is not equal total teaching dose. The sparse weighted gate does not re-rank motif matches; it weights the original top two or discards unsupported hits. A lack of hits is an explicit result.

## Matrix evidence

RC-collapsed max PWM score per motif, plus mononucleotide fractions per sequence quarter and global dinucleotide fractions. Split labelled training pool into three folds. For each teaching fold, fit ridge on each other fold and evaluate reciprocal omission gain on the remaining fold. Standardize using fit fold only. For ridge precision P, omitting coordinate j and refitting all others changes the full prediction by (X P[:,j]) beta_j/P[j,j], verified against explicit fitting. Use reciprocal averaged held-out increase in MSE, sign consistency with catalogue and both positive gains. Weight = clip((gain / SE - 2)/3,0,1), zero otherwise. This is a heuristic reliability score, not a formal p-value (reciprocal fits are dependent, correlated motifs, preselected catalogue). Labels of a teaching fold do not enter its own evidence weights; the CNN itself still sees the entire task pool in warm/fine fitting. A whole-label permutation control in the same train split checks whether the matrix selection generates spurious support; not a conditional-null FDR guarantee. Catalogue previously fitted on 300k training rows, so results do not establish de novo discovery with 20k. No test label access. Feature max pooling may miss position-specific or combinatorial mechanisms and sign filtering may reject real context effects.

## Local verification

- Synthetic identity test, known correlated motifs, teaching-fold exclusion and label null passed.
- Real DREAM training-only audit of 20k rows, 3 repeated partitions of same rows: 7/11/6, 8/9/9, 9/6/8 positive motifs; label permutations yield 0 in all nine folds. See actual_audit.json; this does not demonstrate generalization or biological truth.
- 512-row CPU smoke all seven training arms completed; sparse evidence arms had zero eligible sites, while full_weak and decoy_weak produced active gradients capped at .02. That is not an efficacy experiment. GPU not yet tested for this new code.
