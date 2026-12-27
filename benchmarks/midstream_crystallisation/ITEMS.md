# Item diversity changes which model transfers

2026-12-27 · Small synthetic CPU pilot following [HIERARCHY.md](HIERARCHY.md) at 6c492533. The previous hierarchy excelled at unseen pairs of familiar items and struggled with unseen items. If too few distinct examples constrained each nonlinear encoder, increasing item diversity should help transfer even when the label budget stays fixed.

## Results

Mean test RMSE after 1,778 updates over 16 paired worlds. Lower is better. Each design below uses 2,048 training pairs. Items are counted per context on each side. Wins compare hierarchy against linear on new items.

| Items × labels per item | Familiar linear | Familiar hierarchy | New linear | New hierarchy | Wins |
|---|---:|---:|---:|---:|---:|
| 8 × 32 | .199 | .111 | .380 | .425 | 1/16 |
| 16 × 16 | .235 | .145 | .309 | .285 | 12/16 |
| 32 × 8 | .248 | .164 | .286 | .219 | 16/16 |

Spreading labels over four times as many items reduced hierarchical new-item RMSE by 48.4% (paired change −.206, bootstrap 95% interval −.228 to −.182). Familiar-pair error rose in all 16 worlds (+.053, .043 to .063). Linear transfer also improved (−.094), so some benefit is shared. At 32 × 8 the hierarchy beat linear by .067 (.051 to .081). Across all new pairs the fraction of hierarchical absolute errors above 1.6 fell from .287% to zero observed.

**Both axes matter.** Each cell below gives linear / hierarchical new-item test RMSE. More partners help at every item count. With 8 items even 32 partners were insufficient to beat linear on average. With 16 items the ranking reversed between 8 and 16 partners.

| Items per context | 8 partners | 16 partners | 32 partners |
|---|---:|---:|---:|
| 8 | .458 / .559 | .400 / .453 | .380 / .425 |
| 16 | .329 / .364 | .309 / .285 | .299 / .252 |
| 32 | .286 / .219 | .277 / .168 | .273 / .141 |

**Two ways to miss the result.** At 8 × 32, familiar validation chose the hierarchy every time, picking the worse new-item predictor 15/16 times. New-item validation made zero such errors there, four at 16 × 16 and zero at 32 × 8. But even new-item validation at 32 × 8 chose the hierarchy only 1/16 times at step 100, then 13, 16, 16 and 16 times at steps 316, 562, 1,000 and 1,778. Test wins were 1, 14, 15, 16 and 16. An early screen would have discarded 15 eventual winners despite correctly ranking the early fits.

**Falsification.** On the first eight paired seeds we flipped signs independently by ordered cross-context block for training and both validation sets, preserving within-context labels, magnitudes and clean tests. Hierarchical new-item sign error was 50.2%, 51.3%, 50.7% in table order. In a separate follow-up on eight fresh worlds (91401–91408) we relaxed balanced context coverage by attempting ten edge swaps per training pair, preserving degree and protecting held-out pairs. With fresh noise, linear / hierarchy new-item RMSE was .383 / .408, .303 / .295 and .286 / .225. Wins were 3, 5 and 8 of 8. Both models benefited from broader sampling in 8/8 worlds. The middle ranking is less stable. These swaps do not guarantee uniform graph sampling.

## Design and limits

- Seeds 91201–91216 pair all nine designs and both models. Eight contexts per side, b independent norm-two four-dimensional descriptors per context and d distinct labels per item give 8bd training pairs (512–8,192). Doubling b and d permits exact equal-budget diagonals. Item sets are nested and partner sets are nested at fixed b. Changing b reallocates partners. Each group of eight partners includes one from each context, unlike the earlier local-heavy 13-partner design. Compare within this experiment. Repeated pairs share noise (SD .30).
- The [original generator](hierarchy.py) supplies rotations, nonlinear teacher, initial weights and anchor items. Every fit starts fresh. Equal-weight models both predict by rank-two dot products. Linear uses separate context projections (128 parameters). The hierarchy uses context-specific width-six tanh layers and a shared projection (396). Full-batch learning rates .035 and .0025 for the shared projection, ridge .002. Weight 64/(8bd) per observation holds total gradient weight per context constant.
- Each validation regime has 512 noisy labels outside the training budget. One uses disjoint pairs on the first eight training items per context. The [other](hierarchy_validation.py) uses independent items on both sides. Each fixed read selects the lower validation MSE. Tests only score predictions against noiseless truth, with 448 reserved cross-context pairs on familiar items and 3,584 on separate new items. The all-new metrics also include 512 within-context pairs. No test score chooses a model, threshold or stopping point. Uncertainty uses 10,000 paired bootstrap resamples of worlds (91300), descriptive and unadjusted. Pairs, checkpoints and design cells are dependent.
- Repeated labels can refine an item's latent position without constraining the mapping between observed items. That is a plausible explanation, not an identified mechanism. The teacher favours nonlinear structure. The comparison does not isolate sharing from nonlinearity or capacity, price extra items, match compute, test novel contexts or establish rare-mechanism discovery. PWM500 remains pending. A useful next control is a capacity-matched nonlinear model without a shared head. Keep separate ladders for items, partners and updates, with validation matched to deployment.

## Reproduction

Run here with GCC, Python 3.12 and NumPy 2.3.5. The command regenerates the TSVs. One CPU thread suffices.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec 'gcc -Wall -Wextra -Werror -O3 -fPIC -shared item_fit.c -lm -o item_fit.so && python item_ladder.py && python check_items.py && python item_summary.py && python item_rewire.py' > items-run.log 2>&1 &
```

The [excluded preflight](items/preflight.log) caught an eightfold gradient scaling error in the new [sparse solver](item_fit.c) before scored runs. After correction, [checks](check_items.py) matched the original NumPy refit on 90601 within 1e−10 and all nine one-step dense updates within 1e−12. Smoke seed 91999 is excluded. [Replay log](items/check.log) records exact reproduction of the first main and corrupted seeds and split checks.

[Design](item_ladder.py) · [Raw](items/raw.tsv) · [Sign control](items/scramble.tsv) · [Summary code](item_summary.py) · [Means](items/means.tsv) · [Paired contrasts](items/pairs.tsv) · [Validation choices](items/selection.tsv) · [Rewiring](item_rewire.py) · [Fresh replication](items/rewire.tsv)
