# How many partners does transfer need?

Fresh paired replication and upper-layer controls for [ITEMS.md](ITEMS.md) and [HIERARCHY.md](HIERARCHY.md). On this synthetic teacher, sampling more items helped both models transfer. **Learning a shared upper layer was unnecessary for most of the observed gain over linear.** Estimating nonlinear encoders appears to require both diverse inputs and enough labels per input.

## Fixed training budgets

Mean cross-context test RMSE at 1,778 updates. Pairs of familiar items are unseen combinations. New pairs have two entirely unseen items. Wins count worlds where shared beat linear on new items. The last two columns count selections of the worse new-item model by each validation regime.

| Labels | Items × partners | Familiar linear / shared | New linear / shared | Wins | Familiar validation errors | New validation errors |
|---|---|---|---|---|---|---|
| 1,024 | 8 × 16 | .226 / .164 | .384 / .450 | 0/12 | 12 | 0 |
| 1,024 | 16 × 8 | .267 / .223 | .332 / .359 | 2/12 | 10 | 3 |
| 1,024 | 32 × 4 | .283 / .240 | .308 / .314 | 4/12 | 7 | 2 |
| 2,048 | 8 × 32 | .207 / .111 | .370 / .417 | 0/12 | 12 | 2 |
| 2,048 | 16 × 16 | .242 / .150 | .316 / .289 | 9/12 | 3 | 5 |
| 2,048 | 32 × 8 | .260 / .162 | .285 / .216 | 12/12 | 0 | 0 |

At each budget moving from 8 to 32 items improved new-item and worsened familiar-pair error in every world for both models. The shared model's paired new-item change was −.137 [−.158, −.118] at 1,024 and −.201 [−.227, −.173] at 2,048. With 32 items and 8 partners an early screen at step 100 would again reject the eventual winner in 11/12 worlds using new-item validation. Test wins grew from 0 to 11, 11, 12 and 12 across the five reads.

At 16 items, mean new-item RMSE differences (shared minus linear) were +.027, +.016, +.002, −.011 and −.027 at 8, 10, 12, 14 and 16 partners. All three interior intervals include zero. The apparent crossing between 12 and 14 depends on training duration and seed. New-item validation itself chose incorrectly in 5/12 worlds at 16 × 16.

## Is the shared projection responsible?

All nonlinear models start with identical predictions and width-six encoders. The original shared 6 × 2 projection learns from all contexts. Local heads start as identical copies and update independently per side and context. Frozen heads keep that initial projection while training the encoders. The models have 396, 576 and 384 trainable parameters, respectively, compared with 128 for linear.

| Items × partners | Shared | Local | Frozen | Linear |
|---|---|---|---|---|
| 8 × 32 | .417 | .399 | .399 | .370 |
| 16 × 16 | .289 | .281 | .290 | .316 |
| 32 × 8 | .216 | .209 | .221 | .285 |

At 32 × 8, local beat linear in 12/12 and frozen in 11/12. Shared minus local was +.0075 [−.0015, +.0163] and shared minus frozen −.0052 [−.0211, +.0089]. At 8 × 32, sharing actually worsened new-item error versus local by .0185 [.0102, .0263]. The common head receives pooled gradients while each local head receives fewer contributions at the same learning rate. These comparisons cannot separate parameter count, effective step size and sharing. Frozen retains a common initial basis. No claim of equivalence or evidence of autonomous abstraction follows.

## Could extra optimisation rescue sparse fits?

After seeing the first cohort, we fixed three designs and three reads on eight fresh worlds (91601–91608). At 32 × 4, new-item RMSE rose from .325 to .357 to .394 over 1,778, 3,162 and 5,623 updates. Linear stayed near .307. Shared won 1/8 at every read. Familiar error also worsened (.252 to .287). At 32 × 8, shared rose from .231 to .248 but still beat linear (.288) in 7/8 at the final read. At 16 × 12 it rose from .307 to .359 against .315. Training longer did not fix sparse coverage under this schedule. A useful next test is to compare validation-based early stopping and stronger regularisation under sparse coverage on fresh worlds.

## Protocol and checks

- Same [teacher, base solver and splits](ITEMS.md), fresh seeds 91501–91512 paired across all nine designs. Each of eight contexts per side has b independently sampled items. Each item has d distinct partners, giving 8bd noisy training labels. New intermediate degrees use alternating edges of random closed trails in the bipartite training graph. Each half preserves degrees exactly at half size. This keeps the degree ladder nested for 16 items, but some items see fewer contexts at low degree. No uniform sampling claim.
- Each validation set has 512 additional noisy labels. One covers unseen pairs of familiar items, the other disjoint fresh identities on both sides. At each fixed read, choose the model with lower validation MSE, then score against clean truth on 448 unseen familiar and 3,584 disjoint new cross-context pairs. The evaluator sees test labels only for reporting. The all-new metrics include 512 within-context pairs. Catastrophic rates use absolute error above 1.6, falling from .201% at 8 × 32 to zero observed at 32 × 8 for shared. All intervals are descriptive paired 95% bootstrap intervals, 10,000 world resamples (91500), unadjusted. Checkpoints and pairs are dependent.
- On seeds 91501–91506 we also flipped signs by directed cross-context block in training and both validation sets, preserving within-block dependence and clean tests. At 2,048 labels, shared new-item sign error was 52.2%, 51.4% and 50.8% in increasing item order. Smoke seed 91599 checks two dense updates against the local and frozen C kernels. Seed 91501 replayed exactly for clean and scrambled runs. Baseline numerical parity was rechecked with check_items.parity().
- These are synthetic items in familiar contexts. The experiment does not test unseen contexts, recover rare mechanisms, or price the collection of new items. PWM500 remains pending. CPU time was 32.4 s for the main run including checks and 12.1 s for the extension. Main peak RSS was 37,912 KiB. No per-model compute comparison.

## Reproduce here

Python 3.12.16 with NumPy 2.3.5 and GCC. The summary loads the Python runner by path to avoid a module name clash with the ctypes library encountered on the first summary attempt. No refitting or score changes were needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
nohup bash -ec '
  gcc -Wall -Wextra -Werror -O3 -shared -fPIC item_fit.c -lm -o item_fit.so
  gcc -Wall -Wextra -Werror -O3 -shared -fPIC item_heads.c -lm -o item_heads.so
  python -c "import check_items; check_items.parity()"
  python item_heads.py > items/heads.log
  python item_heads_summary.py
  python item_heads_long.py > items/heads_long.log
' > heads-run.log 2>&1 &
```

[Runner](item_heads.py) · [Kernels](item_heads.c) · [Raw scores](items/heads.tsv) · [Checks](items/heads.log) · [Analysis](item_heads_summary.py) · [Contrasts](items/heads_summary.tsv) · [Extension](item_heads_long.py) · [Fresh scores](items/heads_long.tsv) · [Extension summary](items/heads_long.log)
