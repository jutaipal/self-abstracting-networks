# Can weak features survive by earning predictive credit?

[Matrix derivation](METHOD.md) · [Implementation](predictive.py) · [Initial design](PROTOCOL.md) · [Pilot](PILOT.md) · [Frozen comparison](SEARCH.md) · [Fresh results](check.zip)

Fit the supplied directions for four steps, then let every direction move
for four steps. Before each joint update, estimate the loss of prediction
if each candidate vanished and all its rivals refit. Smoothly shrink
candidates whose removal costs little. One matrix solve supplies all
the deletion scores. No hard feature selection is used in the proposed
model. The order of entry is set in advance.

## Independent synthetic check

Frozen at [43b2ffb](https://github.com/jutaipal/self-abstracting-networks/commit/43b2ffbe98b1fe8493888cf46562cb6d8fcde2f3).
16 paired seeds 4501–4516, four settings and four models, 256 fits. Each
table entry runs from the previous staged model (`soft_gate`) to the
new staged predictive deletion model (`warm`). A joint win requires
both lower clean error and higher net skill on the same seed.

| Setting | Clean test MSE | Noisy test R² | Net skill | Joint wins |
|---|---:|---:|---:|---:|
| Common 48:1, 1,024 rows | .004878 → .000789 | .999863 → .999876 | .889 → .993 | 16/16 |
| Rare 48:1, 1,024 rows | .003606 → .001107 | .999396 → .999429 | .709 → .959 | 16/16 |
| Rare 120:1, 1,024 rows | .01063 → .01189 | .999886 → .999883 | .186 → .671 | 6/16 |
| Rare 120:1, 256 rows | .07130 → .04057 | .999755 → .999821 | −6.145 → −2.776 | 15/16 |

The 48:1 settings use correlation .90, the 120:1 settings use .97.
Clean error is relative to the simulated noiseless signal. Noisy R²
uses independent test observations and the training mean. [Net skill](../linux_analysis/README.md)
scores the three hidden effects and charges for all 42 decoy responses.
It excludes the three supplied weak features. Zero is equivalent to
predicting no change in the unlabelled bank.

**Primary comparison for this check.** In the rare 48:1 condition the
paired mean change in clean MSE was −0.002499 (SE 0.000168), a 69.3%
reduction. Net skill rose 0.251 (SE 0.017). Hidden-only skill changed
by just +0.0035 (SE 0.0070). About 99% of the net gain came from fewer
false responses. The new model also beat joint inhibited fitting
(`all_gate`) on both metrics on every seed in this condition.

**Is feedback necessary?** Freezing penalties after the first predictive
score (`warm_once`) gave MSE .001145 and net skill .955 in that same
condition. The repeated update won both metrics in 10/16 pairs, with
a mean MSE difference of −0.000038 (SE 0.000025). Most improvement was
already present with one score. The first score, the shrinkage function
and the four-step start have yet to be fully separated.

**Where it fails.** At 120:1 and 1,024 rows net skill rose but hidden-only
skill fell from .910 to .672. Clean MSE rose 11.8%. The penalty can silence
real weak effects. At 256 rows the new model had positive net skill on
12/16 seeds but the median was only .020 and the worst was −42.32.
A few severe failures dominated the mean. This remains unsolved.
All trials use independent samples from the same synthetic families.
They do not establish performance on TF motifs, expression or new families.

## Larger Linux run

From this directory use Python 3.10+ and NumPy. Run `bash linux.sh`.
The CPU runner uses eight processes with one BLAS thread each. Override
with `CREDIT_WORKERS=4 bash linux.sh`. The [frozen panel](SEARCH.md)
covers 49,140 fits, including intermediate sample sizes, missing support,
nulls, permuted labels, a training-error control and fixed candidate angles.
Each complete seed and condition is saved atomically. Rerun the same
command to resume. Use one writer per directory.

The final file is `linux_5101/credit_results.zip`. For an interrupted run
or a live snapshot use `bash linux.sh --partial` to produce
`linux_5101/credit_partial.zip`. Both include settings, raw metrics, means,
paired contrasts and text summary. A positive signed difference means
the first method has a larger value. Lower MSE is better.

## Reproduce the local work

Run `python check.py` for the independent check. [Initial pilot](pilot.zip)
contains 896 fits with the original source hashes at a44c8ae.
[Second development pass](tune.zip) adds 448 fits on the same eight
development seeds. To regenerate both panels with the current implementation
use the following from this directory. The first panel predates the
addition of the warm-start arms and its archived source hashes will differ.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v test_credit
python run.py --pilot --out pilot
python report.py pilot
python -c 'from pathlib import Path; from run import run,PILOT; from predictive import WARM; run(Path("tune"),1,PILOT,4001,8,WARM)'
python report.py tune
```

In the second pass, mean R² under row permutation was −.0198 for
`warm`, with no positive net scores in eight seeds. In the missing
direction case, mean net skill was .620 compared with .341 for
`soft_gate`. These small development checks helped select the design.
