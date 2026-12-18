# Can a discovered interaction reveal a deeper one?

18 December 2026. The v2 staircase removes the eight-slot truncation.
The exact enumeration in check_v2.py verifies population covariances
over all 131072 latent states for seed 71001. Absolute covariance of
each gated indicator with the label is below 3e-17 in that check.
Incidental observed matches need not obey this condition.

## Learned contrast search

Use only observed canonical word indicators X and training outcomes.
Represent words by signs s=2X-1. Fit eight main terms by centered
correlation. Multiply the residual by each selected sign before scoring
all single words again. Select twelve two-way products, jointly refit,
then use those products as signed contexts for a further twelve triples.
Search requires eight observations on both sides of a candidate split.
Ridge penalty 5 throughout. No supplied root, family identities or order
of the actual words. The degree and sign-product language are supplied.

The residual control has four batches of eight additive terms. Random
retains the learned root and pair stages but chooses a marginal root and
random partner as the context at the last stage. Static tests all 28
pairs of the eight marginal leaders as contexts at the last stage.
All fit 32 final columns. Search costs and hypothesis classes differ.
Terms selected counts exact planted identities. The signed criterion
also requires fitted effect divided by the true signed coefficient
between 0.5 and 1.5. With B=(1+sB)/2 and the XOR sign equal to -sR*sA,
the coefficient on sR*sA*sB is -delta/2. This measures idealized toggles
in feature space holding other columns fixed. It is not a sequence
perturbation test. Test excess MSE uses 4000 fresh sequences per run.

## Results

Six seeds per condition, four planted triples each. The two sample sizes
use the same motif designs but different data draws. Common seeds
71011–71016, rare seeds 71101–71106. Rare conditions use identical
sequences, coefficients and noise draws within seed and size.

| Condition | Train | Selected /24 | Signed /24 | Learned MSE | Random | Static | Additive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Common insertion |6000|24|24|4.152|11.250|–|23.361|
| Common insertion |24000|24|24|3.792|10.954|–|22.687|
| Rare insertion |6000|15|0|2.001|1.990|2.034|–|
| Rare insertion |24000|17|1|1.914|1.862|2.045|–|
| Rare, oracle B columns |6000|20|20|1.805|1.990|2.038|–|
| Rare, oracle B columns |24000|18|18|1.773|1.861|2.045|–|
| All observed B matches count |6000|24|24|1.712|2.442|2.485|–|
| All observed B matches count |24000|24|24|1.805|2.385|2.557|–|

All listed controls select zero of the true triples. Additive has no
triple terms by design. With common insertions the learned score benefits
from reusing discovered pairs. In the rare insertion condition the search
locates many identities while largely failing the quantitative criterion.
Random has slightly better mean prediction in that condition. Avoid
interpreting selected identities alone as reliable mechanism recovery.

In rare mode each B has insertion probability .01 instead of .5.
In the default model, accidental matches have no effect, but look like
insertions to the learner. The clean diagnostic supplies otherwise
unavailable insertion flags in just these four columns and leaves the
target unchanged. The observable diagnostic instead changes the target
to count every observed match to those four words. It increases effective
support and changes signal variance. Compare MSE within rows. The other
gates still use insertion flags. Both follow-ups were motivated by the
first results and share their seeds. They are diagnoses of the generator.

## Why signed contrasts and accurate observations matter

Take a balanced independent sign S, indicator B of prevalence p,
and Y=d S B + e with conditionally mean-zero e. The marginal covariance
of B with Y vanishes. Multiplying Y by S restores slope d on B.
Now replace B by an observed indicator W with perfect sensitivity and
false-positive probability q among noncarriers, independent of S given B.
For noise of mean zero given S,B,W, the slope of S Y on W with intercept is

    d P(B=1 | W=1) = d p / (p + (1-p)q).

This follows by differencing the two conditional means. Even with unlimited
data the population slope is below half its true magnitude if q exceeds
p/(1-p). With p=.01 that boundary is about .0101. The calculation
illustrates how a reliable search can coexist with biased effect sizes.
It is not an exact analysis of adaptive selection, incidental word
correlations, ridge or errors in the other gate indicators.

The next test should vary observation error separately from prevalence,
use a measured reliability model on independent data, and retain matched
controls with the same interaction language. The measured outcomes here
are wholly synthetic. No CNN has been rerun on v2.

## Reproduction

Run from this folder with Python 3.12, NumPy 2.3.5, SciPy 1.17.0,
scikit-learn 1.8.0. The scripts replace the associated v2 outputs.

```sh
python check_legacy.py
python check_v2.py
python contrasts.py
python contrasts.py --rare
python contrasts.py --clean
python contrasts.py --observable
python summarise_v2.py
```
