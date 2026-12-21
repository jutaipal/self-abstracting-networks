# Severe masking results on independent seeds

[Design](CONFIRM.md) · [Raw archive](confirm/confirm.zip) · [All means](confirm/means.tsv) · [Paired contrasts](confirm/paired.tsv.gz) · [Success frequencies and tails](confirm/thresholds.tsv)

## Does a weak feature need to move?

At 120:1, ρ=.97, τ=1.65 with 1,024 fitting rows, the split local
probe beat warm on clean error, hidden and net skill on all 16 paired
seeds. Lowering only the supplied columns' joint-stage ridge from 1e−5 to
1e−9 (anchor_low) already accounted for 98.6% of the mean MSE difference
by a sequential arithmetic decomposition. This is not a unique causal
allocation. It is evidence of strong regularisation bias.

For split minus anchor_low the net gain was .086 with paired bootstrap
95% interval [.018,.167]. The gain over fixed, which uses the same new
readout but freezes candidate angles, was only .017 [−.008,.047].
Both split and fixed recovered 2.69 of three hidden effects under the
half-error criterion. Split had worse angle error than anchor_low
(.094 vs .056 rad). Clean prediction and intervention accuracy can
improve by coefficient compensation.

At 256 rows split improved hidden skill over fixed by .090 [.004,.197],
but net changed by −.0003 [−.232,.171]. Decoy effects erased the gain.
The strong criterion across both sample sizes failed. The original
soft_gate sometimes gave better hidden-only skill at the expense of many
false responses. Heavy tails strongly affect means. Intervals use seeds
as units and are descriptive across many comparisons.

## All models in the original severe conditions

Each row averages 16 seeds, 7101–7116. Clean MSE uses independent
noiseless test targets. Hidden is 1 minus relative squared error on
private interventions of the three unsupplied true features. Net charges
all 42 decoys using the same total hidden power denominator. Decoy is
mean squared response per decoy. Half counts effects whose squared error
is below half their own power. Time is mean wall milliseconds for fitting
under concurrent CPU load, including validation selection where used.
All models except soft_gate and all_gate use training rows alone.

| n | Model | Clean MSE ↓ | Hidden ↑ | Net ↑ | Decoy ↓ | Half ↑ | ms |
|---:|---|---:|---:|---:|---:|---:|---:|
|256|warm|0.037883|0.137|0.135|1.4e-07|0.25|121|
|256|warm_once|0.044475|0.147|-0.023|1.7e-05|0.25|94|
|256|warm_fixed|0.037714|0.145|0.144|1.4e-07|0.25|120|
|256|warm_train|0.045519|-0.499|-0.951|1.9e-05|0.44|148|
|256|soft_gate|0.056468|0.657|-7.668|0.00077|1.75|52|
|256|all_gate|9.140563|-60.003|-2050.054|0.17|0.44|129|
|256|anchor_low|0.006159|0.228|0.228|4.1e-08|0.44|72|
|256|split|0.005707|0.443|0.350|3.5e-06|1.00|42|
|256|fixed|0.006239|0.352|0.350|1.9e-07|0.81|43|
|256|tangent|0.006206|0.405|0.327|4e-06|0.88|57|
|256|still|0.006132|0.413|0.384|2.7e-06|1.00|38|
|256|damped|0.006220|0.398|0.332|3.5e-06|0.75|55|
|256|screen|0.006154|0.411|0.379|2.7e-06|1.00|90|
|256|exact|0.006206|0.405|0.327|4e-06|0.88|67|
|1024|warm|0.016249|0.572|0.572|1e-08|1.81|307|
|1024|warm_once|0.015534|0.590|0.590|1.9e-08|1.81|251|
|1024|warm_fixed|0.009810|0.508|0.508|1.3e-08|1.31|245|
|1024|warm_train|0.017986|0.625|0.625|8.2e-09|2.19|205|
|1024|soft_gate|0.013598|0.894|-0.168|8.1e-05|2.88|92|
|1024|all_gate|0.295925|-0.746|-97.508|0.0046|2.38|291|
|1024|anchor_low|0.001174|0.793|0.793|4.8e-09|2.25|256|
|1024|split|0.000953|0.880|0.879|1.2e-07|2.69|151|
|1024|fixed|0.000998|0.862|0.862|2.5e-08|2.69|149|
|1024|tangent|0.001186|0.834|0.801|1.6e-06|2.69|297|
|1024|still|0.001323|0.799|0.763|1.6e-06|2.75|150|
|1024|damped|0.001191|0.835|0.803|1.5e-06|2.69|292|
|1024|screen|0.001188|0.840|0.806|1.6e-06|2.69|290|
|1024|exact|0.001186|0.834|0.801|1.6e-06|2.69|237|

## Sample and compute cost

The predeclared simultaneous target is hidden ≥.75, net ≥.75 and clean
MSE ≤.002. At 256, 512 and 1,024 training examples the counts out of 16
were 0/3/14 for split, 0/3/13 for fixed, 0/4/11 for anchor_low, 0/2/12
for tangent and 0/0/0 for each of the six original comparators. This is
a coarse learning curve on nested samples, not a sample complexity bound.
For the moderate rare 48:1 control anchor_low beat split on both mean
clean MSE (.000756 vs .000769) and net (.975 vs .972).

On the 1,024-row severe case median wall times were 104 ms for split,
251 ms for warm, 300 ms for tangent and 168 ms for exact. Models ran in
fixed order with four workers and one BLAS thread each. These machine-
and load-specific timings should not be extrapolated. One pair of products
projecting 405 alternative columns against 18 nuisance columns costs
about 4 × 1024 × 405 × 18 = 29.86 million floating point operations.
The 18 Newton–Schulz rounds on the 45-column joint head alone cost
about 4 × 18 × 45³ = 6.56 million operations. These are component
counts, excluding other matrix products and nonlinearities. The iterative
solver offers no measured speed advantage here.

## Controls and numerical stress

Mean test R² under whole-row permutation was −.0320 for split, −.0273 for
tangent and −.0280 for warm. Predictions can still contain large false
responses under this control. With the strong signals retained and all
weak signals set to zero, decoy MSE was 4.88e−8, 7.33e−8 and 1.74e−8
respectively, against 4.70e−9 for anchor_low. Output shrinkage did not
eliminate false effects. Training and test use independent row draws
from the same synthetic mechanism. The supplied columns and trained
parent damping constants are prior information.

[Agreement](confirm/agreement.tsv) between tangent and exact was within
2.4e−12 on the checked non-timing metrics outside the permuted control.
Under label permutation the maximum MSE discrepancy reached .06984 on
an error scale around 458. [Replaying all permutation seeds](confirm/solver.tsv)
showed scaled condition numbers above ten million and an inverse residual
as large as .992 at depth 18. At 34 rounds the maximum absolute prediction
MSE discrepancy fell below 1.7e−9, but an inverse residual of .00043
remained. Always check conditioning before substituting fixed-depth
matrix products. The reported 18-round results are unchanged.

## The discriminating experiment

In the wide condition the exact same data were presented in rotated
coordinates. Relative to screen, tangent improved net by .164
[.070,.280] and clean MSE by .000470 [.000206,.000807]. Relative to
damped, the smaller net gain was .028 [.008,.052]. The post hoc
[interaction](confirm/interaction.tsv) in net for tangent minus screen
between wide and original coordinates was +.168 [.071,.284], positive
on 13/16 seeds. This is stronger evidence for allowing alternatives to
be assessed before predictive screening than for leaving final motion
unconstrained. See [independent replication](README.md) on continuous
rotations, using the prespecified low-support subset.
