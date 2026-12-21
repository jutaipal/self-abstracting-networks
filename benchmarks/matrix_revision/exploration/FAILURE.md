# Negative result for parallel conditional attention

[360 development fits](attn/attn.zip) at 12f40ba. At n=1024 severe
masking, four updates gave mean clean MSE .26039 and net −5.429 versus
.00452 and .814 for one update. With the wide perturbation net was −29.39.
The direct and product solvers agree to the precision shown. Lower runtime
for direct solves on these small matrices is unsurprising.

Inspection of seed 6103 showed eight columns moving to +.25 rad with
readout norms 171–174 and MSE 2.075. In the generator, rotating by
arccos(.97) ≈ .2456 gives a common parent direction with zero private
signal. This exposes a general instability. If s candidates have identical
unit responses and constant predictive factor r, the parallel best-response
update multiplies the common mode by −(s−1)r. Even with half steps its
multiplier is (1−(s−1)r)/2. For s=8, r=16/17, its magnitude exceeds 1.
This counterexample does not depend on the simulator. The global solve
in the original local probe does not have this instability.

Next compare a joint linear readout and a Gaussian amplitude prior based
on marginal energy. With residualised energy d and marginal energy e,
use penalty e/g, predictive factor d/(d+e/g), and evidence complexity
log(1+g d/e). This avoids giving a nearly redundant direction arbitrarily
large amplitude solely because it is redundant. No family identification,
special angles or true parent locations enter the estimator.
