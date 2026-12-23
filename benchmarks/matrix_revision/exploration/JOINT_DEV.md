# Joint readout development

[240 fits](joint/joint.zip) at 6e4a79d. Joint competition removed the
catastrophic common-mode instability in these eight development seeds.
At n=1024 mean net improved from −5.43 to .828, but lagged the local fixed
model (.926). Joint vs point was .801 vs .454 on wider angular errors,
.828 vs .700 at the original initialisation and .357 vs .303 at n=256.
For the wide case joint improved held-out MSE to .00134 vs .00231,
but attenuating motion still gave .00136. The original angle error grew
from .099 to .177 for joint. Suppressing motion after marginalisation
was almost irrelevant. This weakens the case for decoupling final angles.
The new joint readout, amplitude prior and update count changed together.
The conditional prior alone also worked. No multiplicative speedup.

## Next discriminating test

After fitting supplied directions, residualising against their activations
does not eliminate uncertainty in their positions. For a small displacement
δ a supplied response changes by D diag(δ) B + O(||δ||²). Thus in the
zero-ridge full-rank limit a projector orthogonal to [H,D] removes both
supplied amplitude and first-order displacement errors, leaving O(||δ||²).
This is a larger nuisance space than necessary and may also absorb signal.
Test [H,D] instead of H in the proposal score and joint weak readout,
without adding D to predictions. Also ablate by using [H,D] in the
score alone, keeping directions fixed, or multiplying displacement by
support. Test a shorter bank with five directions rather than nine.
Same eight seeds before independent confirmation.
