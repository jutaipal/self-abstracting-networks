# Can a differentiable matrix update keep a weak shoulder from slipping away?

Exploratory protocol, 20 December 2026. Continue the score experiments with
continuous Gaussian centres and trainable signed amplitudes. Keep the
previous code intact. Test local revision at fixed feature count before
considering expansion. Separate three questions.

1. Is a penalty on the cosine between predictions helpful when the
   generating responses are genuinely correlated?
2. Does removing overlap between proposed *changes* help? Compare
   independent feature fitting with a joint damped Gauss–Newton step.
3. Does a learned smooth gate based on local compensability improve
   stability beyond ordinary damping? Use continuous feature attenuation
   and compute the best compensating change by the competitor. Compare
   against matched scalar damping and a gate with no compensation input.

Use two overlapping unit-width Gaussian features with centre separation
less than two, noisy observations and supplied output signatures.
Fit an update rule through a small fixed number of differentiable steps
using only errors against held-out noisy outputs of synthetic training
tasks. Exclude latent locations, labels of the weak channel and test
generators from the outer training signal. Use no stopping, clipping
or hard projection in the recurrence. Use the same initial states for
all arms. Test seeds 1101–1130 after freezing the code. Reserve seeds
below 1100 for development and learning. Use each seed as the paired
unit. Shared draws across cases are not independent replication.

Primary stress is a dominant component shifted towards a nearby weak
one, with highly similar output profiles. Require both functional and
trajectory evidence. Report held-out clean prediction MSE, error of
the weak contribution, maximum motion of the weak centre towards
the original dominant anchor and transient loss of weak amplitude.
Include an opposite shift, true weak movement, a correct prior,
equal profiles, missing structure, a null weak effect and whole-row
permutation. Watch for methods which merely freeze real changes,
retain null amplitudes, or improve a final score after transient loss.

This is a small mechanism study with a fixed dictionary size and no
real sequence data. A geometric guarantee is not assumed.

## Frozen design before evaluation

Each task has two input positions, output profiles supplied to all methods,
and nominal starting amplitudes 10 and 1. In the swapped stress the initial
amplitudes are reversed. The learner is informed by these priors. The
training seeds 1041–1088 have random displacements, amplitudes and profile
angles. Fit gates on 96 noisy fitting and 96 noisy query rows per task.
The outer loss weights predictions at steps 1, 3, 8 by .05, .15, .80.
Evaluate on 192 fitting and 192 independent test rows per seed. Do not
pool the same seed across conditions. The primary comparison is gated
versus tuned scalar damping on 'toward'. Also compare joint fixed damping,
a block diagonal solve, a squared cosine cost, frozen positions, strength
alone and a cosine-conditioned gate. One fixed penalty is illustrative.

A transient fade is any signed weak amplitude below 0.5. A crossing means
its centre went below 0.5, the initial midpoint. Measure worst inward
motion from 1 and also report reversals of the two centres. Include
initial and all eight updated states. Null and permuted responses ought
to be allowed to fade. Score meaningful weak recovery by the error of
the isolated predicted contribution on independent inputs. These
thresholds are diagnostics only. All gates are trained by prediction.

## Secondary probe after the first experiment

The gate slowed drift but did not supply a restoring force. At equal
output profiles on the first 30 seeds its weak MSE went from .00150
after 8 steps to .00806 after 128 steps. Add a memory term on centre
displacement, scaled by each channel's damping. Leave amplitudes free
to turn off. Freeze the gate and choose the memory multiplier on a
new set of noisy calibration tasks (seeds 1131–1170) by mean output
loss at 64 steps. Compare uniform memory calibrated the same way,
learned damping with and without memory, strength and similarity
controls, the initial joint solver and a tuned scalar. Check sensitivity
to a matched prior, moved weak features in either direction, incorrect
weak strength, null and permutation. Use a fresh paired set of 30 seeds
1201–1230. Record both 8 and 64 steps. This study tests sensitivity
within the simulation family. It is not an independent validation
of the biological hypothesis.

The scalar calibration optimum was on the original grid boundary of
100. Extended and refined the grid for both methods before testing.
Both calibration tables are included. No test scores informed this.
