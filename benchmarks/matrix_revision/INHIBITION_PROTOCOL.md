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
