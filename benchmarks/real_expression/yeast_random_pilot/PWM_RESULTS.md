# Position-tolerant PWM affinity pilot: measured yeast expression

Protocol c7f3f3a; source d2c78b5; all three prespecified shuffles
27201–27203 completed and archived. Exact committed JS experiment
function executed in the tool runtime with the pinned source
data blob (see original README); standalone Node wrapper not
separately rerun. Same 3,330 sequences, D=1800, C=500, V=400,
T=630. Splits overlap and are from the same library as previous
pilot; not independent biological or untouched-library validation.

Each motif is a six-position additive log-affinity matrix, with
seed entries fixed to zero and 18 possible nonseed shape entries.
A sequence's motif activation is exp(max window score over both
strands), with no fixed location. In the fixed model all nonseed
entries equal log(.15); this is a uniform Hamming-distance affinity,
not a learned or calibrated biochemical PWM. In the learned model
four profile-objective descent proposals update mismatch entries,
jointly fitting coefficients on D at each step; accepted steps
decrease squared loss plus ridge and matrix-deviation penalties.
No target or C observations used for matrix fitting. The partial
bank ranks replacements by frozen-coefficient D loss gain, tests
five nested prefixes with C predictions from jointly refitted
models, and retains the best. All matrices freeze before final
D+C fitting and V alpha selection. All long-feature models retain
the same 65 oriented short-word/length columns.

| Method | Mean test MSE | Mean R² | Pearson r | Head columns |
|---|---:|---:|---:|---:|
| Length + 3-mers | 6.00255 | .63644 | .79958 |65|
| Recursive exact64 |6.03327|.63475|.79843|129|
| Fixed position-tolerant affinity | **5.84781** | **.64598** | **.80493** |129|
| Learned PWM |5.95543|.63935|.80249|129|
| Partial replacement |6.03327|.63475|.79843|129|
| Full supported 6-mer ridge |6.12240|.62926|.79820|2145|

Fixed affinity beats exact64 and full 6-mer ridge on every split,
reducing mean MSE by 3.1% and 4.5% respectively. It beats the
short-feature baseline on two of three splits (mean 2.6%
improvement). Exact64 itself is slightly worse than short-only on
these fresh shuffles in mean error; do not generalize the previous
exact64 improvement to every split. Full 6-mer ridge now has a
broader regularization grid through 5120; selected alphas
320,80,320, not at an upper boundary. Learned PWM improves over
exact64 in two of three splits but loses to fixed in two of three;
mean learned error is 1.8% higher than fixed. Discovery penalized
objective falls 14.9%,17.6%,13.6% over four updates, yet this does
not ensure test improvement. C selects zero learned replacements
on all three splits; the guardrail correctly rejects these
proposals according to its own score. It does not establish that
every individual matrix edit is detrimental: only five nested
prefixes were considered, and the fixed-affinity bank was not
an option in that partial-selection experiment.

The compact linear head has 129 rather than 2145 columns. Fitted
PWM shape adds up to 1152 continuous parameters, so head width is
not the same as total description length. No actual execution
benchmark, matched compute, trained CNN comparison, explicit
position features or tissue-specific data. Max pooling is a
reasonable first inductive bias, not proof that motif placement,
orientation, number, spacing, or promoter flanks are immaterial.
The fixed prior is the strongest tested option in this very small
measured library, not proof of the optimal biochemical affinity
model or of self-abstraction. Three split means are descriptive,
not statistical significance or biological replications.

## Recommended next step

Carry a seed-initialized continuous-affinity bank into a larger
measured expression training set. Rather than independently
adjusting 18 entries per motif from 1800 discovery examples,
first learn shared mismatch/temperature scales, then introduce
position/base-specific deviations when supported. Keep frozen
seeds and fixed-affinity banks as ablations, include a matched
trained CNN (ordinary learned convolution/maximum or sum pooling),
well-tuned k-mer ridge, and compare on independently supplied
designed or sequence-family-grouped test data. Allow a few coarse
position bins, orientation and soft occupancy pooling as explicit
controlled alternatives, not assumptions of strict positional
invariance. Next estimate context-specific activity coefficients
for shared PWM affinities and introduce rare pair interactions
only through conditional evidence. This will separate the
advantage of PWM-like low-dimensional sequence features from
the advantage of the proposed feature discovery/revision process.

See PWM_PROTOCOL.md, pwm_experiment.js, pwm_summary.tsv and
pwm_results_2720{1,2,3}.json (test predictions, matrix parameters,
train objective and selection traces).
