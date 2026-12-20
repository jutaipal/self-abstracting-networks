# Protecting a weak shoulder during joint learning

20 December 2026 · [Protocol](INHIBITION_PROTOCOL.md) · [Matrix update](inhibition.py) · [Gates](gates.json) · [Results](inhibition_run.tsv) · [All trajectories](inhibition_paths.jsonl.gz) · [Depth study](inhibition_depth.tsv)

**Estimate how easily other features could replace each feature. Use that
information to regulate how quickly it moves.** In this experiment, forcing
the predictions themselves towards orthogonality pushed the weak detector
away from its true location. Correlated features can make genuinely
different contributions.

![Weak feature position over eight updates with identical output profiles](inhibition.svg)

The true weak centre is 1. Each thin line tracks one of 30 paired seeds.
Thick lines show the median. This is the identical-profile stress case.
The dominant centre starts at 0 and should move to .32. The weak centre
starts at its correct position. [Editable plot](inhibition.svg) · [Source](plot_inhibition.py).

## Computation

The test has two Gaussian features of unit width, each with a signed
amplitude and a moving centre, and two continuous outputs. The centres
start at 0 and 1, and amplitudes at 10 and 1 unless specified. Every arm
receives the same fixed output signatures. Real sequence data and motif
refinement have not been tested. The layer uses the matrix of local
prediction changes J. Its two columns per feature describe unit changes
in amplitude and centre. Let r denote the residual vector and n the
sample count. Use G = JᵀJ/n and d = Jᵀr/n.

Consider smoothly attenuating feature i. Let v be its amplitude derivative
and U the two columns of the rival. Set h = Uᵀv/n and R = UᵀU/n.
The best regularised compensation for one unit of attenuation solves
(R + .002 I)c = h. The fraction of squared signal explained after charging
the ridge cost is

    q = hᵀ (R + .002 I)⁻¹ h / (vᵀv/n + 1e−12).

The tiny denominator floor prevents division by zero. The expression
follows by completing the square. Any nonzero attenuation multiplies
both the optimal decrease and original energy by its square. Thus a
continuous dropout probe can be evaluated analytically here. Four random
attenuations per feature were checked against explicit augmented least
squares. This is local compensation with a fixed tangent, not full
retraining or stochastic dropout regularisation. At zero amplitude q is
a sensitivity to a possible change, since there is nothing to drop.

With s = (a_rival² − a_own²)/(1 + a_rival² + a_own²), compute

    D_i = 0.00001 + sigmoid(θ₀ + θ₁ s + θ₂ q + θ₃ s q)
    Δ = 0.8 (G + diag(D₁,D₁,D₂,D₂))⁻¹ d.

Add Δ to the current amplitudes and centres. Recompute G and the inhibitory
couplings after each step. For two rivals, eliminating a rival block
subtracts a matrix times its drive from the current drive. Thus the
cross-feature interaction adapts to the data. Four shared coefficients
control damping. The inverse denotes a batched differentiable solve of a
four-by-four system. There is no hard barrier, new detector creation,
clipping or trajectory-based early stopping. The learned gate is specific
to two features. The update is smooth for real inputs and positive damping.
The experiment does not establish a cheap multiplication-only solver at scale.

The optional memory adds κ D_i to the centre diagonal and subtracts
κ D_i (w_i − w_initial) from the centre drive. It supplies a restoring force.
Ordinary damping only changes the step, so differences can disappear with
longer optimisation. In the first primary update the learned damping averaged
.02258 for the weak feature and .0000367 for the strong one. These are
additions to curvature, not a ratio of learning rates.

## Eight-step experiment

Outer training used 48 random tasks and noisy query losses at three
depths. Neither the weak labels nor the generating locations were used
in that objective. Initial conditions and supplied signatures provide
substantial prior information. See [generator](inhibition_cases.py)
and [training code](learn_inhibition.py). Each test case uses the same
30 seeds 1101–1130 with disjoint fitting and test rows. Do not treat the
cases as independent replications. Excess MSE averages squared errors
against clean means over rows and contexts. Weak MSE uses the isolated
effect of the second feature. Both are lower when better.

The primary case has 12 to 1 true amplitudes, centres .32 and 1, and
output profile cosine .98. A crossing means the weak centre fell below
the original midpoint .5 at any recorded step. A fade means its signed
amplitude fell below .5. These thresholds are only used for reporting.

| Update | Excess MSE | Weak MSE | Crossings /30 | Fades /30 |
|---|---:|---:|---:|---:|
| Frozen centres | .144198 | 1.351370 | 0 | 0 |
| Independent feature blocks | .005707 | .115598 | 0 | 0 |
| Joint, fixed damping | .000166 | .001314 | 0 | 0 |
| Joint + squared cosine penalty | .001939 | .034361 | 0 | 13 |
| Learned scalar damping | .000166 | .001303 | 0 | 0 |
| Strength gate | .000161 | .001185 | 0 | 0 |
| Strength and cosine gate | .000154 | .001039 | 0 | 0 |
| Strength and compensation gate | .000153 | .001007 | 0 | 0 |

Against learned scalar damping, the compensation gate reduced weak MSE
by .000297 (paired SE .000072, 22/30 wins), about 23%. Excess MSE fell
by .0000130 (SE .0000031, 24/30 wins). Mean worst inward motion fell
only from .032 to .030, with 15/30 strict wins. The stronger cosine gate
came close. The largest improvement came from fitting changes jointly.
The direct cosine penalty used one illustrative weight, .02, on half the
squared cosine. This is a counterexample to requiring orthogonal signals,
not an exhaustive rejection of all decorrelation penalties.

In the identical-profile stress case scalar damping crossed in 21/30
runs. Fixed joint damping never crossed but gave weak MSE .1611.
The learned gate had zero crossings, zero fades and weak MSE .00150,
compared with .00323 for strength alone and .00194 for the cosine gate.
The direct cosine penalty faded in 30/30. Correlation-based damping is
different from a loss penalising correlation.

## Long runs and failure cases

After inspecting the first study, calibrate memory on 40 new tasks
with noisy query loss, then use fresh seeds 1201–1230. The same
eight-step gate was run for 64 steps. [Calibration](memory.json) ·
[Evaluation](inhibition_depth.py).

| Scenario at 64 steps | Weak MSE, scalar | Gated | Gated with memory |
|---|---:|---:|---:|
| Dominant moves towards shoulder | .000999 | .000999 | .000811 |
| Identical profiles | .252936 | .004531 | .002524 |
| True weak centre moves to 1.45 | .000507 | .000507 | .001345 |
| Missing third feature | .075249 | .075249 | .080430 |
| Weak feature absent | .000869 | .000869 | .000594 |

In the identical-profile case, scalar damping crossed in 27/30, both
gated variants in 0/30. Fixed joint damping also avoided crossings but
misestimated amplitude. Memory helped the gated model on weak MSE in
20/30 seeds, mean decrease .00201 (paired SE .00059). In the primary
case a scalar with its own calibrated memory reached .000790, slightly
better than gated memory. For a moving shoulder with identical output
profiles, gated memory increased weak MSE from .00499 to .04080.
It can protect an incorrect starting location.

With no weak effect the gated estimate fell below .5 in 30/30 runs and
mean final amplitude was .015. When training labels were permuted the
same model had test MSE 11.14 and mean weak amplitude 5.01. A retained
feature is not evidence of signal. With the omitted component the model
could not allocate effects reliably. Additional capacity and separate
evidence for retention remain necessary. This is a fixed-width test
of the update rule, separate from [splitting and merging](ROUTING.md).

## Reproduction

Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Optional plot uses Matplotlib.
Run from this directory. Output files use exclusive creation. Use another
empty directory for each replay.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest -q
src="$PWD"
mkdir replay_inhibition
cd replay_inhibition
python "$src/learn_inhibition.py"
python "$src/run_inhibition.py"
python "$src/inhibition_summary.py"
python "$src/inhibition_depth.py" --calibrate
python "$src/inhibition_depth.py"
python "$src/depth_summary.py"
gzip -n -9 -c inhibition_paths.jsonl > inhibition_paths.jsonl.gz
```

All 20 tests in this directory passed, including finite differences through
the eight updates, equivalence of attenuation probes, parent permutation
and output rotation. With the saved coefficients the first experiment
replayed byte for byte on this CPU. Results and fits may vary with the
numerical environment. The depth study stores per-seed diagnostics at
steps 8 and 64. The first study stores every trajectory.
