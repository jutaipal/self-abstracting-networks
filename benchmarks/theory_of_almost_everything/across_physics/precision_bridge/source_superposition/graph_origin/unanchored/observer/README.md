# What can be seen from inside a projection?

**Follow-up** · [Active test of the recurrence, kinetic pressure and the information lost when averaging](intervention/README.md)

An observer can detect that the present visible state is missing predictive information. That does not identify the hidden mechanism. The same visible sequence here has an exact explanation with hidden rotations and another using only a recurrence of visible readings.

[Protocol](../OBSERVER.md) · [Simulator and learner](inside.py) · [Test results](summary.tsv) · [Coefficients](fits.tsv) · [Blocks](blocks.tsv) · [Visible triples](triples.tsv.gz)

## A criterion

Let X be a full state, P the projection accessible to the observer, and Fₐ a full update under an accessible action a. A deterministic present-only law fₐ exists on the reachable projections exactly when

$$
P X=P X' \quad\Longrightarrow\quad P F_a X=P F_a X'.
$$

Necessity follows by applying fₐ to both identical inputs. For sufficiency take any representative of a projected state and project its successor. The implication makes that definition independent of the representative. If two successors instead differ by d, any present-only point forecast makes an absolute error of at least d/2 on one. This describes the limits of a state description. To see a violation in practice the differing branches must be accessible, resolved above noise, and sampled under comparable controls.

An observer need not have a copy of the other universe. A test in a single world asks whether past visible observations predict a residual left by the best present-only model. In squared loss the population reduction is

$$
\mathbb E\big[(\mathbb E[Y_{t+1}\mid Y_t,Y_{t-1}]-\mathbb E[Y_{t+1}\mid Y_t])^2\big].
$$

This follows by orthogonality of conditional-mean residuals. A zero reduction need not mean equal conditional distributions. Longer memory, changes of variance, omitted controls and measurement noise matter. For stochastic transitions, equality of projected transition distributions on each reachable fibre is sufficient for closure for all initializations. An observer restricted to a particular ensemble may see less.

## One example with three controls

A microscopic rule rotates two complex amplitudes L and R. A single macroscopic reading is their real interference contrast x = Re(L R*). The supplied composition enforces this equality at every update. It is an explicit small-to-large coupling for testing the idea, independent of Semantic Composer. The observer fits from scalar triples within each condition without a phase, an angle, an action label or a paired control trajectory.

- **Common phase.** Rotate both amplitudes by δ. Their product L R* is unchanged. An arbitrary common phase motion leaves every contrast identical under the specified readout. The microscopic change can be large and entirely invisible.
- **Persistent relative phase.** Rotate only L by δ each step. Two states with phases ±θ give the same present x = cos θ. Their next readings differ by 2 |sin θ sin δ|. For example, from x = 0 the next readings can be ±0.19867 for δ = 0.2. The two phases are possible states within one world.
- **Random relative phase.** Rotate L by an independently chosen ±δ on every step. With a uniform initial phase this has exactly the same law of adjacent readings as persistent rotation. Given x the next reading is x cos δ ± sqrt(1−x²) sin δ with equal probability in both cases. Under random direction the sign stays unpredictable even with previous readings. In both cases the optimal present-only mean squared error is sin² δ / 2 ≈ 0.019735.

For persistent rotation a single earlier reading gives the exact law

$$
x_{t+1}=2\cos(\delta)x_t-x_{t-1}.
$$

Add the cosine addition identities at ±δ to see this. A purely macroscopic recurrence initialized with the same joint distribution of the first two readings gives identical distributions of **all** later readings under this protocol. No internal statistic of this sequence can distinguish those stories. An intervention would have to give different predictions under the two accounts.

## Measured from inside

The learner fitted a degree-five polynomial in the present scalar and the same polynomial with one additional lag term. A separate fit with just two linear coefficients checks whether the compact recurrence is recoverable. Each condition used 1,024 training preparations and 2,048 fresh test preparations in eight paired blocks. Training seed 75600, test seeds 75601–75608. A preparation contains three consecutive values. The test blocks share initial phases between controls. Each fit and score uses only its own condition. These are paired synthetic comparisons.

| Hidden update | Sensor error bound | Present-only MSE | With a lag MSE |
|---|---:|---:|---:|
| Common | 0 | <10⁻²⁴ | <10⁻²⁴ |
| Persistent relative | 0 | 0.019197 | <10⁻²⁴ |
| Random relative | 0 | 0.019089 | 0.019123 |
| Common | 0.01 | 0.0000673 | 0.0000492 |
| Persistent relative | 0.01 | 0.019259 | 0.000200 |
| Random relative | 0.01 | 0.019150 | 0.019183 |

The separate two-coefficient fit found 1.96013315568248 and −1.00000000000000 in the persistent noiseless condition. For the nested comparison, history helped more in the persistent condition than in the random control in all eight blocks, both with and without noise. With independent uniform sensor errors, two readings also improve the common-phase case by averaging noise. That is a false lead if every history effect is attributed to microscopic injection.

A residual belongs to a specified observer model. The coupling here leaves a predictable residual for one observation of state, none for two in the noiseless persistent case, and no evidence of the number of underlying axiom sets. This experiment neither measures any algorithm's internal residual nor identifies a physical origin of quantum phenomena.

## Reproduce in a temporary directory

From this directory with Python 3.12 and NumPy 2.3.5 use

```bash
temp=$(mktemp -d)
cp inside.py CHECKS.sha256 "$temp/"
(cd "$temp" && nohup python inside.py > run.log 2>&1 && sha256sum -c CHECKS.sha256)
```
