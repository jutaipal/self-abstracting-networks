# When a contradiction is useful

[Follow-up with automatic discovery and trial design](discovery/README.md) tests the new H-ASA stage without supplying a list of rival laws or experiments.

**The useful outcome was an experiment.** Two rules fitted every binary training condition, then predicted opposite answers for a partially cancelled phase. The finite H-ASA resolver selected the one distinguishing intervention in a menu of three. A physical measurement would be needed to choose between real rival theories. Here the answers come from a simulator.

[Plan](CONFLICT_PLAN.md) · [Endpoint fits](out/conflict.tsv) · [API traces](out/conflict_api.json) · [Partial cancellation](out/intervention.tsv) · [Probe selection](out/probe.json) · [Replay](README.md#replay)

## What can conflict?

For one input, one scalar prediction must lie in both error intervals. This is possible exactly when $|y_0-y_1|\leq e_0+e_1$. With equal tolerances the minimax error is half the gap, attained by the midpoint. A model identifier can recover both labels but gives no way to predict the next measurement. A stochastic mixture needs a sampling model and repeated observations.

The [two-path proposal](https://arxiv.org/abs/1707.06050) motivates an example. Compare a specified product of local unitaries with coherent path-dependent phases, as in [models of gravitational entanglement](https://arxiv.org/abs/1803.09124). These are rival **couplings**. Neither quantum mechanics nor general relativity alone specifies this whole comparison.

Start two balanced path qubits with amplitudes $A_{ij}=\exp(i\theta_{ij})/2$. For a pure joint state use the tangle

$$Y=4\det(AA^\dagger)=4|\det A|^2=\sin^2(\phi/2),\qquad
\phi=\theta_{00}+\theta_{11}-\theta_{01}-\theta_{10}.$$

Independent phase shifts of each mass cancel from $\phi$. A product evolution therefore gives zero, whereas a branch interaction can give one at $\phi=\pi$. Phase is a supplied dimensionless input. We do not simulate experimental feasibility, decoherence, direct stray interactions or readout noise. This pure-state identity is unsafe as an entanglement test on a mixed state.

## Change one physical condition

In a second world keep the coherent law throughout. Exchange the paths of one mass for fraction $f$ of the evolution. In this ideal static model that exchanges the columns of the phase matrix and reverses the sign of the accumulated nonlocal phase during that fraction. Write $b=1-2f$. At $b=0$ there is full cancellation and at $b=1$ there is none. The two numerical tables are identical to conflicting labels with an added source flag. Only the interpretation and independent control of $b$ differ.

[Simulate](conflict.py) independent local phases and compute determinants of the reduced states. The mathematical zeros in the training table are stored as zero. Seeds 74201–74203 each have 128 training and 64 new test phases with both arms at each phase. The test includes the same deliberate $\pi$ stress point in each seed. Training pairs stay together in the external split and the SC group split. H-ASA internally splits training rows for model selection, so its internal scores are insufficient to assess transfer.

| Inputs at prediction | H-ASA worst absolute error by seed | SemanticComposer numeric worst error by seed |
|---|---|---|
| Phase only, conflicting rows | 0.590, 0.556, 0.722 | 0.766, 0.760, 0.728 |
| Phase and observed control | All below $10^{-15}$ | 0.532, 0.372, 0.543 |
| Supplied $v=\sin^2(\phi/2)$ and control | All below $10^{-15}$ | 0.0000414, 0.257, 0.298 |
| Phase and reversed tag | 1, 1, 1 | 1.000, 0.898, 1.000 |

A stronger hand-coded hidden-input baseline outputs $v/2$, attaining 0.5 worst error. Reversing the tags simulates a source convention change. [Within-pair random flips](out/gate_null.tsv.gz) gave zero exact passes in 999 draws per seed after choosing the better of two tag directions on training data. That check tests the two directions only.

## An experiment the endpoints cannot answer

The following [comparison](intervene.py) was added after seeing the two endpoint fits. H-ASA's numerical projector returned

$$F(\phi,b)=\tfrac12[1-\cos(b\phi)],\qquad H(v,b)=bv.$$

They agree for every phase when $b$ is zero or one. At $\phi=2\pi$ and $b=1/2$, $F=1$ and $H=0$. The state simulator gives one. There is a stronger obstruction to premature compression. At $\phi=0$ and $2\pi$ the supplied $v$ is identical, yet the partial-cancellation answers are zero and one. No deterministic learner using only $(v,b)$ can resolve that pair to error below 0.5.

On 96 fresh interior settings plus this probe per seed the maximum error of the phase-based H-ASA rule was $7.78\times10^{-16}$ or smaller. The response-based rule missed by one. SC's phase-based worst errors were 0.766, 0.968 and 0.728. Training on only one arm with 256 phases gave H-ASA error one. With the same 256-row budget, random balanced binary controls on 256 distinct phases worked as well as paired arms on 128 phases. Pairing makes conflicts visible but showed no additional predictive gain here. Choosing input coordinates after seeing the result would bias such a comparison. Both alternatives are retained.

## What the APIs do

- The [projector](https://github.com/jutaipal/self-abstracting-networks/blob/65ebd3ce548a2f71b6820e1cf6ae8c5597413342/san/hasa/math_graph_projector.py) fits functions. Its accurate conditional solution required the control column. The data alone cannot tell a physically manipulable input from a predictive source tag.
- The [frame consolidator](https://github.com/jutaipal/self-abstracting-networks/blob/65ebd3ce548a2f71b6820e1cf6ae8c5597413342/san/hasa/frame_consolidator.py) found one frame when given opposite formulas without declared incompatible assumptions, two with opposite Boolean assumptions, two with an inadmissible average and one when a checked conditional alternative was supplied. It rewrote one route. This counts supplied logical conflicts. It does not check physical truth or derive an intervention.
- [SemanticComposer](https://github.com/jutaipal/self-abstracting-networks/blob/65ebd3ce548a2f71b6820e1cf6ae8c5597413342/san/visionary/semantic_composer.py) reported the same redundancy warning and zero structural conflicts for matching and opposite written predictions with identical descriptors. Changing the granularity descriptor triggered a conflict. Its numeric call uses H-ASA's residual injector, a different algorithm from the math projector.
- [FiniteAmbiguityResolver](https://github.com/jutaipal/self-abstracting-networks/blob/65ebd3ce548a2f71b6820e1cf6ae8c5597413342/san/hasa/finitist_graph_mdl.py) kept both candidates when all probes agreed. It selected the separating probe when offered, in both the product versus coherent comparison and the two endpoint fits. The candidate models, binary threshold, probes and simulated responses were supplied. It minimises the largest remaining bucket for a single query.

**Goal** · Choose a discriminating physical observable without knowing the right coupling. **Where I stopped** · This test assumes ideal phase control and two plausible formulas. **Clues** · A lossy coordinate discards winding information. **Likely unlock** · Score candidate measurements by predicted separation after experimental nuisance parameters and errors are allowed. **Smallest discriminating experiment** · Check the partial echo against independent phase calibration and decoherence controls before interpreting a measured difference. No physical experiment was conducted.
