# Does additivity earn its place?

1 January 2027 · [Protocol](PROTOCOL.md) · [Scoring criteria](SCORING.md) · [Previous additive search](../README.md) · [Summary](out/summary.tsv) · [All trials](out/metrics.tsv) · [Replay](#reproduction)

**At noise σ = 0.01 the shortest selected descriptions recovered momentum, kinetic energy and an executable forward collision law in all eight simulated systems.** Omitting model cost left interaction terms in both conserved quantities in all eight. Momentum survived much stronger noise than kinetic energy. The tests establish recovery in a finite language with typed vector observations. The simulation implements classical mechanics. The search did not receive either conservation formula, an instruction to add the particle contributions, the masses or a collision formula.

Two questions need different data. The observer can infer conserved quantities without seeing a contact direction. To predict *both* exits before impact, the observer needs more information. We supplied two independent candidate axes, one physically relevant. The fitted program selected the correct axis on every elastic run. This matters because velocities alone do not determine the exits in the simulator.

## What emerged

The first three directions of the **previous** experiment were recovered using an additive ansatz. Here we search for one joint vector F and, conditionally, a further scalar G. At σ = 0.01 their selected expressions, up to an overall scale and coefficient estimation error, were

$$
F(X)=\sum_i w_i x_i,\qquad G(X)=\sum_i q_i\, x_i\cdot x_i.
$$

The two fits gave similar relative weights independently at the proposal stage. The scalar code uses the selected vector during scoring. No tying of q to w was required. Median maximum absolute errors against the true weights normalized by their largest magnitude were 0.00098 and 0.00297. The units and conventional factor 1/2 in kinetic energy are outside identification.

For one direction of an ordered contact, the learned program was

$$
x'_i=x_i-\lambda\,\frac{w_j}{w_i+w_j}\;n\big((x_i-x_j)\cdot n\big).
$$

Apply the same program with the ports interchanged for the other exit. At σ = 0.01 the median fitted λ was 1.99986 for elastic and 1.54983 for dissipative impacts, where the simulator used 2 and 1.55. These coefficients were fitted from changes, with no supplied restitution parameters. This does not determine which particles will meet, their geometry or their free-flight law.

## Noise and new pairs

Each row covers eight independent mass assignments and 256 held-out AC impacts per assignment. Noise is the standard deviation per velocity component in units of the training component standard deviation. Adjacent noise levels reuse the same preparations and innovations. The first row still includes rounding to 10⁻⁵. RMSE pools all six exit components. The reference knows the actual masses, direction and formula but takes the same noisy inputs and is evaluated against the same noisy exits.

| σ | Momentum | Energy | Forward rule | Forward RMSE | True-rule RMSE | No axes RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8/8 | 6/8 | 8/8 | 0.00000504 | 0.00000419 | 1.1865 |
| 0.001 | 8/8 | 8/8 | 8/8 | 0.001481 | 0.001468 | 1.1864 |
| 0.01 | 8/8 | 8/8 | 8/8 | 0.014812 | 0.014682 | 1.1695 |
| 0.05 | 8/8 | 8/8 | 7/8 | 0.074103 | 0.073408 | 1.1866 |
| 0.15 | 8/8 | 0/8 | 6/8 | 0.235108 | 0.220225 | 1.1977 |

Strict recovery requires the right structure and normalized coefficient error ≤ 0.05. The forward criterion also checks the identity of the chosen axis, gain expression and multiplier error ≤ 0.1. [Criteria](SCORING.md) were set after development and before opening AC. Two quantization-only scalar winners retained tiny cross terms of magnitude 1.91 × 10⁻⁶. They fail strict additivity. At 0.15 six scalar fits abstained and two had the right form but inaccurate weights. The forward rule sometimes used an alternative weight expression or pooled gain. At σ = 0.15, 393 of 4,096 individual exit vectors had a component error above 0.5, versus none through 0.05.

At σ = 0.01 an unstructured polynomial regression with type effects gave 0.42974, independent ordered-pair gains with mean fallback gave 0.50670, and unchanged velocities gave 1.37774. The conditional vector query given the first exit had RMSE 0.02765 for the second exit. Its inputs differ from those of the forward task. For a simple obstruction to blind forward prediction, with incoming (1,0,0) and (0,0,0) the two normals (1,0,0) and (0,1,0) yield different exits for identical incident velocities. No deterministic function of those velocities alone can fit both.

## The search language and the price of simplicity

The new opt-in [EmpiricalUrHASA](../../../../../../../../../../../san/hasa/urhasa/empirical.py) extends the existing urHASA class. It generates numerical proposals and uses the existing operation language, reversible abstraction, prefix code and executable decoder. Numerical agreement does not redefine the existing exact writer's notion of equality. [Simulator](simulate.py) and [audit](verify.py) are separate from fitting. These experiments did not call Semantic Composer.

- **System state.** Four typed three-vectors, with the affected pair identified. Two spectator readings persist unchanged. Search all ten linear and cross-product vector terms and all ten scalar inner products including mixed terms. These bases impose rotation structure, a degree cap and a linear combination of features. They permit genuine nonseparable functions of the particles. They do not explore all possible compositions.
- **Joint conservation search.** For each of 1,023 nonempty supports in each family propose one normalized minimum-change direction by total least squares on training records. Quantize coefficients to signed 20-bit precision. [Score](relations.py) actual integer outcomes. Do not reward a trivially small conservation residual. Include copy and zero baselines. A scalar extension is offered only if the first winning relation is affine and invertible for the needed ports. This restriction limits what can be said about more general nonadditive worlds.
- **Blind packet.** Given incoming vectors, affected IDs and two coordinates of the first exit, the scalar relation predicts the third coordinate up to a paid branch bit by substitution of the decoded affine relation. Encode that residual first, then all three second-exit components using the vector relation and the reconstructed first exit. Thus the roots cannot silently borrow the true exit. A scalar function of already conserved momentum alone is redundant after substitution. Other combinations such as adding a multiple of squared momentum to kinetic energy can represent the same constraints. The shortest basis need not be unique across languages.
- **Forward packet.** [Generate](forward.py) 530 geometrical terms for the two velocities and two candidate directions, using variables, addition, subtraction, cross products and bounded inner-product contractions. Withhold both directions in the blind ablation. A shared program maps each ordered input to an offset port or zero plus a scaled signal. Screen to three proposals per offset by training fit. Compete constant, separate ordered-pair gains and arithmetic expressions of up to two operations over the transferred weights and unity. Charge the full weight packet if reused. A typed gain is a numerical proposal using the fitted vector weights. No label tells the algorithm that these are masses. The directed response schema and the grammar are supplied. The optimum is over the proposals considered, with a greedy fold, finite precision and pruning.
- **Bits.** For the joint packets pay two family bits, ten support bits per nontrivial rule and 20 bits per retained coefficient. Forward programs pay three family bits, three offset bits when needed, the urHASA code, fixed-point gains and any weight packet. A typical typed forward model cost 162 bits. Quantized prediction errors use a signed Rice code with a five-bit parameter per block. [Decoder](wire.py) checked all 192 selected packets, 3,708,247 bits, by reconstructing the observations exactly from the allowed side information. These conditional codes exclude the cost of collecting inputs, the fit sample and the shared runtime. The raw sources for the receiver and its imported replay modules total 212,492 bytes, 1,700,294 bits including gamma lengths, given Python and NumPy. The few-hundred-bit model costs presume reuse.
- **Effect of MDL.** At σ = 0.01, median model-plus-residual savings versus the better trivial code were 3,466.5 bits for the vector and 692.5 for the scalar on 240 selection contacts. Against the best mixed-term competitors the respective advantages were just 17.5 and 19 bits. In a [post hoc reprice](ablation/price.tsv), none of the 16 correct supports even tied for shortest residual alone. With model prices multiplied by 0.5, 1 or 2, the additive forms were required in all 16. The scalar comparison holds the already decoded vector fixed. The forward rule saved a median 73.5 development bits versus the per-pair table. On AC it saved 6.44 residual bits per component compared with withholding geometry. That saving is conditional on having the geometry, not the net value of purchasing a detector.

## Controls, provenance and limits

At σ = 0.01 all eight inelastic runs retained momentum, dropped kinetic conservation and recovered the dissipative response. Joint shuffles of the two exits within each pair removed both rules in all eight. In the deliberately nonadditive simulator a term 0.6 x_A × x_C was added to the vector. The selected mask retained precisely that interaction in all eight runs. Conditional second-exit RMSE was 0.02982, but the forward model failed with RMSE 1.1333. A scalar extension was ineligible in that control. These controls establish specificity for the supplied alternatives only.

Seeds 76301–76308, fixed mass vector (1,2,5,3) on the first and log-uniform draws on the others. Use separate streams for fit, selection and AC. Per seen pair, 96 fit and 48 selection events. Two candidate axes are assigned before outcomes, one relevant and one decoy. The relevant slot alternates with seed. The selection procedure does not receive the seed as a feature. AC uses shifted uniform incoming velocities and an independently implemented centre-frame bounce. It shares the types, masses and underlying mechanism. There is no unseen-species claim. [Records](out/) include incoming vectors, controls, clean outputs and noise innovations. [Read](data.py) generates the paired sensor arrays. Only quantized observer arrays, type indices and permitted axes reach the search. The [64 locked models](out/models.json.gz) were committed at 01266fd before AC data generation. All test metrics use those models unchanged.

**Goal** — remove dependence on typed axes and the chosen feature language. **Where I stopped** — event membership, directions, low-degree operators, resolution and fixed type tags were supplied. **Clues toward a solution** — conditional vector recovery persisted beyond scalar recovery. A single noisy degree of freedom can make an energy relation cease to pay for its branch bit. **Likely unlock** — infer types, detector uncertainties and larger expression families under a common storage and computation budget. **Smallest discriminating experiment** — keep matched inputs and hide both axes until the learner requests one, with a price for each detector and a test on unfamiliar mass ratios.

## Reproduction

From this directory, Python 3.12.16 and NumPy 2.3.5, one CPU thread. [Replay](replay.sh) regenerates all development records in isolation, checks the frozen bytes before creating test data, verifies all packets and runs six tests. Numerical decompositions and compression can depend on library versions. Recheck the separate pricing ablation from this directory with the repository root on PYTHONPATH.

```bash
nohup bash replay.sh > replay.log 2>&1 && tail -n 4 replay.log
export PYTHONPATH="$(cd ../../../../../../../../../../.. && pwd)"
OPENBLAS_NUM_THREADS=1 nohup python ablation/price.py > price-check.tsv 2> price-check.log && cmp price-check.tsv ablation/price.tsv
```
