# From the fly eye to a motor neuron

1 January 2027 • SAN • branch urHASA-connectome-mdl • base 7c1deb09cc87c244efe0e3cd15bbac5dd1c348f7. [Collaborator PDF](Visual-pathways.pdf) · [Model instructions](USAGE.md) · [Frozen data](https://github.com/jutaipal/self-abstracting-networks/tree/50c55e27550afe609bb866bd1ce8c1a043503dbf/benchmarks/connectome_mdl/pathways/results) · [Request](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-connectome-visual-pathways.json).

**Goal.** Can we preserve every visual response up to a chosen error and identify a stimulus where a small representation fails? A wiring graph specifies contact counts. A fixed propagation law turns it into an input–output model. The behavioural map adds phototransduction, internal state, neural dynamics and muscle mechanics. We can test the first two steps exactly for the models below. No matched adult recording was used or inferred. These are candidate drive maps for one adult male reconstruction and a separate larval model. No new public SAN API, default or main-branch changes.

## Adult CNS, independently calculated motor domains

Berg et al., [Cell 2026](https://doi.org/10.1016/j.cell.2026.08.015), Fig. 2 and methods, reported separate maximum-flow allocations on input-normalised connectivity. [Pinned data](https://github.com/flyconnectome/2025malecns/tree/2cee740c1e6e558df46875d2ca8e46fb0d03d297/supplemental_data) include visual-to-motor flow, an optic-column workbook and descending-neuron annotations. File names and SHA-256 values are in adult_data.py and routes.py. These positive-flow subgraphs omit unused synapses and recurrent dynamics. Neither their values nor sums across allocations give simultaneous capacity in bits/s. We analysed all 11 visual partitions and kept the original domain codes for reproducibility. The union has 91,163 cells, 3,665 sources and 815 sinks. It excludes much of the CNS.

**Added calculation.** A flow allocation leaves unspecified which incoming signal goes to which exit. We imposed complete proportional mixing at each vertex. Let f be this allocation, d the outgoing sum and Qᵢⱼ = fᵢⱼ/dᵢ on nonterminals. Inject dₛ xₛ per input cell. Split the resulting signal by Q at each exit and add incoming signals. For each motor endpoint m, set Hₘ to its unit row. For every other cell use Hᵢ = Σⱼ Qᵢⱼ Hⱼ. Then Tₘₛ = dₛ Hₛₘ gives y = Tx for every x by induction in reverse topological order. This is a static routing assumption. The adult algorithm is a C graph elimination followed by ordinary singular value decomposition (SVD). The H-ASA and urH-ASA components are the larval code and response search below. Endpoints came from the study. No anatomical segmentation was supplied to the SVD.

We identified sources and terminals by zero in-degree and zero out-degree on the positive-flow graph. Checks include acyclicity, all internal balances, terminal mass, per-source conservation, all-ones output and five independent normal probes per graph against a forward, incoming-normalised implementation. Maximum absolute disagreement was 4.45 × 10⁻¹⁶ or less. [All results](results/adult.json) include input and output counts, active cells with a DN type prefix, maximum path length, spectra, ranks, counts, simulated errors and noise sensitivity.

|Domain|Input cells|Outputs|Cells with DN prefix|Rank at 1%|5%|10%|20%|
|---|---:|---:|---:|---:|---:|---:|---:|
|Front leg|3512|135|1246|65|6|2|1|
|Middle leg|3439|116|1189|56|5|2|1|
|Hind leg|3496|130|1217|62|7|2|1|
|Wing|3185|67|1126|46|16|5|1|
|Neck|2983|44|1207|41|20|8|1|
|Haltere|1976|16|925|15|9|6|2|

**What a tolerance buys.** Retain the least r such that the discarded squared singular values sum to at most e² times their total. This is optimal for a rank constraint in Frobenius norm. Equal independent unit-variance inputs give the same expected error-energy ratio. The ratio need not hold for a particular input. A right singular vector in the discarded subspace can lose its entire response. A 512-vector normal probe is in the data file. Model evaluations count scalar products and additions separately, ignore copying and indexing, and exclude once-only fitting. Direct T costs 2 nnz(T) − m. A dense rank-r approximation needs r(n+m) multiplies and r(n−1)+m(r−1) adds. The middle-leg graph costs 437,349 multiplications (including source scaling and omitting single-exit routing) plus 393,142 additions. The collapsed exact T costs 797,732 operations. Two modes use 14,102, with 6.38% global error, 6.63% on the normal probe and 77.25% worst column. Source 188433 is especially poorly preserved. 60.83% of the single-source errors exceed 10%.

For each rank, stress.py adds back exactly the residual columns that exceed the per-source tolerance. It minimises full dense arithmetic over this restricted family, charging 2m per corrected input. At 10%, rank 24 plus 687 columns reaches 9.996% worst error and 2.185% aggregate at 329,884 operations. Pure truncation needs 97 modes for that per-source criterion. At 1%, direct T costs less than the best correction-table variant. Alternative objectives should charge for rare but consequential errors and plausible stimulus distributions.

**Information assumption.** For independent x ~ N(0,I), independent additive motor noise N(0,σ²I), fixed T and f independent draws/s, the mutual information rate is f/2 Σ log₂(1 + sᵢ²/σ²) over retained modes. We store bits/draw with σ = (0.01, 0.10, 1.00) × the leading full gain. With f = 10, the full middle-leg map yields 259.4, 42.7 or 5.1 bits/s. These are illustrative choices. No optimisation over power, temporal model, measured rate or estimate of fly neural capacity is implied. MDL storage, operation count, channel rank and information rate have different units.

## Anatomical checks and proposed experiment

The route in the PDF maximises the contribution of one R7/R8 path through body 10001, using shortest paths on −log Q and accounting for the source gain. It contributes 0.000007912 of 0.000177464 total gain for that pair, about 4.46%. The remaining parallel routes matter. Body labels come from the study supplements and Virtual Fly Brain [Tm20 association](https://www.virtualflybrain.org/term/VFB_jrmc0mcd/), [giant fibre](https://www.virtualflybrain.org/blog/2022/01/01/dnp01-fbbt_00004020/), [cord interneuron](https://www.virtualflybrain.org/term/VFB_jrmc2mfw/), [right tibia flexor motor neuron](https://www.virtualflybrain.org/term/VFB_jrmc0nnw/). Type 24800 is unresolved here. The illustrated path is distinct from a verified escape pathway. See also [Ache et al. 2019](https://doi.org/10.1016/j.cub.2019.01.079) on direct visual inputs to the giant fibre.

[Spatial check](results/eyes.json). After fitting the full matrix, 2,555 sources have R7 or R8 optic-column matches. All first-mode weights have one sign. After orienting the second mode for positive mean on the right, its sign agrees with side for 2,428 of 2,555 cells. Permuting side by jointly swapping both eyes and both receptors within 5 by 5 coordinate blocks gives 44 blocks. The control picks the better global sign in each of 9,999 draws. No draw matched the observed agreement (plus-one fraction 0.0001, null 95th percentile 65.8%). The maps show sheared column indices, not calibrated retinal angles. This is exploratory within one specimen. The coordinates are spatially dependent, blocks need not be exchangeable and the modes were inspected before this control.

[Stress test](results/stress.json). A rank-one model that pools all inputs and apportions them by terminal inflow has 13.62% error. Relative to the residual alone, 43 modes are needed at 10%. Reversing whole internal sender signs independently with probability 0.3 raises the 10% width to 84–88 in 20 draws and greatly shrinks signal size. This changes the model, so neither the rank nor the signal size is a physiological inference. It challenges the interpretation that a low width is anatomy alone.

We chose the mapped input with the largest absolute two-mode error at 805010. Among four same-side, same receptor-class candidates within 5% of its two-mode prediction we took the largest full-model separation. R7 150634 and 135626 in right columns 19/20 and 10/21 give a 17.45% increase in the full model, 1.49% for two modes and 15.31% with corrections. These are design predictions, selected for disagreement. A meaningful experiment would verify the correspondence and achievable input selectivity, measure actual drive including co-activation, record motor responses and EMG or limb angle, and test the frozen contrast on new flies. The model does not predict an absolute voltage, force, latency or specific behaviour.

## Larva and recovery on separate recordings

[Larval results](results/larva.json). We reused the [earlier MDL selection](../README.md) and [H-ASA hierarchy](../tour/README.md) on the entire Winding axon-to-dendrite matrix, re-expanded every coefficient and checked numerical action. The 1,262 shared sums are mathematical. Grouping equal weights before multiplication and using binary additions gives 16,736 non-unit multiplies and 56,786 adds across hidden and residual rows. A direct weighted sum uses 37,209 and 61,050. The count is for a specific schedule, independent of interpreter overhead. Dynamic normalisation adds up to 2,720 sender scales. The decomposition of the native storage cost into graph and math terms is in [the price sweep](../results/fly_combined.json).

Let A = ρ Wᵀ diag(1/max(1,outdegree by contacts)), B inject the 29 visual ports and C select 182 DN-VNC cells. We test ρ = 0.90 and 0.65. The impulse array is Kₖ = C Aᵏ B, k ≥ 1, with zero initial state. For lag 160 and beyond, use ||A||₁ ≤ ρ to bound the omitted squared energy after lag 160 by 29 ρ³²²/(1−ρ²). We project the first 160 slices into eigenvectors of the two marginal Gram matrices. With output basis U, input basis V and Mₖ = UᵀKₖV the online calculation is a weighted history of Vᵀx reconstructed by U. We enumerate the lag and both prefix widths, minimising arithmetic subject to measured residual plus that conservative tail bound. This is a restricted search. The earlier direct-equation guarantee applies to every vector. Here the error applies to the impulse tensor only. A 4,096-sample white stream includes the runout for both finite kernels. Channels change with the propagation law. The fly stages remain separate.

[Leaky state results](results/states.json) extend the [recording protocol](../responses/README.md) with 621 urH-ASA candidates including decays of 64, 160, 400, 1000 and 2000 ms, 8- and 32-sample delays and products. Each leak computes z(t)=a z(t−1)+(1−a)x(t), a=exp(−0.03203/τ) for τ in seconds. Tree choice, signs and decay-grid selection are joint through signed sparse regression with validation on a disjoint animal and receptor group. We reset all states at the start of each disjoint block and discard 600/400/400 frames before scoring. The state variables can include indicator dynamics. They are not identified neurons. All full programs were encoded, decoded and replayed. The positive refit constrains the selected terms only. The FIR and other searches re-fit independently.

Animal-mean test correlation 0.7401 exceeds the linear filter by 0.0168 (paired 95% bootstrap 0.0103 to 0.0231 for 2,000 animal resamples conditional on these fits), exceeds the linear state model by 0.0200 and trails the no-delay variant by 0.0029. Products help timing in this search. The state-free version has better pooled R² than the state model. The shared circular phase-shift fraction is 0.00529. This exploratory shift check preserves circular autocorrelation, with imperfect stationarity. Neither sign nor product effects imply biological necessity. The source protocols are related, only three receptor folds are available, and reuse of the test panel across studies precludes a fresh confirmatory claim.

[Worm check](results/worm_states.json). A separate bounded grid fits integrated recurrent transfer (I−A)⁻¹A on 279 cells, with A the sum of chemical and gap adjacency divided by total row counts, each channel scaled by a signed gain from {0, ±0.1, ±0.5, ±0.9}. The absolute row sum ensures stability. Positive readout slope and intercept are fitted on training data with the intercept free. Validation uses the original five held-source-class splits excluding test classes at either endpoint. Both grids give identical predictions with pooled R² −0.03029. The direct two-count baseline gives +0.00250. The atlas summaries lack time series and identified independent animals. At DC a unit-gain leak has gain (1−a)/(1−a)=1 for all a, so a static transfer alone cannot determine those time constants.

**Disproven here.** Two modes do not preserve every visual input to 10%. Adding signed recurrent gains did not improve worm predictions. **Open goal.** Predict visual input to muscle across whole animals. **Where we stopped.** Positive routing reaches identified motor endpoints and the recordings cover separate experiments. **Clues.** Common versus opponent drive, rare residuals, timing sensitivity and the two R7 columns distinguish alternatives. **Likely unlock.** Matched signs, activity, sensory and motor measurements on independent animals with trial-level identities, held-out scenes and explicit transduction and muscle dynamics. Compare with a stimulus-only temporal baseline, direct EM connectivity and controls that preserve behavioural state.

## Reproduction

From the repo root on Linux, use Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, openpyxl 3.1.5, pyarrow 25.0.1, system HDF5, GCC, ReportLab and Liberation Sans.

~~~bash
set -eu
export PYTHONPATH="$PWD:$PWD/benchmarks/connectome_mdl:$PWD/benchmarks/connectome_mdl/tour:$PWD/benchmarks/connectome_mdl/responses"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work="$(mktemp -d)"
mkdir "$work/results" "$work/inputs"
cd benchmarks/connectome_mdl/pathways
nohup gcc -O3 -Wall -Wextra -fPIC -shared dag.c -o dag.so
nohup python adult_data.py "$work/adult"
nohup python ../responses/fetch.py "$work/recordings"
nohup python larva.py "$work/inputs" "$work/results"
nohup python kinetics.py "$work/recordings" "$work/results"
for n in routes stress eyes
do
  nohup python "$n.py" "$work/adult" "$work/results"
done
diff -qr results "$work/results"
nohup python brief.py "$work/Visual-pathways.pdf"
nohup python export.py "$work/adult" "$work/Visual-models.zip"
~~~

The two export commands read checked-in results. All numerical files replayed byte for byte on this host. BLAS signs and compressed bytes may vary by environment. The audit manifest lists hashes and seeds. A NumPy-only extraction test evaluated the three adult contrasts and the larval impulse. The four-page research brief includes an additional full-page visual plate. Every page was rendered and inspected.
