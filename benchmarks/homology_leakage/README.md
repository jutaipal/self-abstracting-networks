# Homology leakage, residual starvation and weak-feature recovery

18 December 2026. Repository review: main 2eac515 already separates
identifiability and reachability; benchmark branch 5bce8fc adds a
paired label-noise experiment (left intact). No preexisting hashFrag
audit was found in that branch. This work adds a distinct controlled
leakage axis, not a replacement for the label-noise diagnostic.

Protocol 0e41e07; source fb566ed (local blob
5d11040eb81b00b77260a3c4f9d66cc8859b628f verified).
Three seeds 43001–43003 completed. 1800 training sequences,
400 novel + 400 mutated-parent validation, 500 novel + 400
mutated-parent test, 32 paired motif insertion interventions per motif.
96%-identical copies with distinct validation/test parents, actual
PWM truth recalculated after mutation; 20 active motifs, 4 null.
Rare five have 21–37 training observations with affinity >.3.
No cross-parent matches at the predeclared 80% aligned-Hamming
threshold; no intervention or novel split hits, all near copies
match their own training parent. This is not an exhaustive local
alignment certificate for all these full splits. Independent
measurement noise SD2; compare with additional family-correlated
random deviation SD4. The latter is nuisance relative to our planted
regulatory law, not independent measurement noise or a claim about
actual biological family-effect magnitudes.

## Exact implicit-bias control

With centered motif design X and centered labels y, predict
X beta + sqrt(c) z on training rows, where each coordinate of z
is a specific sequence-family feature. A new row gets the residual
of its nearest training sequence only if sequence similarity passes
the threshold. The minimum squared norm interpolant (unpenalized
intercept) solves min ||beta||²+||z||² subject to exact fit.
Eliminating z gives min ||y-X beta||²+c||beta||², so
beta_hat=(X^T X+c I)^(-1) X^T y. For an orthogonal motif
direction with squared norm m, its expected coefficient shrinks
by m/(m+c). These are ordinary ridge/minimum-norm identities.
A correct model exists within the same prediction class; the
specified implicit norm biases the learner toward sequence-specific
particulars. This is a reachability/implicit-bias example, not a
strict local minimum, new information bound or universal CNN theorem.

## Results (means of 3 paired seeds)

Fixed joint interpolation path, additional family SD4:
| c | Novel measured MSE | Homologous measured MSE | Novel excess MSE | Mean rare effect ratio | Rare recovered /5 | All recovered /20 |
|---:|---:|---:|---:|---:|---:|---:|
|.5|19.827|7.670|.225|.975|3.67|18.00|
|2|19.819|7.686|.204|.893|3.67|18.33|
|8|19.922|7.770|.270|.668|4.00|18.00|
|32|20.601|8.075|.884|.330|1.33|8.33|
|128|22.028|8.654|2.254|.104|0|2.00|
|512|23.626|9.327|3.849|.026|0|0|

At fixed c=.5 vs 512, independent excess risk rises 17.1-fold
and signed rare effect ratio falls from 97.5% to 2.6%; all
20 mechanisms fail recovery at c512, but homologous measured
MSE rises just 21.6%. The clean measured error includes
irreducible new-family deviation. Homologous error is not a
valid estimate of generalization to novel families. At c512
homologous measured MSE is also much lower than the selected
motif-only model (~20.4), despite complete mechanism loss.
Every joint interpolator fits training labels exactly, and
train noise tracking is 19.807 irrespective of c. That metric
includes the family deviation. This is a deliberately constructed
memorisation branch, not an estimate of real CNN memorisation.

With family SD0, independent measurement noise only, the same
c=.5->512 change reduces rare ratio .908->.023 and recovery
19.67/20->0/20, excess risk .0460->3.8577 (83.8x). Novel and
homologous test MSE at c512 are 7.817 and 9.333 respectively:
copying independent measurement noise is harmful even on
near copies. Sequence homology alone does not imply predictable
label nuisance. Crucially, the poor interpolating endpoint
exists even when validation/test sequences are entirely novel
by construction.

## Does leakage itself cause worse learning?

Negative/mixed result. In this pilot, selecting from the SAME
joint interpolation grid on leaked vs novel validation does NOT
consistently reduce recovery. For SD4, clean validation selects
c=2,32,.5; leaked validation selects 8,.5,2. The latter has mean
rare ratio .851 vs .700, recovery 4.0 vs 2.67 out of 5, and
novel excess MSE .218 vs .425. With SD0 ratio falls modestly
.908->.859 but mean recovery unchanged. Do not interpret the
large fixed-c stress test as a causal effect of contaminated
validation. Leakage hides weak-feature failure and rewards
family recall when nuisance is shared; whether it causes a
worse selected learner is a separate empirical question.
At equal lambda the motif-first then residual fit and joint
interpolator are mathematically identical; no path superiority
established by that comparison. The motif-first library includes
no-memory candidates; on clean validation predictions are
exactly tied with memory candidates and code ordering retains
memory in ties. This is not evidence that clean validation
prefers memory or that a zero-memory choice is inferior.
No training-redundancy intervention yet. No actual sample or
compute advantage claim.

## hashFrag integration, executed exact-score audit

Upstream de-Boer-Lab/hashFrag pinned at
cd02fb2ef743e9c0919e34eb087555ecf968f106. See
https://www.biorxiv.org/content/10.1101/2025.01.22.634321v2 and
https://github.com/de-Boer-Lab/hashFrag.
audit_hashfrag.py (1ee7eb0, blob 2b0113f...) computes exhaustive
both-strand Biopython local-alignment scores, feeds them into the
actual upstream filter_candidates_module and filter_test_split_module
and counts retained IDs. On the selected seed43001 subset:
200 training parents; 100 novel + 100 known near-copy queries.
40,000 pairs (80,000 strand scores), +1/-1, gap open2,
extension1, threshold60. Novel maximum score22; near minimum92.
Removed all 100 injected near copies, retained all 100 novel.
This is a simple strong-injection positive control, not sensitivity
on remote genomic homology. Upstream module Git blobs checked
26dc6540d9d6300ddc6b85fa1ad1bd38351f48d5 and
b235969d14176abaf6349d0e488a01ace78c4a5c. Local offline source
copies used a minimal dependency helper containing the upstream
load_fasta_as_dictionary function. BLAST+ and the installed
hashFrag CLI were unavailable in the sandbox and network DNS
failed; therefore no full BLAST candidate search was executed.
Do not call this a full hashFrag-pure or lightning run.
full_hashfrag.sh (2e23148) integrates the real CLI on all full
FASTA splits, including clean validation/test cross audit; generated
FASTA files retained. It is not yet executed. Install pinned package
and NCBI BLAST+ in an appropriate environment. Run:
  python experiment.py 43001
  python audit_hashfrag.py audit
  bash full_hashfrag.sh audit
For existing real data, strip adapters/shared flanks before
alignment, group homologues before splitting, calibrate the
score threshold for sequence length and background, and audit
train/validation/test and interventions separately. Shared short
functional motif hits are not themselves leakage. Filtering
evaluation can change the evaluated distribution; report removed
counts and use the same clean external test for all model
comparisons. Do not tune thresholds by test performance.

## Raw CNN follow-up: incomplete, not claimed as a result

CNN_PROTOCOL.md bbd2d59, cnn_leakage.py da27783, local blob
4ded85583edb82ddfcf9867dc0f599e3c4704b3e verified. Identical
seed43001 sequences, raw 96-filter CNN vs same CNN with explicit
homology-based residual branch, two nuisance conditions, separate
checkpoint selection. Runtime timeout during first ordinary CNN
SD0 run after epoch32. At 8/16/32 epochs, novel excess MSE
5.404/4.766/3.821, functional recovery 0/20,0/20,2/20, rare
recovery 0/5 throughout. No complete 64-epoch run, no paired
shortcut or SD4 results, no CNN-specific causal leakage conclusion.
The partial log, generated input archive and all completed analytic
model candidate grids and alignment data are preserved in the
conversation artifact homology_leakage_results.zip, SHA256
38c4f43e94a2140896c9c393fdf604f36adf05655fe4ef797fd16747371e9ca2.
Aggregate full summary.tsv committed (439dbb3).

## Next decisive experiment

Complete matched CNN runs (archive every epoch/checkpoint).
Vary train-family redundancy independently of validation leakage:
same row count vs same number of independent families; repeat
label noise and use the same homology-clean held-out perturbations.
Compare raw CNN, explicit feature discovery/revision-off and
revision-on, and strong regularized sparse baselines; train/validation
leakage must be an intervention, not just a test filtering change.
Inject homologues into MR004 with genuine PWM and pair effects
unchanged; vary divergence, family-shared vs independent noise,
and percentage of cross-split homology rather than only 100%.
Report weak recovery, noise tracking, actual computation and
unique-family sample counts. For yeast/real STARR-seq, audit
all splits with hashFrag and independently designed mutations;
without known truth do not infer individual mechanism recovery
from R² alone. This pilot does not yet execute those extensions.
