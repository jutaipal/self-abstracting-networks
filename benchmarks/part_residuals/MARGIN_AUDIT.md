# Does the compositional boundary predict which decisions change?

2 January 2027 · Supplement to the [parts experiment](README.md) · [Frozen input commit](https://github.com/jutaipal/self-abstracting-networks/commit/a345e57641267919abf4848cdbb8a4d00723534f) · [Replay](margin_audit.py) · [Measurements](margin_audit.json).

**Yes for prioritising checks of decisions in this sample. A small margin is a weak guide to where the total numerical error lies.** This is a post hoc diagnostic of the same networks and images. No classifier, rule, representation, decoder or default changed.

## What follows from the proofs

I inspected the Lean statements and proof bodies in six Antigravity commits. The Lean toolchain was unavailable here, so this is a source review. Only the numerical check below was run.

- [Compositional atlas](https://github.com/jutaipal/self-abstracting-networks/commit/570f018a4520c225b46476cabc2b0975d6b76ab1). With the common local descriptions cancelled, a composition wins exactly when its bridge cost plus its residual is less than the translation penalties plus the alternative residual. The first theorem supplies sufficient inequalities. They must be established for each competitor. No positive translation penalty is derived for an arbitrary single language, and the theorem does not imply a minimal nonzero bridge.
- [Traversal](https://github.com/jutaipal/self-abstracting-networks/commit/2ffbcc424d8a731ce2e5babb503aa68cf8732cd2) and [boundary recovery](https://github.com/jutaipal/self-abstracting-networks/commit/42091539bbd692e2f0316a181a6cf08995f4eccf). It is worth revisiting a case if the expected loss prevented exceeds the cost of the check and fallback in the same units. The Lean cost function receives a Boolean indicating a boundary. Its proof compares supplied costs. It supplies neither a detector nor a theorem that the recovery algorithm reconstructs a network's scores. We test that missing detector below. Keep measured runtime separate from bytes unless a conversion price is specified.
- [MDL fragility](https://github.com/jutaipal/self-abstracting-networks/commit/81e9aa5f13cb6fa12fc6980ccdc1dee6e80fb2a7) and [prior cost and three-family comparison](https://github.com/jutaipal/self-abstracting-networks/commit/53b0bb35716bc0b24ec3ab747746423141c1d2d3). Discount only a shared description the recipient actually has. Each additional family must earn its incremental length with gains counted once. A bound on summed gains alone cannot demonstrate that two real predictors exploit disjoint information. Compare re-encoded residuals with and without each candidate. The supplied positive gains and additive model do not establish that three languages are required. No artificial weight penalty is warranted.
- [Orthogonal residual](https://github.com/jutaipal/self-abstracting-networks/commit/6fdb924b699f8f909614d6cba91b9b6abd988341). A residual perpendicular to a stated subspace has irreducible squared error within it. Orthogonality to the current score vector alone does not protect the decision. For example, (2,1) and (−1,2) have zero dot product, but their sum (1,3) changes the winner. This does not imply that an omitted signal is inaccessible to nonlinear features.
- The [composition and decomposition analysis](https://github.com/jutaipal/self-abstracting-networks/tree/d0355d7aedb541fbca074eb36db215348cfcdd48/experiments/sc_hasa_duality) gives a separate information test. If identical accessible part responses require different whole decisions, a deterministic decoder cannot distinguish them without another signal. This audit establishes no such collision. The [language cost analysis](https://github.com/jutaipal/self-abstracting-networks/tree/85470fc8d2a6ca824fa3dfdd662af0faf693a63b/benchmarks/urhasa/axiom_mdl) explains the need to transmit an unshared decoder.

## A check using only the two part responses

For predicted whole scores $z$ define $m$ as the largest score minus the second largest. If every score differs from its true whole-network value by at most $e$, the predicted winner's true advantage over every rival is at least $m-2e$. A strict $m>2e$ therefore protects the winner. Here no prospective bound on $e$ is known. The observed error is used only to verify that necessary condition for each discrepancy.

For each network separately, rank the 357 predictions by increasing gap, breaking ties by row order. Check the first 36 or 90 (10.1% or 25.2%). No whole-image score, digit label, stored correction, or observed error enters the ranking. The script verifies all input streams and predicted score hashes against the prior study. This is a batch rule. A threshold for an individual future trial would need separate calibration.

| Panel | Predictor | All disagreements | Found in 36 per model | Found in 90 per model | Fraction of squared score error in 90 | AUROC for disagreement |
|---|---|---:|---:|---:|---:|---:|
| A | Linear | 156 | 121 | 149 | 30.6% | 0.947 |
| A | First term | 131 | 103 | 127 | 32.4% | 0.944 |
| A | Both terms | 125 | 96 | 121 | 33.0% | 0.944 |
| B | Linear | 114 | 97 | 113 | 30.5% | 0.959 |
| B | First term | 113 | 102 | 113 | 31.0% | 0.963 |
| B | Both terms | 109 | 94 | 109 | 31.6% | 0.958 |
| Shuffled labels | Linear | 646 | 91 | 225 | 25.6% | 0.669 |
| Shuffled labels | First term | 636 | 89 | 222 | 24.4% | 0.662 |
| Shuffled labels | Both terms | 640 | 96 | 229 | 24.4% | 0.661 |

Each trained panel has eight networks, giving 720 flagged model–image pairs out of 2,856 at the larger budget. The shuffled-label panel has four networks. A disagreement is relative to the whole network, which may itself be wrong. The ten digit scores are a different target from the winning class.

**Controls.** For the two-term rule, random checks of the same size captured on average 30.5 and 27.6 disagreements in panels A and B. Each observed count exceeded all 99 shuffles (seeds 46001–46099, common image permutation across models within panel, one-sided rank 0.01). The linear control also ranks well. Even shuffled-label networks show some enrichment, although only 229 of 640 changes were found. This is evidence about decision geometry. It does not establish a special cognitive mechanism or superiority of the learned terms for ranking. Multiple related checks on a reused corpus are exploratory. The test sets have different image IDs with roles exchanged across panels. Networks within a panel share images.

**What a fallback would buy.** Replacing flagged predictions with actual whole decisions would yield 2,445 and 2,632 correct, matching both original totals. Four disagreements survive in A on four distinct images, including one lost correct answer, one gain and two substitutions of one wrong answer for another. B has zero observed misses at this budget. The fallback assumes access to the whole for those cases. It does not make a standalone predictor, nor does it guarantee the result on new data. About two thirds of the squared score error lies outside the flagged region in both trained panels.

**Full storage accounting.** For A, adding the two terms to the linear predictor saved 800 correction bytes and added 1,612 calibration bytes. The short stream lost 812 bytes against linear. The conditional archive saved 5,222 bytes against direct score coding, leaving at most 5,221 additional bytes for a strict win, provided the correction stream is unchanged. The measured part streams need 189,198 bytes. No change of search weights makes those bytes disappear. Even a perfect zero-byte conditional rule would lose if the two part streams had to be sent in that format. In an archive of all three responses the part streams would instead be common to both competitors and could be paid once.

**Next discriminating experiment.** Freeze a gap threshold on separate calibration images. On new handwriting sources compare the learned correction, a linear predictor and a full-network fallback at equal cost. Measure misses, true-class losses, per-class recall, score log loss and wall time including generation of both parts. To target standalone compression, derive the two operands from information already in a smaller decoder and measure the extra bytes for exceptions and routing. Reconsider this route only if it beats the direct model at matched predictive quality.

## Replay from the research checkout

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp)
nohup python3 -m benchmarks.part_residuals.margin_audit > "$out"
cmp "$out" benchmarks/part_residuals/margin_audit.json
```

Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Two replays produced identical JSON with SHA-256 `ac0f4e4c3dd644ca5dbe6a4181023be6b69a7a2fc6b837130b4b8e2351ef5584`. The JSON includes per-model misses, severity summaries, changes to ground-truth correctness and all permutation counts.
