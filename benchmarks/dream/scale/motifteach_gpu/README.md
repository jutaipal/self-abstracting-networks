# Cross-position motif teaching on DREAM

Exploratory RTX 3060 experiment; not a leaderboard submission or a confirmed improvement.

## Run

Use an existing CUDA-enabled PyTorch environment (NumPy, SciPy, pandas and pyarrow are needed for data preparation/scoring). No special GPU extension is required. From this directory:

```bash
nohup bash run_gpu.sh runs/pilot --ntrain 20000 --warm-epochs 3 --fine-epochs 3 --batch 128 --teach-n 16 --seeds 1729 > pilot.log 2>&1 &
tail -f pilot.log
```

Ctrl-C exits tail, not the training process. The first run downloads/prepares the pinned DREAM archives and MotifTeach source with the parent pilot scripts. Return `runs/pilot.zip` (checkpoints, gates, metrics, split IDs, logs). Resume interrupted training using the identical command with `--resume` appended before redirection. To package partial results: `nohup python package_results.py --run runs/pilot > package.log 2>&1 &`. If 128 task examples or 16 teaching examples exceed memory, start a new run directory with smaller batch/teach-n (and if needed --cal-batch). This has been tested on CPU, not on an RTX 3060.

## Hypothesis and arms

Teaching a nucleotide conditional on evidence from **other** PWM positions may avoid circular selection and recover more accurate conditional effects. All arms use the same 50 PWM seed filters, 14 free filters, RC tying, spatial readout plus nonlinear interaction branch, warm weights, labelled minibatches and validation set. Fine-tuning uses equal task steps; additional teacher computation is recorded. No constraint on the first-layer weights.

- task: no teaching.
- original: original MotifTeach profile loss against all PWM positions.
- full: signed conditional-gradient residual and strong whole-window sequence evidence.
- split: complementary alternating informative PWM columns; evidence on one subset, residual-profile teaching on the other.
- split_seq: same split teacher with only sequence-based evidence, so target bases cannot directly determine their own eligibility.
- loo_seq: every other informative PWM column supplies the sequence evidence for each target position. Each physical position chooses its own best eligible window/orientation based only on other bases. The signed Huber loss compares its standardized residual attribution against the PWM contrast; unlike split_seq, the loss itself changes, so this contrast is not a pure gate ablation.

Base/position means and SD, sequence score scaling, sequence score quantiles and empirical maximum-score null gates are fitted using separate training-pool cohorts. Conditional circular-shift nulls calibrate full/split attribution gates; dinucleotide-preserving shuffles calibrate split_seq/loo_seq. The nominal 5% rate refers to a sequence-level maximum under that particular shuffle, not motif-level FDR or a biological site probability. Short evidence halves can have almost unit Pearson correlation by chance. A strict gate can be underpowered; report the eligible fraction/hit counts, not just prediction. Attribution on evidence positions can indirectly depend on target bases in the attribution-gated split arm; the sequence-only controls remove that direct gate dependence. Conditional ridge and OMP readouts are optional post hoc tests of independent predictive contribution, not proof of orthogonal learned biological motifs.

## Data and controls

The motif catalogue was originally fitted on the 300k training pool; this is not de novo PWM discovery at the 20k sample size. Fit/eval arrays are checked against expected SHA-256 of contiguous array bytes; catalogue Git blob is checked. Previous assay design, exact and RC exclusion and score code are inherited. Exact/RC overlaps are checked, but this is not a homology-independent or independently generated assay test. Confirmation rows begin at 8192, thus avoiding the original CNN pilot's confirmation rows; earlier related work used this assay. No test selection of checkpoint or calibration; primary metric raw prediction with validation-only best MSE, CDF calibration and conditional readout secondary. Seed 1729 is a pilot, not evidence of reproducibility across seeds. Hold-out design/random/confirm scores and paired deltas versus task are recorded. For exploratory falsification, use separate output folders and --permute-labels or --teacher-decoy-seed 481; these retain the pre-fit catalogue initialization. A permuted-label fit should not learn an expression relationship from permuted labels, but the inherited real-data PWM initialization means its raw and teaching/readout scores need careful interpretation. If promising, repeat independent seeds and hold out further genuinely independent designs; a matched scalar teacher-gradient budget and matched gate-frequency control are additional experiments.

## Verification

CPU smoke: 128 task, 64 val, 128 per calibration cohort, one warm/fine epoch, batch 64, teaching 16. All six arms, scoring (64 random/confirm, no design) and conditional readout completed. Unit tests include target-column exclusion, dinucleotide preservation and forced-positive/zero-hit leave-one-column-out loss and gradient. In the last smoke only 32 teaching examples were evaluated per arm, so the leave-one-column-out arm produced zero eligible hits. The forced-hit test verified differentiability; real GPU data are needed to test usefulness. See smoke_epochs.jsonl and smoke_scoring.tsv for execution records, not estimates of scientific performance. GPU runtime, memory and determinism have not yet been tested.

Previous stages: dream-motifteach-pilot, dream-motifteach-residual-gate. Main untouched.
