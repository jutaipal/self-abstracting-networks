# PWM500: recovery under limited training data

This is a synthetic test of sequence regression, using real motif probability matrices and simulated expression. No measured expression or experimental intervention data enter this test.

## Linux

From the repository root on an NVIDIA machine with Python 3.10–3.12, git, curl, flock, venv and a CUDA 12.8 compatible driver, run

    nohup bash benchmarks/pwm500/linux.sh pilot > "$HOME/pwm500-pilot.log" 2>&1 &
    tail -f "$HOME/pwm500-pilot.log"

The launcher resolves its own directory. It sets up a separate venv, verifies the source, runs a CPU preflight, and starts only the selected panel. Set PWM500_PYTHON to an existing Python executable only if it already has compatible NumPy, PyTorch and the pinned motifteach. Set PWM500_HOME for a different volume. A new path is required if changing code, package versions or batch size. If CUDA memory is insufficient, use a fresh work directory and append --batch 32. A CPU-only smoke test is available with the smoke stage. More expensive stages below are separate choices after reviewing the pilot.

    nohup bash benchmarks/pwm500/linux.sh main > "$HOME/pwm500-main.log" 2>&1 &
    nohup bash benchmarks/pwm500/linux.sh controls > "$HOME/pwm500-controls.log" 2>&1 &

Run stages one at a time. Repeat a command after interruption. A lock prevents simultaneous launches. Each completed job is skipped. Incomplete neural fits resume from the last atomic epoch checkpoint. Interrupted data generation, ridge and evaluation restart their respective work. No manual environment activation is necessary. Pilot forecast is approximate and ignores fixed costs, throughput changes and validation choices. Do not extrapolate CPU smoke timings to GPU.

| Stage | Fits | Fitting rows | Validation | IID test | Intervention pairs per PWM | Neural epochs |
|---|---:|---:|---:|---:|---:|---:|
| smoke | 14 | 32 | 48 | 96 | 1 | 2 |
| pilot | 9 | 4096 | 2048 | 8192 | 16 | 8 |
| main | 135 | 4096, 16384, 65536 | 2048 | 200000 | 128 | 24 |
| controls | 170 | 16384 | 2048 | 200000 | 128 | 24 |

Five seeds per full stage. Paired within seeds. Budgets use nested prefixes. Test data are shared across methods and budgets. These are descriptive learning curves, not independent replications across budgets. Pilot seed is separate. Keep at least several GB free for full outputs plus installation. Use only your own trusted run directories.

## Inputs and labels

The launcher retrieves [JASPAR 2024 CORE vertebrates, non-redundant](https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt) with SHA-256 recorded in data.py. Cite the JASPAR 2024 release. Sample 628 distinct accessions per seed without replacement, restricting widths to 6–16 so no column is trimmed. A,C,G,T order. The 256-base background has per-row GC uniformly sampled from 35–65%. Sixteen non-overlapping bins each have 0.5 occupancy. A site starts at a random feasible offset inside its bin. This limits the spacing distribution. Full PWM draws use a 0.01 count pseudocount, with random strand. Exact full-sequence and reverse-complement repeats across IID partitions abort a run. Short subsequences, motif identities and the synthetic generator are shared by design. This tests IID generalisation.

All 628 PWMs are inserted. Half have half the uniform sampling probability, the rest have 1.5 times, randomly assigned independently of effects. Ten strong amplitudes span 120 to 10 geometrically, 490 tail amplitudes span 1.25 to 1 linearly and 128 are inactive. Each active motif has a random sign in all eight outputs, a block of four, or just one. Noise has standard deviation one. This is a maximum per-insertion amplitude ratio, not a guarantee about realised aggregate variance. Training standardizes each outcome and reverses that transform for evaluation.

The main target is additive in latent insertion counts. Exact sequence information need not identify which PWM generated a site. Controls repeat all nine fits on joint row permutations of the training and validation response vectors, on a sigmoid of best two-strand PWM scores times effects, and on counts with 96 extra signed pair interactions of magnitude three. In the affinity arm incidental matches contribute and the fixed scan is favored by construction. A decoy insertion may change an active affinity. Inspect inactive_error and intervention_mse against actual paired changes in this arm. Do not interpret nominal decoy exceedance as literal false discovery there. The permutation arm tests original held-out responses after breaking training associations. No test labels enter fitting.

## Nine fits

A is a strand-tied convolutional bank with smooth maximum pooling, layer normalization and linear eight-output head. B adds regional token self-attention. C uses fixed PWM affinity features and validation-selected ridge on five penalties. D initializes the trainable bank from log odds. E adds profile loss to A. F adds the predictive overlap penalty to A. G replaces A's head with recurrent matrix revision. H adds teaching to G. I adds teaching and predictive decorrelation to G. All neural fits use 628 base filters with tied reverse complements, AdamW, learning rate 0.002, gradient clipping and validation selection. These are capacity-comparable experiments with unequal computation. C, D, E, H and I have access to the entire prior including inactive motifs, no identity flags or insertion positions. The original A/E/F and G/H/I paths are paired before intervention. Auxiliary early controls start E/F/H/I immediately. Shuffled teacher controls permute each PWM's informative columns for E/H/I.

For G/H/I, compute the feature correlation matrix R on the first 32 training sequences, fixed as inputs and re-encoded differentiably with current weights. For detector effect vectors B, let P be their row normalization. With diagonal masked, use two rounds

    A = softmax_rows(5 (R + P Pᵀ))
    B ← (B + A B)/2 + U − (A ⊙ R)ᵀ U

U is a learnable private channel. The private contribution equals applying U to z − z(A ⊙ R)ᵀ. It removes a weighted peer estimate while retaining the detector. This is a differentiable approximation motivated by prior transfer matrices. The profile similarity is a proxy, not a measured independent transfer gain. No test-batch statistics or matrix inverse in this head. At evaluation the head is cached. R is noisy with 32 anchors. Directly test G vs A before interpreting a benefit as abstraction.

The decorrelation term uses the off-diagonal squared norm of the elementwise product of activation covariance and B Bᵀ, divided by squared total contribution energy. It penalizes simultaneous firing with parallel output profiles. Reports include both raw and predictive overlap, using off-diagonal to total Frobenius norms. Neither quantity establishes unique recovery.

Teaching calls the [actual motifteach loss](https://github.com/jutaipal/motifteach/blob/d4dc9fd383b280e982201e0a812b8587a4ba0515/motifteach/teach.py), threshold .6, loss weight .1 on every fourth update. For memory, two sequences and one cycling output are used at a time, all 1256 filters. Profile matching is hard, with gradients through the selected normalized attribution mismatch. The recurrent predictor is smooth, the complete teacher assignment is not. The large bank may match many accidental windows. Check hit_fraction and shuffled controls. Default teaching and decorrelation start halfway through the budget, ramping over an epoch. Report midpoint and final snapshots even when earlier checkpoints win validation. Snapshot diagnostics use eight pairs per PWM, drawn from the final probe set. They are correlated descriptive diagnostics. No early stopping uses probe results.

## Readout

Under ~/pwm500-runs/STAGE, raw_results.zip contains raw IID predictions, actual and clean targets, per-pair changes, training predictions, fitted loss traces, code, assignments and source digest. Reconstruct sequences from the pinned data and seeds. No fitted weights are archived. Active checkpoint files are removed only after writing completed metrics. The smaller results.zip contains source, summaries, seed panels, per-motif mean paired responses and counts. Return this one first. summary.tsv is one row per fit, means.tsv averages seeds, paired.tsv is within-seed model minus reference, changes.tsv compares middle and last epochs. Incomplete results can be inspected by running report.py with the stage directory. The final archives are assembled after all fits.

- Predict clean and noisy expression separately. R² pools squared errors across contexts with separate context means. Noise tracking is the projection of training prediction residuals onto training label noise, meaningful on unpermuted data.
- For each probe, reserve one random bin, draw the rest as usual and compare prediction before and after adding the designated PWM draw. Average changes over independent backgrounds per PWM. Score strong and weak by squared eight-vector error below half the true squared norm. Also report private, low-frequency and per-motif errors. Recovery means fidelity to this synthetic response, not a direct filter match.
- weak95 adds a predicted amplitude threshold, the 95th percentile of 64 calibration decoys. held_false95 uses the other 64. Also inspect 90 and 99. This calibrates a nominal exceedance rate, not FDR. Postprocessing capped_weak30 applies one shared attenuation to probe response predictions so calibration-decoy RMS is at most 0.30. capped_power30 reports resulting mean squared response on held-out decoys. Also inspect 0.10 and 0.50. Compare only at similar achieved power. This diagnostic does not alter IID predictions.
- Family scores average effects within connected components at 0.85 cosine similarity of background-centered PWMs under the best shift and strand. The grouping is a heuristic and transitive chains or opposing effects can obscure interpretation. A change in family recovery alone does not prove individual identification.
- This pilot is for feasibility. The full test set is for final evaluation. Avoid interpreting repeated evaluations of the same panel as additional independent evidence. If the protocol changes after pilot inspection, record it before the main experiment.
