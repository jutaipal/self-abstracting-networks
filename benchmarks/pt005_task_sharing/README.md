# PT005 | How much task variation should a predictor keep?

Train three tanh networks on the same synthetic five-task data. Compare full pooling, separate networks, and a shared hidden layer with unrestricted task heads. From the last checkpoint selected by early validation, derive three compressed alternatives without retraining. The primary comparison uses the uncompressed and adaptively compressed versions of the very same checkpoint.

## Running

Use Python 3.10 and NumPy on macOS or Linux. From this directory run

```sh
python3 night_share.py --smoke
python3 night_share.py --hours 4
```

On macOS prefix the second command with `caffeinate -i`. Keep the lid open. Ctrl+C once finishes a paired trial. A second interrupt can discard an unfinished trial. Each completed trial is committed atomically. Relaunch with the same environment and output folder for a fresh budget. Use `--report-only` to rebuild the archive from saved records. The summary refreshes after the first trial, roughly every five minutes and on normal exit. Keep the trials directory to resume. The archive contains scores and code, without fitted weights.

Use `--pairs 12` for one complete seed on a fresh directory. Tests in `python3 test_night_share.py` additionally need SciPy and scikit-learn.

## Why compress predictions?

Let H contain the flattened affine heads, one per row. Write D for H with its across-task mean removed. For a common reference set, let Z map a head to the concatenated raw predictions of both outputs. Then F = DZ is the centered prediction matrix. Rank r compression retains the mean and substitutes PD for D, where P is a rank r orthogonal projection in task space.

The change in squared prediction norm is

$$
\\|(I-P)F\\|_F^2=\\mathrm{tr}(FF^T)-\\mathrm{tr}(PFF^T).
$$

In an eigenbasis of FFᵀ, the diagonal weights of P lie between zero and one and sum to r. Therefore selecting the leading r eigenvectors maximises the retained trace. The optimal error is the sum of the remaining eigenvalues. This result concerns fidelity on reference inputs. Improved prediction on unseen examples requires the removed variation to be sufficiently noisy. Raw head truncation instead uses DDᵀ and can weight inactive hidden directions too strongly.

## Analysis

Use the mixed condition at 2,048 rows per task, fixed equal score mixing, and paired adaptive minus unrestricted differences in average precision and positive dense-rank correlation. Treat one seed as one replication. Examine the larger sample sizes for decay and the unrelated condition for harm to individual tasks. Check fixed rank one in both spaces to separate projection geometry from rank selection. Treat comparisons as exploratory. The generator deliberately includes a favorable low-rank case. Even independent heads share the latent feature basis.

See the generated README.txt for metric definitions and operation counts. The scalar used for calibration is a heuristic. This is a synthetic prediction experiment and does not estimate a competition score.

## Pilot

Linux CPU, seed 95001, all 12 combinations. At 2,048 rows per task the mixed differences were +0.0084 AP and +0.0023 correlation. At 8,192 they were +0.0001 and −0.0007. The runner starts at 96001. Its first four small cells were also used to check launch and reporting, so exclude 96001 in a fresh-seed sensitivity analysis. These checks do not establish efficacy.

## Follow-up

[PT006 and PT007](PARTIAL_SHARING.md) test continuous shrinkage and a two-fold decision rule on fresh seeds. The original runner is unchanged.
