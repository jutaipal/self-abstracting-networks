# Alternating training, feedback and a matrix projection

Read **feedback_results.html** locally for the findings, plots, methods and limitations. The Markdown source is REPORT.md. HIERARCHY.md finishes the earlier derivation and links to the pinned repository data. test_hierarchy.patch contains two additions to the earlier test file, provided separately from the existing repository. It is optional. No Git operation is required to run this package.

## Reproduce with Python 3.12

Unpack in a new folder. The reference run used CPU NumPy and one BLAS thread per worker. No GPU, API key or PyTorch is needed for the five new experiments. The public repository supplies the original numerical methods. fetch_base.py retrieves just the required modules from revision f65bb62c78d3ceab926d1919f3da4ef31269e1b2 and verifies their SHA-256 digests. With an existing checkout, replace the fetch command with `python fetch_base.py --source /path/to/ideas/competition`. Use a clean copy of the archive when recomputing, since each experiment replaces its own result file. The results, data summaries and chart can be inspected offline.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python fetch_base.py
python -m unittest -v test_replay
python verify_runs.py
```

The last command reruns one seed of every task in all five experiments and compares prediction metrics with the supplied outputs. Different BLAS libraries may change model selection at ties. To regenerate every experiment, run the commands below. Set the worker count to suit the machine. The last command is optional and uses Pandoc 3.

```bash
python experiment.py --workers 7
python project.py --workers 7
python check.py --workers 7
python gradient.py --workers 7
python residual.py --workers 7
python analyse.py
python figure.py
python -m unittest -v test_replay
pandoc REPORT.md -s --mathml --embed-resources --css=report.css -o feedback_results.html
```

## Trial map

| File | Seeds, inclusive | Rows | Question |
|---|---|---:|---|
| trials.tsv | 12001–12024 | 2952 | Does an output edit learn more from altered states, original labels or a Hasse teacher? |
| projection.tsv | 12101–12124 | 2232 | When should we project the first layer? Can we retain a rule and learn its residual? |
| check.tsv | 12201–12224 | 2400 | Do equal-energy controls, shared-target axes and handwritten digits support the original results? |
| gradient.tsv | 12401–12424 | 2736 | What happens under equal gradient budgets with no extra readout edit? Does a variance screen help? |
| residual.tsv | 12501–12524 | 1152 | Is a network necessary? Does limited feedback help the residual alone? |

Seeds 12301–12324 were used only for inspecting the input screen prior to the fourth experiment. Each reported file contains one row per seed, task and arm. The main task is held-out regression on nested, mixed and smooth signals. Classification uses 128 training rows sampled without replacement from the first 1,297 rows of scikit-learn load_digits. The final 500 rows are always held out. These test images recur across seeds. The connectome_check.tsv excerpt is from the [existing analysis](https://github.com/jutaipal/self-abstracting-networks/blob/045dcec7abf4db6c11b0c5fe39703318d1290054/connectome/run/comparison.tsv). The motif count measurements were not rerun.

**Summary tables.** means.tsv has the mean and standard error across independent seed draws for each metric. paired.tsv reports improvements of candidate relative to reference with 95% percentile intervals from 10,000 paired seed resamples. Positive gains favour the candidate. For MSE the gain is reference minus candidate, for accuracy the sign reverses. Pooled means use equal weights for the three synthetic tasks. No familywise error correction was applied. Ties within 1e-12 are excluded from wins and losses.

**Columns.** mse, rare and ordinary use all cases, the six rare test states, and their complement respectively. accuracy is a proportion. validation uses noisy labels. For the optional blend, matrix_weight is the convex weight on the fixed circuit. With residual models it equals one minus the residual multiplier. The blend and blend_rare columns are separate results using additional validation data. A direct circuit has zero mixing weight by convention since the two sides are identical. rank is the trace of the orthogonal projector rounded to an integer. retained is the centred ratio before the screen, with zero for an unusable denominator. bifan and rewired in trials.tsv are motif counts. seconds measures partial elapsed work with concurrent workers and shared setup excluded. Use it only for diagnostics.

**Arm keys.** In the first panel labels and matrix give the readout target, followed by gain, noise, direction, timing and solver. direct is the frozen Hasse circuit. In the projection panel first, last, bookends, after and all mean before, after, at both ends, after each block, or before and after each block respectively. Long uses 16 blocks. All residual neural arms reset the last layer to zero. The reset control uses raw labels. The centred quadratic kernel is the square of one plus the inner product divided by mean squared training norm, with a penalty of 0.1 times its mean centred diagonal. Full means original labels, matrix means circuit targets for the readout only. In the check panel the schedule variants use the initial and repeated projection except for translations. In the gradient panel g applies the screen, raw bypasses projection and after forces projection. In the residual panel gains affect the projected residual network, with projections initially and after blocks. The noise reference is the original pretrained first-layer drive RMS in the first and fourth panels, the initially projected RMS for projected follow-ups in the other panels, and the raw RMS for translation runs. Noise draws are paired within a comparison.
