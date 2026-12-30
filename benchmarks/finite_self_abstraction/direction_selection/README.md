# Finite SAN direction selection

Read SAN_direction_selection.md for the derivation, counterexamples, results, hyperparameters and implementation recommendations. There are no repository changes. No source checkout, model weights or external datasets are included.

## Replay

From this directory run the following with Python 3.12 and NumPy. The local clone must already contain both pinned commits from the h-asa-recursive-director branch of https://github.com/jutaipal/self-abstracting-networks .

    nohup bash reproduce.sh /absolute/path/to/self-abstracting-networks > verify.log 2>&1 &

The wrapper reads the five pinned Python files via git show into a sandbox_source directory beside the scripts. It verifies their Git object IDs, writes new CSVs to reproduced/ and compares those with results/. It does not change your clone. Inspect the scripts and referenced code before execution. Python 3.12.16, NumPy 2.3.5, single BLAS thread were used. On a different platform compare numerically if low-order digits differ. The Python checks were run twice against independently hash-verified module copies. The shell extraction helper was syntax checked.

## Contents

- replay.py checks the original and newer SAN projection, radial invariance, two-repeat geometry, screen ablation and two-measurement goal utility. matrix.py independently checks the fixed-projector derivation.
- results/null.csv has 40 seeds per width (93001–93040), old and new squared correlations on fitting or fresh observations, later held-out-fold estimates and actions.
- results/matrix.csv has 500 seeds per rank and noise regime (145001–145500). The reported signal energies are squared lengths in the true direction. max_corrected is the maximum after selecting an axis.
- results/orientation.csv has 500 seeds (111001–111500), two independent repeat estimates per seed, two noise regimes.
- results/screen.csv has 200 seeds (121001–121200) for signal and shuffled cases. gate, gate_fill and rank are inclusion indicators for the originally planted column. A shuffled inclusion is not evidence of a discovery.
- results/vision.csv has 400 paired seeds (133001–133400), two pilot sizes and three worlds. Pair indices are zero based. oracle knows the hidden target and is solely an upper bound. See results/vision_summary.csv for paired comparisons. below_01 counts trials with variance reduction below 0.1. It is a descriptive threshold.
- rerun.log records the console output of the repeated run. SHA256SUMS covers all packaged files except itself.

Reproduce the extra bootstrap quoted for the weak-signal screen with Python from this directory.

    import numpy as np
    g = np.genfromtxt('results/screen.csv', delimiter=',', names=True)
    d = (g['rank'] - g['gate_fill'])[g['null'] == 0]
    print(np.quantile(np.random.default_rng(9967).choice(d,(5000,len(d))).mean(1), [.025,.975]))
