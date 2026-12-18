# Computational primitive transfer benchmark (CPT001)

18 Dec 2026. A **standalone synthetic numerical task** to test whether discovery of a reusable representation can improve a distinct, sparsely sampled prediction problem, including rare or unobserved combinations. This does not replace the original matrix interaction benchmark and supplies no latent memberships to nonoracle fitting. See PROTOCOL.md, OBJECTIVES.md, and RESULTS.md.

## Run tonight

Python 3, NumPy, SciPy, scikit-learn; PyTorch for optional neural controls, tqdm optional.

```sh
python -m pip install numpy scipy scikit-learn tqdm
python test_benchmark.py
# Use your existing working PyTorch environment. Quick device/framework smoke:
python night.py --device auto --hours .05 --max-blocks 1 --first 68201 --sizes 350 --noises 1.5 --conditions shared --neural-seconds 5 --epochs 5 --out gpu_smoke
# Full four-hour budget on Linux GPU:
python night.py --device cuda --hours 4 --out night_results
# Or Apple Silicon:
caffeinate -i python night.py --device mps --hours 4 --out night_results
```

The CPU-only path works with `--no-neural`. Do not use the same output directory for different configurations; change --out for a new setup. To continue an interrupted run, use the identical command (hours and max-blocks can change). Completed paired rows are skipped; an interrupted neural job is rerun from seed, not falsely treated as a continued checkpoint. Results are written atomically after each completed model; best available validation checkpoint is reported on interruption. A CPU block or neural minibatch can extend slightly past the budget. Time progress is shown via tqdm, or a text fallback. Default schedule rotates among shared, mixed and unrelated source/target structure, 350 or 900 target observations, noise SD 1.5 or 2.5, 64 input columns, 3000 source rows, fresh seeds 68301 onward, 25 seconds and 350 target epochs max per neural job. Schedule is paired within block; only compare methods on completed common blocks. Not every planned block will finish in four hours.

CPU controls: strong raw and standardized ridge/elastic net, linear, continuous supervised factor transfer, learned hard/overlap pooling, private-residual and rewrite ablations, validation-adaptive fallback, conservative adaptive selector (night-only, see RESULTS.md), oracle structure (where applicable). Neural: target MLP, source-pretrained MLP, CNN (arbitrary column order; not natural locality), attention with position identity, and frozen structured prediction + neural residual (zero initial residual). Neural training uses validation selection, not test truth; the source-pretrained control includes its source phase in compute. No neural training was executed in the current CPU pilot environment (PyTorch absent); run the short GPU smoke first.

`runs.tsv`, `means.tsv`, `manifest.json`, and per-job neural `histories/*.tsv` are produced. If a numeric failure or OOM occurs it is recorded explicitly in errors.log. To send the results:

```sh
find night_results -type f \( -name '*.tsv' -o -name '*.json' -o -name '*.log' \) -print | zip primitive_transfer_report.zip -@
```

For a small CPU replicate of the pilot:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py --first 68101 --seeds 6 --replicas 2 --out pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py --first 68107 --seeds 4 --replicas 2 --out fresh
```

The final pilot measures source-derived primitive match, rotation-invariant subspace alignment, target IID excess MSE, all-pair zero-background intervention responses, strictly unseen target pairs, weak main effects, true/null pair magnitudes, private effects, separate coefficient/link counts, wall time and approximate dominant fit operations. Binary graph links and continuous parameters are reported separately; the summed proxy is **not** description length in bits. See protocol for limitations.
