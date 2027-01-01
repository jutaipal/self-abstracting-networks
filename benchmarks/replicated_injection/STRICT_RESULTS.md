# Can a stricter check preserve recovery?

On the exact five historical seeds from [v0.6](https://github.com/jutaipal/self-abstracting-networks/tree/11f6662e/benchmarks/rsgl_v06) at eight tasks, the original selected both features on 0/5 and admitted no pure-null edits. The refit recovered 5/5 at .05 but also activated on 1/5 R5 panels. At .001 it recovered 4/5 and activated on 0/5 R5. These retrospective numbers are too small for reliable calibration.

The new 128 alternative panels and **separate** null banks give a better estimate.

| Method | Family budget | Exact support | Signed ≥¼ | Test R² | Permuted activations | R5 activations |
|---|---:|---:|---:|---:|---:|---:|
| Native parent | internal MDL | 2/128 | — | −.00159 | 0/1024 | 0/1024 |
| Ranked | .001 | 102/128 | 41.6% | .00426 | 1/1024 | 0/1024 |
| Refit | .001 | 102/128 | 71.0% | .00874 | 1/1024 | 0/1024 |
| Signed | .001 | 99/128 | 83.7% | .01133 | 1/1024 | 0/1024 |
| Ranked | .05 | 121/128 | 77.1% | .00942 | 54/1024 | 49/1024 |
| Refit | .05 | 121/128 | 92.1% | .01276 | 54/1024 | 49/1024 |
| Signed | .05 | 121/128 | 93.9% | .01305 | 51/1024 | 46/1024 |

At .05, refitting increased R² over the original ranked rule by .00334 (paired bootstrap 95% interval .00301 to .00366). It **lost** to a simple signed projection by .00029 (interval −.00055 to −.00008). The latter is the preferred prediction comparator on this nearly orthogonal panel. All three use the same rank priorities here. The joint bound answers a separate question about overlap and amplitude selection. Lowering alpha depresses the certified amplitudes even conditional on acceptance.

Exact 95% intervals for 0 and 1 activation in 1,024 panels are 0–0.36% and 0.0025–0.54%. No conclusion of zero risk or exact calibration at .001 follows. Within the fresh signal panels, no wrong IDs appeared at .001, while both refit and signed admitted an extra or incorrect ID in 3/128 panels at .05.

Use [STRICT_PROTOCOL.md](STRICT_PROTOCOL.md) for predeclared endpoints. From this directory with repository root on PYTHONPATH and single-thread BLAS, run `nohup python tight.py results/tight.tsv >tight.log 2>&1`, then compress with `gzip -9cn results/tight.tsv > results/tight.tsv.gz` and run `nohup python tight_report.py >tight_summary.log 2>&1`. The full single-worker run took 483 seconds including the two 1,024-panel null banks, 128 fresh alternatives and ten retrospective panels. Raw numerical results and timing of the first study are separate.
