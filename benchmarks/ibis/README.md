# IBIS PWM benchmark pilot (2026-12-18)

User prompt: "OK, go on. Then figure out the DREAM" following the request to benchmark motifscan against IBIS without changing the algorithm first.

## Reproduce

- motifscan source commit `1ded5c05cb67aeb6e8d52a2a4b469fe06807fc3b` (all 30 fetched source/package files verified by Git blob SHA).
- Install motifscan (`CC=gcc python -m pip install .` on Linux), numpy and scikit-learn.
- Get **LEADERBOARD_DATA.TAR** (MD5 `e69fe0822b07b6c46e6fab6c89207c6c`) from https://zenodo.org/records/15056803 ; extract `LEADEBOARD_DATA/IBIS.train_data.Leaderboard.v2.zip` and unzip `HTS/*`. The archive HTS files have already-trimmed 40 nt inserts; verify rather than removing the flanks named in the filenames.
- From this directory: `python ibis_smoke.py` (synthetic sanity check); then `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ibis_cycle_pilot.py /path/to/HTS --out ibis_cycle --top-n 40 --fast`.
- Output: up to four matrices per TF, combined `submission.txt`, `results.json`, and timing/model metadata. PFM format is A,C,G,T by positions, five decimal digits, width 5–30. No raw third-party reads or test data are redistributed here.
- `ibis_pwm.py --tf TF --signal enriched.seq --background baseline.seq --out TF.txt` accepts FASTA/FASTQ/one sequence per line, including gzip. For non-IBIS raw reads, adapter trimming must precede this script.

## Local real-data pilot (not the official IBIS evaluation)

Training: 50k C3 vs 50k C1 reads; evaluation: 20k C4 vs 20k C1 reads per factor. Exact sequences and reverse complements are hash-partitioned once across all cycles, with no groups shared between train and test. R0 for all except NACC2 R1 (has C4). C1 is already selected and is NOT unselected input. This is an enrichment discrimination proxy, not an official test against input/alien backgrounds. Motifscan discovery is unchanged; fast mode, 40 candidates, PWM track only; known-motif matching is disabled to avoid external-data selection. Runtimes total 122 s CPU wall time. Best-of-4 values are retrospective, not a model-selection-free result.

| TF | First PFM AUROC | Best of <=4 AUROC |
|---|---:|---:|
| LEF1 | 0.5375 | 0.6179 |
| NACC2 | 0.9786 | 0.9921 |
| NFKB1 | 0.9807 | 0.9807 |
| RORB | 0.6766 | 0.6766 |
| TIGD3 | 0.9481 | 0.9679 |
| Mean | 0.8243 | 0.8470 |

All five TF matrices passed the actual official `validate_pwm.py` with the official `example_PWM_benchmark.json` (expected warnings for the remaining five TFs). The scoring archive download timed out; no official score, rank, or leaderboard submission is claimed.

## Official evaluation next

Download `ibis_benchmarking_suite.tgz` at https://zenodo.org/records/14176443 (4.4 GB; MD5 `9af7e3b8a18c5c631a1edbe7bc99642c`), keep test labels isolated until models frozen, unpack and follow official https://github.com/autosome-ru/ibis-challenge setup (`conda env create -f environment.yml`, `conda activate bibis`, `pip install -e .`, `bash cli/format_bench.sh /absolute/path/to/suite cli/pwm_scoring`). Run `python cli/run_bench.py --benchmark BENCHMARK_CONFIGS/HTS/Leaderboard/benchmark.json --sub /absolute/path/to/submission.txt --sub_type pwm --scores_path scores.tsv`. This evaluates both best-hit and sum-occupancy via the official PWMEval scorer. Use published comparator scores from `LEADERBOARD_SCORES.TAR`. Do not tune on the official test labels. The other five leaderboard TFs have ChIP/Genomic-SELEX training rather than ordinary HTS; obtaining their genome-based training sequences requires hg38 and peak preprocessing.
