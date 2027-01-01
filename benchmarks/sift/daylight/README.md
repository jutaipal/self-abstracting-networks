# SIFT daytime check, 1 January 2027

The full local pass completed in 235.6 seconds with a four-hour ceiling and no worker failures. The ceiling is an upper bound. This pass does not establish four hours of continuous stability. No live model request, GPU workload or operation on a remote workstation took place.

[Raw packet](review.zip) · [Verification](verification.json) · [Resource samples](resources.json) · [Read-only checks](../tests/check_day.py) · [Launcher and limits](../README.md)

## Fair comparison

One pinned set of 11 series was used for 15 horizons and two EKI conditions. The record for each series includes its source and development SHA-256 values in the verification file. Each task uses the first seven hex digits of the SHA-256 digest of its series ID, a hyphen and its zero-padded three-digit horizon. The two queues share all 165 seeds. There were no collisions. The seed determines random choices. Sharing the data, prefix, forecast dates and missing-value mask ensures comparable examples. All three graph methods see the same local input columns within each condition. Ordinary and loop use paired initialisations. Red Plenty mixes the fitted loop with a separately calibrated model.

The read-only audit verified 330 saved models against their seals, checked the shared training and calibration windows, and decoded all 330 SIFT residues to the exact recorded measurements. Rebuilding the plans with every title withheld preserved 165/165 blind plans and 15/165 plans with hints enabled. All 66 model files on the three overlapping horizons matched the smaller pilot byte for byte. The expanded test has a larger adjustment family. The comparisons across horizons remain dependent.

## Results

| Quantity | EKI off | EKI on |
|---|---:|---:|
| SIFT equations with lower RMSE than strongest conventional reference | 93/165 | 102/165 |
| Equations passing the joint predictive and coding screen | 0 | 0 |
| Ordinary graph median gain | −0.52% | −0.95% |
| Graph with SC, H-ASA and urH-ASA median gain | −0.52% | −0.95% |
| Loop with Red Plenty median gain | +1.89% | +2.03% |
| Graph edits installed, by task | 1 | 3 |
| Red Plenty wins against the loop | 135/165 | 132/165 |
| Rotated control wins against conventional reference | 0/165 | 1/165 |
| Fit CPU seconds | 261.59 | 338.56 |
| Peak worker RSS in MiB | 79.8 | 79.8 |

The equation comparison gave 57 wins each and 51 ties. The reported graph gains are median percentages against the best conventional RMSE, aggregated within each series first. None of the three main graphs achieved a shorter code than the cheapest conventional method. Blind Red Plenty's paired median gain over the loop was 2.97%, falling to 0.25% against recalibrated persistence and 0.00% against matched randomised lag labels. This weakens a transfer-specific interpretation. On gold prices at horizon 48, its blind RMSE was 3.02 times the conventional reference. The corresponding ratio with hints was 3.20. In each lane seven forecasts were over 50% worse than the reference. The rotated win occurred on the market series at horizon 48 with EKI on. No result justifies automatic adoption or a novelty claim.

## Operational checks

* Code under test was `c2c31021f70506b20f67fd9158833d95e92e53b3`. The [offline panel](../pilot/NOTES.md) and prior and review title snapshots were reused. Eight of 16 review queries lacked an offline result. The panel was previously examined. This is a systems test, with incomplete literature coverage.
* Two CPUs per lane, single-thread native maths, CPU-only evaluation. Across the sampled statuses, the minimum available RAM was 8,091 MiB, with at least 4,916 MiB of filesystem space free. The largest sampled output and cache totals were 10 and 3 MiB respectively, rounded down. These are polling observations, not hard bounds on resource usage.
* Six offline adviser tests passed. On a copy of the final report with networking blocked, a simulated transport received two requests containing 29 dataset candidates and 10 diagnostic entries. Repeating the stage made no new request. The original scientific packet was unchanged and every entry in the combined packet was checked for the dummy key. No API key was supplied to the research run.
* A separate simulated deadline revealed [BUG-SIFT-20270101-02](../../../BUGS.md) in the code under test. At four hours the worker was stopped but the supervisor counted the planned stop as a failure and attempted cleanup twice. The real run completed before that path.
* Packet SHA-256 `af63a098c02a424e02568802206edf269b77aa84b6fd6bcf701f016e0432f128`. The raw CSV and reversible residues stayed in temporary storage. The packet includes seeds, model traces, control outcomes, source hashes, diagnostics and cached title metadata.

## Workstation trial

From a current `sift-science-loop` checkout, use a fresh output directory. The adviser is optional. If enabled, enter the key only at the local hidden prompt. Omit `--openai` for no API spending. The real workstation trial queries Crossref and therefore may differ from this offline comparison.

```bash
export SIFT_RUN="$HOME/sift-runs/day-$(date -u +%Y%m%dT%H%M%SZ)"
bash benchmarks/sift/start.sh --hours 4 --three-way --per-arm 2 --cpu-only --openai
```

Wait for the printed log to show the completed report and, if requested, the advisory statuses. Run the following in the same shell while the cache still exists.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup python3 benchmarks/sift/tests/check_day.py "$SIFT_RUN" > "$SIFT_RUN/audit.log" 2>&1 && cat "$SIFT_RUN/audit.log"
```

The audit uses no network. To recreate this exact retrospective pass, use the input and metadata replay procedure in the [small pilot](../field_pilot/README.md), omitting `--small` and setting `--hours 4`. Do not use the live API for the retrospective replay.
