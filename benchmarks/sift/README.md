# SIFT • Scientific Inference and Transfer

**An opt-in, bounded Linux pilot.** The loop finds numeric time series, fits equations with and without literature hints, saves the exact unexplained sequence and ranks follow-up questions. The output is a corpus of predictive tests. It does not establish causal laws, absolute incompressibility or novelty.

## Run locally

From a fresh working directory on Linux with Git, Python 3.10+, NumPy and `taskset` installed, use a sparse checkout to avoid downloading unrelated experiments.

```bash
git clone --depth 1 --filter=blob:none --single-branch -b sift-science-loop --no-checkout https://github.com/jutaipal/self-abstracting-networks.git sift-san &&
cd sift-san &&
git sparse-checkout set --no-cone '/san/' '/benchmarks/sift/' &&
git checkout &&
bash benchmarks/sift/start.sh
```

The launcher detaches under `nohup` and prints the log, report and ZIP locations. Each new run defaults to its own directory under `~/sift-runs`. Read `status.json` and `log` first if a report does not appear. The normal search tests 15 horizons per series and ends when finished or after eight hours. It may finish much earlier. `bash benchmarks/sift/start.sh --small --cpu-only --per-arm 2` uses horizons 1, 6 and 12. No OpenAI keys, LLM inference or paid services are used.

For a chosen output directory, set `SIFT_RUN="$HOME/sift-runs/my-run"` before the command. Use `touch "$HOME/sift-runs/my-run/STOP"` to stop that run. To continue, move STOP aside and launch with the same SIFT_RUN and unchanged code. The configuration and checkpoints are reused. A new directory starts a new investigation. Reboot, termination of the supervisor itself and deletion of the temporary cache require manual intervention.

### Resource limits

* One native math thread per fit. A pair of queues gets at most eight logical CPUs each, sharing at most half the CPUs in the process affinity mask. Fewer than four allowed CPUs stops the launcher. On a 32-thread host this allows 8 + 8. Equal limits do not imply identical actual utilisation.
* Each training process has a 1.5 GiB virtual address limit, a 90 second soft CPU limit and a 180 second wall timeout. The initial width also accounts for free RAM. The supervisor checks available memory, free space on both filesystems and directory usage approximately every two seconds. It stops the worker process group below 20% available RAM or 1.5 GiB, whichever threshold is higher, or below 1 GiB of free disk space. It retries after pressure clears. It stops at 256 MiB of measured files per arm or 768 MiB overall. These are polling thresholds. They can overshoot. They do not guarantee hardware stability.
* Three restarts after worker failure, with backoff. Atomic per-fit outputs are reused. The guard cannot recover from every OS, power or hardware failure. In a managed cluster, use the scheduler's memory and time controls too.
* The CPU trains both arms. On a CUDA workstation with PyTorch already installed, only the final sign-flip calculations may use GPU 0. One shared queue limits the PyTorch allocator to 20% of VRAM, requires at least half of device memory free and sleeps at least as long as each active burst. This aims at a 50% duty cycle. Instantaneous utilisation and board power can exceed 50%. Use `--cpu-only` for zero GPU work. No extra packages get installed. The CUDA path was not exercised here.
* `config.json` gives the private temporary directory. Set `TMPDIR` to a local scratch filesystem before launch if /tmp is small or RAM-backed. Keep the cache to retain the exact residues. A system cleanup can remove it. The summary and `review.zip` persist outside it. No automatic upload.

## What the loop does

1. [Ingest](inputs.py) six small time series pinned by commit and Git blob, plus at most five additional series from a [versioned Rdatasets index](https://github.com/vincentarelbundock/Rdatasets/tree/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae). A fixed topic filter, numeric schema, monotonic regular clock for added series, length, precision, missingness and duplicate checks govern admission. See [source pins](sources.json), `evidence.json` and the catalogue audit for URLs and exclusions. Exact duplicate detection cannot detect every near-duplicate or shared cause. Source terms govern reuse. This is a bounded search over aggregate observations. It cannot ingest arbitrary papers or raw instruments.
2. [Build](cycle.py) separate plans from the same first 80% of each sequence. The first 72% of that prefix supplies training rows. A gap of one forecast horizon separates training targets from the next validation segment. The last 20% remains outside selection. Past observations can supply predictors during rolling evaluation. Missing historical readings are carried forward causally and masked at the target and origin. The scale and validity checks use file metadata, including recorded precision. Calling this a prospective real-time trial would be inappropriate.
3. The data-only arm sees numeric lags. The other arm also receives at most three proposed lags extracted by deterministic title patterns from a [Crossref](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) metadata query per series, filtered through the end of 2018 for live runs. No external title can execute code. Seasonal, memory and interaction vocabulary maps to hand-specified lag proposals. Empty or failed searches are logged. A hint may duplicate a data-derived slot. The cutoff does not prevent historical publications having seen the series. The experiment is retrospective.
4. [Train](learn.py) on the change from forecast origin to target. Each lag denotes the historical value at origin minus lag, less the origin value. Rank lag columns by discovery residual projections. Common lags supported in at least two other series compete for up to three slots in a 12-slot shortlist. Cross-domain memory is shared discovery evidence, with destination omitted from its own vote. It stores indices in sampling steps. It does not imply equal units, exchangeable series or a common mechanism.
5. During two training rounds, the existing [SemanticComposer](../../san/visionary/semantic_composer.py) calls the [H-ASA residual injector](../../san/hasa/certified_injector.py). Selected gates and products nominate operands for refitting bilinear terms. Only revisions that improve validation can enter the final selection. Keep earlier alternatives, unsuccessful proposals and coefficients in `off/` and `on/`. This is SC plus H-ASA in training. It does not call the urH-ASA translator. Statistical guarantees for the internal injector do not automatically cover this loop.
6. [Seal](cycle.py) both arms before [future evaluation](evaluate.py). Compare persistence, ridge autoregression and a seasonal repeat when available. The last baseline may use the sampling calendar unavailable to the blind fitting stage. Also record linear-only, no-memory linear and rotated-target controls. The rotated control shifts labels inside discovery and validation separately. Its test target is unchanged. The paired sign-flip screen assumes block symmetry. Dependence and overlapping horizons make it exploratory, even with the reported multiple-test adjustment.
7. Store the exact residual sequence, mask and decoder in the temporary directory. `evaluate.unroll` reconstructs every numeric series at its recorded decimal precision. Each run checks equality before release. For compression comparisons, charge compressed model bytes plus fixed-width compressed future prediction errors against the cheapest baseline. Persistence and seasonal repeat have zero parameter charge. This is conditional on shared decoder and prior history, excluding the storage cost of the research archive, publications and search code. The original CSV is retained separately. Never discard a residual because it looks like noise.
8. Only after scoring, run at most 16 additional title searches using public topic labels and method families. [The ranker](papers.py) orders the queue by the evidence screen, adjusted result, prior-art status and net savings. It exposes possible precedents, EKI overlap and coverage failures. No title match establishes equivalence. Missing search results cannot establish originality. [The packet](packet.py) also suggests a fresh residual-lag check. This uses test data for exploration, so it must be evaluated on new data. No such proposal returns to the current fit.

The operational principles come from [solving-biology](https://github.com/jutaipal/solving-biology/blob/391b721188424bf29bc41fcfb10e957c5426133f/theory/hierarchy/JointDesign.md) and [composable-science](https://github.com/jutaipal/composable-science). Observations are separated from model choices and review priorities. Retain negative results and retrace each claim to content hashes. The scheduler uses fixed paired budgets. It does not claim to optimise welfare or implement a signed transparency log.

## Local evidence and falsification

[Plan](PLAN.md) · [Pilot report](pilot/NOTES.md) · [Full pilot review packet](pilot/review.zip) · [Control checks](tests/check.py)

```bash
nohup python3 benchmarks/sift/tests/check.py > sift-check.log 2>&1
```

The packet includes predictions as reproducible equations, numerical checks, score tables, seeds, revision traces and bibliographic metadata. To review your own run, pass its review.zip to the check script. A new investigator can change the solver without changing the sources or comparison protocol. Treat transfer as useful only if it improves prediction and pays for itself on separate, unseen sources. A clean primary test of that stronger claim is still open.
