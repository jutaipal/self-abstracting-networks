# SIFT • Scientific Inference and Transfer

**An opt-in, bounded Linux pilot.** The loop finds numeric time series, fits equations with and without literature hints, saves the exact unexplained sequence and ranks follow-up questions. The output is a corpus of predictive tests. It does not establish causal laws, absolute incompressibility or novelty.

## Start with instrument measurements and GPU evaluation

For an existing `sift-science-loop` checkout use this Linux command. [First checkout instructions](#run-locally) are below.

```bash
cd ~/sift-san &&
git pull --ff-only &&
SIFT_RUN="$HOME/sift-runs/instruments-$(date -u +%Y%m%dT%H%M%SZ)" bash benchmarks/sift/start.sh --instruments --gpu --hours 4 --per-arm 2 --openai
```

The hidden prompt accepts a locally created [OpenAI API key](https://platform.openai.com/api-keys). Press Enter to skip, or omit `--openai` entirely. A missing key, noninteractive input without a key, or 30 seconds without an answer disables the optional adviser and leaves collection and scoring active. An unsuccessful API response is recorded. An unavailable dataset is logged and the queue advances. The launcher requires an installed checkout and Python dependencies. If every source is exhausted, a report explains the lack of results.

`--instruments` implies a full survey. It first inspects weak features in NMR, time-of-flight mass spectra, collision records and photometry. Suitable acquisition-time sequences also enter the paired three-way competition. External M4 scoring is done after the paired fits have been archived. See [the benchmark report](instrument_pilot/README.md), [source manifest](instruments.json) and [numerical packet](instrument_pilot/instrument_pilot.zip).

`--gpu` explicitly requests paced CUDA sign-flip evaluation through PyTorch. The instrumental transforms and training use CPUs. If CUDA is missing, busy or fails during evaluation, the CPU handles sign flips and the log records the fallback. Check `evaluation_backends` in `progress.json` or `summary.json`. The optional adviser is billed separately and uses the shared rolling limit described below. The original packet is always `review.zip`. An attempted adviser stage can additionally produce `morning.zip`. Check `advice-status.json` and the two stage statuses before relying on it.

### Add a key after missing the prompt

If the survey is still running in the original checkout, keep that checkout unchanged. Fetching just the helper lets a run started before the fix retain its original code hashes. From the same Ubuntu account and an interactive terminal, use

```bash
cd ~/sift-san &&
git fetch --no-tags origin sift-science-loop &&
git show FETCH_HEAD:benchmarks/sift/tools/resume_key.py | nohup python3 - 2>&1 | cat
```

Select one run explicitly if needed by replacing `python3 -` with `python3 - "$HOME/sift-runs/RUN_DIRECTORY"`. Automatic selection requires exactly one active run. The helper only handles online instrument surveys that skipped the key and have more than 90 seconds remaining. It checks the code and scratch directory before touching STOP. The hidden input has no timer. An empty answer cancels the restart. Leave the terminal open until the supervisor acquires the lock.

The helper requests a graceful stop after initial acquisition, waits for the lock, archives STOP and the previous M4 summary under `pause-*/`, then relaunches with the same run directory and settings. Completed panels and their seeds remain intact. An unfinished unit may be repeated. The original deadline stands. The existing missing-key status file can remain until review starts. The new supervisor confirms startup only. Check the final stage statuses for actual API completion.

A Linux terminal test on the original launcher and watcher used a simulated survey and dummy key with a 32-second wait. The first process kept running during the wait. The restarted process received the key, the saved configuration was identical and the key was absent from the terminal transcript and run files. No paid call was made. The full offline test suite passed 25 tests, including ambiguous runs, blank cancellation, changed code, lock handoff and benchmark recovery.

**Restart validation (BUG-SIFT-20270101-03).** A stop can end benchmark scoring before the first eligible forecast. Earlier code reused that partial summary on restart. The scorer now checks the archives again and rebuilds the report from all completed panels at close. On the saved instrument pilot, stopping and resuming restored all 12 forecasts across H1 and W1 and reproduced the original M4 report byte for byte. The synthetic test also appends a new panel and rejects an altered ZIP.

## Four-hour cross-domain run

For an existing `sift-science-loop` checkout, run the following on Linux. For a fresh checkout, see the setup below and replace its last command with this launcher.

```bash
cd ~/sift-san &&
git pull --ff-only &&
SIFT_RUN="$HOME/sift-runs/survey-$(date -u +%Y%m%dT%H%M%SZ)" bash benchmarks/sift/start.sh --survey --hours 4 --cpu-only --per-arm 2
```

This runs up to four CPU training workers, no GPU and no paid API. The optional `--openai` flag enables two bounded requests after the whole survey. The combined local reservation stays at $1 per rolling day. There is no model call per panel. The after-run scout sees metadata for candidates still in the queue. Today's intake cannot depend on those suggestions.

[Long candidate list](survey_pilot/queue.csv) · [Survey details and results](survey_pilot/README.md) · [Network checks](tests/test_survey.py)

* `--survey` activates the three-way experiment and both EKI conditions, then advances through fresh panels of up to eight series. The 5,052 candidate series include many members of the same archive. Up to 1,500 NOAA stations can join the queue from the live inventory. The initial catalogue is finite. The cursor never rewinds to fill time. Rejected sources are logged. There is no promise that every entry will pass or that every host will respond.
* The four hours cover collection, training and review. Stop early on a depleted inventory, repeated panel failures, insufficient space or STOP. Allow 10 seconds to close the survey, or 85 seconds with the optional adviser. Polling, process cleanup and operating-system delays can add seconds. On fast hosts, `status.json` gives the next panel start time during deliberate pauses based on measured storage use, the remaining entries and the deadline. Test with `--small --panels 2` for two panels and three horizons. Normal surveys use 15 horizons.
* Read `log`, `status.json` and `progress.json` in the directory printed at launch. For a running panel, read `inflight/NNNNN/status.json`. To stop gracefully, use the printed STOP command. A partial panel remains in `inflight/` for resumption with the same code and directory. Completed panels are preserved individually under `panels/`. Each ZIP contains all fits, plans, literature metadata, score rows and report. Working copies are removed only after verifying the archive. No partial panel can enter the ranked list.
* Read `REPORT.md` and `ranked.json` first. Share `review.zip` or, with optional model review, `morning.zip` for a quick assessment. For full reproduction supply the individual panel ZIPs as well. Use a new directory for a new run. Keep the temporary cache for exact residual reconstruction. New downloads are restricted to known endpoints. Source terms apply.
* A four-hour budget does not imply four hours of data are scientifically independent. Source labels, seasonal clocks, historical publication exposure and common physical mechanisms may correlate the series. An EKI-on run with no useful titles is an uninformative comparison. Inspect the nonempty hint counts. A model screening a lead cannot establish originality.

## Run locally

From a fresh working directory on Linux with Git, Python 3.10+, NumPy and `taskset` installed, use a sparse checkout to avoid downloading unrelated experiments.

```bash
git clone --depth 1 --filter=blob:none --single-branch -b sift-science-loop --no-checkout https://github.com/jutaipal/self-abstracting-networks.git sift-san &&
cd sift-san &&
git sparse-checkout set --no-cone '/san/' '/benchmarks/sift/' &&
git checkout &&
bash benchmarks/sift/start.sh
```

The launcher detaches under `nohup` and prints the log, report and ZIP locations. Each new run defaults to its own directory under `~/sift-runs`. Read `status.json` and `log` first if a report does not appear. The normal search tests 15 horizons per series and ends when finished or after eight hours. It may finish much earlier. `bash benchmarks/sift/start.sh --small --cpu-only --per-arm 2` uses horizons 1, 6 and 12. The default uses no OpenAI API calls.

For a chosen output directory, set `SIFT_RUN="$HOME/sift-runs/my-run"` before the command. Use `touch "$HOME/sift-runs/my-run/STOP"` to stop that run. To continue, move STOP aside and launch with the same SIFT_RUN and unchanged code. The configuration and checkpoints are reused. A new directory starts a new investigation. Reboot, termination of the supervisor itself and deletion of the temporary cache require manual intervention.

### Three methods, two knowledge conditions

To run the expanded comparison, replace the last line of the checkout example with the command below. For an existing checkout on `sift-science-loop`, update with `git pull --ff-only` first. Start in a fresh run directory when switching settings.

```bash
bash benchmarks/sift/start.sh --three-way --openai
```

Omit `--openai` for the identical scientific comparison without any paid calls. Use `--small` for three horizons and `--cpu-only` to disable the optional GPU step. The scientific loop can complete well before morning. This is one bounded pass. It does not keep polling the API.

* **Ordinary** trains a small fixed graph from identical starting weights for 48 gradient steps.
* **Loop** uses the same graph and steps. At steps 12 and 30, SC with the H-ASA injector proposes operands from residuals. The urH-ASA writer [translates](field.py) a four-cell sign table to a signed product. An accepted edit replaces a slot before training continues. The writer can abstain.
* **Red** calibrates a Red Plenty blend of that graph with a predictor based on lag positions supported by other source series. Coefficients are fit locally. This adds computation. Compare with double-length training, a direct product without translation, the prior alone, fixed mixing, shrinkage to persistence, shuffled lag labels and rotated targets.

The same three methods run inside each EKI queue. EKI-off receives empty title hints. EKI-on can receive deterministic lags from public paper titles. See [the plan](FIELD_PLAN.md) and [historical pilot](field_pilot/README.md). A separate SIFT equation search supplies the reproducible discoveries, reversible residues and literature queue. The graph comparison is a forecasting benchmark alongside that search. The graph losses have no automatic standing as scientific findings.

### Optional API review and cost control

Only `--openai` enables the [adviser](advice.py). Supply an OpenAI API key on the Linux host at the hidden prompt or through a preconfigured `OPENAI_API_KEY`. Do not paste a key into chat, scripts or command arguments. The supervisor removes the key from the environment before launching the workers. `--offline` disables the API even when `--openai` is supplied.

1. Training, evaluation, literature screening and `review.zip` finish first. The adviser only runs if there is time left and resources are healthy. The first request shortlists public Rdatasets metadata from multiple domains for **a future cohort**. Dataset IDs already in the current cohort are excluded. Nobody follows a URL from the response. Verify provenance, schema, licensing and independence before any new trial.
2. The second request prioritises up to five SIFT leads to check against prior literature. It sees short numerical summaries and title matches, with method and EKI labels withheld. At most one positive-gain equation per series enters this shortlist. Raw series, residuals and credentials stay off the prompt. Missing coverage, failed screens and model judgments are never evidence of novelty. There is no paid web search. The responses cannot change today's panel, models or scores.
3. Open `REPORT.md` before `ADVICE.md`. The unchanged numerical packet is `review.zip`. The combined packet is `morning.zip` and includes the advice, candidate records and request reservations. Check `advice-status.json` for errors, empty queues or skipped attempts. A failed request leaves the numerical packet available.

**Limit.** Each of at most two requests reserves $0.50 before it is sent. The local $1 rolling 24-hour allowance applies across processes sharing the same Linux home and intact ledger at `~/.local/state/sift-openai/attempts.json`. Each run also keeps a nonrepeatable marker per stage. A timeout, bad answer or lost connection spends its reservation. No retries, tool calls, redirects or alternative models. Concurrent starts share a file lock. Preserve the state directory, the run directory and a correct system clock.

The [model](https://developers.openai.com/api/docs/models/gpt-6-luna) is fixed to GPT-6 Luna with standard processing, no reasoning, a request of at most 36,000 bytes and at most 2,048 output tokens. At the [listed rates](https://developers.openai.com/api/docs/pricing) checked on 1 January 2027 even charging the whole 1.05M context at the long-context cache-write rate and adding the output cap and a 10% regional premium would cost under $0.30 per call. The local reservation is conservative. It cannot bind provider pricing, taxes, other programs, users or machines. Check these rates again before reusing this code after a pricing change. The API is billed separately from ChatGPT.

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
5. During two training rounds, the existing [SemanticComposer](../../san/visionary/semantic_composer.py) calls the [H-ASA residual injector](../../san/hasa/certified_injector.py). Selected gates and products nominate operands for refitting bilinear terms. Only revisions that improve validation can enter the final selection. Keep earlier alternatives, unsuccessful proposals and coefficients in `off/` and `on/`. This equation search uses SC and H-ASA. The optional three-way graph experiment also calls the urH-ASA translator. Statistical guarantees for the internal injector do not automatically cover this loop.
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
