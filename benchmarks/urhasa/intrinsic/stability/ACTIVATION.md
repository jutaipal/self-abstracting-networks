# When to switch an individual term

Research branch urHASA-primitive-sieve, parent 366de2fb. No default changes.
Conditional.lean is the standalone extended version of TermPrice.lean with the
corrected list constructor and sharpLedger proof. Lean 4.16 checked it and
Activation.lean with warnings as errors. All 268 previous term checks, the
AAA repeat and the corrected canonical CO2 repeat passed again.

## Decision

Fix the rest of the predictor. In environments one and two, let (u,v) be
active residual bits and (s,t) muted residual bits. With description costs
g for switching, m for always active and d for muted, activate only in the
first region iff the switch fits work and squared-error caps and strictly
beats each feasible alternative. Against always active this requires
v - t > g - m. Against muted this requires s - u > g - d.
The proof assumes additive regional codes. For the actual global Rice code,
re-optimize its four-bit parameter on each prediction and compare total bits
directly. This avoids an invalid additivity assumption. The pilot uses a
different prediction budget from any statistical confidence guarantee.
Native ties are preferred. Ties between edits use RMSE then order.

Each emitted predictor adds one prefix code to its native model. Bit 0
means unchanged. Prefix 10 plus a fixed-width term index mutes a fitted
term by replacing its contribution with its fit mean. Prefix 11 adds that
index, three input-index bits and a direction bit. The predicate is above
the fit median versus at or below. Prices condition on the fit inputs and
the interpreter. An independently shipped model would also need thresholds
and feature means. No refit. Only one modification is allowed. The worker
retains the parent's uncertainty estimates. The term gate can therefore
miscalibrate uncertainty. Native Tier 0 is evaluated on the actual modified
means with incremental structural bits and a 192-candidate search tax.

## Budget and test

Data packaged in ISLP 0.6.0. Auto predicts mpg by held-out model years,
removing exact name overlaps from earlier periods. Related variants remain
possible. College predicts out-of-state tuition by randomized school holdout.
Wage predicts wage by held-out years without logwage. NYSE predicts next
log volume from eight prior observations, with chronological splits made
before windowing. No cross-split windows. Test periods are fixed across
seeds. These datasets are new to this comparison. Results are exploratory.

Native searches all eight Layer 1 views with H-ASA's unmodified symbolic
worker, including subtraction and topology. Each spends 20 ridge and four
symbolic evaluations. Paid searches the first seven, exchanging the mixed
view's 24 evaluations for eight term/environment comparisons with three
edits each (mute, low, high). Screen ranks parent models, fit variation ranks
terms. The first pass pairs successive slots with successive input columns.
If there are fewer than eight slots, repeated mutes are charged. All real
unshifted runs spend 192 evaluations per arm. A shifted run with no active
terms stops at 168. CPU is measured separately, since a switch is cheaper
than fitting. Screen cost is native session model bits plus signed Rice
residual bits plus gate word. The error cap is 1.05 times the raw model's
screen RMSE, with 0.95, 1 and 1.2 sensitivity checks. All choices freeze
before native confirmation and test. The free ablation waives the gate
tariff for selection only. Half-rotated targets within splits are stress
controls, not independent significance tests.

## Findings

Primary paid versus native, test RMSE before gating, 0 wins, 9 ties and
3 losses. All changes were unconditional muting. No conditional activation
paid. Both arms passed Tier 0 in 3/12 cases, all NYSE, and 4/12 met the
screen cap on test. Large errors above one training standard deviation
numbered 1021 versus 1023. Median search CPU was 0.400 vs 0.656 seconds.
Removing the mixed search alone changed no primary test RMSE. Free selection
chose 8 switches and one mute, with 4 wins, 3 ties and 5 losses.
NYSE saved six screen bits for a switch costing eight incremental bits.
Waiving the fee lowered test RMSE from 0.206072 to 0.205827 there. This is
one test period reused across seeds. No shifted primary selection passed.

First synthetic controls missed both true switches. A nonlinear view can
split the signal over several terms. As a follow-up, reserve the sixteen
conditional tests for the highest-variance raw term against all eight
columns, retaining the eight muting tests. If raw has no terms use the first
available term. Fresh synthetic seeds randomize the two input positions.
This found the correct port, environmental column and polarity 4/4 times,
all confirmed. No switches appeared on the four always-active controls.
This synthetic task has one dominant conditional coefficient and state-dependent
variance. It does not establish recovery of weak mechanisms. With fresh solver
seeds on the same real splits, 11 ties and one loss, no paid switches.
Keep native defaults. No evidence for deploying this policy.

Goal — separate beneficial context-specific behavior from fitting artifacts.
Where I stopped — one-term median switches cannot reliably handle a mechanism
spread over several readout terms. Clues — the synthetic rescue and the
small NYSE price gap. Likely unlock — price a shared predicate once for a
group of terms and validate on independent environments.

## Replay

Use Python 3.12 with parent dependencies, from the repository root.

    export PYTHONPATH=$PWD:$PWD/benchmarks/urhasa/intrinsic
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    cd benchmarks/urhasa/intrinsic/stability
    nohup lean -DwarningAsError=true Conditional.lean
    nohup lean -DwarningAsError=true Activation.lean
    nohup python -m pip download --no-deps -d wheels islp==0.6.0
    nohup python gate_trial.py wheels new_gates
    nohup python gate_check.py wheels
    nohup python anchor_trial.py wheels new_anchors

gate_check reads archived gates and repeats Auto, matching canonical JSON
except CPU clocks. It verifies prefix freedom and decoding for one to 32
terms and checks paid choice against every visited candidate. Input SHA256,
seeds, selection indices, term IDs, screen scores, words, gate decisions,
CPU and held-out metrics are stored in gates and anchors. See TERMS.md for
the earlier repeat commands.
