# Locked experiment 5 · Label efficiency on the PWM500 task

Before opening any *aggregate* sequence results, test transfer of the active-learning hypothesis from graph tasks to sequence prediction. A reduced-size software pilot used 60700. Freeze independent generator seeds 60701–60724. Keep the two sequence studies separate. The number of labels, predictor class and probe replication differ.

Each panel has 768 initial labelled examples, an acquisition pool of 4,096 other inputs (stream 71), a separate confirmation set of 512 labels, 3,072 IID test examples and eight held-out paired backgrounds per accession. Use the pinned PWM500 pairs generator as in PWM_PROTOCOL. Every label is one entire eight-output row. A selector cannot see pool labels, confirmation or test data. Compare acquiring **256** rows with either 256 or 1,024 random rows and with doing nothing. Including the initial and confirmation sets, the totals are **1,536 versus 2,304**, a one-third saving if successful. No claim of a fourfold saving in total labels.

## Predictors and acquisition

All arms receive the true motif dictionary. Use exactly the prior-only branches, test metrics and independent acceptance rule specified in PWM_PROTOCOL, with permutation seed 991. Also report the tuned five-point ridge and fixed sharp encoding without admission. Acquiring more examples can change every fitted branch.

Use the 16-bit score encoding for planning. Standardise on the initial inputs plus unlabelled pool only. For initial design A and pool X define

$$C=(A^\top A+0.1n I)^{-1},\quad S=X^\top X/N.$$

Compare three acquisition rules. Sequential posterior variance chooses the remaining row x with largest $x^\top Cx$. Expected gain chooses the largest $x^\top C S Cx/(1+x^\top Cx)$. The latter is the exact reduction in average pool prediction variance under a unit-noise linear ridge prior. After a choice, update C by the rank-one inverse identity. Compute the order without labels. The BLAS implementation updates both numerators using stored matrices XC and XCS and is tested against recomputing full inverses after every action. The third method ranks initial disagreements across six prior branches. It uses initial labels, has no iterative covariance updates, and buys the highest 256 disagreements in one batch.

The planning model is misspecified. Frequency, sparsity, residual heterogeneity and the true simulation labels are unknown to the learner. Deliberately enriching uncertain examples can change frequencies and bias the intercept. No propensity correction in this trial. The objective is clean test risk at natural frequencies.

## Decisions and limits

Primary endpoint is expected-gain 256 minus random 1,024 on average clean MSE of the **admitted** prior. Call it an improvement only if the paired 95% bootstrap interval is below zero. The same-size random comparator is essential. Examine low-frequency weak recovery separately. No equivalence inference from an interval containing zero. Resample 24 independent panels with replacement, 10,000 draws and seed 7113. Preserve paired labels across arms, acquisition order, timings, selected weights and every per-panel endpoint. Report high-response and low-response errors, rare signed sensitivity, decoy effects and catastrophic rate and severity even if they move in opposite directions. This is a follow-up on the supplied dictionary, not a repeat of de novo CNN discovery or a validation on cell measurements.
