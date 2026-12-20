# RTX 3060 verification, 20 December 2026

[Plan](../PLAN.md) · [Width diagnostic](../WIDTH.md) · [Archive](branch_results.zip) · [Audit](audit.py)

Does changing the parent after finding a child rescue a poor first projection? At 128 inputs, revision helped on nested exceptions. At 256 inputs, it failed to show a reliable advantage.

| Method | Low nuisance MSE | High nuisance MSE | High nuisance rare MSE | High nuisance MSE at 256 inputs |
|---|---:|---:|---:|---:|
| Parallel | .06468 | .13946 | .93481 | .38047 |
| Recursive | .00850 | .11557 | .76976 | .36718 |
| Branching | .00361 | .09254 | .58556 | .37935 |
| Reversible | .00344 | .03868 | .26099 | .37787 |

Each seed averages independent and nested rules equally. All four fixed contrasts passed both guard checks and Holm correction. High-nuisance reductions with 95% paired whole-seed bootstrap intervals follow.

| Reference → candidate | Reduction | Wins / ties / losses | Adjusted p |
|---|---:|---:|---:|
| Parallel → branching | .04692 [.03170, .06265] | 65 / 0 / 35 | .00004 |
| Recursive → branching | .02303 [.01310, .03356] | 45 / 15 / 40 | .00004 |
| Branching → reversible | .05386 [.04088, .06645] | 57 / 25 / 18 | .00004 |
| Parallel → recursive | .02389 [.01222, .03603] | 55 / 0 / 45 | .00019 |

The first three adjusted p values reached the simulation floor. The sign-flip test assumes exchangeable signs. Low nuisance gain from revision alone had an interval crossing zero.

## Where revision helped

At high nuisance the independent problem already reached .000910 MSE with branching and .000954 with revision. On nested cases, revision lowered .18417 to .07640, rare MSE from 1.168 to .519 and paired intervention MSE from 2.349 to 1.067. The revised parent won validation in 59/100 nested cases and 3/100 independent cases. This isolates the gain to a particular structure. The archive does not contain learned directions, so it cannot establish that the intended latent parent was reconstructed.

The extra 128 nuisance coordinates held the examples and responses fixed. The branching to reversible MSE reduction fell to .00148 [−.00124, .00430]. Recursive had the lowest mean here. The follow-up should vary samples at fixed width to test whether the loss tracks the number of examples per dimension.

At high nuisance and 128 inputs all four methods scored .0166 on the familiar sign switch. Revision gave .9272 on Gaussian inputs and .4661 on overlapping exceptions. On the smooth problem parallel scored .1917 versus .2062 for revision. With the child shuffled within parent groups the reversible intervention error was 9.000, essentially the error of predicting no change. On pure noise its MSE of .0117 exceeded the constant predictor's .0005. Validation can still select spurious structure.

Run python audit.py with NumPy and pandas to verify archive integrity, pinned source hash, all 10,800 confirmation rows, primary tests, guard bounds and width contrasts. This reanalysis uses recorded scores. It does not retrain models. Full latent states are separated, but component patterns recur under a shared synthetic generator. Methods have matched proposal counts and different search paths. The experiment measures prediction quality under that budget, not acceleration.
