# Wiring-cost arm: protocol (committed before any wiring_cost run)

**Question.** Does an L1 wiring cost on detector-to-context effects improve recovery of weak/rare mechanisms? Origin: toy pilots where wiring cost was the only pressure that helped. Those rest on one small synthetic task.

**Arm.** `wiring_cost` = `two_hit` + `wiring_lambda * mean(|head.weight|)` added to the training MSE (`trainer.py`). `head.weight` is the detector-to-context effect matrix (M x C). Validation loss stays pure MSE. Opt-in via `--arms wiring_cost --wiring-lambda L`; the default six arms and 192 fits are unchanged.

**Correctness gate.** At lambda=0 the arm must reproduce `two_hit` bit-for-bit (raw outputs, same seeds and size). If not, stop and report; no lambda>0 run proceeds.

**Lambda selection.** Grid {1e-4, 1e-3, 1e-2, 1e-1}, development seeds 67101-67102 (disjoint from 67001-67008), one run root per lambda. Report the whole curve. Selection by validation MSE favours small lambda by construction, so the chosen value is the largest lambda whose validation MSE is within 1 SE of lambda=0; this rule is fixed here before any run.

**Endpoint.** Calibrated recovery against the exposure-matched zero-weight decoy null (`grid_frontier.py` on the sparse grid; `decoy_null.py` on the power panel). The shipped relative endpoint is not used (unreachable). Permuted-label fits must stay at ~0.

**Test.** `wiring_cost` vs `two_hit` on seeds 67001-67008, same sizes and epochs. Paired exact sign-flip tests (floor p=2/256), Holm over prespecified contrasts (one per panel x size). Secondary: test MSE, retention, per-seed win counts. Negative results are committed.

**Falsifiers.** No gain on the sparse grid (the setting most favourable to sparsity); gain only at lambda chosen on test data; any gain that vanishes under permuted labels or is matched by an equal-strength L2 control (add an L2 arm if a gain appears).

**Out of scope.** L1 on conv filters; a lasso refit at the ridge readout (separate arm, no trainer change); changes to `main` or the existing six arms.
