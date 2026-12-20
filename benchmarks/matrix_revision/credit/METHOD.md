# Conditional predictive contribution by matrix deletion

The score asks whether feature j improves prediction when all other
readout weights may adjust to its absence. A correlated pair can each
earn a place if their private responses predict distinct residuals.
The method does not force their raw response cosine to zero.

## Two deletions in one matrix solve

Let H and Y be column-centred, n the row count, Λ the positive diagonal
ridge on mean squared loss, and B the linear readout. Include an unpenalised
intercept by centring. For a fixed H and Λ, compute

    C = (HᵀH + nΛ)⁻¹
    V = HC
    B = CHᵀY
    R = Y − HB
    aᵢ = 1 − 1/n − (VHᵀ)ᵢᵢ

Leaving out row i gives residual Rᵢ / aᵢ. Keep nΛ fixed. Removing feature j
first changes the embedded inverse to C − C[:,j] C[j,:] / Cⱼⱼ by the
Schur complement. Its j row and column are zero. Thus the refitted
residual and the complement of the leverage become

    Rᵢ⁽⁻ʲ⁾ = Rᵢ + Vᵢⱼ Bⱼ / Cⱼⱼ
    aᵢ⁽⁻ʲ⁾ = aᵢ + Vᵢⱼ² / Cⱼⱼ

Apply the row identity to this reduced model. The increase in the
prediction residual sum of squares (PRESS) is

    L = Σᵢ ‖Rᵢ / aᵢ‖²
    Δⱼ = Σᵢ ‖Rᵢ⁽⁻ʲ⁾ / aᵢ⁽⁻ʲ⁾‖² − L

The cross term in each squared norm uses RBᵀ. No n by n hat matrix,
per-feature refitting loop or random dropout samples are needed.
For m features and p outputs the main cost is O(nm² + m³ + nmp).
The score is exact for the current fixed linear readout problem. The
detectors and previous penalties have already seen training labels.
It is not a cross-validation estimate for the complete training path.

## From evidence to motion

For q candidates set sⱼ = Δⱼ / (L/(np) + 10⁻¹²). At each joint step use

    uⱼ = (1 + tanh((2 log q − sⱼ)/4))/2
    Λⱼⱼ = 10⁻⁵ + 25 mean(H[:,j]²) uⱼ²

Supplied columns keep the base ridge. These smooth constants are heuristics,
not significance thresholds. Refit B, then take the projected angle update
with this Λ held fixed within that step. With D the centred matrix of
activation derivatives, the curvature used by [predictive.py](predictive.py)
is

    G = (DᵀD − DᵀH C HᵀD)/n ⊙ (BBᵀ)

⊙ denotes elementwise multiplication. An unsupported column gets a smaller
readout and hence a smaller drive for movement. The existing inhibition
adds positive diagonal damping before the angle solve. Recompute the
penalty and readout after the last movement. This is an unrolled smooth
update, not a proof of descent for a global objective. NumPy implements
the forward computation. No autodiff framework or trained outer loop is
required. Exact duplicates cannot be assigned unique causal credit by
this procedure. Both may be suppressed.

## Reading the comparisons

* `warm` uses four anchor-only updates followed by four joint updates.
  `warm_once` freezes the first penalty. `warm_cond` uses conditional
  energy 1/(n Cⱼⱼ) − Λⱼⱼ. `warm_train` substitutes in-sample squared errors.
  `warm_fixed` keeps candidate angles fixed, `warm_scalar` uses scalar
  damping and `warm_soft` applies the earlier partial-residual weights
  repeatedly with the base ridge.
* `recur` starts feedback immediately. `symmetric` regulates every feature
  from the start. `recur_scalar` substitutes scalar damping and `constant`
  uses maximal shrinkage independent of evidence.
* `head_press` and `staged_press` use deletion only at the end of joint
  or anchor-only fitting. `joint_soft` and `matched_soft` instead use the
  earlier soft screen after fitting the full bank with all or only nine
  adjustable directions.
* `all_joint`, `all_gate`, `soft`, `soft_gate`, `matched_gate` and
  `expand_gate` use the [original implementation](../fog_model.py).
  These and the two added final soft screen controls select a global ridge
  using validation data. The new deletion models use the training set alone.

The [tests](test_credit.py) compare the analytic score to direct double
deletion with an intercept, unequal penalties and duplicate columns. They
also check permutation symmetry, replay, a directional finite-difference
consistency check, old metrics, validation independence, nulls, an absent
true feature and summary generation. They do not prove differentiability
of an implementation in a different framework.
