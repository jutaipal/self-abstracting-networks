import Mathlib

namespace SelfAbstraction.EditLedger

/-- If two magnitude intervals cover the same fixed conditional effect,
    they cannot certify opposite sides of the same practical margin. -/
theorem no_conflicting_certificates (theta margin lower upper : ℝ)
    (hlo : lower ≤ |theta|) (hhi : |theta| ≤ upper)
    (hadd : margin < lower) (hremove : upper < margin) : False := by
  linarith

/-- A certificate from one conditioning context can become obsolete.
    A newly fitted nuisance changes the residual contrast by exactly
    its coefficient times the contrast in nuisance prevalence. -/
theorem changed_conditioning (delta b m : ℝ) :
    (delta + b*m) - b*m = delta := by ring

/-- A fixed-objective descent rule cannot accept an immediate reversal.
    It applies only to the same fully specified states, objective and evidence. -/
theorem no_reverse_descent (ja jb : ℝ) (hab : jb < ja) :
    ¬ ja < jb := by linarith

/-- Even a longer closed cycle cannot have every step decrease when
    accumulated strictly positive improvements imply a strict total gain. -/
theorem no_closed_gain (j gain : ℝ) (hg : 0 < gain) :
    ¬ j = j - gain := by linarith

end SelfAbstraction.EditLedger
