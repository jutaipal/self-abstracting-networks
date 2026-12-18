import SelfAbstraction.AccessibleSignal

namespace SelfAbstraction.RecursiveAccessibility

/-- Threshold, retaining only the sign of supported coordinates. -/
noncomputable def signedCode (b x : ℝ) : ℝ :=
  if 2*b < x then 1 else if x < -(2*b) then -1 else 0

/-- On the simultaneous coordinate error event the threshold procedure
    recovers each signed support coordinate exactly. -/
theorem signed_support_exact (b a e s : ℝ)
    (hb : 0 < b) (ha : 4*b ≤ a) (he : |e| ≤ b)
    (hs : s = -1 ∨ s = 0 ∨ s = 1) :
    signedCode b (a*s+e) = s := by
  have he' := abs_le.mp he
  rcases hs with h | h | h
  · subst s
    have h1 : ¬ 2*b < a*(-1)+e := by nlinarith [he'.2]
    have h2 : a*(-1)+e < -(2*b) := by nlinarith [he'.2]
    simp [signedCode, h1, h2]
  · subst s
    have h1 : ¬ 2*b < a*0+e := by nlinarith [he'.2]
    have h2 : ¬ a*0+e < -(2*b) := by nlinarith [he'.1]
    simp [signedCode, h1, h2, show ¬ 2*b < e by linarith [he'.2],
      show ¬ e < -(2*b) by linarith [he'.1]]
  · subst s
    have h1 : 2*b < a*1+e := by nlinarith [he'.1]
    have h2 : 2*b < a+e := by simpa using h1
    simp [signedCode, h1, h2]

/-- A restricted parent with too little alignment can hide a whole
    mechanism, even on the good event of bounded coordinate noise. -/
theorem no_query_detection (b mu e : ℝ)
    (hb : 0 ≤ b) (hm : |mu| ≤ b) (he : |e| ≤ b) :
    signedCode b (mu+e) = 0 := by
  have hm' := abs_le.mp hm
  have he' := abs_le.mp he
  have h1 : ¬ 2*b < mu+e := by linarith [hm'.2, he'.2]
  have h2 : ¬ mu+e < -(2*b) := by linarith [hm'.1, he'.1]
  simp [signedCode, h1, h2]

/-- The common scalar gain minimises the exact bias-variance risk.
    The probabilistic risk identity is derived separately. -/
theorem optimal_common_gain (S d g : ℝ)
    (h : 0 < S+d) :
    S*(1-S/(S+d))^2+d*(S/(S+d))^2 ≤ S*(1-g)^2+d*g^2 := by
  have hl := SelfAbstraction.AccessibleSignal.global_risk_lower_bound S d g h
  have he : S*(1-S/(S+d))^2+d*(S/(S+d))^2 = S*d/(S+d) := by
    field_simp [ne_of_gt h] <;> ring
  rw [he]
  exact hl

/-- A sufficient condition that optimal common gain is less than
    the desired recovery fraction. -/
theorem optimal_gain_small (S d q : ℝ)
    (h : 0 < S+d) (hS : 0 ≤ S) (hq : 0 ≤ q)
    (hc : S < q*d) : S/(S+d) < q := by
  apply (div_lt_iff₀ h).2
  nlinarith [mul_nonneg hq hS]

/-- The deterministic recursion closes on the intersection of the
    stagewise good events. Probability of that event is bounded separately. -/
theorem propagate_exact (P E : ℕ → Prop) (h0 : E 0 → P 0)
    (hstep : ∀ j, P j → E (j+1) → P (j+1))
    (n : ℕ) (hgood : ∀ j ≤ n, E j) : P n := by
  induction n with
  | zero => exact h0 (hgood 0 (Nat.le_refl 0))
  | succ n ih =>
    exact hstep n (ih (fun j hj => hgood j (Nat.le_trans hj (Nat.le_succ n))))
      (hgood (n+1) (Nat.le_refl (n+1)))

end SelfAbstraction.RecursiveAccessibility
