import Mathlib

namespace SelfAbstraction.Structural

/-- Population excess risk for independent unit-variance A,B,U,V.
    Target A+B; features A,B,A+B+U,A+B-U+V.
    The four weights are allowed to vary only on the current support. -/
def risk (a b p q : ℝ) : ℝ :=
  (1-a-p-q)^2 + (1-b-p-q)^2 + (p-q)^2 + q^2

theorem nonnegative (a b p q : ℝ) : 0 ≤ risk a b p q := by
  unfold risk
  positivity

/-- Minimum risk on the two-proxy support. -/
theorem proxy_lower (p q : ℝ) : (2 : ℝ)/11 ≤ risk 0 0 p q := by
  calc
    (2 : ℝ)/11 ≤ (2 : ℝ)/11 +
        3*(p-6/11+(q-4/11)/3)^2 + (11/3)*(q-4/11)^2 := by
      nlinarith [sq_nonneg (p-6/11+(q-4/11)/3), sq_nonneg (q-4/11)]
    _ = risk 0 0 p q := by unfold risk; ring

theorem proxy_attains : risk 0 0 (6/11) (4/11) = 2/11 := by
  norm_num [risk]

/-- All four one-swap alternatives have greater minimum population risk. -/
theorem a_p_lower (a p : ℝ) : (1 : ℝ)/2 ≤ risk a 0 p 0 := by
  unfold risk
  nlinarith [sq_nonneg (1-a-p), sq_nonneg (p-1/2)]

theorem b_p_lower (b p : ℝ) : (1 : ℝ)/2 ≤ risk 0 b p 0 := by
  unfold risk
  nlinarith [sq_nonneg (1-b-p), sq_nonneg (p-1/2)]

theorem a_q_lower (a q : ℝ) : (2 : ℝ)/3 ≤ risk a 0 0 q := by
  unfold risk
  nlinarith [sq_nonneg (1-a-q), sq_nonneg (q-1/3)]

theorem b_q_lower (b q : ℝ) : (2 : ℝ)/3 ≤ risk 0 b 0 q := by
  unfold risk
  nlinarith [sq_nonneg (1-b-q), sq_nonneg (q-1/3)]

theorem a_p_attains : risk (1/2) 0 (1/2) 0 = 1/2 := by norm_num [risk]
theorem b_p_attains : risk 0 (1/2) (1/2) 0 = 1/2 := by norm_num [risk]
theorem a_q_attains : risk (2/3) 0 0 (1/3) = 2/3 := by norm_num [risk]
theorem b_q_attains : risk 0 (2/3) 0 (1/3) = 2/3 := by norm_num [risk]

/-- The first greedy addition chooses the first proxy, not a genuine term. -/
theorem a_only_lower (a : ℝ) : 1 ≤ risk a 0 0 0 := by
  unfold risk
  nlinarith [sq_nonneg (1-a)]

theorem b_only_lower (b : ℝ) : 1 ≤ risk 0 b 0 0 := by
  unfold risk
  nlinarith [sq_nonneg (1-b)]

theorem p_only_lower (p : ℝ) : (2 : ℝ)/3 ≤ risk 0 0 p 0 := by
  unfold risk
  nlinarith [sq_nonneg (p-2/3)]

theorem p_only_attains : risk 0 0 (2/3) 0 = 2/3 := by norm_num [risk]

theorem q_only_lower (q : ℝ) : 1 ≤ risk 0 0 0 q := by
  unfold risk
  nlinarith [sq_nonneg (q-1/2)]

/-- One-swap local optimum, for every possible refit of the four alternative
    supports. It is not a local minimum in the full unconstrained space. -/
theorem strict_one_swap_trap (a b p q : ℝ) :
    risk 0 0 (6/11) (4/11) < risk a 0 p 0 ∧
    risk 0 0 (6/11) (4/11) < risk 0 b p 0 ∧
    risk 0 0 (6/11) (4/11) < risk a 0 0 q ∧
    risk 0 0 (6/11) (4/11) < risk 0 b 0 q := by
  rw [proxy_attains]
  exact ⟨lt_of_lt_of_le (by norm_num) (a_p_lower a p),
    lt_of_lt_of_le (by norm_num) (b_p_lower b p),
    lt_of_lt_of_le (by norm_num) (a_q_lower a q),
    lt_of_lt_of_le (by norm_num) (b_q_lower b q)⟩

theorem true_attains : risk 1 1 0 0 = 0 := by norm_num [risk]

/-- Exact full-bank conditional fit identifies the true coefficients
    without supplying their identities to the optimizer. -/
theorem zero_risk_unique (a b p q : ℝ) (h : risk a b p q = 0) :
    a = 1 ∧ b = 1 ∧ p = 0 ∧ q = 0 := by
  unfold risk at h
  have h1 : (1-a-p-q)^2 = 0 := by
    nlinarith [sq_nonneg (1-b-p-q), sq_nonneg (p-q), sq_nonneg q]
  have h2 : (1-b-p-q)^2 = 0 := by
    nlinarith [sq_nonneg (1-a-p-q), sq_nonneg (p-q), sq_nonneg q]
  have h3 : (p-q)^2 = 0 := by
    nlinarith [sq_nonneg (1-a-p-q), sq_nonneg (1-b-p-q), sq_nonneg q]
  have h4 : q^2 = 0 := by
    nlinarith [sq_nonneg (1-a-p-q), sq_nonneg (1-b-p-q), sq_nonneg (p-q)]
  have z1 : 1-a-p-q = 0 := by
    by_contra hn
    exact (pow_ne_zero 2 hn) h1
  have z2 : 1-b-p-q = 0 := by
    by_contra hn
    exact (pow_ne_zero 2 hn) h2
  have z3 : p-q = 0 := by
    by_contra hn
    exact (pow_ne_zero 2 hn) h3
  have z4 : q = 0 := by
    by_contra hn
    exact (pow_ne_zero 2 hn) h4
  exact ⟨by linarith, by linarith, by linarith, z4⟩

/-- Temporary graph expansion supplies a continuous descent path from
    the wrong compact representation to the correct one. -/
theorem rewrite_path (t : ℝ) :
    risk t t ((1-t)*(6/11)) ((1-t)*(4/11)) = (1-t)^2 * (2/11) := by
  unfold risk
  ring

theorem rewrite_improves (t : ℝ) (ht : 0 < t) (hu : t ≤ 1) :
    risk t t ((1-t)*(6/11)) ((1-t)*(4/11)) < risk 0 0 (6/11) (4/11) := by
  rw [rewrite_path, proxy_attains]
  have hh : 0 < t * (2-t) := mul_pos ht (by linarith)
  nlinarith

end SelfAbstraction.Structural
