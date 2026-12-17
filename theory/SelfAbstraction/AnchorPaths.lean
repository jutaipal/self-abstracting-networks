import Mathlib

open scoped BigOperators

noncomputable section

namespace SelfAbstraction.AnchorPaths

/-- An interpolation between two representations preserving a linear anchor. -/
theorem anchor_exact (h a b t : ℝ) (ha : a = h) (hb : b = h) :
    (1-t)*a+t*b = h := by rw [ha,hb]; ring

/-- Two blocks of factors, scaled by p and q, produce an interpolation
    of their predictions. The squared factor norm interpolates as well. -/
theorem direct_sum_product (a b c d p q : ℝ) (h : p^2+q^2=1) :
    (p*a)*(p*b)+(q*c)*(q*d) = (1-q^2)*(a*b)+q^2*(c*d) := by
  calc
    _ = p^2*(a*b)+q^2*(c*d) := by ring
    _ = _ := by rw [show p^2=1-q^2 by linarith]

theorem direct_sum_norm (a b c d p q : ℝ) (h : p^2+q^2=1) :
    (p*a)^2+(p*b)^2+(q*c)^2+(q*d)^2 =
      (1-q^2)*(a^2+b^2)+q^2*(c^2+d^2) := by
  calc
    _ = p^2*(a^2+b^2)+q^2*(c^2+d^2) := by ring
    _ = _ := by rw [show p^2=1-q^2 by linarith]

/-- The Jensen gap for squared loss is exact, not an approximation. -/
theorem squared_interpolation (y a b t : ℝ) :
    ((1-t)*a+t*b-y)^2 =
      (1-t)*(a-y)^2+t*(b-y)^2-t*(1-t)*(a-b)^2 := by ring

/-- Weighted finite observation loss with nonnegative weights. -/
def objective {I : Type*} [Fintype I] (w y z : I → ℝ) (rho : ℝ) : ℝ :=
    (∑ i, w i * (z i-y i)^2)/2 + rho

/-- With linear interpolation of predictions and regularizer, the entire
    expanded path is no worse than the chord of the endpoint objectives. -/
theorem objective_chord {I : Type*} [Fintype I]
    (w y a b : I → ℝ) (ra rb t : ℝ) (hw : ∀ i, 0 ≤ w i)
    (ht : 0 ≤ t) (ht1 : t ≤ 1) :
    objective w y (fun i => (1-t)*a i+t*b i) ((1-t)*ra+t*rb) ≤
      (1-t)*objective w y a ra+t*objective w y b rb := by
  have hh : ∀ i, w i * (((1-t)*a i+t*b i)-y i)^2 ≤
      (1-t)*(w i*(a i-y i)^2)+t*(w i*(b i-y i)^2) := by
    intro i
    rw [squared_interpolation]
    have hn : 0 ≤ t*(1-t)*(a i-b i)^2 :=
      mul_nonneg (mul_nonneg ht (sub_nonneg.mpr ht1)) (sq_nonneg _)
    have hn2 := mul_nonneg (hw i) hn
    linarith
  have hs : (∑ i, w i * (((1-t)*a i+t*b i)-y i)^2) ≤
      ∑ i, ((1-t)*(w i*(a i-y i)^2)+t*(w i*(b i-y i)^2)) :=
    Finset.sum_le_sum (fun i _ => hh i)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hs
  unfold objective
  linarith

theorem better_endpoint_strict {I : Type*} [Fintype I]
    (w y a b : I → ℝ) (ra rb t : ℝ) (hw : ∀ i, 0 ≤ w i)
    (ht : 0 < t) (ht1 : t ≤ 1)
    (hb : objective w y b rb < objective w y a ra) :
    objective w y (fun i => (1-t)*a i+t*b i) ((1-t)*ra+t*rb) <
      objective w y a ra := by
  have hch := objective_chord w y a b ra rb t hw (le_of_lt ht) ht1
  have hpos := mul_pos ht (sub_pos.mpr hb)
  linarith

/-- A rank-one factor can rotate in a new dimension without changing its
    squared norm or its paired diagonal anchor. -/
theorem rotation_anchor (a b c s : ℝ) (h : c^2+s^2=1) :
    (a*c)*(b*c)+(a*s)*(b*s) = a*b := by
  calc
    _ = a*b*(c^2+s^2) := by ring
    _ = a*b := by rw [h]; ring

theorem rotation_norm (a c s : ℝ) (h : c^2+s^2=1) :
    (a*c)^2+(a*s)^2 = a^2 := by
  calc
    _ = a^2*(c^2+s^2) := by ring
    _ = a^2 := by rw [h]; ring

/-- A cross-group prediction rotates continuously from u*v to -u*v. -/
theorem rotation_cross (a b c s : ℝ) :
    a*(b*c)+0*(b*s) = c*(a*b) := by ring

/-- Crossing a zero factor necessarily loses its nonzero product anchor. -/
theorem zero_factor_anchor_error (h b : ℝ) :
    |0*b-h| = |h| := by simp

/-- Splitting a duplicated primitive preserves its current computation.
    This is the simplest expansion/particularisation identity. -/
theorem split_identity (a b x : ℝ) :
    (a+b)*x = a*x+b*x := by ring

end SelfAbstraction.AnchorPaths
