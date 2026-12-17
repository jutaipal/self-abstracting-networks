import Mathlib

open scoped BigOperators
noncomputable section
namespace SelfAbstraction.CompositionalTransfer

/-- Any source path telescopes to the held-out difference. -/
theorem path_telescopes (p : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ Finset.range n, (p i-p (i+1))) = p 0-p n := by
  induction n with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih]; ring

/-- A component-wise shift cannot change a source edge. -/
theorem component_shift (a b ca cb : ℝ) (h : ca = cb) :
    (a+ca)-(b+cb) = a-b := by rw [h]; ring

/-- Orthogonal flow perturbations cannot reduce flow energy. -/
theorem flow_minimal {I : Type*} [Fintype I] (a v : I → ℝ)
    (h : ∑ i, a i*v i = 0) :
    (∑ i, (a i)^2) ≤ ∑ i, (a i+v i)^2 := by
  have he : (∑ i, (a i+v i)^2) =
      (∑ i, (a i)^2) + 2*(∑ i, a i*v i) + ∑ i, (v i)^2 := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i hi
    ring
  rw [he, h]
  have hn : 0 ≤ ∑ i, (v i)^2 := Finset.sum_nonneg (fun i _ => sq_nonneg _)
  linarith

/-- Embedding an old feasible flow in a larger edge set preserves energy. -/
theorem extra_edge_zero (energy : ℝ) : energy+(0:ℝ)^2=energy := by ring

/-- Exact compositional transfer risk comparison given the variance formula. -/
theorem shared_risk_iff (q d r v R : ℝ) :
    q+r*v*R < d*v*R ↔ q < (d-r)*v*R := by
  constructor <;> intro h <;> linarith [show (d-r)*v*R=d*v*R-r*v*R by ring]

/-- Required calibration information with a positive source precision. -/
theorem calibration_iff (r e s t n : ℝ)
    (he : 0 < e) (ht : 0 < t) (hp : 0 < s+n/t) :
    r/(s+n/t) ≤ e ↔ t*(r/e-s) ≤ n := by
  constructor
  · intro h
    have h1 := (div_le_iff₀ hp).1 h
    have h2 : r/e ≤ s+n/t := (div_le_iff₀ he).2 (by nlinarith only [h1])
    have h3 : r/e-s ≤ n/t := by linarith
    simpa only [mul_comm] using (le_div_iff₀ ht).1 h3
  · intro h
    have h1 : r/e-s ≤ n/t := (le_div_iff₀ ht).2 (by simpa only [mul_comm] using h)
    have h2 : r/e ≤ s+n/t := by linarith
    have h3 := (div_le_iff₀ he).1 h2
    exact (div_le_iff₀ hp).2 (by nlinarith only [h3])

end SelfAbstraction.CompositionalTransfer
