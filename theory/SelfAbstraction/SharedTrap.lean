import Mathlib

noncomputable section

namespace SelfAbstraction.SharedTrap

/-- Two contexts and two responses with a shared rank-one representation.
    Both diagonal entries have weight 1; off-diagonal entries weight 1/4.
    All four population targets equal 1. The ridge coefficient is 3/64. -/
def loss (a b c d : ℝ) : ℝ :=
  ((a*c-1)^2+(b*d-1)^2)/2 +
  ((a*d-1)^2+(b*c-1)^2)/8 +
  (3/128)*(a^2+b^2+c^2+d^2)

def trap : ℝ := loss (3/4) (-3/4) (3/4) (-3/4)

def radiusSq (x y z w : ℝ) : ℝ := x^2+y^2+z^2+w^2

/-- Exact change of loss around the nonzero conflicting-sign representation.
    Deviations are in signed coordinates. The linear part vanishes. -/
theorem expansion (x y z w : ℝ) :
    loss (3/4+x) (-(3/4+y)) (3/4+z) (-(3/4+w)) - trap =
      (3/8)*radiusSq x y z w +
      (1/8)*(x*z+y*w) + (17/32)*(x*w+y*z) +
      (3/4)*((x+z)*(x*z)+(y+w)*(y*w)) +
      (3/16)*((x+w)*(x*w)+(y+z)*(y*z)) +
      ((x*z)^2+(y*w)^2)/2+((x*w)^2+(y*z)^2)/8 := by
  unfold loss trap radiusSq
  ring

/-- Quadratic part is positive definite, with a direct square certificate. -/
theorem quadratic_lower (x y z w : ℝ) :
    (3/64)*radiusSq x y z w ≤
      (3/8)*radiusSq x y z w + (1/8)*(x*z+y*w) +
        (17/32)*(x*w+y*z) := by
  unfold radiusSq
  nlinarith [sq_nonneg (x+z), sq_nonneg (y+w),
    sq_nonneg (x+w), sq_nonneg (y+z)]

/-- Bound cubic remainder in a neighbourhood without assuming signs. -/
theorem cubic_lower (x y : ℝ) (hx : |x| ≤ 1/32) (hy : |y| ≤ 1/32) :
    -(1/32)*(x^2+y^2) ≤ (x+y)*(x*y) := by
  have ha : |x+y| ≤ (1/16 : ℝ) := by
    calc
      |x+y| ≤ |x|+|y| := abs_add_le _ _
      _ ≤ 1/16 := by linarith
  have hb : |x*y| ≤ (x^2+y^2)/2 := by
    apply abs_le.mpr
    constructor <;> nlinarith [sq_nonneg (x+y), sq_nonneg (x-y)]
  have hc : |(x+y)*(x*y)| ≤ (1/32)*(x^2+y^2) := by
    calc
      |(x+y)*(x*y)| = |x+y| * |x*y| := abs_mul _ _
      _ ≤ (1/16)*|x*y| := mul_le_mul_of_nonneg_right ha (abs_nonneg _)
      _ ≤ (1/16)*((x^2+y^2)/2) :=
        mul_le_mul_of_nonneg_left hb (by norm_num)
      _ = (1/32)*(x^2+y^2) := by ring
  have hd := (abs_le.mp hc).1
  linarith

/-- A strict local-minimum certificate in all four real parameters.
    Not a zero-initialization trap or a restriction to a symmetry line. -/
theorem local_gap (x y z w : ℝ)
    (hx : |x| ≤ 1/32) (hy : |y| ≤ 1/32)
    (hz : |z| ≤ 1/32) (hw : |w| ≤ 1/32) :
    (9/512)*radiusSq x y z w ≤
      loss (3/4+x) (-(3/4+y)) (3/4+z) (-(3/4+w)) - trap := by
  rw [expansion]
  have hq := quadratic_lower x y z w
  have h1 := cubic_lower x z hx hz
  have h2 := cubic_lower y w hy hw
  have h3 := cubic_lower x w hx hw
  have h4 := cubic_lower y z hy hz
  unfold radiusSq at *
  linarith [sq_nonneg (x*z), sq_nonneg (y*w), sq_nonneg (x*w), sq_nonneg (y*z)]

theorem strict_local (x y z w : ℝ)
    (hx : |x| ≤ 1/32) (hy : |y| ≤ 1/32)
    (hz : |z| ≤ 1/32) (hw : |w| ≤ 1/32)
    (hn : 0 < radiusSq x y z w) :
    trap < loss (3/4+x) (-(3/4+y)) (3/4+z) (-(3/4+w)) := by
  have hg := local_gap x y z w hx hy hz hw
  linarith

/-- Flipping the second context and response factor jointly keeps both
    diagonal predictions and the parameter norm exactly unchanged. -/
theorem coordinated_rewrite (a b c d : ℝ) :
    loss a b c d - loss a (-b) c (-d) = -(a*d+b*c)/2 := by
  unfold loss
  ring

theorem concrete_improvement :
    trap - loss (3/4) (3/4) (3/4) (3/4) = 9/16 := by
  norm_num [trap, loss]

/-- Every single sign flip is worse at the trap; the paired flip is better. -/
theorem single_flip_worse :
    trap < loss (3/4) (3/4) (3/4) (-3/4) ∧
    trap < loss (3/4) (-3/4) (3/4) (3/4) := by
  norm_num [trap, loss]

end SelfAbstraction.SharedTrap
