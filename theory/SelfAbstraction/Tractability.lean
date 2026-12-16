import Mathlib

noncomputable section

namespace SelfAbstraction.Tractability

/-- Population objective for a single computation encoded by three factors. -/
def loss (s lam a b c : ℝ) : ℝ :=
  (s - a*b*c)^2 / 2 + lam * (a^2+b^2+c^2) / 2

def radiusSq (a b c : ℝ) : ℝ := a^2+b^2+c^2

theorem origin_value (s lam : ℝ) : loss s lam 0 0 0 = s^2/2 := by
  unfold loss
  ring

/-- Elementary product bound, valid without sign assumptions. -/
theorem abs_product_le (b c : ℝ) : |b*c| ≤ (b^2+c^2)/2 := by
  apply abs_le.mpr
  constructor <;> nlinarith [sq_nonneg (b+c), sq_nonneg (b-c)]

/-- Explicit open neighbourhood certificate. In particular when s,lam>0
    and |a|<lam/(2*s), any nonzero triple has strictly higher objective.
    The sufficient slab is stronger than a small-ball local certificate. -/
theorem local_gap (s lam a b c : ℝ) (hl : 0 < lam)
    (ha : |s*a| ≤ lam/2) :
    loss s lam a b c - loss s lam 0 0 0 ≥ lam/4 * radiusSq a b c := by
  have hp : s*(a*b*c) ≤ lam/4*(b^2+c^2) := by
    calc
      s*(a*b*c) = (s*a)*(b*c) := by ring
      _ ≤ |(s*a)*(b*c)| := le_abs_self _
      _ = |s*a| * |b*c| := abs_mul _ _
      _ ≤ (lam/2) * |b*c| := mul_le_mul_of_nonneg_right ha (abs_nonneg _)
      _ ≤ (lam/2)*((b^2+c^2)/2) :=
        mul_le_mul_of_nonneg_left (abs_product_le b c) (by linarith)
      _ = lam/4*(b^2+c^2) := by ring
  rw [origin_value]
  unfold loss radiusSq
  nlinarith [sq_nonneg (a*b*c), mul_nonneg (le_of_lt hl) (sq_nonneg a)]

theorem strict_local_certificate (s lam a b c : ℝ) (hl : 0 < lam)
    (ha : |s*a| ≤ lam/2) (hn : 0 < radiusSq a b c) :
    loss s lam 0 0 0 < loss s lam a b c := by
  have hpos : 0 < lam/4 * radiusSq a b c := mul_pos (by linarith) hn
  have hgap := local_gap s lam a b c hl ha
  linarith

/-- Same objective, same effective computation, a coordinated finite proposal. -/
theorem coordinated_proposal (s lam r : ℝ) (hr : 0 < r)
    (hfit : s = r^3) (hbetter : 3*lam < r^4) :
    loss s lam r r r < loss s lam 0 0 0 := by
  rw [origin_value, hfit]
  unfold loss
  have hp := mul_pos (sq_pos_of_ne_zero (ne_of_gt hr)) (sub_pos.mpr hbetter)
  nlinarith

theorem concrete_escape : loss 1 (1/10) 1 1 1 < loss 1 (1/10) 0 0 0 := by
  norm_num [loss]

/-- Symmetric gradient-flow vector field; derivative and ODE interpretation
    are analytical, while these scalar inequalities are formal. -/
def flow (s lam r : ℝ) : ℝ := r * (s*r-r^4-lam)

theorem symmetric_flow_negative (s lam r : ℝ) (hr : 0 < r)
    (htrap : s*r < lam) : flow s lam r < 0 := by
  unfold flow
  apply mul_neg_of_pos_of_neg hr
  nlinarith [sq_nonneg (r^2)]

/-- Discrete GD has a contraction in the sufficient symmetric basin. -/
def update (s lam eta r : ℝ) : ℝ := r + eta * flow s lam r

theorem contraction (s lam eta r R : ℝ)
    (hs : 0 ≤ s) (he : 0 ≤ eta) (hr : 0 ≤ r) (hR : r ≤ R)
    (hstep : eta*lam ≤ 1) (hfit : r^3 ≤ s)
    (hmargin : s*R < lam) :
    0 ≤ update s lam eta r ∧
    update s lam eta r ≤ (1-eta*(lam-s*R))*r := by
  have heR : s*r ≤ s*R := mul_le_mul_of_nonneg_left hR hs
  have hsignal : 0 ≤ r*(s-r^3) := mul_nonneg hr (sub_nonneg.mpr hfit)
  have hc : 0 ≤ 1-eta*lam+eta*(r*(s-r^3)) := by
    linarith [mul_nonneg he hsignal]
  have hupper : s*r-r^4-lam ≤ s*R-lam := by
    nlinarith [sq_nonneg (r^2)]
  constructor
  · calc
      0 ≤ r*(1-eta*lam+eta*(r*(s-r^3))) := mul_nonneg hr hc
      _ = update s lam eta r := by unfold update flow; ring
  · have hmul := mul_le_mul_of_nonneg_left hupper he
    have hmul2 := mul_le_mul_of_nonneg_right hmul hr
    unfold update flow
    nlinarith

/-- Exact critical signal threshold along the balanced nonnegative branch.
    Write lam=t^4 with t>0. The quartic has a double zero at r=t. -/
theorem quartic_certificate (t r : ℝ) (ht : 0 ≤ t) (hr : 0 ≤ r) :
    0 ≤ r^4-4*t^3*r+3*t^4 := by
  have hq : 0 ≤ r^2+2*t*r+3*t^2 := by positivity
  calc
    0 ≤ (r-t)^2*(r^2+2*t*r+3*t^2) := mul_nonneg (sq_nonneg _) hq
    _ = r^4-4*t^3*r+3*t^4 := by ring

theorem balanced_below_threshold (s t r : ℝ)
    (ht : 0 ≤ t) (hr : 0 ≤ r) (hs : s ≤ 2*t^3) :
    loss s (t^4) 0 0 0 ≤ loss s (t^4) r r r := by
  have hq := quartic_certificate t r ht hr
  have hsr := mul_le_mul_of_nonneg_right hs hr
  have h : 0 ≤ r^4-2*s*r+3*t^4 := by linarith
  have hp := mul_nonneg (sq_nonneg r) h
  unfold loss
  nlinarith

/-- Above the threshold one finite proposal, r=t, beats zero. -/
theorem balanced_above_threshold (s t : ℝ) (ht : 0 < t)
    (hs : 2*t^3 < s) :
    loss s (t^4) t t t < loss s (t^4) 0 0 0 := by
  have hp := mul_pos (pow_pos ht 3) (sub_pos.mpr hs)
  unfold loss
  nlinarith

theorem balanced_at_threshold (t : ℝ) :
    loss (2*t^3) (t^4) t t t = loss (2*t^3) (t^4) 0 0 0 := by
  unfold loss
  ring


/-- An exact sum-of-squares certificate, valid on the half-space ab>=0. -/
theorem four_term_of_nonneg (t a b c : ℝ) (hab : 0 ≤ a*b) :
    0 ≤ (a*b*c)^2+t^4*(a^2+b^2+c^2)-4*t^3*(a*b*c) := by
  have hp : 0 ≤ 2*t^2*(a*b) := by positivity
  calc
    0 ≤ (t^2*a-t^2*b)^2+(a*b*c-t^2*c)^2+
        2*t^2*(a*b)*(c-t)^2 := by
      exact add_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _))
        (mul_nonneg hp (sq_nonneg _))
    _ = _ := by ring

/-- Sign flips of two factors preserve the objective and cover every triple. -/
theorem four_term_certificate (t a b c : ℝ) :
    0 ≤ (a*b*c)^2+t^4*(a^2+b^2+c^2)-4*t^3*(a*b*c) := by
  by_cases hab : 0 ≤ a*b
  · exact four_term_of_nonneg t a b c hab
  · have hpos : 0 ≤ (-a)*b := by nlinarith
    have hh := four_term_of_nonneg t (-a) b (-c) hpos
    nlinarith

/-- Exact global zero-optimality certificate, without a balanced-factor
    restriction or fractional powers. The regularizer is unchanged. -/
theorem global_zero_optimal (s t a b c : ℝ)
    (hs : 0 ≤ s) (ht : 0 ≤ t) (hcut : s ≤ 2*t^3) :
    loss s (t^4) 0 0 0 ≤ loss s (t^4) a b c := by
  by_cases hp : 0 ≤ a*b*c
  · have hh := four_term_certificate t a b c
    have hm := mul_nonneg (sub_nonneg.mpr hcut) hp
    unfold loss
    nlinarith
  · have hn : 0 ≤ -(a*b*c) := by linarith
    have hm := mul_nonneg hs hn
    have hreg : 0 ≤ t^4*(a^2+b^2+c^2) := by positivity
    unfold loss
    nlinarith [sq_nonneg (a*b*c)]

/-- The objective gap at the explicit coordinated proposal r=t. -/
theorem proposal_gap (s t : ℝ) :
    loss s (t^4) 0 0 0 - loss s (t^4) t t t =
      t^3*(s-2*t^3) := by
  unfold loss
  ring

/-- A feature can be favoured by the global objective, yet be suppressed
    at a small symmetric initialization. No sampling noise is involved. -/
theorem optimisation_not_objective_failure (s t r : ℝ)
    (ht : 0 < t) (hr : 0 < r) (hcut : 2*t^3 < s)
    (htrap : s*r < t^4) :
    loss s (t^4) t t t < loss s (t^4) 0 0 0 ∧
      flow s (t^4) r < 0 :=
  ⟨balanced_above_threshold s t ht hcut,
   symmetric_flow_negative s (t^4) r hr htrap⟩

end SelfAbstraction.Tractability
