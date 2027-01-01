import JointAdmission

/-! No assumption that the graph or its activation is linear. We clear the
denominator of the output midpoint by working with *twice* the prediction.
Any pair of functions can be the two possible outputs of the same graph. -/
namespace JointAdmission
variable {I : Type}

/-- Sum of squared errors in the two indistinguishable worlds, scaled by 4. -/
def worlds (rows : List I) (p m q2 : I → Int) : Int :=
  sq rows (fun i => 2*p i - q2 i) + sq rows (fun i => 2*m i - q2 i)

theorem midpoint_identity (rows : List I) (p m q2 : I → Int) :
    worlds rows p m q2 =
    2 * sq rows (fun i => p i - m i) +
    2 * sq rows (fun i => (p i + m i) - q2 i) := by
  unfold worlds sq
  induction rows with
  | nil => simp [dot]
  | cons i rows ih =>
    have two : ∀ t : Int, 2*t=t+t := by intro t; omega
    simp only [dot, two, Int.sub_mul, Int.mul_sub, Int.add_mul, Int.mul_add,
      Int.mul_comm (m i) (p i)] at ih ⊢
    omega

theorem sq_zero (rows : List I) : sq rows (fun _ => 0) = 0 := by
  unfold sq
  induction rows with
  | nil => rfl
  | cons i rows ih => simp [dot, ih]

theorem oracle_midpoint (rows : List I) (p m q2 : I → Int) :
    worlds rows p m (fun i => p i + m i) ≤ worlds rows p m q2 := by
  rw [midpoint_identity, midpoint_identity]
  have nz := energy_nonnegative rows (fun i => p i + m i - q2 i)
  simp only [Int.sub_self, sq_zero]
  omega

/-- A learned prediction improves over the baseline iff it is closer to
the output midpoint than the baseline is. The unobservable odd part drops out. -/
theorem transport_criterion (rows : List I) (p m base2 learned2 : I → Int) :
    worlds rows p m learned2 < worlds rows p m base2 ↔
    sq rows (fun i => p i + m i - learned2 i) <
    sq rows (fun i => p i + m i - base2 i) := by
  rw [midpoint_identity, midpoint_identity]
  constructor <;> intro h <;> omega

/-- Whenever the predictor chooses a sign-blind output, one of the two
possible worlds has at least the midpoint error. The midpoint attains it. -/
theorem midpoint_minimax (rows : List I) (p m q2 : I → Int) :
    sq rows (fun i => p i - m i) ≤ sq rows (fun i => 2*p i - q2 i) ∨
    sq rows (fun i => p i - m i) ≤ sq rows (fun i => 2*m i - q2 i) := by
  have identity := midpoint_identity rows p m q2
  have nz := energy_nonnegative rows (fun i => p i + m i - q2 i)
  unfold worlds at identity
  omega

theorem midpoint_attains (rows : List I) (p m : I → Int) :
    sq rows (fun i => 2*p i - (p i+m i)) = sq rows (fun i => p i-m i) ∧
    sq rows (fun i => 2*m i - (p i+m i)) = sq rows (fun i => p i-m i) := by
  have same : (fun i => 2*p i - (p i + m i)) = (fun i => p i - m i) := by
    funext i
    omega
  rw [same]
  have eq := midpoint_identity rows p m (fun i => p i + m i)
  unfold worlds at eq
  rw [same] at eq
  simp only [Int.sub_self, sq_zero] at eq
  constructor
  · rfl
  · omega

theorem post_additive (b z : Int) : (b+z) + (b-z) = 2*b := by omega

theorem pre_square (b z : Int) :
    (b+z)*(b+z) + (b-z)*(b-z) = 2*(b*b + z*z) := by
  simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub]
  omega

theorem shared_even_is_useful (rows : List I) (p m base : I → Int)
    (curved : 0 < sq rows (fun i => p i + m i - 2*base i)) :
    worlds rows p m (fun i => p i + m i) <
    worlds rows p m (fun i => 2*base i) := by
  rw [transport_criterion]
  simpa only [Int.sub_self, sq_zero] using curved

#print axioms midpoint_identity
#print axioms oracle_midpoint
#print axioms transport_criterion
#print axioms midpoint_minimax
#print axioms midpoint_attains
#print axioms pre_square
#print axioms post_additive
#print axioms shared_even_is_useful
end JointAdmission
