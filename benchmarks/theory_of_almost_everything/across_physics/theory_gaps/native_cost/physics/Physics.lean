import Attribution

namespace Physics
open Attribution

/-- If both descriptions are interchangeable for every permitted setting
    (including any accessible resource meters), adaptive processing of the
    full exact response provides no label. -/
theorem recoding {E Y : Type} (answer : Bool → E → Y)
    (same : ∀ p, answer false p = answer true p) :
    ¬ CanTell (fun w r => answer w = r) id := by
  intro h
  have eq : false = true := (criterion _ _).mp h false true _ (funext same) rfl
  contradiction

/-- A common compiler depending only on a decoded object assigns identical
    costs even to differently encoded winners. -/
theorem common {P Q : Type} (decode : P → Q) (charged : Q → Nat) (a b : P)
    (same : decode a = decode b) :
    charged (decode a) = charged (decode b) := congrArg charged same

/-- Comparing whole archives. A new shared decoder cancels, an extra fee
    for the third template that reaches one byte removes its strict win. -/
theorem archive (commonFee a b : Nat) :
    commonFee + 2114 + b < commonFee + 2115 + a ↔ b ≤ a := by omega

/-- Sample at relative coordinates -a, 0, b. Keep the interpolation residual
    multiplied by (a+b), to make the entire calculation integral. -/
def curv (a b l m h : Int) := b*(m-l) + a*(m-h)

theorem affine (a b l m h c s : Int) :
    curv a b (l+c-a*s) (m+c) (h+c+b*s) = curv a b l m h := by
  have hl : m+c-(l+c-a*s) = m-l+a*s := by omega
  have hh : m+c-(h+c+b*s) = m-h-b*s := by omega
  unfold curv
  rw [hl, hh, Int.mul_add, Int.mul_sub a (m-h) (b*s),
      ← Int.mul_assoc b a s, Int.mul_comm b a, Int.mul_assoc a b s]
  omega

/-- A line through two arbitrary integer readings u,v. Intercept and slope
    are represented with a common positive denominator d (the span). -/
theorem two_fit (u v d : Int) (hd : 0 < d) :
    ∃ c s : Int, 0 < d ∧ c = d*u ∧ c + d*s = d*v := by
  exact ⟨d*u,v-u,hd,rfl,by rw [Int.mul_sub]; omega⟩

/-- The exact symmetric error bound is attained when both endpoints err
    in the opposite direction from the middle. -/
theorem bounded (a b r l m h : Int) (ha : 0 < a) (hb : 0 < b)
    (hl : -r ≤ l ∧ l ≤ r) (hm : -r ≤ m ∧ m ≤ r) (hh : -r ≤ h ∧ h ≤ r) :
    -(2*((a+b)*r)) ≤ curv a b l m h ∧ curv a b l m h ≤ 2*((a+b)*r) := by
  have x := Int.mul_le_mul_of_nonneg_left (show m-l ≤ r+r by omega) (show 0 ≤ b by omega)
  have y := Int.mul_le_mul_of_nonneg_left (show m-h ≤ r+r by omega) (show 0 ≤ a by omega)
  have z := Int.mul_le_mul_of_nonneg_left (show -(r+r) ≤ m-l by omega) (show 0 ≤ b by omega)
  have t := Int.mul_le_mul_of_nonneg_left (show -(r+r) ≤ m-h by omega) (show 0 ≤ a by omega)
  simp only [Int.mul_neg, Int.mul_add, Int.add_mul, curv] at x y z t ⊢
  omega

theorem attained (a b r : Int) :
    curv a b (-r) r (-r) = 2*((a+b)*r) := by
  simp only [curv, Int.sub_neg, Int.mul_add, Int.add_mul]
  omega

/-- For closed interval predictions in the normalized contrast, error r
    per individual height gives radius 2r. This is an exact criterion for
    the interval model. It does not assert that a finite grid encloses nature. -/
theorem gap (lo hi r : Int) (ordered : lo ≤ hi) (hr : 0 ≤ r) :
    (¬ ∃ y : Int, -2*r ≤ y ∧ y ≤ 2*r ∧ lo-2*r ≤ y ∧ y ≤ hi+2*r)
    ↔ 4*r < lo ∨ hi < -4*r := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro overlap
    exact h ⟨max (-2*r) (lo-2*r), by omega⟩
  · rintro far ⟨y,hy⟩
    omega

#print axioms recoding
#print axioms common
#print axioms archive
#print axioms affine
#print axioms two_fit
#print axioms bounded
#print axioms attained
#print axioms gap
end Physics
