import Attribution

/- Two operations on a common, uncalibrated clock. The clock may differ
   between possible worlds. It has positive integer gain (at least one
   observed tick per true unit) and arbitrary shared intercept. -/
namespace NativeClock
open Attribution

def Raw (a b r s t : Int) :=
  ∃ k c : Int, 1 ≤ k ∧
    (k*a + c - r ≤ s ∧ s ≤ k*a + c + r) ∧
    (k*b + c - r ≤ t ∧ t ≤ k*b + c + r)

def Allowed (d r z : Int) :=
  ∃ k : Int, 1 ≤ k ∧ k*d - 2*r ≤ z ∧ z ≤ k*d + 2*r

/-- No information is lost by reducing the record to its difference.
    Construct the intercept for any choice of the second reading. -/
theorem difference (a b r s t : Int) (hr : 0 ≤ r) :
    Raw a b r s t ↔ Allowed (a-b) r (s-t) := by
  constructor
  · rintro ⟨k,c,hk,ha,hb⟩
    refine ⟨k,hk,?_⟩
    rw [Int.mul_sub]
    omega
  · rintro ⟨k,hk,h⟩
    rw [Int.mul_sub] at h
    exact ⟨k,max (s-k*a-r) (t-k*b-r),hk,by omega⟩

def Distinct (a b r : Int) :=
  (0 ≤ a ∧ b ≤ 0 ∧ 4*r < a-b) ∨ (0 ≤ b ∧ a ≤ 0 ∧ 4*r < b-a)

private theorem grow (k a : Int) (hk : 1 ≤ k) (ha : 0 ≤ a) : a ≤ k*a := by
  have h := Int.mul_le_mul_of_nonneg_right hk ha
  rw [Int.one_mul] at h
  exact h

private theorem shrink (k a : Int) (hk : 1 ≤ k) (ha : a ≤ 0) : k*a ≤ a := by
  have h := grow k (-a) hk (by omega)
  rw [Int.mul_neg] at h
  omega

/-- Equal signs can be matched by rescaling. Across zero the closest
    attainable predictions occur at the smallest allowed gains. -/
theorem disjoint (a b r : Int) (hr : 0 ≤ r) :
    (¬ ∃ z, Allowed a r z ∧ Allowed b r z) ↔ Distinct a b r := by
  constructor
  · intro h
    have pos : ¬ (0 < a ∧ 0 < b) := by
      intro hab
      apply h
      refine ⟨a*b, ⟨b,by omega,?_⟩, ⟨a,by omega,by omega⟩⟩
      rw [Int.mul_comm b a]
      omega
    have neg : ¬ (a < 0 ∧ b < 0) := by
      intro hab
      apply h
      refine ⟨-(a*b), ⟨-b,by omega,?_⟩, ⟨-a,by omega,?_⟩⟩
      · rw [Int.neg_mul, Int.mul_comm b a]
        omega
      · rw [Int.neg_mul]
        omega
    apply Classical.byContradiction
    intro no
    unfold Distinct at no
    apply h
    refine ⟨max (a-2*r) (b-2*r), ⟨1,by decide,?_⟩, ⟨1,by decide,?_⟩⟩ <;>
      rw [Int.one_mul] <;> omega
  · rintro sep ⟨z,⟨k,hk,ka⟩,⟨j,hj,jb⟩⟩
    rcases sep with ⟨ha,hb,far⟩ | ⟨hb,ha,far⟩
    · have := grow k a hk ha
      have := shrink j b hj hb
      omega
    · have := shrink k a hk ha
      have := grow j b hj hb
      omega

variable {W L : Type}

/-- a and b are predicted represent-minus-run costs for two settings.
    Include every admissible implementation nuisance in W. Only the native
    label needs to be recovered. The result is for guaranteed identification. -/
theorem clock_iff (label : W → L) (a b : W → Int) (r : Int) (hr : 0 ≤ r) :
    CanTell (fun w (y : Int × Int) => Raw (a w) (b w) r y.1 y.2) label ↔
    ∀ u v, label u ≠ label v → Distinct (a u - b u) (a v - b v) r := by
  rw [criterion]
  constructor
  · intro h u v ne
    apply (disjoint _ _ _ hr).mp
    rintro ⟨z,hu,hv⟩
    apply ne
    exact h u v (z,0) ((difference _ _ _ z 0 hr).mpr (by simpa using hu))
      ((difference _ _ _ z 0 hr).mpr (by simpa using hv))
  · intro h u v y hu hv
    apply Classical.byContradiction
    intro ne
    exact (disjoint _ _ _ hr).mpr (h u v ne)
      ⟨y.1-y.2,(difference _ _ _ _ _ hr).mp hu,(difference _ _ _ _ _ hr).mp hv⟩

/-- Setting an arbitrary positive gain to one would incorrectly license this
    comparison. Doubling a smaller positive contrast can mimic the other. -/
example : ¬ Distinct 10 20 0 := by unfold Distinct; omega

#print axioms difference
#print axioms disjoint
#print axioms clock_iff
end NativeClock
