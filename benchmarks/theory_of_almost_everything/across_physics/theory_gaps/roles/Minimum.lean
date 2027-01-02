import Observer

namespace Roles
variable {V : Type}

/-- On a simple directed menu without opposite pairs, two readings
    always admit an exact graph fit. Even signed values are allowed. -/
theorem two_fit (a b c d : V) (x y : Int) (ab : a ≠ b) (cd : c ≠ d)
    (different : a = c → b = d → False) (noReverse : a = d → b = c → False) :
    ∃ p : V → Int, p b - p a = x ∧ p d - p c = y := by
  classical
  let f := fun i : V => if i = b then x else (0 : Int)
  have hx : f b - f a = x := by simp [f,ab]
  by_cases free : c ≠ a ∧ c ≠ b
  · refine ⟨fun i => if i = c then f d - y else f i, ?_⟩
    simp [Ne.symm free.1, Ne.symm free.2, Ne.symm cd, hx]
    omega
  · have far : d ≠ a ∧ d ≠ b := by
      constructor
      · intro e
        apply free
        exact ⟨fun h => cd (h.trans e.symm),fun h => noReverse e.symm h.symm⟩
      · intro e
        apply free
        exact ⟨fun h => different h.symm e.symm,fun h => cd (h.trans e.symm)⟩
    refine ⟨fun i => if i = d then f c + y else f i, ?_⟩
    simp [Ne.symm far.1,Ne.symm far.2,cd,hx]
    omega

/-- Adding the first two legs and subtracting the direct transition
    leaves the role difference at b, without any endpoint calibration. -/
def edge (p d : V → Int) (a b : V) := p b - p a + d b

theorem triangle (p d : V → Int) (a b c : V) :
    edge p d a b + edge p d b c - edge p d a c = d b := by
  unfold edge
  omega

theorem diamond (p d : V → Int) (a b c z : V) (bias : Int) :
    (edge p d a b + bias) + (edge p d b z + bias) -
    (edge p d a c + bias) - (edge p d c z + bias) = d b - d c := by
  unfold edge
  omega

theorem chain (p d : V → Int) (a b c z : V) :
    edge p d a b + edge p d b c + edge p d c z - edge p d a z = d b + d c := by
  unfold edge
  omega

theorem common_shift (p : V → Int) (a b : V) (k : Int) :
    edge p (fun _ => k) a b - k = edge p (fun _ => 0) a b := by
  dsimp only [edge]
  omega

/-- Exact error set of a three-edge loop. The minus sign on the last
    error is immaterial because the intervals are symmetric. -/
def Band (r x : Int) := -r ≤ x ∧ x ≤ r

theorem band_split (r s t : Int) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    Band (r+s) t ↔ ∃ x, Band r x ∧ Band s (t-x) := by
  unfold Band
  constructor
  · intro h
    exact ⟨max (-r) (t-s),by omega⟩
  · rintro ⟨x,a,b⟩
    omega

/-- x,y,z are the observed values. The two free true legs u,v
    determine the third by the assumed role gap. -/
def Compatible (r s t gap x y z : Int) :=
  ∃ u v, Band r (x-u) ∧ Band s (y-v) ∧ Band t (z-(u+v-gap))

theorem compatible_iff (r s t gap x y z : Int) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (ht : 0 ≤ t) :
    Compatible r s t gap x y z ↔ Band (r+s+t) (x+y-z-gap) := by
  constructor
  · unfold Compatible Band
    rintro ⟨u,v,a,b,c⟩
    omega
  · intro h
    obtain ⟨w,hw,c⟩ := (band_split _ _ _ (by omega : 0 ≤ r+s) ht).mp h
    obtain ⟨u,a,b⟩ := (band_split _ _ _ hr hs).mp hw
    refine ⟨x-u,y-(w-u),?_⟩
    unfold Band at *
    omega

theorem sharp (r s t gap : Int) (hr : 0 ≤ r) (hs : 0 ≤ s) (ht : 0 ≤ t) :
    (∃ x y z, Compatible r s t 0 x y z ∧ Compatible r s t gap x y z) ↔
      Band (2*(r+s+t)) gap := by
  simp only [compatible_iff _ _ _ _ _ _ _ hr hs ht]
  unfold Band
  constructor
  · rintro ⟨x,y,z,a,b⟩
    omega
  · intro h
    exact ⟨max (-(r+s+t)) (gap-(r+s+t)),0,0,by omega⟩

/-- An unknown signed gap of at least m is separated from the graph
    precisely above the doubled error sum. Equality allows a tie. -/
theorem minimum_gap (r s t m : Int) (hr : 0 ≤ r) (hs : 0 ≤ s)
    (ht : 0 ≤ t) (hm : 0 ≤ m) :
    (∀ g, (m ≤ g ∨ g ≤ -m) →
     ¬ ∃ x y z, Compatible r s t 0 x y z ∧ Compatible r s t g x y z) ↔
    2*(r+s+t) < m := by
  simp only [sharp r s t _ hr hs ht, Band]
  constructor
  · intro h
    have := h m (Or.inl (by omega))
    omega
  · intro h g e
    omega

#print axioms two_fit
#print axioms triangle
#print axioms diamond
#print axioms chain
#print axioms common_shift
#print axioms band_split
#print axioms compatible_iff
#print axioms sharp
#print axioms minimum_gap
end Roles
