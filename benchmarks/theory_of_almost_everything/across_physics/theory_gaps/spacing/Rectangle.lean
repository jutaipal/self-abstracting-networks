import Std

namespace Spacing

/-- All measurable information in this experiment is in the readout.
Any shared record across distinct origins rules out a perfect decoder. -/
theorem alias {W R : Type} (read : W → R) (origin : W → Bool)
    (a b : W) (e : read a = read b) (d : origin a ≠ origin b) :
    ¬ ∃ decode : R → Bool, ∀ w, decode (read w) = origin w := by
  rintro ⟨decode,h⟩
  exact d ((h a).symm.trans ((congrArg decode e).trans (h b)))

def closes (a b c d : Int) := a-b-c+d = 0

/-- Literally identical multisets. Permuting only the edge assignments can
    make the identity false even with positive, distinct measurements. -/
theorem lost :
    List.Perm [5,8,4,7] [5,8,7,(4:Int)] ∧ closes 5 8 4 7 ∧ ¬ closes 5 8 7 4 := by
  exact ⟨List.Perm.cons 5 (List.Perm.cons 8 (List.Perm.swap 7 4 [])),by unfold closes; decide,by unfold closes; decide⟩

/-- Exact characterization. An endpoint difference representation and an
    affine surface sampled at the four corners have identical readings. -/
theorem characterize (a b c d : Int) :
    closes a b c d ↔ ∃ i j k l : Int, a=k-i ∧ b=l-i ∧ c=k-j ∧ d=l-j := by
  unfold closes
  constructor
  · intro h
    exact ⟨0,a-c,a,b,by omega⟩
  · rintro ⟨i,j,k,l,h1,h2,h3,h4⟩
    omega

theorem affine (a b c d : Int) :
    closes a b c d ↔ ∃ u v w : Int, a=u ∧ b=u+v ∧ c=u+w ∧ d=u+v+w := by
  unfold closes
  constructor
  · intro h
    exact ⟨a,b-a,c-a,by omega⟩
  · rintro ⟨u,v,w,h1,h2,h3,h4⟩
    omega

/-- No other linear identity, including any supported on fewer edges,
    holds for all independent endpoint assignments. -/
theorem only_identity (a b c d : Int)
    (h : ∀ i j k l : Int, a*(k-i)+b*(l-i)+c*(k-j)+d*(l-j)=0) :
    b = -a ∧ c = -a ∧ d = a := by
  have x := h 1 0 0 0
  have y := h 0 0 1 0
  have z := h 0 0 0 1
  simp at x y z
  omega

/-- If the four edge errors are bounded by r, the held-out error
    lies in the closed interval [-4r,4r]. -/
theorem tolerance (a b c d x y z t r : Int) (h : closes a b c d)
    (A : -r ≤ x-a ∧ x-a ≤ r) (B : -r ≤ y-b ∧ y-b ≤ r)
    (C : -r ≤ z-c ∧ z-c ≤ r) (D : -r ≤ t-d ∧ t-d ≤ r) :
    -4*r ≤ t-(y+z-x) ∧ t-(y+z-x) ≤ 4*r := by
  unfold closes at h
  omega

def win (x y z : Int) : Int := if x<y ∧ x<z then 1 else 0

/-- Under exchangeability the three pairings have equal mass.
    Ties count as failures. This does not assume Gaussian residuals. -/
theorem at_most_one (x y z : Int) :
    win x y z + win y x z + win z x y ≤ 1 := by
  unfold win
  split <;> split <;> split <;> omega

#print axioms alias
#print axioms lost
#print axioms characterize
#print axioms affine
#print axioms only_identity
#print axioms tolerance
#print axioms at_most_one
end Spacing
