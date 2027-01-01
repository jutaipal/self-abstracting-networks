import Std

/- A signed measurement is modelled as a difference of potentials in
   integer ticks of a fixed transformed coordinate. No numerical data
   or physical coordinate transform is used in these proofs. -/
namespace Closure
variable {V : Type} {E : V → V → Prop} {x y z : V}

inductive Walk (E : V → V → Prop) (x : V) : V → Nat → Prop where
  | stay : Walk E x x 0
  | step {y z n} : Walk E x y n → (E y z ∨ E z y) → Walk E x z (n+1)

def Linked (E : V → V → Prop) (x y : V) := ∃ n, Walk E x y n
def gap (f : V → Int) (a b : V) := f b - f a
def Fits (E : V → V → Prop) (w : V → V → Int) (f : V → Int) :=
  ∀ a b, E a b → gap f a b = w a b

theorem across (link : Linked E x y) (edge : E y z ∨ E z y) :
    Linked E x z := by
  obtain ⟨n,p⟩ := link
  exact ⟨n+1,Walk.step p edge⟩

theorem same_gap {w : V → V → Int} {f g : V → Int}
    (a : Fits E w f) (b : Fits E w g) (link : Linked E x y) :
    gap f x y = gap g x y := by
  obtain ⟨n,p⟩ := link
  induction p with
  | stay => simp [gap]
  | @step i j n _ edge ih =>
    have h : gap f i j = gap g i j := by
      rcases edge with e|e
      · exact (a i j e).trans (b i j e).symm
      · have eq := (a j i e).trans (b j i e).symm
        unfold gap at *
        omega
    unfold gap at *
    omega

-- Move one connected component by any integer number of ticks. Only
-- reachability decisions from one vertex are required.
def lift (E : V → V → Prop) (x : V) [DecidablePred (Linked E x)]
    (f : V → Int) (d : Int) (v : V) := f v + if Linked E x v then d else 0

theorem lift_fits [DecidablePred (Linked E x)] {w : V → V → Int} {f : V → Int}
    (a : Fits E w f) (d : Int) : Fits E w (lift E x f d) := by
  intro i j edge
  have iff_ij : Linked E x i ↔ Linked E x j :=
    ⟨fun p => across p (.inl edge),fun p => across p (.inr edge)⟩
  rw [← a i j edge]
  unfold gap lift
  by_cases hi : Linked E x i
  · simp [hi,iff_ij.mp hi]
    omega
  · simp [hi,mt iff_ij.mpr hi]

theorem any_gap [DecidablePred (Linked E x)] {w : V → V → Int} {f : V → Int}
    (a : Fits E w f) (free : ¬ Linked E x y) (t : Int) :
    ∃ g, Fits E w g ∧ gap g x y = t := by
  refine ⟨lift E x f (gap f x y - t), lift_fits a _, ?_⟩
  have self : Linked E x x := ⟨0,Walk.stay⟩
  simp only [gap,lift,if_pos self,if_neg free]
  omega

theorem forced_iff [DecidablePred (Linked E x)] {w : V → V → Int}
    {f : V → Int} (a : Fits E w f) :
    (∀ g, Fits E w g → gap f x y = gap g x y) ↔ Linked E x y := by
  constructor
  · intro only
    by_cases ok : Linked E x y
    · exact ok
    · obtain ⟨g,b,h⟩ := any_gap a ok (gap f x y + 1)
      have clash := (only g b).trans h
      omega
  · exact fun ok _ b => same_gap a b ok

-- A deterministic tolerance applies in the transformed coordinate. Error
-- bounds on differences of two admitted fits can grow with path length.
def Within (E : V → V → Prop) (w : V → V → Int) (f : V → Int) (e : Int) :=
  ∀ a b, E a b → w a b - e ≤ gap f a b ∧ gap f a b ≤ w a b + e

theorem path_bound {w : V → V → Int} {f g : V → Int} {e : Int} {k : Nat}
    (a : Within E w f e) (b : Within E w g e) (p : Walk E x y k) :
    -(k*(2*e) : Int) ≤ gap f x y - gap g x y ∧
    gap f x y - gap g x y ≤ (k*(2*e) : Int) := by
  induction p with
  | stay => simp [gap]
  | @step i j n _ edge ih =>
    have h : -(2*e) ≤ gap f i j - gap g i j ∧ gap f i j - gap g i j ≤ 2*e := by
      rcases edge with e'|e'
      · have u := a i j e'
        have v := b i j e'
        constructor <;> omega
      · have u := a j i e'
        have v := b j i e'
        unfold gap at *
        constructor <;> omega
    simp only [Int.natCast_add, Int.add_mul, Int.one_mul, Int.natCast_one]
    have telescopes : gap f x j - gap g x j =
        (gap f x i - gap g x i) + (gap f i j - gap g i j) := by
      unfold gap
      omega
    rw [telescopes,Int.neg_add]
    exact ⟨Int.add_le_add ih.1 h.1,Int.add_le_add ih.2 h.2⟩

end Closure

#print axioms Closure.across
#print axioms Closure.same_gap
#print axioms Closure.lift_fits
#print axioms Closure.any_gap
#print axioms Closure.forced_iff
#print axioms Closure.path_bound
