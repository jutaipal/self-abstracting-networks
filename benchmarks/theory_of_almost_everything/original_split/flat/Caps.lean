import Budget

/-! Same 64 labelled observations at all caps. The atom width is five bits.
    A system's individual cap counts all of its syntax. Total also counts
    separators. Invalid external labels cannot select a system. -/
namespace NonNested

def two : Book 3 :=
  .more (.atom 1 1) (.last (.gate .both (.atom 2 2) (.atom 0 0)))

theorem two_exact : Exact two := by
  intro x y
  exact (joint_spec 2).1 x y

def need (cap : Nat) : Nat := if cap < 12 then 3 else if cap < 19 then 2 else 1

/-- Below twelve bits no two atoms fit into a single term. Rounding
    must be applied to each individual system before summing capacity. -/
theorem small_terms (cap : Nat) (small : cap < 12)
    (b : Book 3) (h : b.fits .shortAnd 2 cap) : b.size ≤ b.systems := by
  have one (t : Term 3) (ht : t.bits .shortAnd 2 ≤ cap) : t.reads.length ≤ 1 := by
    have m := term_min .shortAnd 2 t
    change 7 * t.reads.length ≤ t.bits .shortAnd 2 + 2 at m
    omega
  unfold Book.size
  induction b with
  | last t => exact one t h
  | more t b ih =>
    obtain ⟨head,tail⟩ := h
    simp only [Book.reads,Book.systems,List.length_append]
    exact Nat.add_le_add (one t head) (ih tail)

/-- Any admissible book, including all Boolean shapes and off-diagonal atoms. -/
theorem necessary (cap total : Nat) (b : Book 3)
    (h : Admitted .shortAnd 2 cap total b) :
    5 ≤ cap ∧ need cap ≤ b.systems ∧ 18 + b.systems ≤ total := by
  obtain ⟨_,ex,fit,lim⟩ := h
  have t := book_min .shortAnd 2 b
  have s := cap_lower .shortAnd 2 cap b fit
  have a := atom_lower b ex
  obtain ⟨pos,sm⟩ := systems_range b
  change 7*b.size + 3*b.systems ≤ b.bits .shortAnd 2 + 3 + 2*b.systems at t
  change 7*b.size ≤ (cap+2)*b.systems at s
  have lo : 5 ≤ cap := by
    by_cases e : 5 ≤ cap
    · exact e
    have := Nat.mul_le_mul_right b.systems (show cap+2 ≤ 6 by omega)
    omega
  refine ⟨lo,?_,by omega⟩
  unfold need
  split
  · exact Nat.le_trans a (small_terms cap (by omega) b fit)
  · split
    · have := Nat.mul_le_mul_right b.systems (show cap+2 ≤ 20 by omega)
      omega
    · exact pos

/-- Concrete optimal expressions for all possible individual caps. -/
theorem attainable (cap : Nat) (h : 5 ≤ cap) :
    ∃ b : Book 3, Admitted .shortAnd 2 cap (18 + need cap) b ∧
      b.systems = need cap := by
  unfold need
  split
  · refine ⟨flatWitness 2,⟨by decide,(flat_optimum 2).2.1,?_,by decide⟩,rfl⟩
    exact ⟨h,h,h⟩
  · split
    · refine ⟨two,⟨by decide,two_exact,?_,by decide⟩,rfl⟩
      exact ⟨h,show 12 ≤ cap by omega⟩
    · refine ⟨jointWitness 2,⟨by decide,(joint_spec 2).1,?_,by decide⟩,rfl⟩
      exact show 19 ≤ cap by omega

theorem budget_iff (cap total : Nat) :
    (∃ b : Book 3, Admitted .shortAnd 2 cap total b) ↔
    5 ≤ cap ∧ 18 + need cap ≤ total := by
  constructor
  · rintro ⟨b,h⟩
    obtain ⟨lo,n,t⟩ := necessary cap total b h
    exact ⟨lo,by omega⟩
  · rintro ⟨lo,t⟩
    obtain ⟨b,⟨w,ex,fit,lim⟩,_⟩ := attainable cap lo
    exact ⟨b,w,ex,fit,Nat.le_trans lim t⟩

theorem unique_count_at_minimum (cap : Nat) (b : Book 3)
    (h : Admitted .shortAnd 2 cap (18 + need cap) b) :
    b.systems = need cap := by
  obtain ⟨_,n,t⟩ := necessary _ _ b h
  omega

/-- Both constraints matter. At cap 12 a budget of 19 fails, 20 forces
    two systems, and at 21 the strictly flat solution is also affordable. -/
theorem strict_window :
    (¬ ∃ b : Book 3, Admitted .shortAnd 2 12 19 b) ∧
    Admitted .shortAnd 2 12 20 two ∧
    (∀ b : Book 3, Admitted .shortAnd 2 12 20 b → b.systems = 2) ∧
    Admitted .shortAnd 2 12 21 (flatWitness 2) ∧
    Admitted .shortAnd 2 19 19 (jointWitness 2) := by
  refine ⟨?_,⟨by decide,two_exact,?_,by decide⟩,?_,
    ⟨by decide,(flat_optimum 2).2.1,?_,by decide⟩,
    ⟨by decide,(joint_spec 2).1,?_,by decide⟩⟩
  · rw [budget_iff]; decide
  · exact ⟨show 5 ≤ 12 by decide,Nat.le_refl _⟩
  · exact fun b h => unique_count_at_minimum 12 b h
  · have h : 5 ≤ 12 := by decide
    exact ⟨h,h,h⟩
  · exact Nat.le_refl 19

end NonNested
