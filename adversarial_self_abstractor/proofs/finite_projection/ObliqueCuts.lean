/-
A finite representation can be a tuple of any projections. Its values
need only decidable equality. Scalar acceptance intervals use integer
ticks (clear denominators for a finite rational problem).
-/
namespace ObliqueCuts
variable {X C : Type}

private def peak (f : X → Int) : List X → Int
  | [] => 0
  | [x] => f x
  | x :: y :: xs => max (f x) (peak f (y :: xs))

private theorem peak_spec (f : X → Int) (xs : List X) (hne : xs ≠ []) :
    (∃ z ∈ xs, peak f xs = f z) ∧ ∀ z ∈ xs, f z ≤ peak f xs := by
  induction xs with
  | nil => exact False.elim (hne rfl)
  | cons x xs ih =>
    cases xs with
    | nil =>
      refine ⟨⟨x, List.mem_cons_self, rfl⟩, ?_⟩
      intro z hz
      rw [List.mem_singleton] at hz
      subst z
      exact Int.le_refl _
    | cons y ys =>
      obtain ⟨⟨u, hu, he⟩, ha⟩ := ih (by intro h; cases h)
      rw [peak]
      constructor
      · rcases Int.le_total (f x) (peak f (y :: ys)) with h | h
        · exact ⟨u, List.mem_cons_of_mem x hu, (Int.max_eq_right h).trans he⟩
        · exact ⟨x, List.mem_cons_self, Int.max_eq_left h⟩
      · intro z hz
        rcases List.mem_cons.mp hz with heq | hm
        · subst z
          exact Int.le_max_left _ _
        · exact Int.le_trans (ha z hm) (Int.le_max_right _ _)

variable [DecidableEq C]

def decode (rows : List X) (cut : X → C) (lo : X → Int) (c : C) :=
  peak lo (rows.filter fun x => decide (cut x = c))

/-- Every lower end is at most every upper end within each cell.
    In particular the code need not distinguish two compatible tasks. -/
theorem intervals_iff (rows : List X) (cut : X → C) (lo hi : X → Int) :
    (∃ d : C → Int, ∀ x ∈ rows, lo x ≤ d (cut x) ∧ d (cut x) ≤ hi x) ↔
    (∀ x ∈ rows, ∀ y ∈ rows, cut x = cut y → lo x ≤ hi y) := by
  constructor
  · rintro ⟨d, hd⟩ x hx y hy he
    have h := (hd x hx).1
    rw [he] at h
    exact Int.le_trans h (hd y hy).2
  · intro h
    refine ⟨decode rows cut lo, ?_⟩
    intro y hy
    let cell := rows.filter fun x => decide (cut x = cut y)
    have mem : y ∈ cell := List.mem_filter.mpr ⟨hy, decide_eq_true rfl⟩
    have ne : cell ≠ [] := by
      intro he
      rw [he] at mem
      exact List.not_mem_nil mem
    obtain ⟨⟨z,hz,he⟩, ha⟩ := peak_spec lo cell ne
    obtain ⟨hm, hc⟩ := List.mem_filter.mp hz
    refine ⟨ha y mem, ?_⟩
    change peak lo cell ≤ hi y
    rw [he]
    exact h z hm y hy (of_decide_eq_true hc)

/-- The ordered pairs include both directions. The inequality on the
    right is exactly the 2e test, including the equality boundary. -/
theorem scalar_iff (rows : List X) (cut : X → C) (f : X → Int) (e : Nat) :
    (∃ d : C → Int, ∀ x ∈ rows, f x - e ≤ d (cut x) ∧ d (cut x) ≤ f x + e) ↔
    (∀ x ∈ rows, ∀ y ∈ rows, cut x = cut y → f x ≤ f y + 2 * (e : Int)) := by
  rw [intervals_iff rows cut (fun x => f x - e) (fun x => f x + e)]
  have shift (a b t : Int) : a - t ≤ b + t ↔ a ≤ b + 2*t := by
    rw [← Int.add_le_add_iff_right t (a := a-t) (b := b+t), Int.sub_add_cancel,
        Int.add_assoc, Int.two_mul]
  simp only [shift]

#print axioms intervals_iff
#print axioms scalar_iff
end ObliqueCuts
