import Split

/-!
A row is an observation or question. A column is an allowed local theory,
rule, or answer. An edge means that this theory meets the public requirement
on that row. This relation is primitive and need not be a numerical loss.
-/
namespace OriginalSplit

variable {X A Y : Type}

/-- A finite vocabulary and a deterministic dispatch. A free router measures
    coverage only. The separate tree experiment pays for its split instructions. -/
def Can (R : X → A → Prop) (k : Nat) : Prop :=
  ∃ (book : Fin k → A) (route : X → Fin k), ∀ x, R x (book (route x))

def Least (R : X → A → Prop) (k : Nat) : Prop :=
  Can R k ∧ ∀ j, Can R j → k ≤ j

def ByTag (q : X → Bool) (R : X → A → Prop) : Prop :=
  ∃ choose : Bool → A, ∀ x, R x (choose (q x))

theorem one_iff (R : X → A → Prop) :
    Can R 1 ↔ ∃ a, ∀ x, R x a := by
  constructor
  · rintro ⟨book,route,ok⟩
    refine ⟨book 0,fun x => ?_⟩
    have he : route x = 0 := Fin.ext (by omega)
    simpa [he] using ok x
  · rintro ⟨a,ha⟩
    exact ⟨fun _ => a,fun _ => 0,ha⟩

theorem tag_iff (q : X → Bool) (R : X → A → Prop) :
    ByTag q R ↔ ∀ b, ∃ a, ∀ x, q x = b → R x a := by
  constructor
  · rintro ⟨choose,h⟩ b
    refine ⟨choose b,fun x e => ?_⟩
    exact e ▸ h x
  · intro h
    obtain ⟨l,hl⟩ := h false
    obtain ⟨r,hr⟩ := h true
    refine ⟨fun b => if b then r else l,fun x => ?_⟩
    cases e : q x
    · exact hl x e
    · exact hr x e

theorem tag_two {q : X → Bool} {R : X → A → Prop} (h : ByTag q R) :
    Can R 2 := by
  obtain ⟨choose,ok⟩ := h
  refine ⟨fun i => choose (decide (i.val = 1)),fun x => if q x then 1 else 0,fun x => ?_⟩
  have := ok x
  cases e : q x <;> simp [e] at this ⊢ <;> exact this

/-- If all dispatch sees is one bit, adding further branches cannot rescue a
    cell with no common acceptable rule. -/
theorem more_cannot_repair {q : X → Bool} {R : X → A → Prop} {k : Nat}
    (book : Fin k → A) (route : Bool → Fin k) (h : ∀ x, R x (book (route (q x)))) :
    ByTag q R :=
  ⟨fun b => book (route b), h⟩

theorem exactly_two {q : X → Bool} {R : X → A → Prop} (x₀ : X) (h : ByTag q R) :
    Least R 2 ↔ ¬ ∃ a, ∀ x, R x a := by
  constructor
  · intro least single
    have := least.2 1 ((one_iff R).mpr single)
    omega
  · intro no
    refine ⟨tag_two h,?_⟩
    intro j works
    match j with
    | 0 =>
      obtain ⟨_,route,_⟩ := works
      exact Fin.elim0 (route x₀)
    | 1 => exact False.elim (no ((one_iff R).mp works))
    | _+2 => omega

/-- A criterion independent of any proposed routing. -/
theorem pair_iff (R : X → A → Prop) [∀ x a, Decidable (R x a)] :
    Can R 2 ↔ ∃ a b, ∀ x, R x a ∨ R x b := by
  constructor
  · rintro ⟨book,route,ok⟩
    refine ⟨book 0,book 1,fun x => ?_⟩
    have h : route x = 0 ∨ route x = 1 := by
      by_cases z : (route x).val = 0
      · exact .inl (Fin.ext z)
      · exact .inr (Fin.ext (by omega))
    rcases h with h | h
    · exact .inl (h ▸ ok x)
    · exact .inr (h ▸ ok x)
  · rintro ⟨a,b,h⟩
    apply tag_two (q := fun x => decide (R x b))
    refine ⟨fun i => if i then b else a,fun x => ?_⟩
    by_cases g : R x b
    · simp [g]
    · simpa [g] using (h x).resolve_right g

/-- Lower certificate for any k. Each pair of the k witness rows conflicts. -/
theorem witness_bound {R : X → A → Prop} {k j : Nat} (row : Fin k → X)
    (conflict : ∀ i l a, R (row i) a → R (row l) a → i = l)
    (cover : Can R j) : k ≤ j := by
  obtain ⟨book,route,ok⟩ := cover
  let pos := fun i => route (row i)
  have nd : ((List.finRange k).map pos).Nodup := by
    apply List.Pairwise.map pos _ (enumerate k).1
    intro i l ne he
    have hi := ok (row i)
    change R (row i) (book (pos i)) at hi
    rw [he] at hi
    exact ne (conflict i l _ hi (ok (row l)))
  have h := subset_bound nd (ys := List.finRange j) (fun i _ => (enumerate j).2 i)
  simpa using h

/-- Same first question (the Boolean coordinate) whatever the number of
    distinguishable answers required on the second coordinate. -/
def first (n : Nat) : Cut (Bool × Fin (n+1)) :=
  ⟨Prod.fst,fun b => (b,0),fun _ => rfl⟩

/-- Every positive local rule count occurs after a genuine binary first cut.
    The router can subsequently read the remaining coordinate. -/
theorem any_count (n : Nat) :
    Least (fun (x : Bool × Fin (n+1)) a => x.2 = a) (n+1) ∧
    ∀ b, (first n).tag (b,0) = b := by
  refine ⟨⟨⟨id,Prod.snd,fun _ => rfl⟩,?_⟩,fun _ => rfl⟩
  intro j h
  exact witness_bound (fun i => (false,i)) (fun _ _ _ hi hl => hi.trans hl.symm) h

/-- For a fixed three-valued world, one, two and three outputs are each
    necessary and sufficient for a different question on exactly the same data. -/
theorem one_two_three :
    Least (fun (_ : Bool × Fin 3) (a : Bool) => a = false) 1 ∧
    Least (fun (x : Bool × Fin 3) a => x.1 = a) 2 ∧
    Least (fun (x : Bool × Fin 3) a => x.2 = a) 3 := by
  refine ⟨⟨⟨fun _ => false, fun _ => 0, fun _ => rfl⟩,?_⟩,?_,(any_count 2).1⟩
  · intro j h
    obtain ⟨_,route,_⟩ := h
    have := (route (false,0)).isLt
    omega
  · apply (exactly_two (q := Prod.fst) (false,0) ⟨id,fun _ => rfl⟩).mpr
    rintro ⟨a,h⟩
    exact Bool.false_ne_true ((h (false,0)).trans (h (true,0)).symm)

/-- Pairwise compatibility does not imply a single globally acceptable theory.
    Any two of three rows can share the third answer. -/
theorem local_agreement_trap :
    (∀ x y : Fin 3, ∃ a : Fin 3, x ≠ a ∧ y ≠ a) ∧
    Least (fun x a : Fin 3 => x ≠ a) 2 := by
  constructor
  · intro x y
    by_cases a : x = 0
    · by_cases b : y = 1
      · exact ⟨2,by simp [a,b]⟩
      · exact ⟨1,by simp [a,b]⟩
    by_cases b : y = 0
    · by_cases c : x = 1
      · exact ⟨2,by simp [b,c]⟩
      · exact ⟨1,by simp [b,c]⟩
    exact ⟨0,a,b⟩
  · apply (exactly_two (q := fun x => decide (x = 0)) 0 ?_).mpr
    · rintro ⟨a,h⟩
      exact h a rfl
    · refine ⟨fun b => if b then 1 else 0,fun x => ?_⟩
      by_cases e : x = 0 <;> simp [e]

/-- Abstract rule presentation and its holistic graph have the very same
    attainable rule counts if they accept exactly the same pairs. -/
theorem extensional {R S : X → A → Prop} (same : ∀ x a, R x a ↔ S x a) (k : Nat) :
    Can R k ↔ Can S k := by
  constructor
  · rintro ⟨book,route,h⟩
    exact ⟨book,route,fun x => (same _ _).mp (h x)⟩
  · rintro ⟨book,route,h⟩
    exact ⟨book,route,fun x => (same _ _).mpr (h x)⟩

/-- If composite laws are admitted, the same routed library is one law. -/
theorem bundle {R : X → A → Prop} {k : Nat} (h : Can R k) :
    Can (fun (x : X) (law : X → A) => R x (law x)) 1 := by
  obtain ⟨book,route,ok⟩ := h
  exact ⟨fun _ x => book (route x),fun _ => 0,ok⟩

/-- Two deterministic, total graphs can fit the entire record and disagree on
    an unobserved case. No prediction works in both completions. -/
theorem unobserved [DecidableEq X] (seen : List X) (u : X) (hu : u ∉ seen)
    (record : X → Bool) :
    ∃ f g : X → Bool, (∀ x, x ∈ seen → f x = record x ∧ g x = record x) ∧
      ∀ y : Bool, y ≠ f u ∨ y ≠ g u := by
  refine ⟨fun x => if x = u then false else record x,
          fun x => if x = u then true else record x, ?_, ?_⟩
  · intro x hx
    have ne : x ≠ u := by
      intro e
      subst x
      exact hu hx
    simp [ne]
  · intro y
    cases y <;> simp

end OriginalSplit
