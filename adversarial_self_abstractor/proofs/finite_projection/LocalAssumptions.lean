/-
  Constructive finite search under two local extensions of the same theory.
  P can be arbitrary. Neither Decidable P nor Classical.choice is used.
  A common, closed list and checker are the interface between the branches.
-/
namespace SAN.LocalAssumptions

variable {W : Type}

/-- A solution carries usable data, not just an existential proposition. -/
def Solution (c : W → Bool) (xs : List W) :=
  { w : W // w ∈ xs ∧ c w = true }

def Has (c : W → Bool) (xs : List W) : Prop :=
  ∃ w, w ∈ xs ∧ c w = true

inductive Verdict (c : W → Bool) (xs : List W) : Type where
  | found : Solution c xs → Verdict c xs
  | absent : (¬ Has c xs) → Verdict c xs

/-- A failed scan certifies exclusion only over the declared list. -/
def scan (c : W → Bool) : (xs : List W) → Verdict c xs
  | [] => .absent (by
      rintro ⟨w, hw, _⟩
      exact List.not_mem_nil hw)
  | a :: tail =>
    if ha : c a = true then .found ⟨a, List.mem_cons_self, ha⟩
    else
      match scan c tail with
      | .found ⟨w, hw, ok⟩ => .found ⟨w, List.mem_cons_of_mem a hw, ok⟩
      | .absent no => .absent (by
          rintro ⟨w, hw, ok⟩
          cases List.mem_cons.mp hw with
          | inl eq => exact ha (eq ▸ ok)
          | inr mem => exact no ⟨w, mem, ok⟩)

/-- The two branches can promise DIFFERENT witnesses, without providing
    computable proofs of P or its negation. The scan finds its own answer. -/
def extract (P : Prop) (c : W → Bool) (xs : List W)
    (yes : P → Has c xs) (no : ¬P → Has c xs) : Solution c xs :=
  match scan c xs with
  | .found sol => sol
  | .absent fail => False.elim (fail (no (fun p => fail (yes p))))

/-- When each branch names a candidate in the common language, one
    check suffices. Its failure proves ¬P relative to the premises. -/
def selectPair (P : Prop) (c : W → Bool) (u v : W)
    (yes : P → c u = true) (no : ¬P → c v = true) :
    { w : W // (w = u ∨ w = v) ∧ c w = true } :=
  if h : c u = true then ⟨u, Or.inl rfl, h⟩
  else ⟨v, Or.inr rfl, no (fun p => h (yes p))⟩

/-- Preserve all checked alternatives in the stated list. -/
theorem all_solutions (c : W → Bool) (xs : List W) (w : W) :
    w ∈ xs.filter c ↔ w ∈ xs ∧ c w = true :=
  List.mem_filter

/-- Exact completeness criterion when two generators propose lists
    a and b. Coverage of a single witness is weaker than this property. -/
theorem complete_pair_iff (c : W → Bool) (xs a b : List W) :
    (∀ w, w ∈ xs.filter c → w ∈ (a ++ b).filter c) ↔
    (∀ w, w ∈ xs → c w = true → w ∈ a ∨ w ∈ b) := by
  constructor
  · intro h w hx ok
    exact List.mem_append.mp (List.mem_filter.mp
      (h w (List.mem_filter.mpr ⟨hx, ok⟩))).1
  · intro h w hw
    obtain ⟨hx, ok⟩ := List.mem_filter.mp hw
    exact List.mem_filter.mpr ⟨List.mem_append.mpr (h w hx ok), ok⟩

/-- Two different successful proposals can fail to cover all solutions.
    Both branches solve the same task but omit a third answer. -/
theorem two_successes_can_miss :
    let c : Nat → Bool := fun _ => true
    Has c [0] ∧ Has c [1] ∧
    (2 : Nat) ∈ [0,1,2].filter c ∧ (2 : Nat) ∉ ([0] ++ [1]).filter c := by
  intro c
  refine ⟨⟨0, List.mem_cons_self, rfl⟩, ⟨1, List.mem_cons_self, rfl⟩, ?_, ?_⟩
  · exact List.mem_filter.mpr
      ⟨List.mem_cons_of_mem 0 (List.mem_cons_of_mem 1 List.mem_cons_self), rfl⟩
  · intro h
    have h' : (2 : Nat) ∈ [0,1] := (List.mem_filter.mp h).1
    cases List.mem_cons.mp h' with
    | inl e => cases e
    | inr h1 =>
      cases List.mem_cons.mp h1 with
      | inl e => cases e
      | inr h0 => exact List.not_mem_nil h0

/-- If the CHECK changes with the unknown context, successful local
    solvers need not have any single context-independent answer. -/
theorem different_check :
    (∀ context : Bool, ∃ w : Bool, w = context) ∧
    ¬ (∃ w : Bool, ∀ context : Bool, w = context) := by
  constructor
  · exact fun b => ⟨b, rfl⟩
  · rintro ⟨w, h⟩
    exact Bool.false_ne_true ((h false).symm.trans (h true))

end SAN.LocalAssumptions

#print axioms SAN.LocalAssumptions.scan
#print axioms SAN.LocalAssumptions.extract
#print axioms SAN.LocalAssumptions.selectPair
#print axioms SAN.LocalAssumptions.all_solutions
#print axioms SAN.LocalAssumptions.complete_pair_iff
#print axioms SAN.LocalAssumptions.two_successes_can_miss
#print axioms SAN.LocalAssumptions.different_check
