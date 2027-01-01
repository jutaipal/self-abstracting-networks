/-
Cost of covering finite portfolios with alternative checked routes.
Each row denotes one obligation. The caller supplies validated routes,
admissible frame bundles, and their shared setup costs in integer ticks.
Checks feasibility inside this catalog. No catalog completeness is assumed.
-/
namespace BudgetCover

structure Route (F : Type) where
  accepts : F → Bool
  cost : Nat

variable {F : Type}

def fits (p : List F) (r : Route F) := p.any r.accepts

/-- B+1 marks an empty or unaffordable row. -/
def cheapest (B : Nat) (p : List F) : List (Route F) → Nat
  | [] => B + 1
  | r :: rs =>
    if fits p r then min r.cost (cheapest B p rs) else cheapest B p rs

private theorem min_test (a b t : Nat) : min a b ≤ t ↔ a ≤ t ∨ b ≤ t := by
  constructor
  · intro h
    rcases Nat.le_total a b with hab | hba
    · rw [Nat.min_eq_left hab] at h
      exact Or.inl h
    · rw [Nat.min_eq_right hba] at h
      exact Or.inr h
  · rintro (ha | hb)
    · exact Nat.le_trans (Nat.min_le_left _ _) ha
    · exact Nat.le_trans (Nat.min_le_right _ _) hb

theorem cheapest_iff (B : Nat) (p : List F) (rs : List (Route F))
    (b : Nat) (hb : b ≤ B) :
    cheapest B p rs ≤ b ↔ ∃ r ∈ rs, fits p r = true ∧ r.cost ≤ b := by
  induction rs with
  | nil =>
    constructor
    · intro h
      exact False.elim (Nat.not_succ_le_self B (Nat.le_trans h hb))
    · rintro ⟨r, hm, _⟩
      exact False.elim (List.not_mem_nil hm)
  | cons r rs ih =>
    simp only [cheapest]
    split
    next h =>
      rw [min_test, ih]
      constructor
      · rintro (hc | ⟨s, hs, hf, hc⟩)
        · exact ⟨r, List.mem_cons_self, h, hc⟩
        · exact ⟨s, List.mem_cons_of_mem r hs, hf, hc⟩
      · rintro ⟨s, hs, hf, hc⟩
        rcases List.mem_cons.mp hs with he | hm
        · subst s
          exact Or.inl hc
        · exact Or.inr ⟨s, hm, hf, hc⟩
    next h =>
      rw [ih]
      constructor
      · rintro ⟨s, hs, hf, hc⟩
        exact ⟨s, List.mem_cons_of_mem r hs, hf, hc⟩
      · rintro ⟨s, hs, hf, hc⟩
        rcases List.mem_cons.mp hs with he | hm
        · subst s
          exact False.elim (h hf)
        · exact ⟨s, hm, hf, hc⟩

abbrev Rows (F : Type) := List (List (Route F))

/-- Independent specification by joint choices, with slack allowed. -/
def Possible (p : List F) : Rows F → Nat → Prop
  | [], _ => True
  | rs :: rows, b =>
    ∃ r ∈ rs, fits p r = true ∧ ∃ t, Possible p rows t ∧ r.cost + t ≤ b

def bill (B : Nat) (p : List F) : Rows F → Nat
  | [] => 0
  | rs :: rows => cheapest B p rs + bill B p rows

private theorem split_budget {a c b : Nat} (h : a + c ≤ b) : a ≤ b ∧ c ≤ b :=
  ⟨Nat.le_trans (Nat.le_add_right _ _) h, Nat.le_trans (Nat.le_add_left _ _) h⟩

theorem bill_iff (B : Nat) (p : List F) (rows : Rows F)
    (b : Nat) (hb : b ≤ B) :
    bill B p rows ≤ b ↔ Possible p rows b := by
  induction rows generalizing b with
  | nil => exact ⟨fun _ => True.intro, fun _ => Nat.zero_le _⟩
  | cons rs rows ih =>
    rw [bill, Possible]
    constructor
    · intro h
      obtain ⟨ha, ht⟩ := split_budget h
      obtain ⟨r, hm, hf, hc⟩ :=
        (cheapest_iff B p rs _ (Nat.le_trans ha hb)).mp (Nat.le_refl _)
      exact ⟨r, hm, hf, bill B p rows, (ih _ (Nat.le_trans ht hb)).mp (Nat.le_refl _),
        Nat.le_trans (Nat.add_le_add hc (Nat.le_refl _)) h⟩
    · rintro ⟨r, hm, hf, t, hp, h⟩
      obtain ⟨ha, ht⟩ := split_budget h
      have hc := (cheapest_iff B p rs _ (Nat.le_trans ha hb)).mpr
        ⟨r, hm, hf, Nat.le_refl _⟩
      exact Nat.le_trans (Nat.add_le_add hc ((ih _ (Nat.le_trans ht hb)).mpr hp)) h

def scan (B : Nat) (setup : List F → Nat) (catalog : List (List F)) (rows : Rows F) : Bool :=
  catalog.any fun p => decide (setup p + bill B p rows ≤ B)

def Cover (B : Nat) (setup : List F → Nat) (p : List F) (rows : Rows F) : Prop :=
  ∃ t, Possible p rows t ∧ setup p + t ≤ B

theorem scan_iff (B : Nat) (setup : List F → Nat) (catalog : List (List F)) (rows : Rows F) :
    scan B setup catalog rows = true ↔ ∃ p ∈ catalog, Cover B setup p rows := by
  simp only [scan, List.any_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨p, hm, h⟩
    exact ⟨p, hm, bill B p rows,
      (bill_iff B p rows _ (split_budget h).2).mp (Nat.le_refl _), h⟩
  · rintro ⟨p, hm, t, hp, h⟩
    have ht := (bill_iff B p rows t (split_budget h).2).mpr hp
    exact ⟨p, hm, Nat.le_trans (Nat.add_le_add (Nat.le_refl _) ht) h⟩

/-- A rejection extends to the full family only with a completeness
    witness. This premise concerns bundles. Row completeness is separate. -/
theorem exclude (B : Nat) (setup : List F → Nat) (catalog : List (List F)) (rows : Rows F)
    (allowed : List F → Prop) (complete : ∀ p, allowed p → p ∈ catalog)
    (no : scan B setup catalog rows = false) :
    ∀ p, allowed p → ¬ Cover B setup p rows := by
  intro p ha hc
  have yes := (scan_iff B setup catalog rows).mpr ⟨p, complete p ha, hc⟩
  rw [no] at yes
  cases yes

/- Small closed checks, reduced by the Lean kernel. -/
namespace Examples

def bitRows : Rows Bool :=
  [[⟨fun x => x, 9⟩, ⟨fun x => !x, 1⟩], [⟨fun x => x, 1⟩]]

example : scan 2 (fun _ => 0) [[true], [false]] bitRows = false := by decide
example : scan 2 (fun _ => 0) [[true, false]] bitRows = true := by decide
example : scan 1 (fun _ => 0) [[true, false]] bitRows = false := by decide
example : scan 2 (fun _ => 1) [[true, false]] bitRows = false := by decide
example : scan 20 (fun _ => 0) [[true, false]] [[]] = false := by decide

inductive Kind where
  | a | b | c
  deriving DecidableEq

open Kind

def onlyAt (k : Kind) (price : Nat) : Route Kind :=
  ⟨fun f => decide (f = k), price⟩

def threeRows : Rows Kind :=
  [[onlyAt a 1], [onlyAt b 1], [onlyAt c 1, onlyAt a 4]]

def upToTwo := [[], [a], [b], [c], [a,b], [a,c], [b,c]]

/-- The same routes can require three or two frames at different budgets.
    We enumerate canonical subsets and charge no setup in this example. -/
theorem budget_switch :
    scan 3 (fun _ => 0) upToTwo threeRows = false ∧
    scan 3 (fun _ => 0) [[a,b,c]] threeRows = true ∧
    scan 5 (fun _ => 0) upToTwo threeRows = false ∧
    scan 6 (fun _ => 0) upToTwo threeRows = true ∧
    scan 6 (fun _ => 0) [[a], [b], [c]] threeRows = false := by decide
end Examples

#print axioms Examples.budget_switch
#print axioms cheapest_iff
#print axioms bill_iff
#print axioms scan_iff
#print axioms exclude
end BudgetCover
