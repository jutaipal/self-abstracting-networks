import Retention

namespace Retention
variable {K D L : Type}

/-- Each parent is computable solely from its child ID. An edge points
    from finer to coarser. A chain uses successive edges only. -/
def Nested (xs : List K) (edge : L → L → Prop) (w : L → Nat)
    (id : (l : L) → K → Fin (2 ^ w l)) :=
  ∀ i j, edge i j → ∃ f : Fin (2 ^ w i) → Fin (2 ^ w j),
    ∀ x ∈ xs, f (id i x) = id j x

def CanRetain (xs : List K) (edge : L → L → Prop)
    (lo hi : L → K → D → Int) (budget : L → Nat) :=
  ∃ w : L → Nat, (∀ l, w l ≤ budget l) ∧
    ∃ id : (l : L) → K → Fin (2 ^ w l),
      Nested xs edge w id ∧ ∀ l, ∃ dec, Fits xs (lo l) (hi l) (id l) dec

/-- Data-only feasibility. The search needs neither unknown decoders nor
    target values at prediction time. A finite level set admits enumeration. -/
theorem nestedCriterion (xs : List K) (edge : L → L → Prop)
    (lo hi : L → K → D → Int) (budget : L → Nat) :
    CanRetain xs edge lo hi budget ↔
    ∃ w : L → Nat, (∀ l, w l ≤ budget l) ∧
      ∃ id : (l : L) → K → Fin (2 ^ w l),
        Nested xs edge w id ∧ ∀ l, Compatible xs (lo l) (hi l) (id l) := by
  unfold CanRetain
  simp only [boxCriterion]

/-- A single nested construction reaching each packing bound in bits
    certifies the complete feasible region, even against other hierarchies.
    If the bounds do not match this theorem makes no optimality claim. -/
theorem exactWidths (xs : List K) (edge : L → L → Prop)
    (lo hi : L → K → D → Int) (w n : L → Nat)
    (id : (l : L) → K → Fin (2 ^ w l))
    (chain : Nested xs edge w id)
    (ok : ∀ l, Compatible xs (lo l) (hi l) (id l))
    (key : (l : L) → Fin (n l) → K)
    (mem : ∀ l i, key l i ∈ xs)
    (sep : ∀ l i j, i ≠ j → ∃ d, hi l (key l i) d < lo l (key l j) d ∨
                                hi l (key l j) d < lo l (key l i) d)
    (tight : ∀ l b, b < w l → 2 ^ b < n l) (budget : L → Nat) :
    CanRetain xs edge lo hi budget ↔ ∀ l, w l ≤ budget l := by
  constructor
  · rintro ⟨v,cap,other,_,h⟩ l
    obtain ⟨read,fit⟩ := h l
    have bound := packing xs (lo l) (hi l) (key l) (mem l) (sep l) (other l) read fit
    have lower : w l ≤ v l := Nat.le_of_not_gt (fun lt =>
      (Nat.not_lt_of_ge bound) (tight l (v l) lt))
    exact Nat.le_trans lower (cap l)
  · intro cap
    exact (nestedCriterion xs edge lo hi budget).mpr ⟨w,cap,id,chain,ok⟩

/-- A strict nesting penalty, even in one dimension. -/
def five (i : Fin 5) : Int :=
  if i = 0 then 0 else if i = 1 then 3 else if i = 2 then 6 else if i = 3 then 7 else 13

def accurate {n : Nat} (e : Int) (code : Fin 5 → Fin n) (read : Fin n → Int) :=
  ∀ i, five i - e ≤ read (code i) ∧ read (code i) ≤ five i + e

theorem separateFits :
    (∃ a : Fin 5 → Fin 4, ∃ r, accurate 1 a r) ∧
    (∃ b : Fin 5 → Fin 2, ∃ s, accurate 3 b s) := by
  constructor
  · refine ⟨fun i => if i = 0 then 0 else if i = 1 then 1 else if i = 4 then 3 else 2,
            fun j => if j = 0 then 0 else if j = 1 then 3 else if j = 2 then 6 else 13, ?_⟩
    unfold accurate
    decide
  · refine ⟨fun i => if i.val < 3 then 0 else 1, fun j => if j = 0 then 3 else 10, ?_⟩
    unfold accurate
    decide

theorem nestingPenalty {n : Nat} (a : Fin 5 → Fin n) (parent : Fin n → Fin 2)
    (r : Fin n → Int) (s : Fin 2 → Int)
    (fine : accurate 1 a r) (coarse : accurate 3 (parent ∘ a) s) : 5 ≤ n := by
  let b := parent ∘ a
  have apart : ∀ i j, five i + 6 < five j → b i ≠ b j := by
    intro i j gap eq
    have h : five i - 3 ≤ s (b i) ∧ s (b i) ≤ five i + 3 := coarse i
    have k : five j - 3 ≤ s (b j) ∧ s (b j) ≤ five j + 3 := coarse j
    rw [eq] at h
    omega
  have left := apart 0 3 (by decide)
  have right := apart 2 4 (by decide)
  have outer := apart 0 4 (by decide)
  have split : b 2 ≠ b 3 := by omega
  have pairs : ∀ i j, five i ≤ five j + 2 → five j ≤ five i + 2 →
      i = j ∨ (i = 2 ∧ j = 3) ∨ (i = 3 ∧ j = 2) := by decide
  apply CarrierInfo.inject_bound a
  intro i j eq
  have u := fine i
  have v := fine j
  rw [eq] at u
  rcases pairs i j (by omega) (by omega) with h | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
  · exact h
  · exact False.elim (split (congrArg parent eq))
  · exact False.elim (split (congrArg parent eq.symm))

#print axioms separateFits
#print axioms nestingPenalty
#print axioms nestedCriterion
#print axioms exactWidths
end Retention
