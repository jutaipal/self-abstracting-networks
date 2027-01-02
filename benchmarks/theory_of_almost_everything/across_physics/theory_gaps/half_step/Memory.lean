import InformationWindConservationTheory
import Simulation
import Information

namespace EchoBound
open InformationWindConservation
variable {X : Type}

def twice (v : X → X) (z : X) := v (v z)
def sixth (v : X → X) (z : X) := v (v (v (v (v (v z)))))

/-- A return after 1, 2 or 3 steps would force a return after 6.
    The detector need never read in the middle of this experiment. -/
theorem distinct (v : X → X) (inj : ∀ a b, v a = v b → a = b)
    (z : X) (h : sixth v z ≠ z) :
    z ≠ v z ∧ z ≠ v (v z) ∧ z ≠ v (v (v z)) ∧
    v z ≠ v (v z) ∧ v z ≠ v (v (v z)) ∧ v (v z) ≠ v (v (v z)) := by
  have one : z ≠ v z := by
    intro e
    apply h
    unfold sixth
    rw [← e,← e,← e,← e,← e,← e]
  have two : z ≠ v (v z) := by
    intro e
    apply h
    unfold sixth
    rw [← e,← e,← e]
  have three : z ≠ v (v (v z)) := by
    intro e
    apply h
    unfold sixth
    rw [← e,← e]
  exact ⟨one,two,three,fun e => one (inj _ _ e),fun e => two (inj _ _ e),
         fun e => one (inj _ _ (inj _ _ e))⟩

def orbit (v : X → X) (z : X) (i : Nat) :=
  if i = 0 then z else if i = 1 then v z else if i = 2 then v (v z) else v (v (v z))

theorem four (v : X → X) (inj : ∀ a b, v a = v b → a = b)
    (z : X) (h : sixth v z ≠ z) (i j : Nat) (a : i < 4) (b : j < 4)
    (eq : orbit v z i = orbit v z j) : i = j := by
  obtain ⟨d,e,f,g,k,l⟩ := distinct v inj z h
  unfold orbit at eq
  repeat' split at eq
  all_goals first | omega | contradiction | (have reverse := eq.symm; contradiction)

theorem stable (read : X → Bool) (v : X → X) (fixed : ∀ z, read (v z) = read z)
    (z : X) (i : Nat) : read (orbit v z i) = read z := by
  unfold orbit
  repeat' split
  all_goals simp [fixed]

/-- Two intermediate states of opposite readings each detect the echo.
    This only assumes a fixed final observation function (e.g. read after U).
    No linearity or amplitude model for the competing machine. -/
theorem eight {n : Nat} (read final : Fin n → Bool) (v : Fin n → Fin n)
    (inj : ∀ a b, v a = v b → a = b) (fixed : ∀ z, read (v z) = read z)
    (seed : Bool → Fin n) (balanced : ∀ b, read (seed b) = b)
    (contrast : ∀ b, final (sixth v (seed b)) ≠ final (seed b)) : 8 ≤ n := by
  let side := fun i : Fin 8 => decide (4 ≤ i.val)
  let embed := fun i : Fin 8 => orbit v (seed (side i)) (i.val % 4)
  apply inj_card_le embed
  intro i j eq
  have same := congrArg read eq
  simp only [embed,stable read v fixed,balanced] at same
  unfold embed at eq
  rw [same] at eq
  have moved : sixth v (seed (side j)) ≠ seed (side j) :=
    fun h => contrast _ (congrArg final h)
  have modEq := four v inj _ moved _ _ (by omega) (by omega) eq
  unfold side at same
  apply Fin.ext
  by_cases m : 4 ≤ i.val <;> by_cases k : 4 ≤ j.val <;> simp [m,k] at same <;> omega

/-- If the population has < 8 states, a whole readout sector is
    unchanged by V^6 as far as any fixed final test is concerned. -/
theorem quiet {n : Nat} (small : n < 8) (read final : Fin n → Bool) (v : Fin n → Fin n)
    (inj : ∀ a b, v a = v b → a = b) (fixed : ∀ z, read (v z) = read z) :
    ∃ b, ∀ z, read z = b → final (sixth v z) = final z := by
  classical
  apply Classical.byContradiction
  intro none
  have moved : ∀ b, ∃ z, read z = b ∧ final (sixth v z) ≠ final z := by
    intro b
    apply Classical.byContradiction
    intro no
    exact none ⟨b,fun z h => Classical.byContradiction (fun ne => no ⟨z,h,ne⟩)⟩
  let s := fun b => Classical.choose (moved b)
  have p (b) := Classical.choose_spec (moved b)
  exact Nat.not_lt_of_ge (eight read final v inj fixed s (fun b => (p b).1)
    (fun b => (p b).2)) small

def hits (test : X → Bool) (xs : List X) :=
  (xs.map (fun z => if test z then 1 else 0)).sum (α := Nat)

theorem gain (read final : X → Bool) (v : X → X) (b : Bool)
    (still : ∀ z, read z = b → final (sixth v z) = final z) (xs : List X) :
    hits (fun z => final (sixth v z)) xs ≤ hits final xs +
      hits (fun z => decide (read z ≠ b)) xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons h t ih =>
    simp only [hits,List.map_cons,List.sum_cons] at ih ⊢
    by_cases e : read h = b
    · simp only [still h e]
      omega
    · have b' : decide (read h ≠ b) = true := by simp [e]
      simp only [b', if_true]
      split <;> omega

/-- Return gain cannot exceed the size of the larger sector.
    Without the calibration, a prepared imbalance can conceal the bound. -/
theorem count_bound {n : Nat} (small : n < 8) (read final : Fin n → Bool) (v : Fin n → Fin n)
    (inj : ∀ a b, v a = v b → a = b) (fixed : ∀ z, read (v z) = read z)
    (xs : List (Fin n)) (cap : Nat)
    (calibrated : ∀ b, hits (fun z => decide (read z ≠ b)) xs ≤ cap) :
    hits (fun z => final (sixth v z)) xs ≤ hits final xs + cap := by
  obtain ⟨b,h⟩ := quiet small read final v inj fixed
  exact Nat.le_trans (gain read final v b h xs) (Nat.add_le_add_left (calibrated b) _)

/-- Deterministic finite support for all length-d binary histories needs
    at least d bits in initial state plus all external choices. -/
theorem record_cost (d held supplied : Nat)
    (localPart : Fin (2^d) → Fin (2^held)) (inflow : Fin (2^d) → Fin (2^supplied))
    (run : Fin (2^held) → Fin (2^supplied) → Nat)
    (allRecords : ∀ i, run (localPart i) (inflow i) = i.val) :
    d ≤ held + supplied :=
  (CarrierInfo.exact_cut d held supplied).mp ⟨localPart,inflow,run,allRecords⟩

#print axioms distinct
#print axioms four
#print axioms stable
#print axioms eight
#print axioms quiet
#print axioms gain
#print axioms count_bound
#print axioms record_cost
end EchoBound
