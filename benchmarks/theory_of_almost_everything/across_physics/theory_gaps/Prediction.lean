import Std

/-!
First principles. A rule answers binary questions. I may include a sequence of
interventions and all previous readings. The order can depend on the answers.
No probability measure, sampling assumption, or physics vocabulary is used.
A finite list implements integer prior weights by repetition.
-/
namespace Prediction
variable {I : Type}

abbrev Rule (I : Type) := I → Bool
abbrev Data (I : Type) := List (I × Bool)

def cut (p : List (Rule I)) (q : I) (b : Bool) :=
  p.filter fun f => f q == b

def vote (p : List (Rule I)) (q : I) : Bool :=
  decide ((cut p q false).length < (cut p q true).length)

theorem partition (p : List (Rule I)) (q : I) :
    (cut p q false).length + (cut p q true).length = p.length := by
  induction p with
  | nil => rfl
  | cons f l ih =>
    unfold cut at *
    cases h : f q <;> simp [h] at ih ⊢ <;> omega

theorem halve (p : List (Rule I)) (q : I) (b : Bool) (miss : vote p q ≠ b) :
    2 * (cut p q b).length ≤ p.length := by
  have sum := partition p q
  unfold vote at miss
  cases b <;> simp only [Bool.not_eq_true, Bool.not_eq_false, decide_eq_true_eq, decide_eq_false_iff_not] at miss <;> omega

/-- Newest pair first. A vote is computed before the new answer is processed. -/
def left (p : List (Rule I)) : Data I → List (Rule I)
  | [] => p
  | (q,b) :: h => cut (left p h) q b

def misses (p : List (Rule I)) : Data I → Nat
  | [] => 0
  | (q,b) :: h => misses p h + if vote (left p h) q = b then 0 else 1

/-- Valid even when the candidate list is ultimately falsified. -/
theorem ledger (p : List (Rule I)) (h : Data I) :
    2 ^ misses p h * (left p h).length ≤ p.length := by
  induction h with
  | nil => simp [left, misses]
  | cons a h ih =>
    obtain ⟨q,b⟩ := a
    simp only [left, misses]
    split
    · simp only [Nat.add_zero]
      exact Nat.le_trans (Nat.mul_le_mul_left _ (List.length_filter_le _ _)) ih
    · rename_i miss
      rw [Nat.pow_succ, Nat.mul_assoc]
      exact Nat.le_trans (Nat.mul_le_mul_left _ (halve _ _ _ miss)) ih

theorem survives (p : List (Rule I)) (h : Data I) (f : Rule I) (w : Nat)
    (copies : (List.replicate w f).Sublist p)
    (fits : ∀ z ∈ h, f z.1 = z.2) :
    (List.replicate w f).Sublist (left p h) := by
  induction h with
  | nil => exact copies
  | cons a h ih =>
    obtain ⟨q,b⟩ := a
    have r : f q = b := fits (q,b) (by simp)
    have sub := ih (fun z hz => fits z (List.mem_cons_of_mem _ hz))
    have filtered := List.Sublist.filter (fun g => g q == b) sub
    rw [List.filter_replicate, if_pos (by simp [r])] at filtered
    exact filtered

/-- If one exact rule has prior fraction at least 2^(-b), weighted majority
makes at most b mistakes in total. This includes its initial conditions.
The same observer works for all the rules and all data in the premise. -/
theorem mistake_bound (p : List (Rule I)) (h : Data I) (f : Rule I) (w b : Nat)
    (positive : 0 < w) (copies : (List.replicate w f).Sublist p)
    (short : p.length ≤ 2^b * w) (fits : ∀ z ∈ h, f z.1 = z.2) :
    misses p h ≤ b := by
  have keep := (survives p h f w copies fits).length_le
  rw [List.length_replicate] at keep
  have upper := Nat.le_trans (Nat.mul_le_mul_left (2 ^ misses p h) keep)
    (Nat.le_trans (ledger p h) short)
  apply Classical.byContradiction
  intro bad
  have lower := Nat.pow_le_pow_right (n := 2) (by decide)
    (show b + 1 ≤ misses p h by omega)
  have impossible := Nat.le_trans (Nat.mul_le_mul_right w lower) upper
  rw [Nat.pow_succ, Nat.mul_assoc] at impossible
  have := Nat.le_of_mul_le_mul_left impossible (Nat.pow_pos (by decide))
  omega

/-- A data-based exclusion rule. No individual rule is named. -/
theorem exclude_short (p : List (Rule I)) (h : Data I) (b : Nat)
    (surprises : b < misses p h) (f : Rule I) (w : Nat)
    (positive : 0 < w) (copies : (List.replicate w f).Sublist p)
    (short : p.length ≤ 2^b * w) :
    ¬ (∀ z ∈ h, f z.1 = z.2) :=
  fun fits => Nat.not_lt_of_le (mistake_bound p h f w b positive copies short fits) surprises

#print axioms partition
#print axioms halve
#print axioms ledger
#print axioms survives
#print axioms mistake_bound
#print axioms exclude_short

end Prediction
