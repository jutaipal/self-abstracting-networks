import NoisePlan

namespace UrHASA.Uncertain.Choice

variable {W I T Q R : Type} [DecidableEq R]

/-- Classify a probe by its physical identity in the observed history.
The continuation can freely mix the two classes. -/
def best (L : Lab W Q R) (M : Workload W I T) (b : Nat) (v : State W)
    (seen : Q → Bool) (rep : Bool) :=
  high 0 ((available L b).filter fun q => seen q == rep) (firstValue L M b v)

variable {L : Lab W Q R} {M : Workload W I T} {b : Nat} {v : State W}
    {seen : Q → Bool} {g : Nat} {rep : Bool}

theorem best_iff (hv : v ≠ []) (pos : 0 < g) :
    g ≤ best L M b v seen rep ↔
      ∃ q ∈ L.experiments, L.price q ≤ b ∧ seen q = rep ∧
        ∀ r ∈ possible L v q, Guarantees L M g (b - L.price q) (update L v q r) := by
  rw [best, high_iff]
  simp only [List.mem_filter, available, decide_eq_true_eq, beq_iff_eq]
  constructor
  · rintro (lt | ⟨q, ⟨⟨hq, pay⟩, eq⟩, win⟩)
    · omega
    · exact ⟨q, hq, pay, eq, (first_iff hv hq pay).mp win⟩
  · rintro ⟨q, hq, pay, eq, win⟩
    exact Or.inr ⟨q, ⟨⟨hq,pay⟩,eq⟩, (first_iff hv hq pay).mpr win⟩

theorem split (L : Lab W Q R) (M : Workload W I T) (b : Nat) {v : State W}
    (hv : v ≠ []) (seen : Q → Bool) :
    value L M b b v = max (count M v)
      (max (best L M b v seen true) (best L M b v seen false)) := by
  have floor := stopping_floor L M b hv
  have cap (flag : Bool) : best L M b v seen flag ≤ value L M b b v := by
    by_cases z : best L M b v seen flag = 0
    · omega
    obtain ⟨q,hq,pay,_,next⟩ := (best_iff (L:=L) (M:=M) (seen:=seen)
      (b:=b) (rep:=flag) hv (Nat.pos_of_ne_zero z)).mp (Nat.le_refl _)
    exact (optimal_iff hv).mp (.ask q hq pay next)
  have a := cap true
  have c := cap false
  by_cases need : count M v < value L M b b v
  · obtain ⟨q,hq,pay,h⟩ := (choose_next (L:=L) (b:=b) hv need).mp (Nat.le_refl _)
    have good : value L M b b v ≤ best L M b v seen (seen q) :=
      (best_iff hv (Nat.lt_of_le_of_lt (Nat.zero_le _) need)).mpr
        ⟨q,hq,pay,rfl,(first_iff hv hq pay).mp h⟩
    cases he : seen q <;> rw [he] at good <;> omega
  · omega

end UrHASA.Uncertain.Choice
