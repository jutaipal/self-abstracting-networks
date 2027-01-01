import Counts

namespace Detector
set_option maxHeartbeats 8000000
set_option maxRecDepth 4096

/-- Mask bits in order H-ASA, original, fixed and adaptive.
A decision includes each term supported by at least one active voter. -/
def vote (m : Nat) (c : Cell) : Nat :=
  (if m &&& c.station = 0 then 0 else 1) + (if m &&& c.counter = 0 then 0 else 2)

def eligible (rows : List Cell) (m : Nat) : Bool :=
  rows.all fun c => decide ((vote m c &&& c.truth) = vote m c ∧
                            (c.level = 2 → vote m c = c.truth))

def hits (rows : List Cell) (m : Nat) : Nat :=
  (rows.map fun c => if c.level = 1 ∧ vote m c = c.truth then c.copies else 0).sum

/-- Check feasibility, attainment, the upper bound for every eligible
subset, and list ALL tied optimizers. -/
def cert (rows : List Cell) (score : Nat) (ties : List Nat) : Bool :=
  eligible rows 13 && (hits rows 13 == score) &&
  (List.range 16).all (fun m => !eligible rows m || decide (hits rows m ≤ score)) &&
  ((List.range 16).filter (fun m => eligible rows m && (hits rows m == score)) == ties)

theorem archive_exact : cert archive 827 [13] = true := by decide
theorem second_exact : cert fresh 815 [12,13] = true := by decide
theorem challenge_exact : cert challenge 199 [4,5,8,9,12,13] = true := by decide

theorem upper_bound {rows : List Cell} {score : Nat} {ties : List Nat}
    (h : cert rows score ties = true) :
    eligible rows 13 = true ∧ hits rows 13 = score ∧
    ∀ m : Nat, m < 16 → eligible rows m = true → hits rows m ≤ hits rows 13 := by
  simp only [cert, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨feasible, exactHits⟩, le⟩, _⟩ := h
  refine ⟨feasible, exactHits, ?_⟩
  intro m hm he
  have bound := le m (List.mem_range.mpr hm)
  rw [exactHits]
  simpa [he] using bound

#print axioms archive_exact
#print axioms second_exact
#print axioms challenge_exact
#print axioms upper_bound

end Detector
