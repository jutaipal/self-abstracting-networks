/-
A family of two-part codes on a chain of revisions. This is an example
with an exact reachability threshold, not an assumption about every search.
-/
import Std

namespace CompressionSearch.Barrier

/-- Node i has description length i+1 (unary with a stop bit). On this
instance the residual drops to zero only after the full bundle is built. -/
def cost (depth gain i : Nat) : Nat :=
  i + 1 + if i < depth then depth + gain else 0

theorem optimum (d g : Nat) (hg : 0 < g) (i : Nat) (hne : i ≠ d) :
    cost d g d < cost d g i := by
  simp only [cost, Nat.lt_irrefl, ite_false]
  split <;> omega

theorem net_saving (d g : Nat) (hd : 0 < d) :
    cost d g d + g = cost d g 0 := by
  simp [cost,hd]
  omega

/-- One proposal may change at most j steps in either direction. Every
visited code must fit within h ticks above the initial cost. Waiting is legal
so t steps represents a budget of at most t steps. -/
inductive Reach (d g j h : Nat) : Nat → Nat → Prop where
  | start : Reach d g j h 0 0
  | move {t a b : Nat} (prev : Reach d g j h t a)
      (forward : b ≤ a+j) (back : a ≤ b+j)
      (budget : cost d g b ≤ cost d g 0 + h) : Reach d g j h (t+1) b

variable {d g j h t i : Nat}

theorem distance_bound (p : Reach d g j h t i) : i ≤ t*j := by
  induction p with
  | start => simp
  | @move n a b _ forward _ _ ih =>
    rw [Nat.succ_mul]
    omega

/-- If even a single jump from the affordable partial nodes falls short,
every legal path stays on the initial side of the gap. -/
theorem trapped (hd : h + j < d) (p : Reach d g j h t i) : i ≤ h := by
  induction p with
  | start => omega
  | @move n a b _ forward _ budget ih =>
    have hb : b < d := by omega
    have h0 : 0 < d := by omega
    simp only [cost, hb, h0, ite_true] at budget
    omega

private theorem partial_path (hd : 0 < d) (hi : i < d) (hi' : i ≤ h)
    (ht : i ≤ t*j) : Reach d g j h t i := by
  induction t generalizing i with
  | zero =>
    rw [Nat.zero_mul] at ht
    have : i = 0 := by omega
    subst i
    exact .start
  | succ n ih =>
    rw [Nat.succ_mul] at ht
    have p := ih (i := i-j) (by omega) (by omega) (by omega)
    apply Reach.move p (by omega) (by omega)
    simp only [cost, hi, hd, ite_true]
    omega

/-- Exact characterization. The two resource constraints are both
necessary. A path to the global minimum attains them simultaneously. -/
theorem escape_iff (d g j h t : Nat) (hd : 0 < d) (hg : 0 < g) :
    (∃ i, Reach d g j h t i ∧ cost d g i < cost d g 0) ↔
      d ≤ t*j ∧ d ≤ h+j := by
  constructor
  · rintro ⟨i,p,better⟩
    have far : d ≤ i := by
      apply Nat.le_of_not_gt
      intro hi
      simp only [cost, hi, hd, ite_true] at better
      omega
    refine ⟨Nat.le_trans far (distance_bound p), ?_⟩
    apply Nat.le_of_not_gt
    intro short
    have stuck := trapped short p
    omega
  · rintro ⟨dist,bar⟩
    have win := net_saving d g hd
    refine ⟨d, ?_, by omega⟩
    have hj : 0 < j := Nat.pos_of_mul_pos_left (Nat.lt_of_lt_of_le hd dist)
    cases t with
    | zero =>
      rw [Nat.zero_mul] at dist
      omega
    | succ n =>
      rw [Nat.succ_mul] at dist
      have p : Reach d g j h n (d-j) :=
        partial_path hd (by omega) (by omega) (by omega)
      exact Reach.move p (by omega) (by omega) (by omega)

/-- A unit edit with no temporary allowance cannot reach even an arbitrarily
large improvement, no matter how many proposals are permitted. -/
theorem greedy_stuck (d g t : Nat) (hd : 1 < d) (hg : 0 < g) :
    ¬ ∃ i, Reach d g 1 0 t i ∧ cost d g i < cost d g 0 := by
  rw [escape_iff d g 1 0 t (by omega) hg]
  omega

end CompressionSearch.Barrier
