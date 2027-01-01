/-
A fixed finite workload with two specialist codes. Each row records the
cost of encoding it with either code, in integer bit units. Multiplicities
allow different task frequencies. Setup and routing are fully charged.
-/
namespace DualEconomy

structure Row where
  count : Nat
  a : Nat
  b : Nat

def bill (rows : List Row) (price : Row → Nat) : Nat :=
  (rows.map (fun r => r.count * price r)).sum

def base (rows : List Row) := bill rows (fun r => min r.a r.b)
def gainB (rows : List Row) := bill rows (fun r => r.a - r.b)
def gainA (rows : List Row) := bill rows (fun r => r.b - r.a)

private theorem add_bill (rows : List Row) (a b : Row → Nat) :
    bill rows (fun r => a r + b r) = bill rows a + bill rows b := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    unfold bill at ih ⊢
    simp only [List.map_cons, List.sum_cons]
    rw [ih, Nat.mul_add]
    exact Nat.add_add_add_comm _ _ _ _

theorem bill_A (rows : List Row) : bill rows Row.a = base rows + gainB rows := by
  unfold base gainB
  rw [← add_bill]
  have h : (fun r : Row => min r.a r.b + (r.a - r.b)) = Row.a := by
    funext r
    rw [Nat.add_comm, Nat.sub_add_min_cancel]
  rw [h]

theorem bill_B (rows : List Row) : bill rows Row.b = base rows + gainA rows := by
  unfold base gainA
  rw [← add_bill]
  have h : (fun r : Row => min r.a r.b + (r.b - r.a)) = Row.b := by
    funext r
    rw [Nat.add_comm, Nat.min_comm, Nat.sub_add_min_cancel]
  rw [h]

/-- A and B have standalone setup prices ca and cb. The pair pays
    a joint overhead h including its interface and every selection bit.
    No per-row selection is allowed to hide extra side information. -/
theorem pair_iff (rows : List Row) (ca cb h : Nat) :
    (base rows + h < bill rows Row.a + ca ∧
     base rows + h < bill rows Row.b + cb) ↔
    (h < gainB rows + ca ∧ h < gainA rows + cb) := by
  rw [bill_A, bill_B, Nat.add_assoc, Nat.add_assoc, Nat.add_lt_add_iff_left,
    Nat.add_lt_add_iff_left]

/-- With separate installation and an extra interface charge, the
    smaller of the two advantages can veto adoption of the pair. -/
theorem additive_iff (rows : List Row) (ca cb interfaceCost : Nat) :
    (base rows + (ca+cb+interfaceCost) < bill rows Row.a + ca ∧
     base rows + (ca+cb+interfaceCost) < bill rows Row.b + cb) ↔
    (cb + interfaceCost < gainB rows ∧ ca + interfaceCost < gainA rows) := by
  rw [pair_iff]
  constructor
  · rintro ⟨ha,hb⟩
    rw [Nat.add_assoc, Nat.add_comm ca] at ha
    rw [Nat.add_right_comm ca cb interfaceCost] at hb
    exact ⟨Nat.lt_of_add_lt_add_right ha, Nat.lt_of_add_lt_add_right hb⟩
  · rintro ⟨ha,hb⟩
    constructor
    · rw [Nat.add_assoc, Nat.add_comm ca]
      exact Nat.add_lt_add_right ha _
    · rw [Nat.add_right_comm ca cb interfaceCost]
      exact Nat.add_lt_add_right hb _

/-- A finite menu may also contain single unified machines and larger
    portfolios. Beating A and B does not discharge these comparisons. -/
theorem all_rivals (rows : List Row) (ca cb h : Nat) (others : List Nat) :
    (∀ price ∈ (bill rows Row.a + ca) :: (bill rows Row.b + cb) :: others,
        base rows + h < price) ↔
    (h < gainB rows + ca ∧ h < gainA rows + cb) ∧
      ∀ price ∈ others, base rows + h < price := by
  rw [← pair_iff]
  simp only [List.forall_mem_cons, and_assoc]

/-- An explicit price schedule in which a lower-rate
    joint code loses at intermediate workloads. -/
def solo (n : Nat) := 2 + 8*n
def pair (n : Nat) := 8 + 3*n
def unified (n : Nat) := 32 + 2*n

theorem regime (n : Nat) : (pair n < solo n ∧ pair n < unified n) ↔
    (2 ≤ n ∧ n < 24) := by
  have h1 : pair n < solo n ↔ 6 < 5*n := by
    have hs : solo n = (2+3*n) + 5*n := by
      unfold solo
      rw [Nat.add_assoc, ← Nat.add_mul]
    have hp : pair n = (2+3*n) + 6 := by
      unfold pair
      rw [Nat.add_right_comm 2 (3*n) 6]
    rw [hs,hp,Nat.add_lt_add_iff_left]
  have h2 : pair n < unified n ↔ n < 24 := by
    have hp : pair n = (8+2*n)+n := by
      unfold pair
      rw [Nat.add_assoc, ← Nat.succ_mul]
    have hu : unified n = (8+2*n)+24 := by
      unfold unified
      rw [Nat.add_right_comm 8 (2*n) 24]
    rw [hp,hu,Nat.add_lt_add_iff_left]
  rw [h1,h2]
  constructor
  · rintro ⟨h,hn⟩
    refine ⟨Nat.le_of_not_gt ?_, hn⟩
    intro low
    have hs : 5*n ≤ 5*1 := Nat.mul_le_mul_left 5 (Nat.le_of_lt_succ low)
    exact (Nat.not_lt.mpr (Nat.le_trans hs (by decide : 5*1 ≤ 6))) h
  · rintro ⟨h,hn⟩
    exact ⟨Nat.lt_of_lt_of_le (by decide : 6 < 5*2) (Nat.mul_le_mul_left 5 h), hn⟩

#print axioms bill_A
#print axioms bill_B
#print axioms pair_iff
#print axioms additive_iff
#print axioms all_rivals
#print axioms regime
end DualEconomy
