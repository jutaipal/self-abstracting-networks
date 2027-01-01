/-
Finite rational input x = p/q with 0 < q ≤ Q. Compare two sign-product
graphs in exact arithmetic, clearing the common denominator at each node.
The convention at zero is +1, matching the SAN graph evaluator.
-/
namespace FiniteSign

structure Input (Q : Int) where
  p : Int
  q : Int
  pos : 0 < q
  bound : q ≤ Q

variable {Q : Int}

/-- Numerator over q of the dedicated sign primitive. -/
def signNum (x : Input Q) : Int :=
  if x.p < 0 then -x.q else x.q

/-- Numerator over q of clamp(1 + 2 Q x, -1, 1). -/
def clampNum (x : Input Q) : Int :=
  max (-x.q) (min x.q (x.q + 2 * Q * x.p))

theorem leaf_exact (x : Input Q) : clampNum x = signNum x := by
  have hq := Int.le_of_lt x.pos
  have hQ := Int.le_trans hq x.bound
  have hc := Int.mul_nonneg (show (0 : Int) ≤ 2 by decide) hQ
  have hqq := Int.le_trans (Int.neg_nonpos_of_nonneg hq) hq
  unfold clampNum signNum
  by_cases h : x.p < 0
  · have hp := Int.le_sub_one_of_lt h
    rw [Int.zero_sub] at hp
    have hi := Int.mul_le_mul_of_nonneg_left hp hc
    rw [Int.mul_neg_one] at hi
    have hb := Int.neg_le_neg (Int.add_le_add x.bound x.bound)
    rw [← Int.two_mul Q] at hb
    have hs := Int.add_le_add_left (Int.le_trans hi hb) x.q
    rw [Int.neg_add, ← Int.add_assoc, Int.add_right_neg, Int.zero_add] at hs
    rw [ite_eq_left h, Int.min_eq_right (Int.le_trans hs hqq), Int.max_eq_left hs]
  · have hi := Int.mul_nonneg hc (Int.le_of_not_gt h)
    rw [ite_eq_right h, Int.min_eq_left (Int.le_add_of_nonneg_right hi), Int.max_eq_right hqq]

/-- A nonempty binary product tree. Leaf variables may repeat. -/
inductive Tree (Q : Int) where
  | leaf (x : Input Q)
  | mul (a b : Tree Q)

def evalNum (f : Input Q → Int) : Tree Q → Int
  | .leaf x => f x
  | .mul a b => evalNum f a * evalNum f b

/-- The denominator on each side is evalNum Input.q t. -/
theorem compile_exact (t : Tree Q) : evalNum clampNum t = evalNum signNum t := by
  induction t with
  | leaf x => exact leaf_exact x
  | mul a b ha hb => simp only [evalNum, ha, hb]

def leaves : Tree Q → Nat
  | .leaf _ => 1
  | .mul a b => leaves a + leaves b

/-- Count scale, add and clamp at each leaf, and each binary product.
    Inputs and shared literal constants are excluded. -/
def gateCount : Tree Q → Nat
  | .leaf _ => 3
  | .mul a b => gateCount a + gateCount b + 1

theorem linear_gates (t : Tree Q) : gateCount t + 1 = 4 * leaves t := by
  induction t with
  | leaf _ => rfl
  | mul a b ha hb =>
    simp only [gateCount, leaves]
    rw [Nat.mul_add, ← ha, ← hb, ← Nat.add_assoc (gateCount a + 1),
        Nat.add_right_comm (gateCount a) 1 (gateCount b)]

/-- On inputs 0 and -1/Q the desired outputs in integer units are +D
    and -D. Any gain cap M (output units per input unit) and absolute
    error at most e must obey this necessary condition. -/
theorem gain_needed (Q D e yZero yNeg M : Int)
    (hq : 0 < Q) (h0 : D - e ≤ yZero) (hn : yNeg ≤ -D + e)
    (hgain : Q * (yZero - yNeg) ≤ M) :
    Q * (2 * (D - e)) ≤ M := by
  have hd := Int.sub_le_sub h0 hn
  have he : -D + e = -(D - e) := by
    rw [Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg]
  rw [he, Int.sub_neg, ← Int.two_mul] at hd
  exact Int.le_trans (Int.mul_le_mul_of_nonneg_left hd (Int.le_of_lt hq)) hgain

#print axioms leaf_exact
#print axioms compile_exact
#print axioms linear_gates
#print axioms gain_needed
end FiniteSign
