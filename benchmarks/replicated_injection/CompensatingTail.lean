import Std

/-!
A finite, integer-counting version of the rare compensation argument.
At every row, k tickets reproduce the original response x and one ticket
pays -k*x. Given ANY original response, this new response has mean zero.
Its support is finite for each k but there is no common bound across k.
-/
namespace CompensatingTail

theorem centred (x : Int) (k : Nat) :
    (k : Int) * x + (-(k : Int) * x) = 0 := by
  rw [Int.neg_mul]
  omega

/-- Count accepting tapes of independent, uniform (k+1)-way choices.
A natural-valued test can count multiple fixed randomisation seeds. -/
def tickets (k : Nat) : List Int → (List Int → Nat) → Nat
  | [], f => f []
  | x :: xs, f =>
      k * tickets k xs (fun ys => f (x :: ys)) +
      tickets k xs (fun ys => f ((-(k : Int)*x) :: ys))

theorem total (k : Nat) (xs : List Int) :
    tickets k xs (fun _ => 1) = (k+1)^xs.length := by
  induction xs with
  | nil => simp [tickets]
  | cons x xs ih =>
    simp only [tickets, ih, List.length_cons, Nat.pow_succ, Nat.mul_succ]
    rw [Nat.mul_comm k]

theorem unchanged (k : Nat) (xs : List Int) (f : List Int → Nat) :
    f xs * k^xs.length ≤ tickets k xs f := by
  induction xs generalizing f with
  | nil => simp [tickets]
  | cons x xs ih =>
    simp only [tickets, List.length_cons, Nat.pow_succ]
    have h := Nat.mul_le_mul_left k (ih (fun ys => f (x :: ys)))
    rw [← Nat.mul_assoc, Nat.mul_comm _ k]
    exact Nat.le_trans h (Nat.le_add_right _ _)

/-- A panel can encode the inputs and the test's random state in its function.
The function sees the observed responses but cannot see the ticket choices. -/
structure Panel (n : Nat) where
  responses : List Int
  size : responses.length = n
  accept : List Int → Nat

def original {n : Nat} : List (Panel n) → Nat
  | [] => 0
  | p :: ps => p.accept p.responses + original ps

def contaminated {n : Nat} (k : Nat) : List (Panel n) → Nat
  | [] => 0
  | p :: ps => tickets k p.responses p.accept + contaminated k ps

theorem finite_coupling {n : Nat} (k : Nat) (panels : List (Panel n)) :
    original panels * k^n ≤ contaminated k panels := by
  induction panels with
  | nil => simp [original, contaminated]
  | cons p ps ih =>
    have h := unchanged k p.responses p.accept
    rw [p.size] at h
    rw [original, contaminated, Nat.add_mul]
    exact Nat.add_le_add h ih

/-- A denominator-cleared union bound, including the empty sample. -/
theorem union_bound (k n : Nat) :
    (k+1)^n * (k+1) ≤ k^n * (k+1) + n * (k+1)^n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h := Nat.mul_le_mul_right k ih
    rw [Nat.add_mul] at h
    have h2 : (n * (k+1)^n) * k ≤ n * (k+1)^n.succ := by
      rw [Nat.pow_succ, Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.le_succ _))
    have h3 : k^n * (k+1) * k = k^n.succ * (k+1) := by
      rw [Nat.pow_succ]
      ac_rfl
    rw [h3, ← Nat.pow_succ (k+1) n] at h
    rw [Nat.succ_mul, Nat.mul_succ ((k+1)^n.succ) k]
    have ub := Nat.le_trans h (Nat.add_le_add_left h2 (k^n.succ * (k+1)))
    rw [← Nat.add_assoc]
    exact Nat.add_le_add_right ub _

/-- No limiting argument. A single finite k contradicts any strict excess. -/
theorem no_excess (a b n : Nat)
    (h : ∀ k : Nat, a*k^n ≤ b*(k+1)^n) : a ≤ b := by
  let k := a*n + 1
  have u := Nat.mul_le_mul_left a (union_bound k n)
  rw [Nat.mul_add a (k^n * (k+1)), ← Nat.mul_assoc a (k^n), ← Nat.mul_assoc a n,
      Nat.mul_comm ((k+1)^n) (k+1), ← Nat.mul_assoc a (k+1)] at u
  have v := Nat.mul_le_mul_right (k+1) (h k)
  rw [Nat.mul_assoc b, Nat.mul_comm ((k+1)^n) (k+1), ← Nat.mul_assoc b] at v
  have ub : (a*(k+1))*(k+1)^n ≤ (b*(k+1)+a*n)*(k+1)^n := by
    rw [Nat.add_mul]
    omega
  by_cases he : a ≤ b
  · exact he
  · have growth := Nat.mul_le_mul_right (k+1) (show b+1 ≤ a by omega)
    rw [Nat.add_mul, Nat.one_mul] at growth
    have hk : a*n < k+1 := by unfold k; omega
    have bad := Nat.mul_lt_mul_of_pos_right
      (show b*(k+1)+a*n < a*(k+1) by omega) (show 0 < (k+1)^n from Nat.pow_pos (by omega))
    omega

/-- Let B/D bound the acceptable count on the original panel scale.
If this bound holds uniformly under the centred corruptions for every k,
it must also hold on the uncorrupted alternatives themselves. -/
theorem no_uniform_mean_power {n : Nat} (panels : List (Panel n)) (D B : Nat)
    (control : ∀ k : Nat, D * contaminated k panels ≤ B * (k+1)^n) :
    D * original panels ≤ B := by
  apply no_excess _ _ n
  intro k
  rw [Nat.mul_assoc]
  exact Nat.le_trans (Nat.mul_le_mul_left D (finite_coupling k panels)) (control k)

#print axioms centred
#print axioms total
#print axioms finite_coupling
#print axioms union_bound
#print axioms no_excess
#print axioms no_uniform_mean_power
end CompensatingTail
