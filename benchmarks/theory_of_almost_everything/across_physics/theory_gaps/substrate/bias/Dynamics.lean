import Density
namespace Dynamics

-- u and v are positive weights for zero and one. Normalization cancels.
def mass (n u v ones : Nat) := u^(n-ones) * v^ones

theorem powerStrict {a b : Nat} (ha : 0 < a) (h : a < b) (k : Nat) :
    a^(k+1) < b^(k+1) := by
  induction k with
  | zero => simpa using h
  | succ k ih =>
    rw [Nat.pow_succ a (k+1),Nat.pow_succ b (k+1)]
    exact Nat.lt_trans (Nat.mul_lt_mul_of_pos_right ih ha)
      (Nat.mul_lt_mul_of_pos_left h (Nat.pow_pos (by omega)))

theorem distinctWeights {n u v i j : Nat} (hu : 0 < u) (hv : 0 < v)
    (ij : i < j) (jn : j ≤ n) (eq : mass n u v i = mass n u v j) : u = v := by
  let k := j-i-1
  have e1 : n-i = n-j+(k+1) := by unfold k; omega
  have e2 : j = (k+1)+i := by unfold k; omega
  unfold mass at eq
  rw [e1,Nat.pow_add,Nat.mul_assoc] at eq
  have same := Nat.mul_left_cancel (Nat.pow_pos hu) eq
  rw [e2,Nat.pow_add v (k+1) i] at same
  have powers := Nat.mul_right_cancel (Nat.pow_pos hv) same
  rcases Nat.lt_trichotomy u v with h | h | h
  · exact False.elim ((Nat.ne_of_lt (powerStrict hu h k)) powers)
  · exact h
  · exact False.elim ((Nat.ne_of_lt (powerStrict hv h k)) powers.symm)

-- For a permutation each state has exactly one predecessor, so stationarity
-- is precisely equality of the two atom masses across every transition.
variable {X : Type}
def Preserves (step : X → X) (count : X → Nat) (n u v : Nat) :=
  ∀ x, mass n u v (count x) = mass n u v (count (step x))

theorem dichotomy (step : X → X) (count : X → Nat) (n u v : Nat)
    (bound : ∀ x, count x ≤ n) (hu : 0 < u) (hv : 0 < v) :
    Preserves step count n u v ↔ u = v ∨ ∀ x, count x = count (step x) := by
  constructor
  · intro h
    by_cases e : u = v
    · exact Or.inl e
    right
    intro x
    rcases Nat.lt_trichotomy (count x) (count (step x)) with lt | eq | gt
    · exact (e (distinctWeights hu hv lt (bound _) (h x))).elim
    · exact eq
    · exact (e (distinctWeights hu hv gt (bound _) (h x).symm)).elim
  · rintro (rfl|h) x
    · unfold mass
      rw [← Nat.pow_add,← Nat.pow_add,Nat.sub_add_cancel (bound x),
          Nat.sub_add_cancel (bound (step x))]
    · rw [h x]

def pairCount (p : Bool × Bool) := p.1.toNat+p.2.toNat
def stepPair (p : Bool × Bool) := Density.splitPair p.1 p.2

theorem pairInvertible :
    (∀ p, Density.recover (stepPair p).1 (stepPair p).2 = p) ∧
    (∀ p : Bool × Bool, stepPair (Density.recover p.1 p.2) = p) := by
  constructor
  · intro p; exact Density.reversible _ _
  · rintro ⟨x,y⟩; cases x <;> cases y <;> rfl

theorem pairOnlyFair {u v : Nat} (hu : 0 < u) (hv : 0 < v) :
    Preserves stepPair pairCount 2 u v ↔ u = v := by
  rw [dichotomy _ _ _ _ _ (by rintro ⟨x,y⟩; cases x <;> cases y <;> decide) hu hv]
  have ne : pairCount (true,false) ≠ pairCount (stepPair (true,false)) := by decide
  exact ⟨fun h => h.resolve_right (fun eq => ne (eq _)),Or.inl⟩

theorem swapEveryBias (u v : Nat) :
    Preserves Prod.swap pairCount 2 u v := by
  rintro ⟨x,y⟩
  simp only [pairCount,Prod.swap,Nat.add_comm]

-- Without independence even the identical pair map leaves a free bias.
-- Put mass a at 00 and b on each state of the other orbit.
def orbitMass (a b : Nat) (p : Bool × Bool) :=
  if p = (false,false) then a else b

theorem pairCorrelated (a b : Nat) :
    (∀ p, orbitMass a b (stepPair p) = orbitMass a b p) ∧
    orbitMass a b (true,false) + orbitMass a b (true,true) = b+b ∧
    orbitMass a b (false,false) + orbitMass a b (false,true) = a+b := by
  refine ⟨?_,rfl,rfl⟩
  rintro ⟨x,y⟩
  cases x <;> cases y <;> rfl

-- Given an initial fair label, each specified link determines the next label.
theorem fairPaths (bs : List Bool) (x : Bool) :
    Density.paths (Density.edge 1 1) bs x = 1 := by
  induction bs generalizing x with
  | nil => rfl
  | cons b bs ih =>
    rw [Density.paths,ih,ih]
    cases b <;> cases x <;> decide

theorem fairLinks (bs : List Bool) : Density.mass 1 1 0 bs = 2 := by
  simp [Density.mass,Density.levels,fairPaths]

-- Enumerate both branches per bit. Sum the minority count over all words.
def minoritySum (n : Nat) : Nat → Nat → Nat
  | 0, k => min k (n-k)
  | t+1, k => minoritySum n t k + minoritySum n t (k+1)

-- Expected cost multiplied by 2^q. Includes 10 bits for record length and mode.
def scaledCost (d : Nat) : Nat :=
  let q := 2^d
  let blocks := 256/q
  (10 + d + 2*blocks)*2^q + (d+1)*blocks*minoritySum q q 0

theorem fairRejectsEight :
    scaledCost 2 = 380 * 2^4 ∧ scaledCost 3 = 449 * 2^8 ∧
    scaledCost 2 * 2^8 < scaledCost 3 * 2^4 ∧ 266 * 2^4 < scaledCost 2 := by
  decide

-- A cyclic counter on the whole configuration space. The only stationary
-- weights are constant. This need not be the case for a multi-orbit map.
def tick (n i : Nat) := if i+1<n then i+1 else 0
def back (n i : Nat) := if i=0 then n-1 else i-1

theorem cyclicInverse {n i : Nat} (h : i<n) :
    tick n i < n ∧ back n (tick n i) = i ∧ tick n (back n i) = i := by
  unfold tick back
  repeat (first | omega | split) <;> try omega

theorem cyclicStationary (n : Nat) (w : Nat → Nat)
    (stationary : ∀ i, i<n → w i = w (tick n i)) :
    ∀ i, i<n → w i = w 0 := by
  intro i hi
  induction i with
  | zero => rfl
  | succ i ih =>
    have e := stationary i (by omega)
    rw [tick,if_pos hi] at e
    exact e.symm.trans (ih (by omega))

-- Each residue occurs once per complete K-cycle. These are counts of
-- observations, not fitted probabilities.
def markCount (k m : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => markCount k m n + (if n%k < m then 1 else 0)

theorem cycleCount (k m : Nat) (hm : m ≤ k) (blocks : Nat) :
    markCount k m (k*blocks) = m*blocks := by
  induction blocks with
  | zero => simp [markCount]
  | succ b ih =>
    have h : ∀ t, t ≤ k → markCount k m (k*b+t) = m*b + min t m := by
      intro t ht
      induction t with
      | zero => simp [ih]
      | succ t acc =>
        rw [← Nat.add_assoc,markCount,acc (by omega),Nat.mul_add_mod,Nat.mod_eq_of_lt (by omega)]
        split <;> omega
    rw [Nat.mul_succ,Nat.mul_succ,h k (by omega),Nat.min_eq_right hm]

#print axioms cyclicInverse
#print axioms cyclicStationary
#print axioms cycleCount
#print axioms powerStrict
#print axioms distinctWeights
#print axioms dichotomy
#print axioms pairCorrelated
#print axioms pairInvertible
#print axioms pairOnlyFair
#print axioms swapEveryBias
#print axioms fairPaths
#print axioms fairLinks
#print axioms fairRejectsEight
end Dynamics
