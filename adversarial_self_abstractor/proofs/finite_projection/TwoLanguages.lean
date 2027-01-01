/-
A fixed pair of finite-description arithmetic languages. Observations
are exact on x = 2, 3. Formulas can add a literal. Graphs can share a
product. Only the mathematical cost models, not bit parsers, are proved.
-/
namespace TwoLanguages

inductive Formula where
  | var
  | mul (a b : Formula)
  | addLit (a : Formula) (width k : Nat) (fits : k < 2 ^ width)

open Formula

def value (x : Nat) : Formula → Nat
  | var => x
  | mul a b => value x a * value x b
  | addLit a _ k _ => value x a + k

/-- Prefix tags 0, 10, 11. A literal has unary width and width data bits. -/
def bits : Formula → Nat
  | var => 1
  | mul a b => bits a + bits b + 2
  | addLit a w _ _ => bits a + w + 1 + (w + 2)

theorem formula_bound (t : Formula) : value 2 t ≤ 2 ^ bits t := by
  induction t with
  | var => exact Nat.le_refl 2
  | mul a b ha hb =>
    rw [bits, value]
    apply Nat.le_trans _ (Nat.pow_le_pow_right (by decide : 0 < 2)
      (Nat.le_add_right (bits a + bits b) 2))
    rw [Nat.pow_add]
    exact Nat.mul_le_mul ha hb
  | addLit a w k hk ha =>
    have h1 := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_add_right (bits a) w)
    have h2 := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_add_left w (bits a))
    have h := Nat.add_le_add (Nat.le_trans ha h1) (Nat.le_trans (Nat.le_of_lt hk) h2)
    rw [← Nat.mul_two, ← Nat.pow_succ] at h
    exact Nat.le_trans h (Nat.pow_le_pow_right (by decide) (Nat.le_add_right _ (w+2)))

theorem repeated_square_lower (t : Formula) (n : Nat)
    (h : value 2 t = 2 ^ (2 ^ n)) : 2 ^ n ≤ bits t := by
  have hu := formula_bound t
  rw [h] at hu
  apply Nat.le_of_not_gt
  intro hlt
  have hp : 2 ^ bits t < 2 ^ (bits t + 1) := by
    rw [Nat.pow_succ, Nat.mul_two]
    exact Nat.lt_add_of_pos_right (Nat.pow_pos (by decide))
  exact Nat.not_lt.mpr hu (Nat.lt_of_lt_of_le hp
    (Nat.pow_le_pow_right (by decide) hlt))

/-- Any output at depth ≤ d of a directed acyclic graph with input x,
    unary successor and multiplication has this pair of values at 2,3.
    The relation even allows unrestricted branching at previous depths. -/
inductive At : Nat → Nat → Nat → Prop where
  | input (d) : At d 2 3
  | inc {d a b} : At d a b → At (d+1) (a+1) (b+1)
  | prod {d a b c e} : At d a b → At d c e → At (d+1) (a*c) (b*e)

private theorem prod_gap {a b c e : Nat} (ha : 2 ≤ a) (hb : a+1 ≤ b)
    (he : c+1 ≤ e) : a*c+1 < b*e := by
  have h : a*c+1 < a*(c+1) := by
    rw [Nat.mul_add, Nat.mul_one]
    exact Nat.add_lt_add_left ha _
  exact Nat.lt_of_lt_of_le h (Nat.mul_le_mul (Nat.le_of_lt hb) he)

theorem gap {d a b : Nat} (t : At d a b) :
    2 ≤ a ∧ a+1 ≤ b ∧ (b = a+1 → a ≤ 2+d) := by
  induction t with
  | input d => exact ⟨Nat.le_refl _, Nat.le_refl _, fun _ => Nat.le_add_right _ _⟩
  | inc _ ih =>
    refine ⟨Nat.le_trans ih.1 (Nat.le_succ _), Nat.succ_le_succ ih.2.1, ?_⟩
    intro he
    exact Nat.succ_le_succ (ih.2.2 (Nat.succ.inj he))
  | @prod d a b c e _ _ hl hr =>
    have h := prod_gap hl.1 hl.2.1 hr.2.1
    have h2 := Nat.mul_le_mul hl.1 hr.1
    exact ⟨Nat.le_trans (by decide : 2 ≤ 2*2) h2, Nat.le_of_lt h,
      fun he => False.elim ((Nat.ne_of_lt h) he.symm)⟩

theorem shift_lower (d k : Nat) (t : At d (2+k) (3+k)) : k ≤ d := by
  have h := (gap t).2.2 (Nat.add_right_comm 2 1 k)
  exact Nat.le_of_add_le_add_left h

/-- The construction reuses the same previous value at both incoming edges. -/
theorem square_chain (n : Nat) : At n (2 ^ (2 ^ n)) (3 ^ (2 ^ n)) := by
  induction n with
  | zero => exact At.input _
  | succ n ih =>
    rw [Nat.pow_succ 2 n, Nat.mul_two, Nat.pow_add, Nat.pow_add]
    exact At.prod ih ih

def shift256 := addLit var 9 256 (by decide)

/-- Unary gate count, one opcode bit and two fixed-width indices per gate. -/
def graphBits (n w : Nat) := (n+1) + n * (1+2*w)

theorem concrete :
    bits shift256 = 22 ∧ value 2 shift256 = 258 ∧ value 3 shift256 = 259 ∧
    graphBits 8 4 = 81 ∧ (1 + graphBits 8 4) + (1 + bits shift256) = 105 ∧
    105 < 2^8 := by decide

#print axioms formula_bound
#print axioms repeated_square_lower
#print axioms gap
#print axioms shift_lower
#print axioms square_chain
#print axioms concrete
end TwoLanguages
