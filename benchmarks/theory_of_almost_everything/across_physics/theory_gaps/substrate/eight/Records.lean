import Balance
namespace Balance

-- A full binary tree of pairs. A leaf false writes 00 and true writes 10.
-- Tape h is thus a concrete ordered string of 2^(h+1) binary sites.
inductive Tape : Nat → Type where
  | pair : Bool → Tape 0
  | join {h : Nat} : Tape h → Tape h → Tape (h+1)

def ones : {h : Nat} → Tape h → Nat
  | _, .pair b => if b then 1 else 0
  | _, .join l r => ones l + ones r

theorem half {h : Nat} (t : Tape h) : ones t ≤ 2^h := by
  induction t with
  | pair b => cases b <;> decide
  | @join n l r hl hr =>
    simp only [ones,Nat.pow_succ]
    omega

-- Fill the left subtree, then the right. Every allowable count is realizable.
theorem realize (h e : Nat) (small : e ≤ 2^h) : ∃ t : Tape h, ones t = e := by
  induction h generalizing e with
  | zero =>
    have he : e = 0 ∨ e = 1 := by omega
    rcases he with rfl | rfl
    · exact ⟨.pair false,rfl⟩
    · exact ⟨.pair true,rfl⟩
  | succ h ih =>
    rw [Nat.pow_succ] at small
    obtain ⟨l,hl⟩ := ih (min e (2^h)) (Nat.min_le_right _ _)
    obtain ⟨r,hr⟩ := ih (e-2^h) (by omega)
    exact ⟨.join l r,by rw [ones,hl,hr]; omega⟩

-- Split until the requested scale is reached. A default of one costs
-- one exception per zero, so each actual block selects the cheaper polarity.
def marks {h : Nat} (t : Tape h) := min (ones t) (2^(h+1)-ones t)
theorem zeroDefault {h : Nat} (t : Tape h) : marks t = ones t := by
  have := half t
  unfold marks
  rw [Nat.pow_succ]
  omega

def exceptions (d : Nat) : {h : Nat} → Tape h → Nat
  | _, .pair b => marks (.pair b)
  | h+1, .join l r =>
      if h+2 ≤ d then marks (.join l r) else exceptions d l + exceptions d r

theorem sameRecord {h : Nat} (t : Tape h) (d : Nat) : exceptions d t = ones t := by
  induction t with
  | pair b => simp only [exceptions,zeroDefault]
  | @join n l r hl hr => simp only [exceptions,zeroDefault,ones,hl,hr,ite_self]

def tapeLength {h : Nat} (t : Tape h) (d : Nat) := price (h+1) (exceptions d t) d

-- A fixed observed string for each counterexample. Competitors must all
-- encode that very same string, including when they group it differently.
theorem actualRecord (h d : Nat) (lo : 1 < d) (hi : d < h+1) :
    ∃ t : Tape h, Motion.Model d ∧ exceptions d t = blocks (h+1) d ∧
      Unique (h+1) (tapeLength t) d := by
  have le : blocks (h+1) d ≤ 2^h :=
    Nat.pow_le_pow_right (by decide) (by omega : h+1-d ≤ h)
  obtain ⟨t,ht⟩ := realize h _ le
  have eq : tapeLength t = price (h+1) (blocks (h+1) d) := by
    funext j
    simp only [tapeLength,sameRecord,ht]
  exact ⟨t,Motion.everyRank d,by rw [sameRecord,ht],eq.symm ▸ equalUse _ _ lo hi⟩

#print axioms half
#print axioms realize
#print axioms zeroDefault
#print axioms sameRecord
#print axioms actualRecord
end Balance
