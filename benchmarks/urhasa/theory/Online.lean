import NoisePlan

/-! No archive or predeclared corruption count. A binary adaptive experiment.
All weights are integer masses in common units. The true and design laws can
differ. The design law serves both to test hypotheses and to value actions. -/
namespace UrHASA.Uncertain.Online
variable {S A W : Type}

structure Lab (S A : Type) where
  menu : List A
  cost : A → Nat
  pos : ∀ q, 0 < cost q
  next : S → A → Bool → S
  seen : S → A → Bool
  weight : S → Nat
  flow : ∀ s a, weight s = weight (next s a false) + weight (next s a true)
  covered : S → Nat

inductive Tree (A : Type) where
  | stop
  | ask (a : A) (l r : Tree A)

variable (D : Lab S A)

def valid (s : S) (b : Nat) : Tree A → Prop
  | .stop => True
  | .ask a l r => a ∈ D.menu ∧ D.cost a ≤ b ∧
      valid (D.next s a false) (b-D.cost a) l ∧ valid (D.next s a true) (b-D.cost a) r

/-- For true mass P and design mass Q, an excluded true world requires
den * P < num * Q. Count each path only at its first crossing. -/
def crossing (P : S → Nat) (num den : Nat) (s : S) : Tree A → Nat
  | .stop => if den * P s < num * D.weight s then P s else 0
  | .ask a l r => if den * P s < num * D.weight s then P s else
      crossing P num den (D.next s a false) l + crossing P num den (D.next s a true) r

theorem anytime (P : S → Nat) (num den : Nat) (s : S) (t : Tree A) :
    den * crossing D P num den s t ≤ num * D.weight s := by
  induction t generalizing s with
  | stop =>
    rw [crossing]
    split
    · omega
    · simp
  | ask a l r hl hr =>
    rw [crossing]
    split
    · omega
    · rw [Nat.mul_add, D.flow s a, Nat.mul_add]
      exact Nat.add_le_add (hl _) (hr _)

/-- A profile upper-bounds each fixed noise law's likelihood in a world.
The largest mismatch count among retained worlds covers the true count
unless the likelihood test crosses. -/
def retained (ws : List W) (profile : W → Nat) (num den mass : Nat) :=
  ws.filter fun w => decide (num * mass ≤ den * profile w)

theorem count_bound (ws : List W) (profile errors : W → Nat) (num den mass p : Nat)
    {w : W} (mem : w ∈ ws) (dom : p ≤ profile w) (ok : num * mass ≤ den * p) :
    w ∈ retained ws profile num den mass ∧
    errors w ≤ high 0 (retained ws profile num den mass) errors := by
  have h : w ∈ retained ws profile num den mass :=
    List.mem_filter.mpr ⟨mem, decide_eq_true (Nat.le_trans ok (Nat.mul_le_mul_left _ dom))⟩
  exact ⟨h, (high_iff ..).mpr (Or.inr ⟨w,h,Nat.le_refl _⟩)⟩

def reward (s : S) : Tree A → Nat
  | .stop => D.weight s * D.covered s
  | .ask a l r => reward (D.next s a false) l + reward (D.next s a true) r

def spend (rep : Bool) (s : S) : Tree A → Nat
  | .stop => 0
  | .ask a l r =>
      (if D.seen s a = rep then D.weight s * D.cost a else 0) +
      spend rep (D.next s a false) l + spend rep (D.next s a true) r

theorem single_budget (s : S) (b : Nat) (t : Tree A) (ok : valid D s b t) :
    spend D true s t + spend D false s t ≤ D.weight s * b := by
  induction t generalizing s b with
  | stop => simp [spend]
  | ask a l r hl hr =>
    rw [valid] at ok
    obtain ⟨_,pay,vl,vr⟩ := ok
    have h := Nat.add_le_add (hl _ _ vl) (hr _ _ vr)
    rw [← Nat.add_mul, ← D.flow s a] at h
    have eq := Nat.mul_add (D.weight s) (D.cost a) (b-D.cost a)
    rw [Nat.add_sub_of_le pay] at eq
    rw [spend, spend]
    cases he : D.seen s a <;> simp only [he, Bool.false_eq_true, Bool.true_eq_false,
      if_true, if_false] <;> omega

def value : Nat → Nat → S → Nat
  | 0, _, s => D.weight s * D.covered s
  | k+1, b, s =>
    high (D.weight s * D.covered s) (D.menu.filter fun a => decide (D.cost a ≤ b)) fun a =>
      value k (b-D.cost a) (D.next s a false) + value k (b-D.cost a) (D.next s a true)

theorem dominates {s : S} {b k : Nat} {t : Tree A} (ok : valid D s b t) (fuel : b ≤ k) :
    reward D s t ≤ value D k b s := by
  induction t generalizing s b k with
  | stop =>
    cases k with
    | zero => exact Nat.le_refl _
    | succ k => rw [value, high_iff]; exact Or.inl (Nat.le_refl _)
  | ask a l r hl hr =>
    rw [valid] at ok
    obtain ⟨legal,pay,vl,vr⟩ := ok
    have pos := D.pos a
    cases k with
    | zero => omega
    | succ k =>
      rw [value, high_iff, reward]
      exact Or.inr ⟨a, by simp [legal, pay], Nat.add_le_add (hl vl (by omega)) (hr vr (by omega))⟩

theorem attains (k b : Nat) (s : S) :
    ∃ t, valid D s b t ∧ value D k b s ≤ reward D s t := by
  induction k generalizing b s with
  | zero => exact ⟨.stop, trivial, Nat.le_refl _⟩
  | succ k ih =>
    have h := Nat.le_refl (value D (k+1) b s)
    conv at h => rhs; rw [value]
    rw [high_iff] at h
    rcases h with h | ⟨a, ha, h⟩
    · exact ⟨.stop, trivial, h⟩
    · simp only [List.mem_filter, decide_eq_true_eq] at ha
      obtain ⟨l, vl, hl⟩ := ih (b-D.cost a) (D.next s a false)
      obtain ⟨r, vr, hr⟩ := ih (b-D.cost a) (D.next s a true)
      exact ⟨.ask a l r, ⟨ha.1,ha.2,vl,vr⟩, Nat.le_trans h (Nat.add_le_add hl hr)⟩

theorem optimal (s : S) (b g : Nat) :
    g ≤ value D b b s ↔ ∃ t, valid D s b t ∧ g ≤ reward D s t := by
  constructor
  · intro h
    obtain ⟨t,v,r⟩ := attains D b b s
    exact ⟨t,v,Nat.le_trans h r⟩
  · rintro ⟨t,v,h⟩
    exact Nat.le_trans h (dominates D v (Nat.le_refl _))

def first (s : S) (b : Nat) (a : A) :=
  let left := b-D.cost a
  value D left left (D.next s a false) + value D left left (D.next s a true)

/-- This test is exact for either requested class of first action. After
the first measurement all affordable actions are again available. -/
theorem choose_class (s : S) (b g : Nat) (rep : Bool) :
    (∃ a ∈ D.menu, D.cost a ≤ b ∧ D.seen s a = rep ∧ g ≤ first D s b a) ↔
    ∃ a l r, D.seen s a = rep ∧ valid D s b (.ask a l r) ∧ g ≤ reward D s (.ask a l r) := by
  constructor
  · rintro ⟨a,ha,pay,c,h⟩
    obtain ⟨l,vl,hl⟩ := attains D (b-D.cost a) (b-D.cost a) (D.next s a false)
    obtain ⟨r,vr,hr⟩ := attains D (b-D.cost a) (b-D.cost a) (D.next s a true)
    exact ⟨a,l,r,c,⟨ha,pay,vl,vr⟩,Nat.le_trans h (Nat.add_le_add hl hr)⟩
  · rintro ⟨a,l,r,c,v,h⟩
    rw [valid] at v
    obtain ⟨ha,pay,vl,vr⟩ := v
    exact ⟨a,ha,pay,c,Nat.le_trans h (Nat.add_le_add
      (dominates D vl (Nat.le_refl _)) (dominates D vr (Nat.le_refl _)))⟩

end UrHASA.Uncertain.Online
