/-
Two-part coding and search with directed bounds. Public knowledge and decoding
conventions are fixed throughout. All lengths are nonnegative integer ticks.
The model universe is chosen *after* fixing any scientific acceptance criteria.
-/
import Std

namespace CompressionSearch

variable {α : Type}

/-- The decoder must already know how to separate the parts. -/
def total (model residual : α → Nat) (x : α) := model x + residual x

/-- A new model costs c ticks more. On each of k rare cases it saves g,
and on the other n-k cases it loses h. Includes ties and off-target harm. -/
theorem rare_break_even (m r : α → Nat) (x y : α) (n k c g h : Nat)
    (hk : k ≤ n) (hg : 0 < g + h)
    (hm : m y = m x + c)
    (hs : r y + k * g = r x + (n-k) * h) :
    total m r y < total m r x ↔ (c + n * h) / (g + h) < k := by
  rw [Nat.div_lt_iff_lt_mul hg, Nat.mul_add]
  have he : n*h = (n-k)*h + k*h := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hk]
  unfold total
  omega

/-- Directed cap on residual reduction from moving from a to b. -/
structure Cap (α : Type) where
  d : α → α → Nat
  self : ∀ x, d x x = 0
  tri : ∀ x y z, d x z ≤ d x y + d y z

structure Reading (α : Type) where
  atModel : α
  lo : Nat
  hi : Nat
  deriving Repr

def Fits (D : Cap α) (obs : List (Reading α)) (r : α → Nat) : Prop :=
  (∀ a b, r a ≤ r b + D.d a b) ∧
  ∀ u ∈ obs, u.lo ≤ r u.atModel ∧ r u.atModel ≤ u.hi

/-- The maximum of the observed lower endpoints less the directed caps.
Nat subtraction supplies the zero floor even for an empty list. -/
def envelope (D : Cap α) : List (Reading α) → α → Nat
  | [], _ => 0
  | u :: us, x => max (u.lo - D.d u.atModel x) (envelope D us x)

theorem envelope_le_iff (D : Cap α) (obs : List (Reading α)) (x : α) (b : Nat) :
    envelope D obs x ≤ b ↔ ∀ u ∈ obs, u.lo ≤ b + D.d u.atModel x := by
  induction obs with
  | nil => simp [envelope]
  | cons u us ih =>
    rw [envelope, Nat.max_le, Nat.sub_le_iff_le_add, ih]
    simp

theorem lower {D : Cap α} {obs : List (Reading α)} {r : α → Nat}
    (fit : Fits D obs r) (x : α) : envelope D obs x ≤ r x := by
  apply (envelope_le_iff D obs x (r x)).mpr
  intro u hu
  exact Nat.le_trans (fit.2 u hu).1 (fit.1 u.atModel x)

/-- Reject inconsistent observations rather than prove a vacuous certificate. -/
def consistent (D : Cap α) (obs : List (Reading α)) : Bool :=
  obs.all fun u => decide (envelope D obs u.atModel ≤ u.hi)

/-- All these lower bounds can hold simultaneously. The direction of the
triangle inequality matters. No symmetry of D is needed. -/
theorem attained {D : Cap α} {obs : List (Reading α)}
    (ok : consistent D obs = true) : Fits D obs (envelope D obs) := by
  have base (x : α) := (envelope_le_iff D obs x (envelope D obs x)).mp (Nat.le_refl _)
  constructor
  · intro x y
    apply (envelope_le_iff D obs x _).mpr
    intro u hu
    have h := base y u hu
    have t := D.tri u.atModel x y
    omega
  · intro u hu
    have h := base u.atModel u hu
    rw [D.self, Nat.add_zero] at h
    exact ⟨h, of_decide_eq_true (List.all_eq_true.mp ok u hu)⟩

theorem consistent_iff (D : Cap α) (obs : List (Reading α)) :
    consistent D obs = true ↔ ∃ r, Fits D obs r := by
  constructor
  · intro ok
    exact ⟨_, attained ok⟩
  · rintro ⟨r, fit⟩
    apply List.all_eq_true.mpr
    intro u hu
    exact decide_eq_true (Nat.le_trans (lower fit u.atModel) (fit.2 u hu).2)

/-- Largest possible saving relative to a fixed incumbent code of length b.
It should be an independently known complete code or a measured candidate. -/
def hidden (D : Cap α) (obs : List (Reading α)) (m : α → Nat) (b : Nat) :
    List α → Nat
  | [] => 0
  | x :: xs => max (b - total m (envelope D obs) x) (hidden D obs m b xs)

private theorem hidden_le_iff (D : Cap α) (obs : List (Reading α))
    (m : α → Nat) (b tol : Nat) (xs : List α) :
    hidden D obs m b xs ≤ tol ↔
    ∀ x ∈ xs, b ≤ total m (envelope D obs) x + tol := by
  induction xs with
  | nil => simp [hidden]
  | cons x xs ih =>
    rw [hidden, Nat.max_le, Nat.sub_le_iff_le_add, Nat.add_comm tol, ih]
    simp

/-- Sharp stopping rule relative to this candidate list and information.
A failed certificate has a witness residual function, not necessarily a
realizable dataset or a better model under the actual residuals. -/
theorem certified_iff {D : Cap α} {obs : List (Reading α)}
    (ok : consistent D obs = true) (m : α → Nat) (b tol : Nat) (xs : List α) :
    hidden D obs m b xs ≤ tol ↔
    ∀ r, Fits D obs r → ∀ x ∈ xs, b ≤ total m r x + tol := by
  rw [hidden_le_iff]
  constructor
  · intro h r fit x hx
    have obsBound := h x hx
    have lo := lower fit x
    unfold total at *
    omega
  · intro h
    exact h _ (attained ok)

/-- A check that returns no certificate on inconsistent input. -/
def gap (D : Cap α) (obs : List (Reading α)) (m : α → Nat) (b : Nat)
    (xs : List α) : Option Nat :=
  if consistent D obs then some (hidden D obs m b xs) else none

/-- An extension must cost less than both the remaining residual and the
maximum amount the extension can remove. -/
theorem extension_window {D : Cap α} {obs : List (Reading α)} {r : α → Nat}
    (fit : Fits D obs r) (m : α → Nat) (x y : α) (c : Nat)
    (hm : m y = m x + c) (better : total m r y < total m r x) :
    c < min (r x) (D.d x y) := by
  have bound := fit.1 x y
  unfold total at better
  omega

/-- An exact reading fixes the incumbent score in every compatible world. -/
theorem incumbent_iff {D : Cap α} {obs : List (Reading α)}
    (ok : consistent D obs = true) (m : α → Nat) (a : α) (v tol : Nat)
    (ha : Reading.mk a v v ∈ obs) (xs : List α) :
    hidden D obs m (m a + v) xs ≤ tol ↔
    ∀ r, Fits D obs r → ∀ x ∈ xs, total m r a ≤ total m r x + tol := by
  rw [certified_iff ok]
  have exactAt : ∀ r, Fits D obs r → r a = v := by
    intro r fit
    have h : v ≤ r a ∧ r a ≤ v := fit.2 _ ha
    exact Nat.le_antisymm h.2 h.1
  constructor
  · intro h r fit x hx
    unfold total
    rw [exactAt r fit]
    exact h r fit x hx
  · intro h r fit x hx
    rw [← exactAt r fit]
    exact h r fit x hx

end CompressionSearch
