import Std

/- All candidates describe the same required data at the same fidelity.
   Compare lengths of complete messages in bits. A compiler is allowed to
   change the representation while preserving the decoded result. -/
namespace NativeMDL

/-- body includes the model, parameters and encoded residuals. -/
def total (header body : Nat) := header + body

theorem common_header (a b h : Nat) :
    total h a < total h b ↔ a < b := by
  unfold total
  omega

/-- a has the shorter body. The receiver has to acquire its own decoder
    for each competing message. The header is paid once per archive. -/
theorem pay_once (a b ha hb : Nat) (shorter : a ≤ b) :
    total ha a < total hb b ↔ ha < hb + (b - a) := by
  unfold total
  omega

/-- An arbitrary advantage can be created by supplying the chosen primitive
    to just one receiver for free, even with equal complete lengths. -/
theorem subsidy (body h : Nat) (pos : 0 < h) :
    total 0 body < total h body ∧ total h body = total h body := by
  unfold total
  omega

variable {H : Type}
abbrev Code (H : Type) := H → Nat → Prop

def Shortest (A : Code H) (x : H) (n : Nat) := A x n ∧ ∀ k, A x k → n ≤ k

def Compiles (A B : Code H) (c : Nat) :=
  ∀ x n, A x n → ∃ m, B x m ∧ m ≤ n + c

theorem translate {A B : Code H} {c a b : Nat} {x : H}
    (ab : Compiles A B c) (ax : Shortest A x a) (bx : Shortest B x b) :
    b ≤ a + c := by
  obtain ⟨m,hm,bound⟩ := ab x a ax.1
  exact Nat.le_trans (bx.2 m hm) bound

/-- Every pair of nonnegative lengths consistent with the two overhead
    bounds preserves the strict win exactly beyond the sum of the bounds.
    This is a worst-case certificate. Specific compilers can do better. -/
theorem robust_iff (x y c d : Nat) :
    (∀ u v : Nat, u ≤ x+c → x ≤ u+d → v ≤ y+c → y ≤ v+d → u < v) ↔
    x + c + d < y := by
  constructor
  · intro h
    have := h (x+c) (y-d) (by omega) (by omega) (by omega) (by omega)
    omega
  · intro gap u v h1 _ _ h2
    omega

theorem portable {A B : Code H} {c d x y u v : Nat} {p q : H}
    (ab : Compiles A B c) (ba : Compiles B A d)
    (ap : Shortest A p x) (aq : Shortest A q y)
    (bp : Shortest B p u) (bq : Shortest B q v)
    (gap : x + c + d < y) : u < v :=
  (robust_iff x y c d).mpr gap u v
    (translate ab ap bp) (translate ba bp ap) (translate ab aq bq) (translate ba bq aq)

/-- One-time asymmetry need not dominate when the same definition is reused. -/
theorem amortise (a b ha hb n : Nat) (gain : a < b) (many : ha < n) :
    total ha (n*a) < total hb (n*b) := by
  have step := Nat.mul_le_mul_left n gain
  change n * (a + 1) ≤ n * b at step
  rw [Nat.mul_add, Nat.mul_one] at step
  unfold total
  omega

#print axioms common_header
#print axioms pay_once
#print axioms subsidy
#print axioms translate
#print axioms robust_iff
#print axioms portable
#print axioms amortise
end NativeMDL
