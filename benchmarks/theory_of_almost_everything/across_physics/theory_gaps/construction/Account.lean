import Std

namespace Construction

/-- A candidate implementation with charged program, constants and corrections. -/
structure Bill where
  rule : Nat
  data : Nat
  residual : Nat
  memory : Nat
  work : Nat
  worst : Nat

def bits (b : Bill) := b.rule + b.data + b.residual
def Within (s t e : Nat) (b : Bill) :=
  b.memory ≤ s ∧ b.work ≤ t ∧ b.worst ≤ e
def Achieves (L : Bill → Prop) (s t e k : Nat) :=
  ∃ b, L b ∧ Within s t e b ∧ bits b ≤ k
def Opt (L : Bill → Prop) (s t e k : Nat) :=
  Achieves L s t e k ∧ ∀ m, Achieves L s t e m → k ≤ m

/-- Include language, storage and execution overhead separately. -/
def Compiles (L M : Bill → Prop) (a u v : Nat) :=
  ∀ b, L b → ∃ c, M c ∧ bits c ≤ bits b + a ∧
    c.memory ≤ b.memory + u ∧ c.work ≤ b.work + v ∧ c.worst ≤ b.worst

theorem translate {L M : Bill → Prop} {a u v s t e k : Nat}
    (f : Compiles L M a u v) (h : Achieves L s t e k) :
    Achieves M (s+u) (t+v) e (k+a) := by
  obtain ⟨b,hb,⟨p,q,r⟩,l⟩ := h
  obtain ⟨c,hc,i,j,m,n⟩ := f b hb
  exact ⟨c,hc,⟨by omega,by omega,by omega⟩,by omega⟩

theorem native_bound {L M : Bill → Prop} {a s t e k m : Nat}
    (f : Compiles L M a 0 0) (x : Opt L s t e k) (y : Opt M s t e m) :
    m ≤ k+a :=
  y.2 _ (translate f x.1)

theorem equal_frontiers {L M : Bill → Prop}
    (f : Compiles L M 0 0 0) (g : Compiles M L 0 0 0) (s t e k : Nat) :
    Achieves L s t e k ↔ Achieves M s t e k :=
  ⟨fun h => translate f h,fun h => translate g h⟩

/-- A marginal benefit must cover the one-time construction of the reference. -/
theorem amortize (header cold warm n : Nat) (h : warm ≤ cold) :
    header + n * warm < n * cold ↔ header < n * (cold - warm) := by
  have z : n * (cold - warm) + n * warm = n * cold := by
    rw [← Nat.mul_add,Nat.sub_add_cancel h]
  omega

/-- A graph with two weighted arcs implements sampling between knots. -/
theorem knot (x y q : Int) (hq : q ≠ 0) : (q*x + 0*y) / q = x := by
  simp [Int.mul_ediv_cancel_left _ hq]

theorem interpolant (x y q a : Int) :
    ((q-a)*x + a*y) / q = (q*x + a*(y-x)) / q := by
  rw [Int.sub_mul,Int.mul_sub]
  congr 1
  omega

variable {W Q : Type}

def Reads (see : W → Q → Int) (r : Q → Int) (w : W) (y : Q → Int) :=
  ∀ q, see w q - r q ≤ y q ∧ y q ≤ see w q + r q
def Tells (A B : W → Prop) (see : W → Q → Int) (r : Q → Int) :=
  ∃ decideA : (Q → Int) → Bool,
    (∀ w, A w → ∀ y, Reads see r w y → decideA y = true) ∧
    (∀ w, B w → ∀ y, Reads see r w y → decideA y = false)

/-- A and B include *all* feasible implementations and nuisance settings.
    Only counters included in see are visible. The output is a table
    of persistent readings with independently bounded integer errors. -/
theorem tell_iff (A B : W → Prop) (see : W → Q → Int) (r : Q → Int)
    (hr : ∀ q, 0 ≤ r q) :
    Tells A B see r ↔ ∀ a, A a → ∀ b, B b → ∃ q,
      see a q + 2*r q < see b q ∨ see b q + 2*r q < see a q := by
  classical
  constructor
  · rintro ⟨f,h,g⟩ a ha b hb
    apply Classical.byContradiction
    intro none
    let y := fun q => max (see a q) (see b q) - r q
    have joint (q : Q) :
        (see a q - r q ≤ y q ∧ y q ≤ see a q + r q) ∧
        (see b q - r q ≤ y q ∧ y q ≤ see b q + r q) := by
      have u := hr q
      have v : ¬ (see a q + 2*r q < see b q ∨ see b q + 2*r q < see a q) :=
        fun z => none ⟨q,z⟩
      dsimp only [y]
      omega
    have clash := (h a ha y (fun q => (joint q).1)).symm.trans
      (g b hb y (fun q => (joint q).2))
    contradiction
  · intro sep
    refine ⟨fun y => if ∃ w, A w ∧ Reads see r w y then true else false,?_,?_⟩
    · intro a ha y hy
      exact if_pos ⟨a,ha,hy⟩
    · intro b hb y hy
      apply if_neg
      rintro ⟨a,ha,h⟩
      obtain ⟨q,d⟩ := sep a ha b hb
      have i := h q
      have j := hy q
      omega

theorem hidden_costs {A B : W → Prop} {see : W → Q → Int} {r : Q → Int}
    (hr : ∀ q, 0 ≤ r q) {a b : W} (ha : A a) (hb : B b)
    (same : ∀ q, see a q = see b q) : ¬ Tells A B see r := by
  intro h
  obtain ⟨q,d⟩ := (tell_iff _ _ _ _ hr).mp h a ha b hb
  have := hr q
  rw [same q] at d
  omega

#print axioms translate
#print axioms native_bound
#print axioms equal_frontiers
#print axioms amortize
#print axioms knot
#print axioms interpolant
#print axioms tell_iff
#print axioms hidden_costs
end Construction
