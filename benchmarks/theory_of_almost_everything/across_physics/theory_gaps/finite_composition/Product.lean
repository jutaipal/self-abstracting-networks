import Std

/- Finite arrays of integers. No wavefunction, inner-product probability rule,
   tensor postulate or continuous field. Exact units can be scaled. -/
namespace ProductTest

def total : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n+1, f => f 0 + total n (fun i => f i.succ)

private theorem zeroTotal (n : Nat) : total n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => exact (show (0 : Int) + total n (fun _ => 0) = 0 by omega)

private theorem delta (n : Nat) (i : Fin n) (f : Fin n → Int) :
    total n (fun k => if k = i then f k else 0) = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    refine Fin.cases ?_ (fun j => ?_) i
    · simp only [total, if_true, if_neg (Fin.succ_ne_zero _), zeroTotal, Int.add_zero]
    · have ne : (0 : Fin (n+1)) ≠ j.succ := Ne.symm (Fin.succ_ne_zero j)
      simp only [total, if_neg ne, Int.zero_add, Fin.succ_inj]
      exact ih j (fun k => f k.succ)

private theorem difference (n : Nat) (f g : Fin n → Int) :
    total n f - total n g = total n (fun i => f i - g i) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h := ih (fun i => f i.succ) (fun i => g i.succ)
    simp only [total]
    omega

/-- Probes with entries exclusively in {1,2} suffice. Subtracting the
    all-ones probe isolates a coordinate without sending a basis zero. -/
def Probe {n : Nat} (x : Fin n → Int) := ∀ i, x i = 1 ∨ x i = 2

theorem separate {n : Nat} (f : Fin n → Int)
    (vanish : ∀ x : Fin n → Int, Probe x → total n (fun k => f k * x k) = 0)
    (i : Fin n) : f i = 0 := by
  let x := fun k : Fin n => if k = i then (2 : Int) else 1
  have px : Probe x := by
    intro k
    dsimp only [x]
    split <;> simp
  have a := vanish x px
  have b := vanish (fun _ => 1) (fun _ => Or.inl rfl)
  have eq : (fun k => f k * x k - f k * 1) = (fun k => if k = i then f k else 0) := by
    funext k
    dsimp only [x]
    split <;> omega
  have h := difference n (fun k => f k * x k) (fun k => f k * 1)
  rw [a, b, eq, delta] at h
  exact h.symm

abbrev Table (m n : Nat) := Fin m → Fin n → Int

variable {m n : Nat}

/-- Contraction against the product x_i y_j, grouped by rows. -/
def against (w : Table m n) (x : Fin m → Int) (y : Fin n → Int) :=
  total m (fun i => total n (fun j => w i j * y j) * x i)

theorem no_orthogonal_residual (w : Table m n)
    (h : ∀ x y, Probe x → Probe y → against w x y = 0) :
    ∀ i j, w i j = 0 := by
  intro i j
  apply separate (w i) _ j
  intro y py
  exact separate (fun a => total n (fun b => w a b * y b))
    (fun x px => h x y px py) i

/-- One product, allowing a nonzero common scale. For pure tables exclude
    the zero table separately. This test does not certify a mixed state. -/
def OneProduct (w : Table m n) :=
  ∃ (d : Int) (x : Fin m → Int) (y : Fin n → Int), d ≠ 0 ∧
    ∀ i j, d * w i j = x i * y j

def MinorsVanish (w : Table m n) :=
  ∀ i k j l, w i j * w k l = w i l * w k j

theorem product_iff (w : Table m n) : OneProduct w ↔ MinorsVanish w := by
  constructor
  · rintro ⟨d,x,y,ne,h⟩ i k j l
    apply Int.eq_of_mul_eq_mul_left (Int.mul_ne_zero ne ne)
    have reorder (a b c e : Int) : a*b*(c*e) = a*c*(b*e) := by
      rw [Int.mul_assoc a b, Int.mul_left_comm b c, Int.mul_assoc a c]
    rw [reorder d d (w i j) (w k l), reorder d d (w i l) (w k j),
        h i j, h k l, h i l, h k j, reorder (x i) (y j) (x k) (y l),
        reorder (x i) (y l) (x k) (y j), Int.mul_comm (y l) (y j)]
  · intro h
    by_cases nz : ∃ a b, w a b ≠ 0
    · obtain ⟨a,b,pivot⟩ := nz
      refine ⟨w a b,fun i => w i b,w a,pivot,?_⟩
      intro i j
      rw [Int.mul_comm (w a b) (w i j)]
      exact h i a j b
    · refine ⟨1,fun _ => 0,fun _ => 0,by decide,?_⟩
      intro i j
      have z : w i j = 0 := Classical.byContradiction fun ne => nz ⟨i,j,ne⟩
      rw [z]
      rfl

/-- Strictly positive classical mixture of two product count tables. -/
def u (i : Fin 2) : Int := if i.val = 0 then 1 else 2
def v (i : Fin 2) : Int := if i.val = 0 then 2 else 1
def mixed (i j : Fin 2) := u i * u j + v i * v j

theorem mixture_counterexample : ¬ OneProduct mixed := by
  intro h
  have t := (product_iff mixed).mp h 0 1 0 1
  exact (by decide : mixed 0 0 * mixed 1 1 ≠ mixed 0 1 * mixed 1 0) t

#print axioms separate
#print axioms no_orthogonal_residual
#print axioms product_iff
#print axioms mixture_counterexample
end ProductTest
