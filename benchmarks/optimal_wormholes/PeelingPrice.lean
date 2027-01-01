import Std

/-! Costs are integers in an agreed common currency. The incumbent is funded
and meets the error cap. Compare extra work from THIS checkpoint onward.
The code prices may include a shared dictionary, or charge both payloads. -/
namespace Wormhole.Sieve

structure Quote where
  decideCost : Nat
  peelCost : Nat
  verifyCost : Nat
  useCost : Nat
  unitPrice : Nat
  extraBits : Nat
  cheap : Nat
  full : Nat
  error : Nat
  limit : Nat
  remaining : Nat

def setup (q : Quote) := q.decideCost + q.peelCost + q.verifyCost
def work (q : Quote) (n : Nat) := setup q + n*q.useCost
def bill (q : Quote) (n : Nat) := q.extraBits + q.unitPrice * work q n + n*q.full
def fixed (q : Quote) := q.extraBits + q.unitPrice * setup q
def margin (q : Quote) := q.cheap - (q.full + q.unitPrice*q.useCost)
def worth (q : Quote) (n : Nat) : Prop :=
  q.error ≤ q.limit ∧ work q n ≤ q.remaining ∧ bill q n < n*q.cheap

/-- A paid rejection has no opportunity to refund the measurement. -/
theorem rejection (q : Quote) (n : Nat) :
    n*q.cheap ≤ n*q.cheap + q.unitPrice*setup q := Nat.le_add_right _ _

theorem break_even (q : Quote) (n : Nat) :
    bill q n < n*q.cheap ↔ fixed q < n*margin q := by
  unfold bill work fixed margin
  rw [Nat.mul_add,Nat.mul_sub_left_distrib,Nat.mul_add,
      Nat.mul_left_comm q.unitPrice n q.useCost]
  omega

/-- With a strictly positive incremental margin, the first profitable count
is one past the integer quotient. The work budget also imposes an upper bound. -/
theorem profitable_window (q : Quote) (n : Nat)
    (pos : 0 < margin q) (use : 0 < q.useCost) :
    worth q n ↔ q.error ≤ q.limit ∧ setup q ≤ q.remaining ∧
      fixed q / margin q + 1 ≤ n ∧ n ≤ (q.remaining - setup q) / q.useCost := by
  unfold worth
  rw [break_even,← Nat.div_lt_iff_lt_mul pos,Nat.le_div_iff_mul_le use]
  unfold work
  omega

theorem cached_use (q : Quote) (n : Nat)
    (pos : 0 < margin q) (use : q.useCost = 0) :
    worth q n ↔ q.error ≤ q.limit ∧ setup q ≤ q.remaining ∧
      fixed q / margin q + 1 ≤ n := by
  unfold worth
  rw [break_even,← Nat.div_lt_iff_lt_mul pos]
  simp only [work,use,Nat.mul_zero,Nat.add_zero]
  omega

theorem zero_margin (q : Quote) (n : Nat) (flat : margin q = 0) :
    ¬ worth q n := by
  simp [worth,break_even,flat]

/-- Exact choice for two complete code lengths. Allows a smaller model
after peeling. Multiply both bit prices by the same denominator for fractions. -/
def takeFull (before after price extra budget err limit : Nat) : Bool :=
  decide (err ≤ limit ∧ extra ≤ budget ∧ after + price*extra < before)

theorem decision (before after price extra budget err limit : Nat) :
    takeFull before after price extra budget err limit = true ↔
    err ≤ limit ∧ extra ≤ budget ∧ price*extra < before-after := by
  simp only [takeFull,decide_eq_true_eq]
  omega

/-- A pre-fit pruning certificate for an entire set of possible continuations.
The lower bounds have to hold for all completions, including interactions. -/
theorem prune {A : Type} {xs : List A} {code time : A → Nat}
    {base lower fee price : Nat}
    (bounds : ∀ a ∈ xs, lower ≤ code a ∧ fee ≤ time a)
    (stop : base ≤ lower + price*fee) :
    ∀ a ∈ xs, base ≤ code a + price*time a := by
  intro a h
  obtain ⟨c,t⟩ := bounds a h
  exact Nat.le_trans stop (Nat.add_le_add c (Nat.mul_le_mul_left price t))

/-- One 4-bit Rice header and at least one bit per residual. -/
theorem rice_floor (n k quotientSum : Nat) :
    4+n ≤ 4+n*(k+1)+quotientSum := by
  rw [Nat.mul_add,Nat.mul_one]
  omega

/-- Before purchase the unknown future code might be anywhere in an interval.
No decision on this common evidence can be optimal in both endpoint worlds. -/
theorem ambiguous {lo hi cost base : Nat}
    (good : lo+cost < base) (bad : base ≤ hi+cost) (d : Bool) :
    ¬ ((d = true ↔ lo+cost < base) ∧ (d = true ↔ hi+cost < base)) := by
  intro h
  exact (Nat.not_lt.mpr bad) (h.2.mp (h.1.mpr good))

/-- With probabilities given as exact natural weights, pay for searching
in ALL worlds. Benefit counts only outcomes actually retained. -/
theorem paid_option (wins losses saving cost : Nat) :
    wins*cost + losses*cost < wins*saving ↔ (wins+losses)*cost < wins*saving := by
  rw [Nat.add_mul]

/-- Primitive pair with zero individual correlation to the product.
The four examples enumerate independent signs. Each coordinate is
orthogonal both to the other and to the target. -/
def dot (x y : List Int) := (List.zipWith (· * ·) x y).sum

theorem orthogonal_pair :
    let x : List Int := [1,1,-1,-1]
    let y : List Int := [1,-1,1,-1]
    let target : List Int := [1,-1,-1,1]
    dot x target = 0 ∧ dot y target = 0 ∧ dot x y = 0 ∧
    List.zipWith (· * ·) x y = target ∧ dot target target = 4 := by decide

/-- On a repeated four-state XOR the same singleton scores allow both
a world with no joint gain and one with a profitable conjunction. -/
theorem singleton_blind (test : Nat → Nat → Bool) :
    ¬ ((test 8 8 = true ↔ 2+1 < 8) ∧ (test 8 8 = true ↔ 8+1 < 8)) :=
  ambiguous (by decide) (by decide) _

end Wormhole.Sieve
