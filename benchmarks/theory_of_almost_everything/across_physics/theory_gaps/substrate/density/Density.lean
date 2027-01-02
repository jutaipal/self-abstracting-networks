import Std
namespace Density

def splitPair (x y : Bool) := (x != y,x)
def recover (c detail : Bool) := (detail,detail != c)
theorem reversible (x y : Bool) :
    recover (splitPair x y).1 (splitPair x y).2 = (x,y) := by
  cases x <;> cases y <;> decide

theorem cancel (x y z : Bool) : ((x != y) != (y != z)) = (x != z) := by
  cases x <;> cases y <;> cases z <;> decide

-- An independent bit stream with one-count v and zero-count u has
-- post-merge one-count 2uv out of (u+v)^2.
theorem independentFixed (u v : Nat) :
    u*v + v*u = v*(u+v) ↔ v = 0 ∨ u = v := by
  rw [Nat.mul_comm u v, Nat.mul_add, Nat.add_left_cancel_iff]
  constructor
  · intro h
    by_cases z : v = 0
    · exact Or.inl z
    · exact Or.inr (Nat.eq_of_mul_eq_mul_left (by omega : 0 < v) h)
  · rintro (h|h) <;> simp [h]

-- Independent hidden labels with positive total weight. The observation is
-- 1 when consecutive labels differ. Counts use no real-number arithmetic.
def weight (u v : Nat) (a : Bool) := if a then v else u
abbrev Kernel := Bool → Bool → Bool → Nat
def edge (u v : Nat) : Kernel :=
  fun x z b => if (x != z) = b then weight u v z else 0

-- Sum over middle label and first output. The second output is fixed by XOR.
def join (K : Kernel) : Kernel := fun x z b =>
  K x false false * K false z b + K x false true * K false z (!b) +
  (K x true false * K true z b + K x true true * K true z (!b))

def times (a : Nat) (K : Kernel) : Kernel := fun x z b => a * K x z b
def levels (K : Kernel) : Nat → Kernel
  | 0 => K
  | k+1 => join (levels K k)

theorem oneMerge (u v : Nat) : join (edge u v) = times (u+v) (edge u v) := by
  funext x z b
  cases x <;> cases z <;> cases b <;> simp [join,edge,weight,times,Nat.add_mul]

theorem scaleJoin (a : Nat) (K : Kernel) :
    join (times a K) = times (a*a) (join K) := by
  funext x z b
  simp only [join,times,Nat.mul_add]
  simp only [Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc]

-- factor counts the hidden interior labels in each length-2^k block.
def factor (s : Nat) : Nat → Nat
  | 0 => 1
  | k+1 => factor s k * factor s k * s

theorem factorSize (s k : Nat) : factor s k * s = s^(2^k) := by
  induction k with
  | zero => simp [factor]
  | succ k ih =>
    rw [factor,Nat.pow_succ 2 k,Nat.pow_mul,Nat.pow_two,← ih]
    simp only [Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc]

theorem coarseKernel (u v k : Nat) :
    levels (edge u v) k = times (factor (u+v) k) (edge u v) := by
  induction k with
  | zero => funext x z b; simp [levels,factor,times]
  | succ k ih =>
    rw [levels,ih,scaleJoin,oneMerge,factor]
    funext x z b
    simp only [times,Nat.mul_assoc]

def paths (K : Kernel) : List Bool → Bool → Nat
  | [], _ => 1
  | b::bs, x => K x false b * paths K bs false + K x true b * paths K bs true

theorem pathScale (a : Nat) (K : Kernel) (bs : List Bool) (x : Bool) :
    paths (times a K) bs x = a^bs.length * paths K bs x := by
  induction bs generalizing x with
  | nil => simp [paths]
  | cons b bs ih =>
    simp only [paths,times,ih,List.length_cons,Nat.pow_succ,Nat.mul_add]
    simp only [Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc]

def mass (u v k : Nat) (bs : List Bool) :=
  u * paths (levels (edge u v) k) bs false + v * paths (levels (edge u v) k) bs true

-- After dividing by total label weight at the respective depths, every word
-- has identical probability. This includes correlations of all orders.
theorem invariantWord (u v k : Nat) (bs : List Bool) :
    mass u v k bs * (u+v)^bs.length =
      mass u v 0 bs * ((u+v)^(2^k))^bs.length := by
  unfold mass
  rw [coarseKernel u v k,← factorSize,Nat.mul_pow,levels]
  simp only [pathScale,Nat.add_mul]
  simp only [Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc]

theorem defectMass (u v : Nat) : mass u v 0 [true] = u*v+v*u := by
  simp [mass,levels,paths,edge,weight]

theorem differentDensities :
    mass 15 1 0 [true] = 30 ∧ mass 14 2 0 [true] = 56 ∧
    mass 12 4 0 [true] = 96 := by decide

#print axioms reversible
#print axioms cancel
#print axioms independentFixed
#print axioms oneMerge
#print axioms scaleJoin
#print axioms factorSize
#print axioms coarseKernel
#print axioms pathScale
#print axioms invariantWord
#print axioms defectMass
#print axioms differentDensities
end Density
