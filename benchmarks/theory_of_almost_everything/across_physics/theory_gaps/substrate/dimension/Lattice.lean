import Capacity
open Capacity
namespace Lattice

abbrev Site (d : Nat) := Fin d → Int
abbrev Word (d s : Nat) := Fin d → Fin s

-- A concrete radix codec for d independent coordinates.
theorem digits (s : Nat) (hs : 0 < s) (d : Nat) :
    ∃ enc : Word d s → Fin (s^d), ∃ dec : Fin (s^d) → Word d s,
    (∀ x, dec (enc x) = x) ∧ (∀ n, enc (dec n) = n) := by
  induction d with
  | zero =>
    refine ⟨fun _ => ⟨0,by simp⟩,fun _ i => Fin.elim0 i,?_,?_⟩
    · intro x; funext i; exact Fin.elim0 i
    · intro n; apply Fin.ext
      have := n.isLt
      simp only [Nat.pow_zero] at this
      simp only
      omega
  | succ d ih =>
    obtain ⟨f,g,undo,redo⟩ := ih
    rw [Nat.pow_succ, Nat.mul_comm (s^d)]
    let tail (x : Word (d+1) s) : Word d s := fun j => x j.succ
    let put (x : Word (d+1) s) : Fin (s*s^d) :=
      ⟨(x 0).val + s * (f (tail x)).val, by
        have h := Nat.mul_le_mul_left s
          (show (f (tail x)).val+1 ≤ s^d from (f (tail x)).isLt)
        rw [Nat.mul_succ] at h
        omega⟩
    let hi (n : Fin (s*s^d)) : Fin (s^d) := ⟨n.val/s,Nat.div_lt_of_lt_mul n.isLt⟩
    let lo (n : Fin (s*s^d)) : Fin s := ⟨n.val%s,Nat.mod_lt _ hs⟩
    let get (n : Fin (s*s^d)) : Word (d+1) s := Fin.cases (lo n) (g (hi n))
    refine ⟨put,get,?_,?_⟩
    · intro x
      have h : hi (put x) = f (tail x) := by
        apply Fin.ext
        simp only [hi,put,Nat.add_mul_div_left _ _ hs,Nat.div_eq_of_lt (x 0).isLt,Nat.zero_add]
      funext i
      refine Fin.cases ?_ (fun j => ?_) i
      · apply Fin.ext
        simp only [get,Fin.cases_zero,lo,put,Nat.add_mul_mod_self_left,Nat.mod_eq_of_lt (x 0).isLt]
      · simp only [get,Fin.cases_succ,h,undo,tail]
    · intro n
      have h : tail (get n) = g (hi n) := by
        funext j; simp only [tail,get,Fin.cases_succ]
      apply Fin.ext
      simp only [put,h,redo,get,Fin.cases_zero,lo,hi,Nat.mod_add_div]

variable {d s : Nat}
def walk (x v : Site d) : Site d := fun i => x i + v i
def scale (s : Nat) (v : Site d) : Site d := fun i => (s : Int) * v i
def Compatible (s : Nat) (Q : Site d → Site d) :=
  ∀ x v, Q (walk x (scale s v)) = walk (Q x) v

theorem reversible (x v : Site d) :
    walk (walk x v) (fun i => -v i) = x := by
  funext i; simp only [walk]; omega

-- No choice of representative, linearity, origin or cell shape is assumed.
def centre (s : Nat) (x : Site d) : Site d := fun i => x i / (s : Int)
theorem centreWorks (hs : 0 < s) : Compatible s (centre (d:=d) s) := by
  intro x v; funext i
  exact Int.add_mul_ediv_left _ _ (by omega)

def remnant (hs : 0 < s) (x : Site d) : Word d s := fun i =>
  ⟨(x i % (s : Int)).toNat,
    (Int.toNat_lt (Int.emod_nonneg _ (by omega))).mpr (Int.emod_lt_of_pos _ (by omega))⟩
def liftWord (w : Word d s) : Site d := fun i => (w i).val
def child (Q : Site d → Site d) (y : Site d) (w : Word d s) : Site d :=
  walk (liftWord w) (scale s (fun i => y i - Q (liftWord w) i))

-- Every coarse site has exactly one fine site for EACH residue vector.
theorem onto {Q : Site d → Site d} (ok : Compatible s Q) (y : Site d) (w : Word d s) :
    Q (child Q y w) = y := by
  unfold child
  rw [ok]
  funext i
  simp only [walk]
  omega

theorem detail (hs : 0 < s) (Q : Site d → Site d) (y : Site d) (w : Word d s) :
    remnant hs (child Q y w) = w := by
  funext i
  apply Fin.ext
  simp only [remnant,child,walk,scale,Int.add_mul_emod_self_left,liftWord]
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  simp

theorem restore (hs : 0 < s) {Q : Site d → Site d} (ok : Compatible s Q) (x : Site d) :
    child Q (Q x) (remnant hs x) = x := by
  let base := liftWord (remnant hs x)
  have split : walk base (scale s (centre s x)) = x := by
    funext i
    simp only [base,walk,liftWord,remnant,scale,centre,
      Int.toNat_of_nonneg (Int.emod_nonneg _ (show (s : Int) ≠ 0 by omega))]
    exact Int.emod_add_ediv _ _
  have h := ok base (centre s x)
  rw [split] at h
  have diff : (fun i => Q x i - Q base i) = centre s x := by
    funext i
    rw [h]
    simp only [walk]; omega
  change walk base (scale s (fun i => Q x i - Q base i)) = x
  rw [diff,split]

theorem exactCost {k : Nat} {Q : Site d → Site d} (ok : Compatible (2^k) Q) :
    Recovers Q (k*d) ∧ ∀ b, Recovers Q b → k*d ≤ b := by
  have hs : 0 < (2:Nat)^k := Nat.pow_pos (by decide)
  obtain ⟨enc,dec,t,c⟩ := digits _ hs d
  constructor
  · unfold Recovers
    rw [Nat.pow_mul]
    refine ⟨fun x => enc (remnant hs x), fun y n => child Q y (dec n), ?_⟩
    intro x
    simp only [t,restore hs ok]
  · intro b feasible
    let y : Site d := fun _ => 0
    let pts := fun i => child Q y (dec i)
    have dist : ∀ i j, pts i = pts j → i = j := by
      intro i j eq
      have h := congrArg (fun x => enc (remnant hs x)) eq
      simpa only [pts,detail,c] using h
    have h := capacity feasible pts dist (fun _ => (0 : Fin 1)) (by
      intro i j _
      simp only [pts,onto ok])
    apply (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    rw [Nat.pow_mul]
    rwa [Nat.one_mul] at h

theorem recurse {Q : Site d → Site d} (ok : Compatible 2 Q) (k : Nat) :
    Compatible (2^k) (level Q k) := by
  induction k with
  | zero => intro x v; funext i; simp [level,scale,walk]
  | succ k ih =>
    intro x v
    have sc : scale (2^(k+1)) v = scale 2 (scale (2^k) v) := by
      funext i
      rw [Nat.pow_succ,Nat.mul_comm]
      simp only [scale,Int.natCast_mul,Int.mul_assoc]
    simp only [level,sc]
    rw [ok,ih]

theorem allDimensions (d : Nat) :
    ∃ Q : Site d → Site d, Compatible 2 Q ∧ ∀ k,
      Recovers (level Q k) (k*d) ∧ ∀ b, Recovers (level Q k) b → k*d ≤ b := by
  have ok : Compatible 2 (centre (d:=d) 2) := centreWorks (by decide)
  exact ⟨_,ok,fun k => exactCost (recurse ok k)⟩

#print axioms digits
#print axioms reversible
#print axioms centreWorks
#print axioms onto
#print axioms detail
#print axioms restore
#print axioms exactCost
#print axioms recurse
#print axioms allDimensions
end Lattice
