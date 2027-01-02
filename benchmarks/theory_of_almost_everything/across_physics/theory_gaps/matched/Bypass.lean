import Minimum

/- An unknown fee of 0 or 2 applies to every fresh transaction, including
   a matched bypass. The extra map charge applies only to fresh symbolic
   requests. Neither fee is visible at the actuator. -/
namespace Bypass
inductive Arm where
  | ready | fresh | direct
open Arm
abbrev Q := Arm × Int

def read (b : Int) (fee cost : Bool) (q : Q) : Bool :=
  let m := b - if fee then 2 else 0
  match q.1 with
  | ready => decide (q.2 ≤ b)
  | direct => decide (q.2 ≤ m)
  | fresh => decide (q.2 ≤ m - if cost then 2 else 0)

theorem confounded (b k : Int) :
    read b true false (ready,k) = read b false true (ready,k) ∧
    read b true false (fresh,k) = read b false true (fresh,k) := by
  simp [read]

/-- Ten feasible alternating worlds. The first two have capacity 8
    and fee 2. The next eight have capacities 8,10,12,14 and no fee. -/
def b (i : Nat) := max 8 (Minimum.baseline i-2)
def fee (i : Nat) := decide (i < 2)
def shift : Q → Minimum.Q
  | (fresh,k) => (true,k+2)
  | (direct,k) => (false,k+2)
  | (ready,k) => (false,if k ≤ 8 then 8 else k+2)

theorem valid (i : Nat) (h : i < 10) : 8 ≤ b i ∧ b i ≤ 15 := by
  unfold b Minimum.baseline
  omega

theorem equiv (i : Nat) (q : Q) :
    read (b i) (fee i) (Minimum.label i) q = Minimum.answer i (shift q) := by
  obtain ⟨a,k⟩ := q
  have m : b i - (if fee i then 2 else 0) = Minimum.baseline i - 2 := by
    by_cases h : i<2 <;> simp [fee,h,b,Minimum.baseline] <;> omega
  have r : 8 ≤ Minimum.baseline i := by unfold Minimum.baseline; omega
  cases a with
  | ready =>
    by_cases h : k ≤ 8 <;> simp [read,Minimum.answer,Minimum.bit,shift,h,b] <;> omega
  | direct =>
    simp only [read,shift,Minimum.answer,Minimum.bit,m]
    simp
    omega
  | fresh =>
    simp only [read,shift,Minimum.answer,Minimum.bit,m]
    cases Minimum.label i <;> simp <;> omega

def Good (f : Int → Bool → Bool → Bool) :=
  ∀ u : Int, 8 ≤ u → u ≤ 15 → ∀ z c, f u z c = c

theorem fixed_lower (qs : List Q) (decode : List Bool → Bool)
    (ok : Good (fun u z c => decode (qs.map (read u z c)))) : 9 ≤ qs.length := by
  have works (i : Nat) (hi : i < 10) :
      decode ((qs.map shift).map (Minimum.answer i)) = Minimum.label i := by
    obtain ⟨l,h⟩ := valid i hi
    have e : read (b i) (fee i) (Minimum.label i) = Minimum.answer i ∘ shift :=
      funext (equiv i)
    rw [List.map_map,← e]
    exact ok (b i) l h (fee i) (Minimum.label i)
  have grow (i : Nat) (h : i ≤ 9) : i ≤ Minimum.weight (qs.map shift) i := by
    induction i with
    | zero => omega
    | succ i ih =>
      have w := ih (by omega)
      obtain ⟨p,q⟩ := Minimum.increasing (qs.map shift) i
      have d : Minimum.weight (qs.map shift) i ≠ Minimum.weight (qs.map shift) (i+1) := by
        intro eq
        apply Minimum.flips i
        exact (works i (by omega)).symm.trans
          ((congrArg decode (q eq)).trans (works (i+1) (by omega)))
      omega
  have g := grow 9 (by decide)
  have l : Minimum.weight (qs.map shift) 9 ≤ ((qs.map shift).map (Minimum.answer 9)).length :=
    List.length_filter_le _ _
  simp only [List.length_map] at l
  omega

inductive Tree where
  | leaf : Bool → Tree
  | node : Q → Tree → Tree → Tree
open Tree

def run (u : Int) (z c : Bool) : Tree → Bool
  | leaf v => v
  | node q x y => if read u z c q then run u z c y else run u z c x

def translate : Tree → Minimum.Tree
  | leaf v => .done v
  | node q x y => .ask (shift q) (translate x) (translate y)

theorem simulation (i : Nat) (t : Tree) :
    Minimum.run (Minimum.baseline i) (Minimum.label i) (translate t) =
      run (b i) (fee i) (Minimum.label i) t := by
  induction t with
  | leaf => rfl
  | node q l r ih jh =>
    have m := equiv i q
    unfold Minimum.answer at m
    simp only [run,translate,Minimum.run,m,ih,jh]

theorem adaptive_lower (t : Tree) (ok : Good (fun u z c => run u z c t)) :
    4 ≤ Minimum.depth (translate t) := by
  have h := Minimum.capacity (translate t) 0 10 (by
    intro i _ a
    obtain ⟨l,u⟩ := valid i (by omega)
    rw [simulation]
    exact ok (b i) l u _ _)
  by_cases small : Minimum.depth (translate t) ≤ 3
  · have w : 2^Minimum.depth (translate t) ≤ (2:Nat)^3 :=
      Nat.pow_le_pow_right (by decide) small
    omega
  · omega

def test (k : Int) := node (fresh,k) (leaf true) (leaf false)
def four := node (ready,10) (node (direct,8) (test 6) (test 8))
  (node (direct,12) (node (direct,10) (test 8) (test 10))
                    (node (direct,14) (test 12) (test 14)))
def nine : List Q := [(fresh,6),(fresh,8),(direct,8),(fresh,10),(direct,10),
                      (fresh,12),(direct,12),(fresh,14),(direct,14)]
theorem upper : Minimum.depth (translate four) = 4 ∧ nine.length = 9 ∧
    ∀ i : Fin 8, ∀ z c : Bool,
      run (8+i.val : Int) z c four = c ∧
      Minimum.oddRule (nine.map (read (8+i.val : Int) z c)) = c := by
  set_option maxRecDepth 4096 in decide

#print axioms confounded
#print axioms valid
#print axioms equiv
#print axioms fixed_lower
#print axioms simulation
#print axioms adaptive_lower
#print axioms upper
end Bypass
