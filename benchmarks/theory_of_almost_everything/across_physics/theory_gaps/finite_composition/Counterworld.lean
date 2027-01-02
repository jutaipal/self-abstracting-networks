import Interface
import Product

/- A controlled finite world. A binary switch picks the route. A shutter
   advances the chosen graded coordinate. Its quantization feeds back to the
   switch. Sectors couple when unlocked. Each party has this same machine. -/
namespace Counterworld
open FiniteInterface ProductTest

structure Cell (n : Nat) where
  route : Bool
  x : Grid n
  sector : Bool

structure Control where
  left : Bool
  right : Bool
  unlock : Bool

variable {n : Nat}

def active (s : Cell n) (c : Control) := if s.route then c.left else c.right

def step (s : Cell n) (c : Control) : Cell n :=
  let y := if active s c then tick n s.x else s.x
  ⟨bin n y, y, if c.unlock then !s.sector else s.sector⟩

def lit (s : Cell n) (l r : Bool) :=
  let c : Control := ⟨l,r,false⟩
  active s c && (step s c).route

def click (s : Cell n) (l r : Bool) : Nat := if lit s l r then 1 else 0

/-- Shutters really control the graded level, and the level controls a
    subsequent discrete decision. The side lock has an active positive control. -/
theorem active_coupling (n : Nat) :
    ∃ s : Cell n, click s true false = 1 ∧ click s false true = 0 ∧
      (step s ⟨true,false,false⟩).route ≠ (step s ⟨false,true,false⟩).route ∧
      (step s ⟨true,false,true⟩).sector ≠ s.sector := by
  refine ⟨⟨true,⟨n,by omega⟩,false⟩,?_⟩
  simp [click,lit,active,step,tick,bin]
  omega

def count (ss : List (Cell n)) (l r : Bool) : Nat :=
  (ss.map (fun s => click s l r)).sum

/-- No cross term. The same list of hidden states is probed in each setting.
    A positive background can be added to all four counts. -/
theorem additive (ss : List (Cell n)) (bg : Nat) :
    (bg + count ss true true) + (bg + count ss false false) =
    (bg + count ss true false) + (bg + count ss false true) := by
  induction ss with
  | nil => rfl
  | cons s rest ih =>
    have point : click s true true + click s false false =
        click s true false + click s false true := by
      cases h : s.route <;> simp [click,lit,step,active,h]
    simp only [count,List.map_cons,List.sum_cons] at ih ⊢
    omega

def Locked (s t : Cell n) := ∃ c : Control, c.unlock = false ∧ step s c = t

theorem no_cross {s t : Cell n} (w : Walk Locked s t) : t.sector = s.sector := by
  induction w with
  | here => rfl
  | more _ move ih =>
    obtain ⟨c,closed,rfl⟩ := move
    simp [step,closed,ih]

def Next (s : Cell n) (a : Control) (t : Cell n) := t = step s a

theorem unique_next (s t u : Cell n) (a : Control) (ht : Next s a t) (hu : Next s a u) :
    t = u := ht.trans hu.symm

/-- A concrete all-positive joint preparation, even if neither party gives
    an exact zero in either channel. -/
def localTable (s : Cell n) (i : Fin 2) : Int :=
  if lit s (decide (i.val = 0)) true then 2 else 1

def joint (s t : Cell n) (i j : Fin 2) := localTable s i * localTable t j

theorem unentangled (s t : Cell n) : OneProduct (joint s t) := by
  exact ⟨1,localTable s,localTable t,by decide,fun _ _ => Int.one_mul _⟩

/-- All four absences hold in the SAME family at every resolution. These are
    operational tests, not definitions of quantum mechanics. -/
theorem together (n : Nat) :
    (∀ (ss : List (Cell n)) (bg : Nat), (bg+count ss true true)+(bg+count ss false false)
       = (bg+count ss true false)+(bg+count ss false true)) ∧
    (∀ s t : Cell n, Walk Locked s t → t.sector = s.sector) ∧
    (∀ (s t u : Cell n) (a : Control), Next s a t → Next s a u → t = u) ∧
    (∀ s t : Cell n, OneProduct (joint s t)) :=
  ⟨additive,fun _ _ => no_cross,unique_next,unentangled⟩

/-- A common hidden ensemble may correlate outcomes. For every member,
    Alice's answer uses only her setting and Bob's only his. The same list
    (including multiplicities) must be used at all four settings. -/
structure Local where
  a0 : Bool
  a1 : Bool
  b0 : Bool
  b1 : Bool

def matchBit (a b : Bool) : Int := if a = b then 1 else 0

def score (s : Local) :=
  matchBit s.a0 s.b0 + matchBit s.a0 s.b1 +
  matchBit s.a1 s.b0 - matchBit s.a1 s.b1

theorem corners (s : Local) : score s = 0 ∨ score s = 2 := by
  rcases s with ⟨a,b,c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;> decide

theorem bell_bound (ss : List Local) :
    0 ≤ (ss.map score).sum ∧ (ss.map score).sum ≤ 2 * (ss.length : Int) := by
  induction ss with
  | nil => simp
  | cons s rest ih =>
    have t := corners s
    simp only [List.map_cons,List.sum_cons,List.length_cons]
    omega

/-- Positive matching counts 28,28,28,4 out of 32. Each setting can split
    the matching and mismatching totals equally between their two outcomes.
    The bound excludes a common local table even with symmetric background. -/
theorem positive_violation (scale floor : Nat) :
    2*(32*scale+2*floor) <
       (28*scale+floor)+(28*scale+floor)+(28*scale+floor)-(4*scale+floor)
      ↔ floor < 8*scale := by
  omega

#print axioms active_coupling
#print axioms additive
#print axioms no_cross
#print axioms unique_next
#print axioms unentangled
#print axioms together
#print axioms corners
#print axioms bell_bound
#print axioms positive_violation
end Counterworld
