import DeepEconomics

/-! A row supplies its lower residual and exclusive upper bound once.
Combining blocks uses aligned coordinates. No observation is fetched by
the operation that combines the summaries. -/
namespace Wormhole.Nested.Reuse
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry
open Wormhole.Nested.Deep

abbrev Band := Nat × Option Nat
abbrev Bands := List Band

def meet (a b : Band) : Band :=
  (max a.1 b.1, match a.2,b.2 with
    | none,y => y
    | x,none => x
    | some x,some y => some (min x y))

theorem meet_assoc (a b c : Band) : meet (meet a b) c = meet a (meet b c) := by
  rcases a with ⟨x,_|x'⟩ <;> rcases b with ⟨y,_|y'⟩ <;> rcases c with ⟨z,_|z'⟩ <;>
    simp [meet,Nat.max_assoc,Nat.min_assoc]

theorem meet_comm (a b : Band) : meet a b = meet b a := by
  rcases a with ⟨x,_|x'⟩ <;> rcases b with ⟨y,_|y'⟩ <;> simp [meet,Nat.max_comm,Nat.min_comm]

def cell (e a x : Nat) : Band := (x-(a+e),some (x+e+1-a))

theorem cell_valid (e a x : Nat) :
    below (cell e a x).1 (cell e a x).2 = true ↔
      x ≤ a + (x-(a+e)) + e ∧ a + (x-(a+e)) ≤ x + e := by
  simp only [cell,below,decide_eq_true_eq]
  omega

theorem interval_cons (e j : Nat) (r : Row) (rs : List Row) :
    interval e j (r::rs) = meet (cell e (base r) (atCol r j)) (interval e j rs) := by
  rw [interval]
  cases h : (interval e j rs).2 <;> simp [cell,meet,h]

theorem interval_append (e j : Nat) (rs ts : List Row) :
    interval e j (rs++ts) = meet (interval e j rs) (interval e j ts) := by
  induction rs with
  | nil => simp [interval,meet]
  | cons r rs ih => rw [List.cons_append,interval_cons,ih,interval_cons,meet_assoc]

def spec (w e : Nat) (rs : List Row) : Bands :=
  (List.range w).map fun j => interval e j rs

def bounds (w e : Nat) (r : Row) : Bands :=
  let a := base r
  let values := r.toArray
  (List.range w).map fun j => cell e a (values[j]?.getD 0)

theorem block_read (w e : Nat) (r : Row) :
    bounds w e r = (List.range w).map fun j => cell e (base r) (atCol r j) := by
  simp [bounds,atCol,List.getD_eq_getElem?_getD]

def join (x y : Bands) := List.zipWith meet x y

theorem bounds_spec (w e : Nat) (r : Row) : bounds w e r = spec w e [r] := by
  simp [block_read,spec,interval,cell]

theorem aligned {α : Type} (f g : α → Band) (xs : List α) :
    join (xs.map f) (xs.map g) = xs.map fun j => meet (f j) (g j) := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp [join] at ih ⊢

theorem join_spec (w e : Nat) (rs ts : List Row) :
    join (spec w e rs) (spec w e ts) = spec w e (rs++ts) := by
  simp only [spec,aligned,interval_append]

theorem same_bounds (w e : Nat) (rs ts : List Row) :
    spec w e (rs++ts) = spec w e (ts++rs) := by
  unfold spec
  apply List.map_congr_left
  intro j _
  rw [interval_append,interval_append,meet_comm]

def quoteBands (bs : Bands) : Bool × Nat :=
  (bs.all fun b => below b.1 b.2, (bs.map fun b => b.1+1).sum)

theorem quote_spec (w e : Nat) (rs : List Row) :
    quoteBands (spec w e rs) = (check w e rs (derive e rs), bodyBits w (derive e rs)) := by
  let d : Problem := {data:=rs,width:=w,e:=e,budget:=0,capacity:=0,rent:=0}
  have h := assessment d
  apply Prod.ext
  · exact Bool.eq_iff_iff.mpr (h.1.trans check_iff.symm)
  · exact h.2

/-- A locally impossible residual is exactly a forced literal. -/
theorem forced_iff (w e : Nat) (r : Row) :
    (!(quoteBands (bounds w e r)).1) = forced w e r := by
  simp only [quoteBands,block_read,forced,List.all_map,Function.comp_def,cell,below]
  have card : ∀ j, (decide (atCol r j - (base r + e) < atCol r j + e + 1 - base r)) =
      !(decide (atCol r j + e < base r)) := by
    intro j
    apply Bool.eq_iff_iff.mpr
    simp
    omega
  simp only [card]
  generalize List.range w = js
  induction js with
  | nil => rfl
  | cons j js ih => simp [ih,Bool.not_and]

/-- Keeping only separate feasibility flags and lengths loses joint
information, even for exact reproduction and two observations. -/
theorem prices_insufficient :
    let a := bounds 3 0 [10,14,11]
    let b := bounds 3 0 [20,21,24]
    quoteBands a = quoteBands b ∧ (quoteBands (join a a)).1 = true ∧
      (quoteBands (join a b)).1 = false := by decide

end Wormhole.Nested.Reuse
