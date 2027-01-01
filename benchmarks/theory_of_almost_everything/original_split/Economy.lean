import Std

/-!
A finite rate/distortion example. These are local defaults in a specified
language, not a measure of the number of independent logical foundations.
The public design fixes 15 record addresses and their two binary tests.
-/
namespace OriginalSplit.Economy

inductive Letter where
  | a | b | c | d
  deriving DecidableEq, Repr
open Letter

/-- Every pruning of the same two-level binary tree. -/
inductive Plan where
  | one (l : Letter)
  | two (l r : Letter)
  | left (ll lr r : Letter)
  | right (l rl rr : Letter)
  | four (ll lr rl rr : Letter)
open Plan

def leaves : Plan → Nat
  | one _ => 1
  | two _ _ => 2
  | left _ _ _ | right _ _ _ => 3
  | four _ _ _ _ => 4

def label : Letter → List Bool
  | a => [false,false]
  | b => [false,true]
  | c => [true,false]
  | d => [true,true]

-- Preorder. An internal node is 1. A terminal is 0 followed by two bits.
-- The leading 1 selects a tree. Leading 0 instead selects the raw table.
def leaf (l : Letter) := false :: label l

def header : Plan → List Bool
  | one l => true :: leaf l
  | two l r => true :: true :: (leaf l ++ leaf r)
  | left x y z => true :: true :: true :: (leaf x ++ leaf y ++ leaf z)
  | right x y z => true :: true :: (leaf x ++ (true :: (leaf y ++ leaf z)))
  | four w x y z =>
    true :: true :: true :: (leaf w ++ leaf x ++ (true :: (leaf y ++ leaf z)))

theorem leaf_len (l : Letter) : (leaf l).length = 3 := by cases l <;> rfl

theorem header_len (p : Plan) : (header p).length = 4 * leaves p := by
  cases p <;> simp [header,leaves,leaf_len]

/-- The four cells of the public design have sizes 4,4,4,3. The observed
    targets in this example are A,A,B,C in those cells. -/
def flags (w x y z : Letter) : List Bool :=
  List.replicate 4 (decide (w ≠ a)) ++ List.replicate 4 (decide (x ≠ a)) ++
  List.replicate 4 (decide (y ≠ b)) ++ List.replicate 3 (decide (z ≠ c))

def errors : Plan → List Bool
  | one w => flags w w w w
  | two w y => flags w w y y
  | left w x y => flags w x y y
  | right w y z => flags w w y z
  | four w x y z => flags w x y z

theorem record_count (p : Plan) : (errors p).length = 15 := by
  cases p <;> simp [errors,flags]

def count : List Bool → Nat
  | [] => 0
  | h :: t => h.toNat + count t

/-- One flag per record. A set flag transmits its true two-bit letter.
    The indices count literals sent and mistakes still left, respectively. -/
inductive Repair : List Bool → Nat → Nat → Prop where
  | nil : Repair [] 0 0
  | keep {xs m r} (h : Bool) : Repair xs m r → Repair (h :: xs) m (h.toNat + r)
  | send {xs m r} (h : Bool) : Repair xs m r → Repair (h :: xs) (m+1) r

theorem repair_lower {xs m r} (h : Repair xs m r) : count xs ≤ m + r := by
  induction h with
  | nil => exact Nat.le_refl _
  | keep b _ ih => simp only [count]; omega
  | send b _ ih => cases b <;> simp [count] <;> omega

theorem repair_attained (xs : List Bool) (e : Nat) :
    ∃ r, r ≤ e ∧ Repair xs (count xs - e) r := by
  induction xs generalizing e with
  | nil => exact ⟨0,Nat.zero_le _,by simpa [count] using Repair.nil⟩
  | cons h t ih =>
    cases h with
    | false =>
      obtain ⟨r,hr,z⟩ := ih e
      exact ⟨r,hr,by simpa [count] using Repair.keep false z⟩
    | true =>
      cases e with
      | zero =>
        obtain ⟨r,hr,z⟩ := ih 0
        exact ⟨r,hr,by simpa [count,Nat.add_comm] using Repair.send true z⟩
      | succ e =>
        obtain ⟨r,hr,z⟩ := ih e
        exact ⟨1+r,by omega,by
          have eq : count (true :: t) - (e+1) = count t - e := by simp [count]; omega
          rw [eq]
          exact Repair.keep true z⟩

def bits (p : Plan) (sent : Nat) : Nat :=
  (header p).length + (errors p).length + 2 * sent

def price (p : Plan) (e : Nat) : Nat :=
  4 * leaves p + 15 + 2 * (count (errors p) - e)

/-- Eliminate all possible choices of literal positions without an optimiser. -/
theorem exact_price (p : Plan) (e : Nat) :
    (∃ m r, Repair (errors p) m r ∧ r ≤ e ∧ bits p m = price p e) ∧
    ∀ m r, Repair (errors p) m r → r ≤ e → price p e ≤ bits p m := by
  constructor
  · obtain ⟨r,hr,h⟩ := repair_attained (errors p) e
    exact ⟨_,r,h,hr,by simp [bits,price,header_len,record_count]⟩
  · intro m r h hr
    have := repair_lower h
    simp only [bits,price,header_len,record_count]
    omega

/-- One representative attaining the least mistakes at each leaf count. -/
def representative : Nat → Plan
  | 1 => one a
  | 2 => two a b
  | 3 => right a b c
  | _ => four a a b c

def floorCost (k e : Nat) : Nat :=
  4*k + 15 + 2*((if k = 1 then 7 else if k = 2 then 3 else 0) - e)

theorem floor_attained (k e : Nat) (h : 1 ≤ k) (g : k ≤ 4) :
    leaves (representative k) = k ∧ price (representative k) e = floorCost k e := by
  have cases4 : k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 := by omega
  rcases cases4 with rfl | rfl | rfl | rfl <;> exact ⟨rfl,rfl⟩

theorem floor_lower (p : Plan) (e : Nat) :
    1 ≤ leaves p ∧ leaves p ≤ 4 ∧ floorCost (leaves p) e ≤ price p e := by
  have miss : (if leaves p = 1 then 7 else if leaves p = 2 then 3 else 0)
      ≤ count (errors p) := by
    cases p with
    | one x => cases x <;> decide
    | two x y => cases x <;> cases y <;> decide
    | left | right | four => exact Nat.zero_le _
  refine ⟨by cases p <;> simp [leaves],by cases p <;> simp [leaves],?_⟩
  unfold floorCost price
  omega

/-- One mode bit and fifteen two-bit letters without any rule. -/
def tableBits : Nat := 1 + 15 * 2

def Wins (e k : Nat) : Prop :=
  ∃ p, leaves p = k ∧ price p e ≤ tableBits ∧ ∀ q, price p e ≤ price q e

/-- Exact frontier, including ties. Tolerance counts wrong records. -/
theorem frontier (e k : Nat) :
    Wins e k ↔ (k = 1 ∧ 5 ≤ e) ∨ (k = 2 ∧ 1 ≤ e ∧ e ≤ 5) ∨ (k = 3 ∧ e ≤ 1) := by
  constructor
  · rintro ⟨p,rfl,_,opt⟩
    obtain ⟨h,g,low⟩ := floor_lower p e
    have c1 := opt (representative 1)
    have c2 := opt (representative 2)
    have c3 := opt (representative 3)
    rw [(floor_attained 1 e (by decide) (by decide)).2] at c1
    rw [(floor_attained 2 e (by decide) (by decide)).2] at c2
    rw [(floor_attained 3 e (by decide) (by decide)).2] at c3
    simp only [floorCost] at low c1 c2 c3
    simp at c1 c2 c3
    have range : leaves p = 1 ∨ leaves p = 2 ∨ leaves p = 3 ∨ leaves p = 4 := by omega
    rcases range with u | u | u | u
    · left
      simp [u] at low
      exact ⟨u,by omega⟩
    · right; left
      simp [u] at low
      exact ⟨u,by omega,by omega⟩
    · right; right
      simp [u] at low
      exact ⟨u,by omega⟩
    · simp [u] at low
      exact False.elim (by omega)
  · intro cases3
    obtain ⟨hk,cost⟩ := floor_attained k e (by omega) (by omega)
    refine ⟨representative k,hk,?_,?_⟩
    · rw [cost]
      unfold floorCost tableBits
      split <;> (try split) <;> omega
    · intro q
      obtain ⟨h,g,low⟩ := floor_lower q e
      rw [cost]
      apply Nat.le_trans _ low
      unfold floorCost
      split <;> split <;> (try split) <;> (try split) <;> omega

/-- Sensitivity check. Add a run format on prefix 01, move raw to 00,
    and keep the tree prefix 1. This decoder reads four length bits and a
    two-bit letter per run. The caller checks the known total row count. -/
def runs : List Bool → Option (List Letter)
  | [] => some []
  | w :: x :: y :: z :: u :: v :: rest => do
    let n := w.toNat * 8 + x.toNat * 4 + y.toNat * 2 + z.toNat
    let l := if u then (if v then d else c) else (if v then b else a)
    if n = 0 then none else return List.replicate n l ++ (← runs rest)
  | _ => none

def packet : List Bool :=
  [false,true,
   true,false,false,false,false,false,
   false,true,false,false,false,true,
   false,false,true,true,true,false]

def observed := List.replicate 8 a ++ List.replicate 4 b ++ List.replicate 3 c

/-- Bind the encoded target to the cells used by the tree example. -/
theorem same_data :
    observed = List.replicate 4 a ++ List.replicate 4 a ++
      List.replicate 4 b ++ List.replicate 3 c := by rfl

theorem shorter_presentation :
    packet.take 2 = [false,true] ∧ packet.length = 20 ∧
    runs (packet.drop 2) = some observed ∧
    ∀ p, 20 < price p 0 := by
  refine ⟨rfl,rfl,by decide,?_⟩
  intro p
  obtain ⟨h,g,lower⟩ := floor_lower p 0
  apply Nat.lt_of_lt_of_le _ lower
  unfold floorCost
  split <;> (try split) <;> omega

end OriginalSplit.Economy
