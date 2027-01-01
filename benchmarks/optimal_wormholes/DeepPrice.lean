import DeepExact

namespace Wormhole.Nested.Deep
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single

/-- Upper endpoint is exclusive. Zero represents an empty interval,
including a row below the anchor by more than the error tolerance. -/
def interval (e j : Nat) : List Row → Nat × Option Nat
  | [] => (0,none)
  | r::rs =>
    let t := interval e j rs
    let hi := (atCol r j + e + 1) - base r
    (max (atCol r j - (base r + e)) t.1, some (min hi (t.2.getD hi)))

def below (x : Nat) (cap : Option Nat) : Bool :=
  match cap with
  | none => true
  | some hi => decide (x < hi)

theorem low (e j : Nat) (rs : List Row) :
    (interval e j rs).1 = derive e rs j := by
  induction rs with
  | nil => rfl
  | cons r rs ih => simp [interval,derive] at ih ⊢; rw [ih]

theorem high (e j x : Nat) (rs : List Row) :
    below x (interval e j rs).2 = true ↔ ∀ r ∈ rs, base r + x ≤ atCol r j + e := by
  induction rs with
  | nil => simp [interval,below]
  | cons r rs ih =>
    rw [List.forall_mem_cons,← ih]
    simp only [interval]
    cases h : (interval e j rs).2 <;> simp [below] <;> omega

/-- Compute the feasibility bit and the unary length without constructing
a search state. Each column combines one interval per additional row. -/
def assess (d : Problem) : Bool × Nat :=
  let bs := (List.range d.width).map fun j => interval d.e j d.data
  (bs.all fun b => below b.1 b.2, (bs.map fun b => b.1 + 1).sum)

theorem assessment (d : Problem) :
    ((assess d).1 = true ↔ Fits d.width d.e d.data (derive d.e d.data)) ∧
    (assess d).2 = bodyBits d.width (derive d.e d.data) := by
  simp only [assess,List.all_eq_true,List.mem_map,List.mem_range,bodyBits,List.map_map]
  constructor
  · constructor
    · intro h r hr j hj
      have ok := h _ ⟨j,hj,rfl⟩
      rw [low,high] at ok
      exact ⟨(derive_le_iff.mp (Nat.le_refl _)) r hr,ok r hr⟩
    · rintro fit _ ⟨j,hj,rfl⟩
      rw [low,high]
      exact fun r hr => (fit _ hr j hj).2
  · simp [Function.comp_def,low]

def target (d : Problem) := shared d.data.length 0

theorem tape_shared (n : Nat) :
    tape (shared n 0) = List.replicate n (some 0) := by
  simp only [tape,shared,List.reverse_replicate]
  induction n with
  | zero => rfl
  | succ n ih => simp [List.replicate_succ,List.flatMap_cons,ih,slot] at *

theorem assignment (d : Problem) (i : Nat) :
    assigned d (target d) i = if i = 0 then d.data else [] := by
  rw [assigned,pairs,target,tape_shared]
  generalize d.data = rows
  induction rows with
  | nil => simp
  | cons x rows ih =>
    simp only [List.length_cons,List.replicate_succ,List.zip_cons_cons,List.filter_cons]
    cases i <;> simp_all <;> assumption

theorem faithful (d : Problem) :
    Faithful d (target d) (fit d (target d)) ↔ (assess d).1 = true := by
  rw [(assessment d).1]
  constructor
  · intro h
    simpa [fit,assignment] using h 0
  · intro h i
    cases i with
    | zero => simpa [fit,assignment] using h
    | succ => simp [Fits,assignment]

def storage (body : Nat) := 3 + body
def work (d : Problem) := d.data.length + (1+d.buildExtra) + (1+d.keepExtra)

def quoteValue (d : Problem) (p : Price) (body : Nat) :=
  p.bits * (1 + 8*d.data.length + storage body + 3*d.data.length + d.rent) +
    p.work * work d

theorem target_work (d : Problem) : deploy d (target d) = work d := by
  simp [deploy,work,target,shared]

theorem target_storage (d : Problem) :
    stored d (target d) (fit d (target d)) = storage (assess d).2 := by
  rw [(assessment d).2]
  change 1 + (2 + bodyBits d.width (fit d (target d) 0) + 0) = _
  simp [fit,assignment,storage]; omega

theorem reference_cost (w n : Nat) (f : Curves) :
    groupBits w f ((List.replicate n slot).map Block.wire) = 3*n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [groupBits,List.replicate_succ,List.map_cons,List.sum_cons] at ih ⊢
    rw [ih,Nat.mul_succ]
    simp [slot,bits,Nat.add_comm]

theorem target_price (d : Problem) (p : Price) :
    val d p (target d) = quoteValue d p (assess d).2 := by
  have raw : (tape (target d)).count none = 0 := by
    simp [target,tape_shared,List.count_replicate]
  unfold val value charge size
  rw [raw,target_storage,target_work]
  have wire := reference_cost d.width d.data.length (fit d (target d))
  change groupBits d.width (fit d (target d)) ((target d).stack.map Block.wire) = _ at wire
  rw [wire]
  simp [quoteValue,target,shared]

theorem priced (d : Problem) (cash : Nat) :
    passes d cash (target d) = true ↔
      (assess d).1 = true ∧ storage (assess d).2 ≤ d.capacity ∧ cash + work d ≤ d.budget := by
  have len : (tape (target d)).length = d.data.length := by simp [target,tape_shared]
  have zero : (target d).room = 0 := rfl
  simp only [passes,zero,len,beq_self_eq_true,Bool.true_and,Bool.and_eq_true,
    decide_eq_true_eq,target_work,accepts_iff,faithful,target_storage]
  exact ⟨fun ⟨⟨a,b⟩,c⟩ => ⟨b,c,a⟩,fun ⟨a,b,c⟩ => ⟨⟨c,a⟩,b⟩⟩

end Wormhole.Nested.Deep
