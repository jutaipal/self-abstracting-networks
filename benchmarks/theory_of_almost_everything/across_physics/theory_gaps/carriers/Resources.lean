import Criterion
import Attribution

namespace Carrier

/-- Four independent ceilings, with no exchange rate between units. -/
structure Bill where
  bits : Nat
  store : Nat
  steps : Nat
  traffic : Nat
  deriving Repr, DecidableEq

def Inside (v cap : Bill) : Prop := v.bits ≤ cap.bits ∧ v.store ≤ cap.store ∧
  v.steps ≤ cap.steps ∧ v.traffic ≤ cap.traffic

variable {M R L : Type}

/-- Restrict to independently admissible worlds before looking at a record.
    If a global limit is unknown it cannot be used to delete histories. -/
def Possible (bill : M → Bill) (cap : Bill) (obs : M → R → Prop) (m : M) (r : R) :=
  Inside (bill m) cap ∧ obs m r

theorem tell (bill : M → Bill) (cap : Bill) (obs : M → R → Prop) (label : M → L) :
    Attribution.CanTell (Possible bill cap obs) label ↔
    ∀ i j, Inside (bill i) cap → Inside (bill j) cap →
      label i ≠ label j → ∀ r, obs i r → ¬ obs j r := by
  rw [Attribution.criterion]
  constructor
  · intro h i j a b diff r u v
    exact diff (h i j r ⟨a,u⟩ ⟨b,v⟩)
  · intro h i j r a b
    exact Classical.byContradiction (fun ne => h i j a.1 b.1 ne r a.2 b.2)

/-- Constrained MDL within the admissible set, including arbitrary
    observation loss. A zero in work means the hard limits were already
    applied via the subtype. -/
def priced (bill : M → Bill) (cap : Bill) (loss : M → Nat) :
    BudgetMDL.Task {m // Inside (bill m) cap} :=
  ⟨fun _ => 0,fun m => loss m.val,fun m => (bill m.val).bits⟩

theorem mdl (bill : M → Bill) (cap : Bill) (loss : M → Nat)
    (e : Nat) (label : M → L) (a : L) :
    BudgetMDL.Forced (priced bill cap loss) 0 e (fun m => label m.val = a) ↔
      ∃ x, Inside (bill x) cap ∧ loss x ≤ e ∧ ∀ y, Inside (bill y) cap →
        loss y ≤ e → label y ≠ a → (bill x).bits < (bill y).bits := by
  rw [BudgetMDL.gap]
  constructor
  · rintro ⟨x,ok,h⟩
    exact ⟨x.val,x.property,ok.2,fun y hy ly ne => h ⟨y,hy⟩ ⟨Nat.le_refl _,ly⟩ ne⟩
  · rintro ⟨x,b,l,h⟩
    exact ⟨⟨x,b⟩,⟨Nat.le_refl _,l⟩,fun y hy ne => h y.val y.property hy.2 ne⟩

inductive Arch where
  | ext | pp | gg | pg | gp | core
  deriving DecidableEq, Repr
open Arch

/-- Site and particle counts refer to copies of a rule and its constant. -/
def pCount : Arch → Nat
  | pp => 2
  | pg | gp => 1
  | _ => 0
def gCount : Arch → Nat
  | gg => 2
  | pg | gp => 1
  | _ => 0

def store (w p g : Nat) (a : Arch) :=
  (w+1)*(p*pCount a + g*gCount a) +
  match a with
  | ext => 2*(w+1)
  | core => w
  | _ => 0

/-- Each request originates at a particle. Count round trips. -/
def link (a : Arch) (x y : Nat) : Nat :=
  match a with
  | pp => 0
  | pg => y
  | gp => x
  | _ => x+y

def trips (a : Arch) (x y : Nat) := link a x y + if a = ext then x+y else 0

/-- x and y count A and B commands. Each packet send, launch and
    application costs one step. A round trip moves 2w+1 bits. -/
def charge (tag : Arch → Nat) (w p g x y : Nat) (a : Arch) : Bill :=
  ⟨tag a + w,store w p g a,2*(x+y) + 2*trips a x y,(2*w+1)*trips a x y⟩

theorem replicas (tag : Arch → Nat) (w p g x y : Nat) :
    (charge tag w (p+1) g x y pp).bits = (charge tag w p g x y pp).bits ∧
    (charge tag w (p+1) g x y pp).store = (charge tag w p g x y pp).store + (w+1)*2 ∧
    (charge tag w p (g+1) x y gg).store = (charge tag w p g x y gg).store + (w+1)*2 := by
  simp [charge,store,pCount,gCount,Nat.add_mul,Nat.mul_add,Nat.add_assoc,Nat.add_comm,
        Nat.add_left_comm]

theorem trade (w p g x y : Nat) :
    (charge (fun _ => 3) w p g x y pg).store = (charge (fun _ => 3) w p g x y gp).store ∧
    ((charge (fun _ => 3) w p g x y pg).traffic =
      (charge (fun _ => 3) w p g x y gp).traffic ↔ x = y) := by
  simp only [charge,store,pCount,gCount,trips,link]
  simp [eq_comm]
  exact ⟨Nat.eq_of_mul_eq_mul_left (by omega),congrArg (fun z => (2*w+1)*z)⟩

/-- Example of a cap that matters only if established independently.
    Width three, two particles and three sites, three A commands and one B. -/
def sample := charge (fun _ => 3) 3 2 3 3 1

theorem private_bill :
    sample ext = ⟨6,8,24,56⟩ ∧ sample core = ⟨6,3,16,28⟩ := by decide

theorem hidden_caps (cap : Bill) :
    (Inside (sample core) cap ∧ ¬ Inside (sample ext) cap) ↔
    6 ≤ cap.bits ∧ 3 ≤ cap.store ∧ 16 ≤ cap.steps ∧ 28 ≤ cap.traffic ∧
    (cap.store < 8 ∨ cap.steps < 24 ∨ cap.traffic < 56) := by
  rw [private_bill.1,private_bill.2]
  simp only [Inside]
  omega

#print axioms tell
#print axioms mdl
#print axioms replicas
#print axioms trade
#print axioms private_bill
#print axioms hidden_caps
end Carrier
