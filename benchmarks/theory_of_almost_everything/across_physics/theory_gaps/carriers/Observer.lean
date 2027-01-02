import Resources

namespace Carrier
open Arch

inductive Probe where
  | moreP (n : Nat) | moreG (n : Nat)
  | applyLocal (n : Nat) | move (x y : Nat)
  deriving Repr, DecidableEq
open Probe

def size : Probe → Nat
  | moreP n | moreG n | applyLocal n => n
  | move x y => x+y

def debit (w : Nat) (a : Arch) : Probe → Nat
  | moreP n => (w+1)*n*pCount a
  | moreG n => (w+1)*n*gCount a
  | applyLocal n => if a = ext ∨ a = core then 0 else n
  | move x y => (2*w+1)*link a x y

def group : Arch → Arch
  | ext => core
  | a => a

theorem view (w : Nat) (a : Arch) : debit w a = debit w (group a) := by
  funext p
  cases a <;> cases p <;> rfl

/-- A single resource reading always aliases distinct operational labels,
    even with a perfect meter and arbitrarily large workload. -/
theorem one_fails (w : Nat) (p : Probe) :
    ∃ a b, group a ≠ group b ∧ debit w a p = debit w b p := by
  cases p with
  | moreP n | moreG n | applyLocal n => exact ⟨pg,gp,by decide,rfl⟩
  | move x y => exact ⟨ext,gg,by decide,rfl⟩

def reverse : Probe → Probe
  | move x y => move y x
  | p => p

theorem phase_symmetry (w : Nat) (p : Probe) :
    debit w pg p = debit w gp (reverse p) := by cases p <;> rfl

/-- A common scalar operation and its two projections. k' represents
    the opposite choice of phase convention on a finite ring. -/
def shifted (m k : Nat) (forward : Bool) (state : Nat) :=
  (state + (if forward then k else m-k)) % m

theorem opposite (m k : Nat) (hk : k ≤ m) (dir : Bool) (state : Nat) :
    shifted m k dir state = shifted m (m-k) (!dir) state := by
  cases dir <;> simp [shifted,Nat.sub_sub_self hk]

/- A complete answer strategy may include control choices depending
    on past readings, unrelated clock offsets and correlated errors.
    The observer receives no hidden resource channel. -/
variable {Q Y : Type}
def trace (respond : Arch → List Y → Q → Y) (choose : List Y → Q)
    (a : Arch) (ys : List Y) : Nat → List Y
  | 0 => ys
  | n+1 => trace respond choose a (respond a ys (choose ys)::ys) n

theorem adaptive (respond : Arch → List Y → Q → Y) (choose : List Y → Q)
    (a b : Arch) (matchAll : ∀ ys q, respond a ys q = respond b ys q)
    (ys : List Y) (n : Nat) :
    trace respond choose a ys n = trace respond choose b ys n := by
  induction n generalizing ys with
  | zero => rfl
  | succ n ih => rw [trace, trace, matchAll, ih]

theorem behind (process : (Probe → Nat) → List Y → Q → Y) (w : Nat)
    (choose : List Y → Q) (ys : List Y) (n : Nat) :
    trace (fun a => process (debit w a)) choose ext ys n =
    trace (fun a => process (debit w a)) choose core ys n := by
  apply adaptive
  intro hist cmd
  rw [view w ext]
  rfl

/-- Private, fully warmed copies move the effective point of service
    to the particle. The old site can still have a measurable footprint
    unless its allocations are inaccessible too. -/
def warm (w : Nat) (exposeBacking : Bool) (a : Arch) : Probe → Nat
  | moreP n => (w+1)*n*2
  | moreG n => if exposeBacking then (w+1)*n*gCount a else 0
  | applyLocal n => n
  | move _ _ => 0

theorem warm_alias (w : Nat) (a : Arch) : warm w false a = debit w pp := by
  funext p
  cases p <;> simp [warm,debit,pCount,gCount,link]

theorem backing (w : Nat) (a : Arch) :
    warm w true a = debit w pp ↔ gCount a = 0 := by
  constructor
  · intro same
    have x := congrFun same (moreG 1)
    cases a <;> simp [warm,debit,gCount,Nat.mul_add,Nat.mul_succ] at x ⊢ <;> omega
  · intro h
    funext p
    cases p <;> simp [warm,debit,pCount,h,link]
    <;> rfl

/-- Exact paired counter with two underlying units per tick. -/
def attainable (m r y : Int) :=
  ∃ base a b : Int, -r ≤ a ∧ a ≤ r ∧ -r ≤ b ∧ b ≤ r ∧
    y = ((base + m) / 2 + a) - (base / 2 + b)

theorem interval (m r y : Int) (hr : 0 ≤ r) :
    attainable m r y ↔ m/2 - 2*r ≤ y ∧ y ≤ (m+1)/2 + 2*r := by
  constructor
  · rintro ⟨base,a,b,h⟩
    omega
  · intro h
    by_cases lower : y ≤ m/2
    · exact ⟨0,max (-r) (y-m/2),max (-r) (y-m/2)-(y-m/2),by omega⟩
    · exact ⟨1,min r (y-(m+1)/2),min r (y-(m+1)/2)-(y-(m+1)/2),by omega⟩

def lo (w : Nat) (a : Arch) (p : Probe) : Int := (debit w a p : Int) / 2
def hi (w : Nat) (a : Arch) (p : Probe) : Int := ((debit w a p : Int) + 1) / 2

def split (w : Nat) (r : Int) (a b : Arch) (p : Probe) :=
  hi w a p + 4*r < lo w b p ∨ hi w b p + 4*r < lo w a p

/-- A fresh paired baseline and two free bounded errors for each
    reading. For shared nuisance constraints this box may be too wide. -/
def fits {I : Type} (w : Nat) (r : Int) (probes : I → Probe) (a : Arch) (y : I → Int) :=
  ∀ i, attainable (debit w a (probes i)) r (y i)

theorem batch {I : Type} (w : Nat) (r : Int) (hr : 0 ≤ r) (probes : I → Probe)
    {L : Type} (label : Arch → L) :
    Attribution.CanTell (fits w r probes) label ↔
    ∀ a b, label a ≠ label b → ∃ i, split w r a b (probes i) := by
  let l := fun a i => lo w a (probes i)
  let h := fun a i => hi w a (probes i)
  have eq : fits w r probes = Attribution.Box l h (2*r) := by
    funext a y
    apply propext
    simp only [fits,Attribution.Box,l,h,lo,hi,interval _ _ _ hr]
  have ordered : ∀ a i, l a i ≤ h a i := by
    intro a i
    simp only [l,h,lo,hi]
    omega
  rw [eq,Attribution.batch l h (2*r) label ordered (by omega)]
  have mult : 2*(2*r) = 4*r := by omega
  simp only [mult,split,l,h]

#print axioms view
#print axioms one_fails
#print axioms phase_symmetry
#print axioms opposite
#print axioms adaptive
#print axioms behind
#print axioms warm_alias
#print axioms backing
#print axioms interval
#print axioms batch
end Carrier
