import Std

/- Small-scale and large-scale rules act on potentially different types.
   The fine update can already be a stride of several microscopic steps.
   The bridge is fixed, testable and total on the declared states. -/
namespace Scales
variable {X Y : Type}

def Agrees (F : X → X) (G : Y → Y) (P : X → Y) :=
  ∀ x, P (F x) = G (P x)

def Stable (F : X → X) (P : X → Y) :=
  ∀ x z, P x = P z → P (F x) = P (F z)

-- A section supplies one fine representative of each coarse state. This
-- avoids assuming a canonical labelling or an uncharged inverse of P.
def induce (F : X → X) (P : X → Y) (repr : Y → X) : Y → Y :=
  fun y => P (F (repr y))

theorem required (F : X → X) (G : Y → Y) (P : X → Y)
    (ok : Agrees F G P) : Stable F P := by
  intro x z same
  rw [ok x,ok z,same]

theorem exact_iff (F : X → X) (P : X → Y) (repr : Y → X)
    (sectionLaw : ∀ y, P (repr y) = y) :
    (∃ G, Agrees F G P) ↔ Stable F P := by
  constructor
  · rintro ⟨G,ok⟩
    exact required F G P ok
  · intro stable
    exact ⟨induce F P repr,fun x => stable x (repr (P x)) (sectionLaw (P x)).symm⟩

theorem unique_rule (F : X → X) (G K : Y → Y) (P : X → Y) (repr : Y → X)
    (sectionLaw : ∀ y, P (repr y) = y)
    (ok : Agrees F G P) (other : Agrees F K P) (y : Y) : G y = K y := by
  have a := ok (repr y)
  have b := other (repr y)
  rw [sectionLaw] at a b
  exact a.symm.trans b

def run (F : X → X) (x : X) : Nat → X
  | 0 => x
  | n+1 => F (run F x n)

theorem agreement_all_steps (F : X → X) (G : Y → Y) (P : X → Y)
    (ok : Agrees F G P) (x : X) (t : Nat) :
    P (run F x t) = run G (P x) t := by
  induction t with
  | zero => rfl
  | succ n ih => rw [run,ok,ih,run]

-- A finite permutation has a common period. Here the recurrence witness is
-- supplied explicitly, so the theorem also holds on periodic infinite sets.
theorem coarse_period (F : X → X) (G : Y → Y) (P : X → Y) (repr : Y → X)
    (sectionLaw : ∀ y, P (repr y) = y) (ok : Agrees F G P)
    (n : Nat) (period : ∀ x, run F x n = x) (y : Y) : run G y n = y := by
  have h := agreement_all_steps F G P ok (repr y) n
  rw [period,sectionLaw] at h
  exact h.symm

theorem run_first (G : Y → Y) (n : Nat) (y : Y) :
    run G y (n+1) = run G (G y) n := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg G ih

theorem no_coarse_merger (F : X → X) (G : Y → Y) (P : X → Y) (repr : Y → X)
    (sectionLaw : ∀ y, P (repr y) = y) (ok : Agrees F G P)
    (n : Nat) (period : ∀ x, run F x (n+1) = x)
    (u v : Y) (merge : G u = G v) : u = v := by
  have a := coarse_period F G P repr sectionLaw ok _ period u
  have b := coarse_period F G P repr sectionLaw ok _ period v
  rw [run_first,merge] at a
  rw [run_first] at b
  exact a.symm.trans b

-- Wrapping two typed laws as one tagged law preserves their behaviour.
-- The tag does not supply or prove an interface.
def combined (F : X → X) (G : Y → Y) : Sum X Y → Sum X Y
  | .inl x => .inl (F x)
  | .inr y => .inr (G y)

theorem two_as_one (F : X → X) (G : Y → Y) :
    (∀ x, combined F G (.inl x) = .inl (F x)) ∧
    (∀ y, combined F G (.inr y) = .inr (G y)) := ⟨fun _ => rfl,fun _ => rfl⟩

-- A reversible swap is invisible as an autonomous one-tick rule on the
-- first bit alone, but exact at a stride of two.
def swap (x : Bool × Bool) := (x.2,x.1)

theorem stride_matters :
    (¬ ∃ G, Agrees swap G Prod.fst) ∧
    Agrees (fun x => swap (swap x)) id Prod.fst := by
  constructor
  · rintro ⟨G,ok⟩
    have clash : false = true := required _ _ _ ok (false,false) (false,true) rfl
    cases clash
  · intro x; rfl

-- Every deterministic pair (coarse rule and hidden update) can be inlined.
-- In this product representation the coarse part is truly autonomous.
def assemble (G : Y → Y) (hidden : Y → X → X) (s : Y × X) :=
  (G s.1, hidden s.1 s.2)

theorem assemble_correct (G : Y → Y) (hidden : Y → X → X) :
    Agrees (assemble G hidden) G Prod.fst := fun _ => rfl

theorem decompose (F : Y × X → Y × X) (G : Y → Y)
    (ok : Agrees F G Prod.fst) :
    ∃ hidden : Y → X → X, ∀ s, assemble G hidden s = F s := by
  refine ⟨fun y x => (F (y,x)).2,?_⟩
  rintro ⟨y,x⟩
  exact Prod.ext (ok (y,x)).symm rfl

end Scales

namespace Expansion

-- One published primitive duplicates the entire state. A unary clock is
-- deliberately inefficient but suffices to separate output and replay sizes.
def expand : Nat → List Bool
  | 0 => [true]
  | n+1 => expand n ++ expand n

def message (t : Nat) := List.replicate t true ++ [false]

def decode : List Bool → List Bool
  | true::tail => decode tail ++ decode tail
  | _ => [true]

theorem replay (t : Nat) : decode (message t) = expand t := by
  induction t with
  | zero => rfl
  | succ n ih =>
    have h : message (n+1) = true::message n := by
      unfold message
      rw [List.replicate_succ,List.cons_append]
    rw [h,decode,ih,expand]

theorem message_size (t : Nat) : (message t).length = t+1 := by
  simp [message]

theorem output_size (t : Nat) : (expand t).length = 2^t := by
  induction t with
  | zero => rfl
  | succ n ih => rw [expand,List.length_append,ih,Nat.pow_succ,Nat.mul_two]

-- If a state has a short executable description, every computable deterministic
-- readout has one in the composed language. The extra interface must be paid.
theorem compose_code {X Y : Type} (D : List Bool → X) (P : X → Y)
    (b : List Bool) (x : X) (ok : D b = x) (base link : Nat) :
    ∃ c : List Bool, (P ∘ D) c = P x ∧ base + link + c.length = base + link + b.length :=
  ⟨b,congrArg P ok,rfl⟩

end Expansion

namespace Scales
variable {X : Type}

-- Any fixed score of a complete state, including the length assigned by
-- a fixed compressor, returns to its original value on a recurrent orbit.
theorem no_strict_growth_on_return (F : X → X) (s : X) (n : Nat)
    (returns : run F s (n+1) = s) (size : X → Nat) :
    ¬ ∀ t, t ≤ n → size (run F s t) < size (run F s (t+1)) := by
  intro grows
  have step : ∀ k, k ≤ n → size s < size (run F s (k+1)) := by
    intro k
    induction k with
    | zero => exact grows 0
    | succ k ih =>
      intro le
      exact Nat.lt_trans (ih (Nat.le_of_succ_le le)) (grows _ le)
  have bad := step n (Nat.le_refl _)
  rw [returns] at bad
  exact Nat.lt_irrefl _ bad

-- A surjective observation and a surjective fine step imply a surjective
-- coarse step. On a finite carrier this rules out a merger.
theorem coarse_onto {Y : Type} (F : X → X) (G : Y → Y) (P : X → Y)
    (allFine : ∀ z, ∃ x, F x = z) (allCoarse : ∀ y, ∃ x, P x = y)
    (ok : Agrees F G P) (y : Y) : ∃ u, G u = y := by
  obtain ⟨z,hz⟩ := allCoarse y
  obtain ⟨x,hx⟩ := allFine z
  exact ⟨P x,(ok x).symm.trans ((congrArg P hx).trans hz)⟩

end Scales

#print axioms Scales.required
#print axioms Scales.exact_iff
#print axioms Scales.unique_rule
#print axioms Scales.agreement_all_steps
#print axioms Scales.coarse_period
#print axioms Scales.run_first
#print axioms Scales.no_coarse_merger
#print axioms Scales.two_as_one
#print axioms Scales.stride_matters
#print axioms Scales.assemble_correct
#print axioms Scales.decompose
#print axioms Expansion.replay
#print axioms Expansion.message_size
#print axioms Expansion.output_size
#print axioms Expansion.compose_code
#print axioms Scales.no_strict_growth_on_return
#print axioms Scales.coarse_onto
