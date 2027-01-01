import OptimalWormhole

/-! Derive a reusable alternative representation from observations.
Each task is a row. A row may remain literal or invoke the learned residual
curve relative to its first observation. The shared curve can be compiled
locally or retained. The parameters below are arbitrary natural numbers. -/

namespace Wormhole.Synthesis

abbrev Row := List Nat
abbrev Mask := List Bool
abbrev Body := Nat → Nat

def atCol (r : Row) (j : Nat) := r.getD j 0
def base (r : Row) := atCol r 0

def selected : List Row → Mask → List Row
  | r::rs, b::bs => if b then r :: selected rs bs else selected rs bs
  | _, _ => []

/-- Lowest residual allowed by every selected row, with a floor of zero. -/
def derive (e : Nat) (rs : List Row) : Body :=
  fun j => rs.foldr (fun r acc => max (atCol r j - (base r + e)) acc) 0

def Fits (w e : Nat) (rs : List Row) (f : Body) : Prop :=
  ∀ r ∈ rs, ∀ j, j < w →
    atCol r j ≤ base r + f j + e ∧ base r + f j ≤ atCol r j + e

def check (w e : Nat) (rs : List Row) (f : Body) : Bool :=
  rs.all fun r => (List.range w).all fun j =>
    decide (atCol r j ≤ base r + f j + e ∧ base r + f j ≤ atCol r j + e)

theorem check_iff {w e : Nat} {rs : List Row} {f : Body} :
    check w e rs f = true ↔ Fits w e rs f := by
  simp [check, Fits, List.all_eq_true, List.mem_range]

theorem derive_le_iff {rs : List Row} {e j t : Nat} :
    derive e rs j ≤ t ↔ ∀ r ∈ rs, atCol r j ≤ base r + t + e := by
  induction rs with
  | nil => simp [derive]
  | cons r rs ih =>
    change max (atCol r j - (base r + e)) (derive e rs j) ≤ t ↔ _
    rw [Nat.max_le, ih, List.forall_mem_cons]
    have h : atCol r j - (base r + e) ≤ t ↔ atCol r j ≤ base r + t + e := by omega
    rw [h]

theorem derived_le {w e : Nat} {rs : List Row} {f : Body}
    (h : Fits w e rs f) {j : Nat} (hj : j < w) :
    derive e rs j ≤ f j :=
  derive_le_iff.mpr fun r hr => (h r hr j hj).1

/-- This removes the quantifier over *all* possible curves from the solver. -/
theorem synthesis_iff {w e : Nat} {rs : List Row} :
    Fits w e rs (derive e rs) ↔ ∃ f : Body, Fits w e rs f := by
  constructor
  · exact fun h => ⟨_, h⟩
  · rintro ⟨f,h⟩ r hr j hj
    have lo := (derive_le_iff.mp (Nat.le_refl (derive e rs j))) r hr
    have hi := (h r hr j hj).2
    have le := derived_le h hj
    exact ⟨lo, by omega⟩

/-- Unary nonnegative payload. A monotone prefix code. -/
def bodyBits (w : Nat) (f : Body) : Nat :=
  ((List.range w).map fun j => f j + 1).sum

theorem body_min {w e : Nat} {rs : List Row} {f : Body} (h : Fits w e rs f) :
    bodyBits w (derive e rs) ≤ bodyBits w f := by
  suffices aux : ∀ js : List Nat, (∀ j ∈ js, j < w) →
      (js.map fun j => derive e rs j + 1).sum ≤ (js.map fun j => f j + 1).sum from
    aux (List.range w) (fun _ hmem => List.mem_range.mp hmem)
  intro js
  induction js with
  | nil => intro _; simp
  | cons j js ih =>
    intro hj
    have head := derived_le h (hj j (by simp))
    have tail := ih (fun i hi => hj i (by simp [hi]))
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (Nat.succ_le_succ head) tail

def masks : Nat → List Mask
  | 0 => [[]]
  | n+1 => (masks n).map (false :: ·) ++ (masks n).map (true :: ·)

theorem masks_iff {z : Mask} {n : Nat} :
    z ∈ masks n ↔ z.length = n := by
  induction n generalizing z with
  | zero => simp [masks]
  | succ n ih =>
    cases z with
    | nil => simp [masks]
    | cons b bs => cases b <;> simp [masks, ih]

theorem mask_count (n : Nat) : (masks n).length = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [masks, ih, Nat.pow_succ, Nat.mul_two]

structure Schedule where
  use : Mask
  keep : Bool
  deriving Repr, DecidableEq, BEq

def schedules (n : Nat) : List Schedule :=
  (masks n).map (fun m => ⟨m,false⟩) ++ (masks n).map (fun m => ⟨m,true⟩)

theorem schedule_count (n : Nat) : (schedules n).length = 2^n * 2 := by
  simp [schedules, mask_count, Nat.mul_two]

theorem schedules_iff {z : Schedule} {n : Nat} :
    z ∈ schedules n ↔ z.use.length = n := by
  rcases z with ⟨m,b⟩
  cases b <;> simp [schedules, masks_iff]

/-- Work is in declared machine units. A probe prices scanning and scoring
one schedule, including rejection, maintenance of the minimum and tie handling.
The entire verification pass is reserved before constructing any alternatives. -/
structure Job where
  data : List Row
  width : Nat
  budget : Nat
  e : Nat
  probeExtra : Nat := 0
  readCost : Nat := 0
  rawCost : Nat := 1
  setup : Nat := 1
  emitInline : Nat := 1
  install : Nat := 1
  emitCall : Nat := 1
  rent : Nat := 0
  pointer : Nat := 0
  deriving Repr

def planning (d : Job) :=
  d.readCost + (2^d.data.length * 2) * (1 + d.probeExtra)

theorem exact_meter (d : Job) :
    planning d = d.readCost + (schedules d.data.length).length * (1 + d.probeExtra) := by
  rw [schedule_count]; rfl

def rows (d : Job) (z : Schedule) := selected d.data z.use
def body (d : Job) (z : Schedule) := derive d.e (rows d z)
def uses (z : Schedule) := z.use.count true

def deployment (d : Job) (z : Schedule) (f : Body) : Nat :=
  let k := uses z
  (d.data.length - k)*d.rawCost +
    if k = 0 then 0 else d.setup + bodyBits d.width f +
      if z.keep then d.install + k*d.emitCall else k*d.emitInline

/-- Fixed layout for byte data. One deployment flag, a use mask, literal rows,
one offset byte per selected row and either inline copies or a shared body. -/
def code (d : Job) (z : Schedule) (f : Body) : Nat :=
  let k := uses z
  1 + d.data.length + (d.data.length-k)*(8*d.width) + k*8 +
    if z.keep then d.rent + bodyBits d.width f + k*d.pointer
    else k*bodyBits d.width f

def allowed (d : Job) (z : Schedule) (f : Body) : Prop :=
  z.use.length = d.data.length ∧ (z.keep = true → 0 < uses z) ∧
  Fits d.width d.e (rows d z) f ∧ planning d + deployment d z f ≤ d.budget

theorem reduce_body {d : Job} {z : Schedule} {f : Body}
    (h : allowed d z f) :
    allowed d z (body d z) ∧ code d z (body d z) ≤ code d z f := by
  obtain ⟨hlen,hk,hf,hw⟩ := h
  have le : bodyBits d.width (body d z) ≤ bodyBits d.width f := body_min hf
  refine ⟨⟨hlen,hk,synthesis_iff.mpr ⟨f,hf⟩,?_⟩,?_⟩
  · simp only [deployment] at hw ⊢
    split <;> split at hw <;> omega
  · simp only [code]
    have hmul := Nat.mul_le_mul_left (uses z) le
    split <;> omega

def feasible (d : Job) : List Schedule :=
  (schedules d.data.length).filter fun z =>
    decide (z.keep = true → 0 < uses z) &&
    check d.width d.e (rows d z) (body d z) &&
    decide (planning d + deployment d z (body d z) ≤ d.budget)

theorem feasible_iff {d : Job} {z : Schedule} :
    z ∈ feasible d ↔ allowed d z (body d z) := by
  simp only [feasible, List.mem_filter, schedules_iff, Bool.and_eq_true, decide_eq_true_eq,
    check_iff, allowed, and_assoc]

/-- The actual guard precedes schedule enumeration. -/
def choose (d : Job) : Option Schedule :=
  if planning d ≤ d.budget then pick (fun z => code d z (body d z)) (feasible d)
  else none

/-- Global optimum over every schedule and every natural-valued template.
Template parameters are never supplied to the optimiser. -/
theorem joint_optimal {d : Job} {z : Schedule} (h : choose d = some z) :
    allowed d z (body d z) ∧
    ∀ t f, allowed d t f → code d z (body d z) ≤ code d t f := by
  unfold choose at h
  split at h
  · obtain ⟨hz, hm⟩ := pick_best h
    refine ⟨feasible_iff.mp hz, ?_⟩
    intro t f ht
    obtain ⟨ht',hle⟩ := reduce_body ht
    exact Nat.le_trans (hm t (feasible_iff.mpr ht')) hle
  · contradiction

theorem none_iff (d : Job) :
    choose d = none ↔ ¬∃ z f, allowed d z f := by
  constructor
  · rintro h ⟨z,f,hz⟩
    have hm := feasible_iff.mpr (reduce_body hz).1
    have pay : planning d ≤ d.budget :=
      Nat.le_trans (Nat.le_add_right _ _) hz.2.2.2
    rw [choose, if_pos pay, pick_none] at h
    simp [h] at hm
  · intro h
    cases hopt : choose d with
    | none => rfl
    | some z => exact False.elim (h ⟨z,_,(joint_optimal hopt).1⟩)

/-- For the same uses and body, when both deployments fit the budget,
retention wins exactly when avoided copies pay for storage and references. -/
theorem retain_iff (d : Job) (m : Mask) (f : Body) :
    code d ⟨m,true⟩ f < code d ⟨m,false⟩ f ↔
    d.rent + bodyBits d.width f + m.count true*d.pointer <
      m.count true*bodyBits d.width f := by
  simp [code, uses]

end Wormhole.Synthesis
