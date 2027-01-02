import Std

namespace FiniteInterface

variable {X A Y : Type}

/-- Every finite path between distinct readouts contains an edge with
    distinct readouts. A boundary requires an accessible connecting path. -/
inductive Walk (edge : X → X → Prop) (x : X) : X → Prop
  | here : Walk edge x x
  | more {y z} : Walk edge x y → edge y z → Walk edge x z

theorem boundary (read : X → Y) {edge : X → X → Prop} {x z : X}
    (path : Walk edge x z) (diff : read x ≠ read z) :
    ∃ u v, Walk edge x u ∧ edge u v ∧ read u ≠ read v := by
  induction path with
  | here => exact False.elim (diff rfl)
  | @more y z hist step ih =>
    by_cases earlier : read x = read y
    · exact ⟨y,z,hist,step,fun eq => diff (earlier.trans eq)⟩
    · exact ih earlier

/-- A closed deterministic visible update exists iff each erased distinction
    stays erased after each action. No randomness is postulated. -/
theorem visible_iff (read : X → Y) (update : X → A → X)
    (encode : Y → X) (roundtrip : ∀ y, read (encode y) = y) :
    (∃ next : Y → A → Y, ∀ x a, read (update x a) = next (read x) a) ↔
    ∀ x z, read x = read z → ∀ a, read (update x a) = read (update z a) := by
  constructor
  · rintro ⟨next,h⟩ x z eq a
    rw [h x, h z, eq]
  · intro h
    exact ⟨fun y a => read (update (encode y) a),
      fun x a => h x (encode (read x)) (roundtrip (read x)).symm a⟩

/-- A fresh-seed update and a predetermined list have the same output
    for each list of draws under any fixed adaptive experiment policy.
    This statement concerns possible records, independently of weights. -/
def observations (read : X → Y) (step : X → A → Bool → X)
    (policy : List Y → A) (s : X) (past : List Y) : List Bool → List Y
  | [] => past
  | b :: bs =>
    let s' := step s (policy past) b
    observations read step policy s' (read s' :: past) bs

def possible (read : X → Y) (step : X → A → Bool → X)
    (policy : List Y → A) (s : X) (past final : List Y) : Nat → Prop
  | 0 => final = past
  | n+1 => ∃ b, possible read step policy (step s (policy past) b)
      (read (step s (policy past) b) :: past) final n

theorem finite_tape (read : X → Y) (step : X → A → Bool → X)
    (policy : List Y → A) (s : X) (past final : List Y) (n : Nat) :
    possible read step policy s past final n ↔
    ∃ tape, tape.length = n ∧ final = observations read step policy s past tape := by
  induction n generalizing s past with
  | zero =>
    rw [possible]
    constructor
    · intro eq
      exact ⟨[],rfl,eq⟩
    · rintro ⟨t,h,g⟩
      cases t with
      | nil => exact g
      | cons _ _ => simp at h
  | succ n ih =>
    rw [possible]
    constructor
    · rintro ⟨b,h⟩
      obtain ⟨t,len,eq⟩ := (ih _ _).mp h
      exact ⟨b::t,by simp [len],eq⟩
    · rintro ⟨t,len,eq⟩
      cases t with
      | nil => simp at len
      | cons b bs =>
        exact ⟨b,(ih _ _).mpr ⟨bs,Nat.succ.inj len,eq⟩⟩

/-- A graded coordinate with two bins, each containing n+1 points.
    No topology on an infinite set is used. -/
abbrev Grid (n : Nat) := Fin (n+n+2)

def bin (n : Nat) (x : Grid n) : Bool := decide (n < x.val)
def encode (n : Nat) (b : Bool) : Grid n :=
  if b then ⟨n+1,by omega⟩ else ⟨0,by omega⟩

theorem exact_roundtrip (n : Nat) (b : Bool) : bin n (encode n b) = b := by
  cases b <;> simp [bin,encode]

def tick (n : Nat) (x : Grid n) : Grid n :=
  ⟨min (x.val+1) (n+n+1),by omega⟩

theorem unit_step (n : Nat) (x : Grid n) :
    x.val ≤ (tick n x).val ∧ (tick n x).val ≤ x.val+1 := by
  simp only [tick]
  omega

/-- For every nontrivial resolution, two adjacent fine preparations give
    the same current bit and opposite next bits using the very same update. -/
theorem ambiguity (n : Nat) (hn : 0 < n) :
    ∃ x z : Grid n, x.val+1 = z.val ∧ bin n x = bin n z ∧
    bin n (tick n x) ≠ bin n (tick n z) := by
  refine ⟨⟨n-1,by omega⟩,⟨n,by omega⟩,?_⟩
  simp [bin,tick]
  omega

/-- Even with sharp bins, reflecting the entire finite coordinate is a
    closed visible dynamics. The threshold by itself forces no ambiguity. -/
def reflect (n : Nat) (x : Grid n) : Grid n := ⟨n+n+1-x.val,by omega⟩

theorem reflection (n : Nat) (x : Grid n) :
    bin n (reflect n x) = !(bin n x) := by
  unfold bin reflect
  apply Bool.eq_iff_iff.mpr
  simp
  omega

#print axioms boundary
#print axioms visible_iff
#print axioms finite_tape
#print axioms exact_roundtrip
#print axioms unit_step
#print axioms ambiguity
#print axioms reflection
end FiniteInterface
