import NestedSearch
import NestedDecoder

namespace Wormhole.Nested
open Wormhole.Synthesis

structure Problem where
  data : List Row
  width : Nat
  budget : Nat
  e : Nat
  rent : Nat
  capacity : Nat
  nest : Bool := true
  probeExtra : Nat := 0
  buildExtra : Nat := 0
  keepExtra : Nat := 0
  deriving Repr

abbrev Curves := Nat → Body

def pairs (d : Problem) (s : State) := (tape s).zip d.data

def assigned (d : Problem) (s : State) (i : Nat) : List Row :=
  ((pairs d s).filter fun p => p.1 == some i).map Prod.snd

def fit (d : Problem) (s : State) : Curves :=
  fun i => derive d.e (assigned d s i)

def Faithful (d : Problem) (s : State) (f : Curves) :=
  ∀ i, Fits d.width d.e (assigned d s i) (f i)

theorem assigned_iff {d : Problem} {s : State} {i : Nat} {r : Row} :
    r ∈ assigned d s i ↔ (some i,r) ∈ pairs d s := by
  simp only [assigned,List.mem_map,List.mem_filter,beq_iff_eq]
  constructor
  · rintro ⟨⟨q,v⟩,⟨h,hq⟩,hv⟩
    change q = some i at hq
    change v = r at hv
    subst q v
    exact h
  · exact fun h => ⟨(some i,r),⟨h,rfl⟩,rfl⟩

def accepts (d : Problem) (s : State) (f : Curves) :=
  (pairs d s).all fun p =>
    match p.1 with
    | none => true
    | some i => check d.width d.e [p.2] (f i)

theorem accepts_iff {d : Problem} {s : State} {f : Curves} :
    accepts d s f = true ↔ Faithful d s f := by
  rw [accepts,List.all_eq_true]
  constructor
  · intro all i r hr
    have h : check d.width d.e [r] (f i) = true := all (some i,r) (assigned_iff.mp hr)
    exact check_iff.mp h r (by simp)
  · rintro hf ⟨q,r⟩ hr
    cases q with
    | none => rfl
    | some i =>
      apply check_iff.mpr
      intro v hv
      have eq := List.mem_singleton.mp hv
      subst v
      exact hf i r (assigned_iff.mpr hr)

/-- This holds also for unused and composite indices. -/
theorem fit_min {d : Problem} {s : State} {f : Curves} (ok : Faithful d s f) :
    Faithful d s (fit d s) ∧ ∀ i, bodyBits d.width (fit d s i) ≤ bodyBits d.width (f i) :=
  ⟨fun i => synthesis_iff.mpr ⟨_,ok i⟩,fun i => body_min (ok i)⟩

def emit (f : Curves) (q : Tag) (r : Row) (j : Nat) :=
  match q with
  | none => atCol r j
  | some i => base r + f i j

theorem error_bound {d : Problem} {s : State} {f : Curves} (ok : Faithful d s f)
    {q : Tag} {r : Row} (hr : (q,r) ∈ pairs d s) {j : Nat} (hj : j < d.width) :
    atCol r j ≤ emit f q r j + d.e ∧ emit f q r j ≤ atCol r j + d.e := by
  cases q with
  | none => simp [emit]
  | some i => exact ok i r (assigned_iff.mpr hr) j hj

/-- Four two-bit tags. A reference carries its zero-based unary slot.
The leaf index is an encoder key. Its unary curve replaces the key on the wire. -/
def bits (w : Nat) (f : Curves) : Expr → Nat
  | .raw => 2
  | .leaf i => 2 + bodyBits w (f i)
  | .cat a b => 2 + bits w f a + bits w f b
  | .ref slot => 3 + slot

def groupBits (w : Nat) (f : Curves) (xs : List Expr) := (xs.map (bits w f)).sum

def stored (d : Problem) (s : State) (f : Curves) :=
  s.saved.length + groupBits d.width f s.saved

/-- One directory terminator. The decoder knows n,w. Every row carries
one anchor byte and escaped rows carry their remaining bytes as well. -/
def size (d : Problem) (s : State) (f : Curves) :=
  1 + 8*d.data.length + 8*(d.width-1)*(tape s).count none +
    stored d s f + groupBits d.width f (s.stack.map Block.wire)

def charge (d : Problem) (s : State) (f : Curves) :=
  size d s f + d.rent * s.saved.length

theorem bits_le {w : Nat} {f g : Curves}
    (le : ∀ i, bodyBits w (f i) ≤ bodyBits w (g i)) (x : Expr) :
    bits w f x ≤ bits w g x := by
  induction x with
  | raw => exact Nat.le_refl _
  | leaf i => exact Nat.add_le_add_left (le i) _
  | cat a b ia ib => exact Nat.add_le_add (Nat.add_le_add_left ia _) ib
  | ref => exact Nat.le_refl _

theorem group_le {w : Nat} {f g : Curves}
    (le : ∀ i, bodyBits w (f i) ≤ bodyBits w (g i)) (xs : List Expr) :
    groupBits w f xs ≤ groupBits w g xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    simp only [groupBits,List.map_cons,List.sum_cons]
    exact Nat.add_le_add (bits_le le x) ih

def planning (d : Problem) :=
  d.data.length + (allStates d.nest d.data.length).length*(1+d.probeExtra)

def deploy (d : Problem) (s : State) :=
  d.data.length + (1+d.buildExtra)*s.pool.length + (1+d.keepExtra)*s.saved.length

/-- No upper bound on curve components, depth or number of definitions
is included in the specification. -/
def Legal (d : Problem) (s : State) (f : Curves) :=
  Reach d.nest d.data.length s ∧ s.room = 0 ∧ (tape s).length = d.data.length ∧
  planning d + deploy d s ≤ d.budget ∧ Faithful d s f ∧ stored d s f ≤ d.capacity

theorem reduce {d : Problem} {s : State} {f : Curves} (ok : Legal d s f) :
    Legal d s (fit d s) ∧ charge d s (fit d s) ≤ charge d s f := by
  obtain ⟨hr,room,len,cost,hf,cap⟩ := ok
  obtain ⟨hf',le⟩ := fit_min hf
  have hstore : stored d s (fit d s) ≤ stored d s f :=
    Nat.add_le_add_left (group_le le _) _
  refine ⟨⟨hr,room,len,cost,hf',Nat.le_trans hstore cap⟩,?_⟩
  exact Nat.add_le_add_right (Nat.add_le_add (Nat.add_le_add_left hstore _)
    (group_le le _)) _

/-- Semantic guarantee on the program after erasing the temporary pool. -/
theorem deployed {d : Problem} {s : State} {f : Curves} (ok : Legal d s f) :
    ∃ ts, decode s.saved (s.stack.reverse.map Block.wire) = some ts ∧
      ts.length = d.data.length ∧
      ∀ q r, (q,r) ∈ ts.zip d.data → ∀ j, j < d.width →
        atCol r j ≤ emit f q r j + d.e ∧ emit f q r j ≤ atCol r j + d.e :=
  ⟨tape s, decoded ok.1, ok.2.2.1, fun _ _ hr _ hj => error_bound ok.2.2.2.2.1 hr hj⟩

end Wormhole.Nested
