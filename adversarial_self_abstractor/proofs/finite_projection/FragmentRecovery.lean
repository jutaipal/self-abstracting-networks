/-
Projections as unlinked sets of answers. Each view can come from a
different member of W. This is different from a tuple of observations
made on the same input, as in ObliqueCuts.lean.
-/
namespace FragmentRecovery

variable {X Q Y : Type} (allow : Q → Prop) (view : Q → X → Y)
  (data : Q → Y → Prop)

def realizes (W : X → Prop) : Prop :=
  ∀ q, allow q → ∀ y, data q y ↔ ∃ x, W x ∧ view q x = y

def join (x : X) : Prop := ∀ q, allow q → data q (view q x)

theorem maximal (W : X → Prop) (h : realizes allow view data W) :
    ∀ x, W x → join allow view data x :=
  fun x hx q hq => (h q hq _).mpr ⟨x,hx,rfl⟩

/-- Every recorded local value must have a global extension. -/
theorem coherent_iff :
    (∃ W, realizes allow view data W) ↔
    realizes allow view data (join allow view data) := by
  constructor
  · rintro ⟨W,h⟩ q hq y
    constructor
    · intro hy
      obtain ⟨x,hx,he⟩ := (h q hq y).mp hy
      exact ⟨x, maximal allow view data W h x hx, he⟩
    · rintro ⟨x,hx,rfl⟩
      exact hx q hq
  · exact fun h => ⟨_,h⟩

/-- Every allowed observation of x is supplied by some other point.
    The other point may depend on the view. -/
def replaceable (x : X) : Prop :=
  ∀ q, allow q → ∃ z, join allow view data z ∧ z ≠ x ∧ view q z = view q x

theorem can_omit_iff [DecidableEq X] (good : realizes allow view data (join allow view data))
    (x : X) (hx : join allow view data x) :
    (∃ W, realizes allow view data W ∧ ¬ W x) ↔ replaceable allow view data x := by
  constructor
  · rintro ⟨W,h,absent⟩ q hq
    obtain ⟨z,hz,he⟩ := (h q hq _).mp (hx q hq)
    exact ⟨z, maximal allow view data W h z hz, fun heq => absent (heq ▸ hz), he⟩
  · intro h
    refine ⟨fun z => join allow view data z ∧ z ≠ x, ?_, fun hbad => hbad.2 rfl⟩
    intro q hq y
    constructor
    · intro hy
      obtain ⟨z,hz,he⟩ := (good q hq y).mp hy
      by_cases eq : z = x
      · subst z
        obtain ⟨w,hw,ne,hwq⟩ := h q hq
        exact ⟨w,⟨hw,ne⟩,hwq.trans he⟩
      · exact ⟨z,⟨hz,eq⟩,he⟩
    · rintro ⟨z,⟨hz,_⟩,rfl⟩
      exact hz q hq

/-- A local inference from an exact program family cannot become
    inconsistent merely by keeping fewer views. -/
theorem from_world (W : X → Prop) :
    realizes allow view (fun q y => ∃ x, W x ∧ view q x = y) W :=
  fun _ _ _ => Iff.rfl

section Parity
variable {I : Type}

def parity (x : I → Bool) : List I → Bool
  | [] => false
  | i :: is => xor (x i) (parity x is)

def mask (q x : I → Bool) : I → Bool := fun i => q i && x i

def proper (q : I → Bool) : Prop := ∃ j, q j = false

variable [DecidableEq I]

def flip (x : I → Bool) (j : I) : I → Bool :=
  fun i => if i = j then !(x i) else x i

private theorem untouched (x : I → Bool) (j : I) (l : List I) (h : j ∉ l) :
    parity (flip x j) l = parity x l := by
  induction l with
  | nil => rfl
  | cons i is ih =>
    have ne : i ≠ j := fun e => h (List.mem_cons.mpr (Or.inl e.symm))
    have hn : j ∉ is := fun hm => h (List.mem_cons_of_mem _ hm)
    rw [parity, parity, ih hn]
    simp only [flip, ne, ↓reduceIte]

private theorem toggles (x : I → Bool) (j : I) (l : List I)
    (nd : l.Nodup) (mem : j ∈ l) :
    parity (flip x j) l = !(parity x l) := by
  induction l with
  | nil => exact False.elim (List.not_mem_nil mem)
  | cons i is ih =>
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp nd
    rw [parity, parity]
    rcases List.mem_cons.mp mem with he | hm
    · subst i
      rw [untouched x j is fresh]
      have e : flip x j j = !(x j) := by simp [flip]
      rw [e]
      cases x j <;> cases parity x is <;> rfl
    · have ne : i ≠ j := fun he => fresh (he.symm ▸ hm)
      have e : flip x j i = x i := by simp [flip,ne]
      rw [e, ih rest hm]
      cases x i <;> cases parity x is <;> rfl

/-- Each proper projection of either parity class is the projection
    of the full cube. One unobserved coordinate suffices. -/
theorem invisible (order : List I) (nd : order.Nodup) (all : ∀ i, i ∈ order)
    (b : Bool) :
    realizes proper mask (fun q y => ∃ x, mask q x = y)
      (fun x => parity x order = b) := by
  intro q hq y
  constructor
  · rintro ⟨x,rfl⟩
    obtain ⟨j,hj⟩ := hq
    by_cases eq : parity x order = b
    · exact ⟨x,eq,rfl⟩
    · refine ⟨flip x j, ?_, ?_⟩
      · change parity (flip x j) order = b
        rw [toggles x j order nd (all j)]
        have h : ∀ u v : Bool, u ≠ v → (!u) = v := by decide
        exact h _ _ eq
      · funext i
        by_cases e : i = j
        · subst i
          simp [mask,hj]
        · simp [mask,flip,e]
  · rintro ⟨x,_,he⟩
    exact ⟨x,he⟩

theorem finite_case (n : Nat) (b : Bool) :
    realizes (proper (I := Fin n)) mask (fun q y => ∃ x, mask q x = y)
      (fun x => parity x (List.finRange n) = b) :=
  invisible _ (List.nodup_finRange n) List.mem_finRange b
end Parity

namespace Triangle

inductive Edge where
  | ab | bc | ca
  deriving DecidableEq

open Edge
abbrev State := Bool × Bool × Bool
abbrev Pair := Bool × Bool

def observe (e : Edge) (x : State) : Pair :=
  match e with
  | ab => (x.1, x.2.1)
  | bc => x.2
  | ca => (x.2.2, x.1)

def differ (_ : Edge) (p : Pair) := p.1 ≠ p.2

/-- Any two complete edge tables can be realized together. -/
theorem two_edges (missing : Edge) :
    ∃ W, realizes (fun e => e ≠ missing) observe differ W := by
  rw [coherent_iff]
  intro e he y
  constructor
  · intro hd
    obtain ⟨a,b⟩ := y
    change a ≠ b at hd
    have rev := Ne.symm hd
    cases missing <;> cases e
    · exact False.elim (he rfl)
    · exact ⟨(a,a,b), by intro j hj; cases j; exact False.elim (hj rfl); exact hd; exact rev, rfl⟩
    · exact ⟨(b,b,a), by intro j hj; cases j; exact False.elim (hj rfl); exact rev; exact hd, rfl⟩
    · exact ⟨(a,b,b), by intro j hj; cases j; exact hd; exact False.elim (hj rfl); exact rev, rfl⟩
    · exact False.elim (he rfl)
    · exact ⟨(b,a,a), by intro j hj; cases j; exact rev; exact False.elim (hj rfl); exact hd, rfl⟩
    · exact ⟨(a,b,a), by intro j hj; cases j; exact hd; exact rev; exact False.elim (hj rfl), rfl⟩
    · exact ⟨(b,a,b), by intro j hj; cases j; exact rev; exact hd; exact False.elim (hj rfl), rfl⟩
    · exact False.elim (he rfl)
  · rintro ⟨x, hx, rfl⟩
    exact hx _ he

theorem no_joint : ¬ ∃ W, realizes (fun _ => True) observe differ W := by
  rintro ⟨W,h⟩
  obtain ⟨⟨a,b,c⟩,hw,_⟩ := (h ab trivial (true,false)).mp (by decide : true ≠ false)
  have hc := maximal _ _ _ W h _ hw
  have impossible : ∀ u v w : Bool, u ≠ v → v ≠ w → w ≠ u → False := by decide
  exact impossible a b c (hc ab trivial) (hc bc trivial) (hc ca trivial)

end Triangle

#print axioms Triangle.two_edges
#print axioms Triangle.no_joint
#print axioms maximal
#print axioms coherent_iff
#print axioms can_omit_iff
#print axioms from_world
#print axioms finite_case
end FragmentRecovery
