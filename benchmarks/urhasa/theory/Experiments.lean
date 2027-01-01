import Correspondence

namespace UrHASA

variable {X Y : Type} {A : Language X} {B : Language Y}
  {p q : Coding X Y}

/-- The admissible maps are all bidirectional bridges obeying the observations.
A matched pair may be added at any source point. -/
def Compatible (A : Language X) (B : Language Y) (D : X → Y → Prop)
    (q : Coding X Y) : Prop :=
  Bridge A B q ∧ ∀ x y, D x y → q.to x = y

def Grounded (D : X → Y → Prop) (g : Coding X X) : Prop :=
  ∀ x y, D x y → g.to x = x

def Determined (A : Language X) (V : Coding X Y → Prop) : Prop :=
  ∀ p q, V p → V q → Same A p q

def Fixes (g : Coding X X) (xs : List X) : Prop :=
  ∀ x ∈ xs, g.to x = x

def Agree (p q : Coding X Y) (xs : List X) : Prop :=
  ∀ x ∈ xs, p.to x = q.to x

def Enough (A : Language X) (V : Coding X Y → Prop) (xs : List X) : Prop :=
  ∀ p q, V p → V q → Agree p q xs → Same A p q

def Separates (A : Language X) (D : X → Y → Prop) (xs : List X) : Prop :=
  ∀ g, Bridge A A g → Grounded D g → Fixes g xs → Auto A g

variable {D : X → Y → Prop} {xs : List X}

theorem compatible_pre (hp : Compatible A B D p) (g : Coding X X) :
    Compatible A B D (g.seq p) ↔ Bridge A A g ∧ Grounded D g := by
  constructor
  · intro h
    refine ⟨(bridge_pre hp.1 g).mp h.1, ?_⟩
    intro x y d
    have e : p.to (g.to x) = p.to x := (h.2 x y d).trans (hp.2 x y d).symm
    simpa only [p.undo] using congrArg p.back e
  · rintro ⟨h,k⟩
    refine ⟨(bridge_pre hp.1 g).mpr h, ?_⟩
    intro x y d
    change p.to (g.to x) = y
    rw [k x y d, hp.2 x y d]

theorem relative_grounded (hp : Compatible A B D p) (hq : Compatible A B D q) :
    Grounded D (p.seq q.rev) := by
  intro x y d
  change q.back (p.to x) = x
  rw [hp.2 x y d, ← hq.2 x y d, q.undo]

theorem separates_enough (h : Separates A D xs) :
    Enough A (Compatible A B D) xs := by
  intro p q hp hq eq
  apply (same_iff_auto A p q).mpr
  apply h _ (hp.1.trans hq.1.reverse) (relative_grounded hp hq)
  intro x hx
  change q.back (p.to x) = x
  rw [eq x hx, q.undo]

/-- A certificate along just one possible sequence of answers suffices
for a global certificate. This is the symmetry used in the lower bound. -/
theorem path_separates (hp : Compatible A B D p)
    (h : ∀ q, Compatible A B D q → Agree p q xs → Same A p q) :
    Separates A D xs := by
  intro g hg ground fix
  apply (same_pre _ p g).mp
  apply h _ ((compatible_pre hp g).mpr ⟨hg,ground⟩)
  intro x hx
  change p.to x = p.to (g.to x)
  rw [fix x hx]

theorem enough_iff (hp : Compatible A B D p) :
    Enough A (Compatible A B D) xs ↔ Separates A D xs :=
  ⟨fun h => path_separates hp (fun q hq => h _ q hp hq), separates_enough⟩

theorem determined_iff (hp : Compatible A B D p) :
    Determined A (Compatible A B D) ↔
      ∀ g, Bridge A A g → Grounded D g → Auto A g := by
  constructor
  · intro h g hg k
    exact (same_pre A p g).mp (h _ _ hp ((compatible_pre hp g).mpr ⟨hg,k⟩))
  · intro h r s hr hs
    exact (same_iff_auto _ _ _).mpr
      (h _ (hr.1.trans hs.1.reverse) (relative_grounded hr hs))

abbrev State (X Y : Type) := Coding X Y → Prop

def observe (V : State X Y) (x : X) (y : Y) : State X Y :=
  fun q => V q ∧ q.to x = y

/-- Finite adaptive trees with a hard worst-case cost bound. The query at
the next node may depend on all previous answers. Empty states may stop. -/
inductive Can (A : Language X) (cost : X → Nat) : State X Y → Nat → Prop
  | stop {V b} (h : Determined A V) : Can A cost V b
  | ask {V b left} (x : X) (afford : cost x + left ≤ b)
      (next : ∀ y, Can A cost (observe V x y) left) : Can A cost V b

def price (cost : X → Nat) (xs : List X) := (xs.map cost).sum

variable {cost : X → Nat} {b : Nat} {V : State X Y}

theorem batch_suffices (h : Enough A V xs) (pay : price cost xs ≤ b) :
    Can A cost V b := by
  induction xs generalizing V b with
  | nil =>
    apply Can.stop
    intro p q hp hq
    exact h _ _ hp hq (by simp [Agree])
  | cons x rest ih =>
    have key : cost x + price cost rest ≤ b := by simpa [price] using pay
    apply Can.ask x key
    intro y
    refine ih ?_ (Nat.le_refl _)
    intro p q hp hq agree
    apply h p q hp.1 hq.1
    intro u hu
    rcases List.mem_cons.mp hu with rfl | hu
    · exact hp.2.trans hq.2.symm
    · exact agree _ hu

theorem path_witness (h : Can A cost V b) (hp : V p) :
    ∃ xs, price cost xs ≤ b ∧ ∀ q, V q → Agree p q xs → Same A p q := by
  induction h with
  | stop solved =>
    exact ⟨[], Nat.zero_le _, fun q hq _ => solved p q hp hq⟩
  | @ask V b left x pay _ ih =>
    obtain ⟨xs, hxs, cert⟩ := ih (p.to x) ⟨hp,rfl⟩
    refine ⟨x :: xs, ?_, ?_⟩
    · have e := Nat.le_trans (Nat.add_le_add_left hxs (cost x)) pay
      simpa [price] using e
    · intro q hq agree
      exact cert q ⟨hq, (agree x (by simp)).symm⟩
        (fun u hu => agree u (List.mem_cons_of_mem x hu))

/-- No adaptivity advantage for noiseless, answer-independent point costs
and the full family of compatible translations. No prior is needed. -/
theorem adaptive_iff_batch (hp : Compatible A B D p) :
    Can A cost (Compatible A B D) b ↔
      ∃ xs, price cost xs ≤ b ∧ Separates A D xs := by
  constructor
  · intro h
    obtain ⟨xs, pay, cert⟩ := path_witness h hp
    exact ⟨xs, pay, path_separates hp cert⟩
  · rintro ⟨xs, pay, cert⟩
    exact batch_suffices (separates_enough cert) pay

/-- An identification experiment must hit the support of every
remaining relabelling that changes an executable rule. -/
theorem hitting_iff : Separates A D xs ↔
    ∀ g, Bridge A A g → Grounded D g → ¬Auto A g →
       ∃ x ∈ xs, g.to x ≠ x := by
  classical
  constructor
  · intro h g hg hd bad
    apply Classical.byContradiction
    intro miss
    exact bad (h g hg hd (fun x hx => by
      apply Classical.byContradiction
      intro e
      exact miss ⟨x,hx,e⟩))
  · intro h g hg hd fix
    apply Classical.byContradiction
    intro bad
    obtain ⟨x, hx, diff⟩ := h g hg hd bad
    exact diff (fix _ hx)

end UrHASA
