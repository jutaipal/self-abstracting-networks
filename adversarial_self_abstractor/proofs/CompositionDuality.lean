/-
  Duality of composition and decomposition in a typed language.
  Lean 4.16.0, Init only. The declarations below are about mathematical
  contracts. They do not assert that arbitrary Python implementations satisfy them.
-/
namespace SAN.CompositionDuality
set_option autoImplicit false

section Semantics
variable {P X Y A : Type}

/-- P is the set of allowed expressions, X the observable objects.
    A decomposition can always be read as a relation, possibly empty or multivalued. -/
def Explains (C : P → X) (x : X) (p : P) : Prop := C p = x

def SectionOf (C : P → X) (D : X → P) : Prop := ∀ x, C (D x) = x

/-- The second test specifies which distinctions between expressions matter.
    Choose obs = id for literal equality. -/
def Dual (C : P → X) (D : X → P) (obs : P → Y) : Prop :=
  SectionOf C D ∧ ∀ p, obs (D (C p)) = obs p

theorem deterministic_iff_unique (C : P → X) (D : X → P) :
    Dual C D id ↔ ∀ x p, Explains C x p ↔ D x = p := by
  constructor
  · rintro ⟨h, k⟩ x p
    constructor
    · intro e
      change C p = x at e
      rw [← e]
      exact k p
    · intro e
      exact e ▸ (show Explains C x (D x) from h x)
  · intro h
    exact ⟨fun x => (h x (D x)).mpr rfl, fun p => (h (C p) p).mp rfl⟩

/-- Given object reconstruction, recoverability of a property is independent
    of which decomposition algorithm selects representatives. -/
theorem dual_iff_fibres {C : P → X} {D : X → P} (h : SectionOf C D)
    (obs : P → Y) :
    Dual C D obs ↔ ∀ p q, C p = C q → obs p = obs q := by
  constructor
  · rintro ⟨_, k⟩ p q e
    exact (k p).symm.trans ((congrArg (fun x => obs (D x)) e).trans (k q))
  · intro same
    exact ⟨h, fun p => same _ _ (h (C p))⟩

theorem strict_iff_injective {C : P → X} {D : X → P} (h : SectionOf C D) :
    Dual C D id ↔ ∀ p q, C p = C q → p = q :=
  dual_iff_fibres h id

theorem recoverable_iff_factors {C : P → X} {D : X → P} (h : SectionOf C D)
    (obs : P → Y) :
    Dual C D obs ↔ ∃ readout : X → Y, ∀ p, readout (C p) = obs p := by
  constructor
  · exact fun k => ⟨fun x => obs (D x), k.2⟩
  · rintro ⟨f, k⟩
    apply (dual_iff_fibres h obs).mpr
    intro p q e
    exact (k p).symm.trans ((congrArg f e).trans (k q))

/-- Existence criterion in the unrestricted function space. This is not
    a computable selector or a resource bound on a synthesizer. -/
theorem exists_dual_iff (C : P → X) (obs : P → Y) :
    (∃ D, Dual C D obs) ↔
      (∀ x, ∃ p, C p = x) ∧ (∀ p q, C p = C q → obs p = obs q) := by
  constructor
  · rintro ⟨D, k⟩
    exact ⟨fun x => ⟨D x, k.1 x⟩, (dual_iff_fibres k.1 obs).mp k⟩
  · rintro ⟨cover, same⟩
    let D := fun x => Classical.choose (cover x)
    have h : SectionOf C D := fun x => Classical.choose_spec (cover x)
    exact ⟨D, (dual_iff_fibres h obs).mpr same⟩

/-- Independent side information must separate every collision that matters.
    Conversely this condition suffices on the realizable augmented objects. -/
theorem tag_criterion (C : P → X) (tag : P → A) (obs : P → Y) :
    (∀ p q, (C p, tag p) = (C q, tag q) → obs p = obs q) ↔
    ∀ p q, C p = C q → obs p ≠ obs q → tag p ≠ tag q := by
  constructor
  · intro h p q e ne t
    exact ne (h p q (Prod.ext e t))
  · intro h p q e
    apply Classical.byContradiction
    intro ne
    exact h p q (congrArg Prod.fst e) ne (congrArg Prod.snd e)

def norm (C : P → X) (D : X → P) (p : P) := D (C p)

theorem normal_form {C : P → X} {D : X → P} (h : SectionOf C D) (p : P) :
    C (norm C D p) = C p ∧ norm C D (norm C D p) = norm C D p :=
  ⟨h (C p), congrArg D (h (C p))⟩

theorem same_normal_form_iff {C : P → X} {D : X → P} (h : SectionOf C D)
    (p q : P) : norm C D p = norm C D q ↔ C p = C q := by
  constructor
  · intro e
    exact (h (C p)).symm.trans ((congrArg C e).trans (h (C q)))
  · exact fun e => congrArg D e

/-- Recursive use needs a stronger check. An expression edit descends to
    objects exactly when replacing a subexpression by an equivalent one is safe. -/
def Respects (C : P → X) (edit : P → P) : Prop :=
  ∀ p q, C p = C q → C (edit p) = C (edit q)

theorem context_iff_executable {C : P → X} {D : X → P} (h : SectionOf C D)
    (edit : P → P) :
    Respects C edit ↔ ∃ run : X → X, ∀ p, run (C p) = C (edit p) := by
  constructor
  · intro k
    exact ⟨fun x => C (edit (D x)), fun p => k _ _ (h (C p))⟩
  · rintro ⟨run, k⟩ p q e
    exact (k p).symm.trans ((congrArg run e).trans (k q))

/-- Check a whole sequence of nested edits by checking its primitives. -/
def Safe (C : P → X) (keep : X → A) (edit : P → P) : Prop :=
  Respects C edit ∧ ∀ p, keep (C (edit p)) = keep (C p)

def runEdits (edits : List (P → P)) (p : P) : P :=
  edits.foldl (fun x f => f x) p

theorem safe_nesting (C : P → X) (keep : X → A) (edits : List (P → P))
    (h : ∀ f ∈ edits, Safe C keep f) : Safe C keep (runEdits edits) := by
  induction edits with
  | nil => exact ⟨fun _ _ e => e, fun _ => rfl⟩
  | cons f fs ih =>
    have hf := h f (List.mem_cons_self ..)
    have ht := ih (fun g hg => h g (List.mem_cons_of_mem f hg))
    exact ⟨fun p q e => ht.1 (f p) (f q) (hf.1 p q e),
      fun p => (ht.2 (f p)).trans (hf.2 p)⟩

/-- Perfect cycles can encode the wrong semantics. Fix an independent interpreter. -/
theorem swapped_code : Dual Bool.not Bool.not id ∧ Bool.not true ≠ id true := by
  exact ⟨⟨by intro x; cases x <;> rfl, by intro x; cases x <;> rfl⟩, by decide⟩

/-- Same language, perfect reconstruction, lost trace, unsafe nested context. -/
theorem hidden_bit :
    SectionOf (fun p : Bool × Bool => p.1) (fun b => (b, false)) ∧
    (¬ ∃ D : Bool → Bool × Bool, Dual Prod.fst D id) ∧
    ¬ Respects (fun p : Bool × Bool => p.1) Prod.swap := by
  refine ⟨fun _ => rfl, ?_, ?_⟩
  · rintro ⟨D, hD⟩
    have bad := (strict_iff_injective hD.1).mp hD (true, true) (true, false) rfl
    exact Bool.noConfusion (congrArg Prod.snd bad)
  · intro h
    exact Bool.noConfusion (h (true, true) (true, false) rfl)

end Semantics

section Drift
variable {X : Type}

/-- For a fixed approximate round trip, one-step error need not bound later drift. -/
def repeatLoop (step : X → X) (x : X) : Nat → X
  | 0 => x
  | n+1 => step (repeatLoop step x n)

theorem drift_le (dist : X → X → Nat) (step : X → X) (e : Nat)
    (self : ∀ x, dist x x = 0)
    (tri : ∀ x y z, dist x z ≤ dist x y + dist y z)
    (localBound : ∀ x, dist x (step x) ≤ e) (x : X) (n : Nat) :
    dist x (repeatLoop step x n) ≤ n * e := by
  induction n with
  | zero => simp [repeatLoop, self]
  | succ n ih =>
    rw [repeatLoop, Nat.succ_mul]
    exact Nat.le_trans (tri _ (repeatLoop step x n) _) (Nat.add_le_add ih (localBound _))

theorem drift_sharp (x e n : Nat) :
    repeatLoop (fun y => y + e) x n - x = n * e := by
  suffices h : repeatLoop (fun y => y + e) x n = x + n * e by omega
  induction n with
  | zero => simp [repeatLoop]
  | succ n ih => rw [repeatLoop, ih, Nat.succ_mul, Nat.add_assoc]

end Drift

section Frames
variable {K P X Y : Type}

/-- A route can require a value at a key (a question with its full context)
    or be silent. A frame is a single assignment. Keys are independent.
    Values 0 and 1 at e = 0 give the partial Boolean case. -/
abbrev Demand (K : Type) := K → Option Nat

def Close (e a b : Nat) : Prop := a ≤ b + e ∧ b ≤ a + e

def Fits (e : Nat) (u : Demand K) (f : K → Nat) : Prop :=
  ∀ k a, u k = some a → Close e a (f k)

def Clash (e : Nat) (u v : Demand K) : Prop :=
  ∃ k a b, u k = some a ∧ v k = some b ∧ ¬ Close (2*e) a b

def centre (u v : Demand K) (k : K) : Nat :=
  match u k, v k with
  | some a, some b => (a + b) / 2
  | some a, none => a
  | none, some b => b
  | none, none => 0

theorem separate_fits (e : Nat) (u : Demand K) :
    Fits e u (fun k => (u k).getD 0) := by
  intro k a h
  simp [h, Close]

/-- The sharp tolerance for sharing an independent, integer-valued key
    comes from the intersection of its two allowed intervals. -/
theorem common_iff_no_clash (e : Nat) (u v : Demand K) :
    (∃ f, Fits e u f ∧ Fits e v f) ↔ ¬ Clash e u v := by
  constructor
  · rintro ⟨f, hu, hv⟩ ⟨k, a, b, ha, hb, bad⟩
    have xa := hu k a ha
    have xb := hv k b hb
    unfold Close at *
    omega
  · intro good
    refine ⟨centre u v, ?_, ?_⟩
    · intro k a ha
      cases hb : v k with
      | none => simp [centre, ha, hb, Close]
      | some b =>
        have ab : Close (2*e) a b :=
          Classical.byContradiction (fun bad => good ⟨k,a,b,ha,hb,bad⟩)
        simp only [centre, ha, hb, Close] at *
        omega
    · intro k b hb
      cases ha : u k with
      | none => simp [centre, ha, hb, Close]
      | some a =>
        have ab : Close (2*e) a b :=
          Classical.byContradiction (fun bad => good ⟨k,a,b,ha,hb,bad⟩)
        simp only [centre, ha, hb, Close] at *
        omega

/-- Allowing the direction in the question changes the signature. A tagged
    metalanguage can carry both answers even in the presence of a clash. -/
theorem tagged_always_fits (e : Nat) (u v : Demand K) :
    ∃ f : Bool → K → Nat, Fits e u (f false) ∧ Fits e v (f true) := by
  exact ⟨fun dir k => ((if dir then v else u) k).getD 0,
    separate_fits e u, separate_fits e v⟩

/-- Compare alternative implementations of the same external task. The
    caller specifies the checked catalogue, including semantic anchors.
    Costs include the dictionary, routing and any retained information.
    e is a tolerance for frame obligations, not an equivalence on programs. -/
structure Route (P X K : Type) where
  compose : P → X
  decompose : X → P
  forward : Demand K
  backward : Demand K
  sharedCost : Nat
  splitCost : Nat

variable (offer : Route P X K → Prop) (obs : P → Y) (B e : Nat)

def One : Prop :=
  ∃ r, offer r ∧ Dual r.compose r.decompose obs ∧ r.sharedCost ≤ B ∧
    ∃ f, Fits e r.forward f ∧ Fits e r.backward f

def Split : Prop :=
  ∃ r, offer r ∧ Dual r.compose r.decompose obs ∧ r.splitCost ≤ B ∧
    ∃ f g, Fits e r.forward f ∧ Fits e r.backward g

/-- Quantify over *all* allowed rewrites. A split must be feasible.
    A failure caused by price is distinguished from a forced disagreement. -/
theorem split_required_iff :
    (Split offer obs B e ∧ ¬ One offer obs B e) ↔
    (∃ r, offer r ∧ Dual r.compose r.decompose obs ∧ r.splitCost ≤ B) ∧
    ∀ r, offer r → Dual r.compose r.decompose obs →
      B < r.sharedCost ∨ Clash e r.forward r.backward := by
  constructor
  · rintro ⟨⟨r, hr, hd, hb, _⟩, no⟩
    refine ⟨⟨r, hr, hd, hb⟩, ?_⟩
    intro s hs dual
    by_cases h : B < s.sharedCost
    · exact .inl h
    · right
      apply Classical.byContradiction
      intro nc
      exact no ⟨s, hs, dual, Nat.le_of_not_gt h, (common_iff_no_clash ..).mpr nc⟩
  · rintro ⟨⟨r, hr, hd, hb⟩, block⟩
    refine ⟨⟨r, hr, hd, hb, _, _, separate_fits e _, separate_fits e _⟩, ?_⟩
    rintro ⟨s, hs, dual, cost, fits⟩
    cases block s hs dual with
    | inl over => exact (Nat.not_lt_of_ge cost) over
    | inr bad => exact (common_iff_no_clash ..).mp fits bad

/-- Changing a frame cannot rescue an information-destroying representation
    if every offered route collapses a distinction required by the task. -/
theorem collision_blocks_both
    (lost : ∀ r, offer r → ∃ p q, r.compose p = r.compose q ∧ obs p ≠ obs q) :
    ¬ One offer obs B e ∧ ¬ Split offer obs B e := by
  have block : ∀ r, offer r → ¬ Dual r.compose r.decompose obs := by
    intro r hr h
    obtain ⟨p,q,eq,ne⟩ := lost r hr
    exact ne ((dual_iff_fibres h.1 obs).mp h p q eq)
  exact ⟨fun ⟨r, hr, h, _⟩ => block r hr h, fun ⟨r, hr, h, _⟩ => block r hr h⟩

/-- A concrete counterexample to inferring shared assumptions from perfect
    cycles. A rewrite at cost 5 aligns conventions. At e = 1 the two raw
    demands can already share the midpoint. Costs are illustrative. -/
def raw : Route Bool Bool Unit :=
  ⟨id, id, fun _ => some 0, fun _ => some 2, 2, 3⟩

def aligned : Route Bool Bool Unit :=
  { raw with backward := fun _ => some 0, sharedCost := 5, splitCost := 6 }

def toy (r : Route Bool Bool Unit) := r = raw ∨ r = aligned

theorem toy_boundary :
    (Split toy id 3 0 ∧ ¬ One toy id 3 0) ∧ One toy id 5 0 ∧ One toy id 3 1 := by
  have ok : Dual (id : Bool → Bool) id id := ⟨fun _ => rfl, fun _ => rfl⟩
  refine ⟨(split_required_iff ..).mpr ⟨⟨raw, .inl rfl, ok, by decide⟩, ?_⟩,
    ⟨aligned, .inr rfl, ok, by decide, fun _ => 0, ?_, ?_⟩,
    ⟨raw, .inl rfl, ok, by decide, fun _ => 1, ?_, ?_⟩⟩
  · rintro r (rfl | rfl) _
    · exact .inr ⟨(), 0, 2, rfl, rfl, by simp [Close]⟩
    · exact .inl (by decide)
  all_goals simp [Fits, aligned, raw, Close]

end Frames
end SAN.CompositionDuality
