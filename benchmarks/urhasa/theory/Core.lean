import Cost

namespace UrHASA

variable {X Y : Type} {A L : Language X} {B : Language Y}
  {D E : X → Y → Prop} {p q : Coding X Y} {n : Nat} {f : Op X n}

/-- A single derived operation may be determined before the whole writer. -/
def SafeCore (A : Language X) (D : X → Y → Prop) : Language X :=
  fun n f => TermOp A n f ∧ ∀ g, Bridge A A g → Grounded D g → push g f = f

/-- One target term operation must be valid under every surviving coding. -/
def Uniform (A : Language X) (B : Language Y) (D : X → Y → Prop) (f : Op X n) : Prop :=
  ∃ t, TermOp B n t ∧ ∀ q, Compatible A B D q → push q f = t

theorem core_uniform (h : SafeCore A D n f) (hp : Compatible A B D p) :
    Uniform A B D f := by
  refine ⟨push p f, lift_terms hp.1.1 h.1, ?_⟩
  intro q hq
  apply push_inj p.rev
  rw [push_back]
  exact h.2 (q.seq p.rev) (hq.1.trans hp.1.reverse) (relative_grounded hq hp)

theorem uniform_core (hp : Compatible A B D p) (h : Uniform A B D f) :
    SafeCore A D n f := by
  obtain ⟨t, ht, eq⟩ := h
  constructor
  · apply ((bridge_iff p).mp hp.1 n f).mpr
    rw [eq _ hp]
    exact ht
  · intro g hg hd
    apply push_inj p
    rw [← push_seq, eq _ ((compatible_pre hp g).mpr ⟨hg,hd⟩), eq _ hp]

theorem core_iff (hp : Compatible A B D p) :
    SafeCore A D n f ↔ Uniform A B D f :=
  ⟨fun h => core_uniform h hp, uniform_core hp⟩

/-- The admissible operations are already closed under arbitrary finite nesting. -/
theorem core_closed : TermOp (SafeCore A D) n f ↔ SafeCore A D n f := by
  refine ⟨?_, primitive⟩
  intro term
  constructor
  · induction term with
    | var i => exact .var i
    | app u h args _ ih => exact substitute h.1 args ih
  · intro g hg hd
    let i : Coding X X := ⟨id, id, fun _ => rfl, fun _ => rfl⟩
    have same : Same (SafeCore A D) g i := fun _ _ h => h.2 g hg hd
    exact same_nested same term

/-- Any collection of uniformly translatable primitives generates only safe terms. -/
theorem core_greatest (hp : Compatible A B D p)
    (h : ∀ k u, L k u → Uniform A B D u) (t : TermOp L n f) :
    SafeCore A D n f := by
  apply core_closed.mp
  induction t with
  | var i => exact .var i
  | app u hu args _ ih => exact .app u (uniform_core hp (h _ _ hu)) args ih

theorem core_monotone (more : ∀ x y, D x y → E x y) (h : SafeCore A D n f) :
    SafeCore A E n f :=
  ⟨h.1, fun g hg hd => h.2 g hg (fun x y d => hd x y (more x y d))⟩

theorem full_core_iff (hp : Compatible A B D p) :
    (∀ k u, A k u → SafeCore A D k u) ↔ Determined A (Compatible A B D) := by
  rw [determined_iff hp]
  exact ⟨fun h g hg hd k u a => (h k u a).2 g hg hd,
         fun h k u a => ⟨primitive a, fun g hg hd => h g hg hd k u a⟩⟩

/-- The maximal common language is unchanged by naming derived expressions. -/
theorem Extension.core (h : Extension A L) :
    SafeCore L D n f ↔ SafeCore A D n f := by
  have normal (g : Coding X X) : Bridge L L g ↔ Bridge A A g := by
    rw [bridge_iff, bridge_iff]
    exact ⟨fun k m u => h.terms.symm.trans ((k m u).trans h.terms),
           fun k m u => h.terms.trans ((k m u).trans h.terms.symm)⟩
  exact ⟨fun k => ⟨h.terms.mp k.1, fun g hg => k.2 g ((normal g).mpr hg)⟩,
         fun k => ⟨h.terms.mpr k.1, fun g hg => k.2 g ((normal g).mp hg)⟩⟩

end UrHASA
