import Std

/-!
The observer sees only an accessible record. A row is a whole possible world,
including nuisance values. The label is the distinction the observer wants.
-/
namespace Attribution

variable {W R L E : Type}

def CanTell (possible : W → R → Prop) (label : W → L) :=
  ∃ decode : R → Option L, ∀ w r, possible w r → decode r = some (label w)

/-- Works for full transcripts of an adaptive policy, sets of exact probability
laws, or individual records. These three choices are different guarantees. -/
theorem criterion (possible : W → R → Prop) (label : W → L) :
    CanTell possible label ↔
    ∀ u v r, possible u r → possible v r → label u = label v := by
  constructor
  · rintro ⟨d,hd⟩ u v r hu hv
    exact Option.some.inj ((hd u r hu).symm.trans (hd v r hv))
  · intro h
    classical
    let d : R → Option L := fun r =>
      if p : ∃ w, possible w r then some (label (Classical.choose p)) else none
    refine ⟨d, fun w r hw => ?_⟩
    have p : ∃ v, possible v r := ⟨w,hw⟩
    simp only [d, dif_pos p]
    exact congrArg some (h _ w r (Classical.choose_spec p) hw)

/-- For a batch of exact observable laws, different labels require at least
one different law. No restriction on the type used to represent a law. -/
theorem laws (read : W → E → R) (label : W → L) :
    CanTell (fun w r => read w = r) label ↔
    ∀ u v, label u ≠ label v → ∃ e, read u e ≠ read v e := by
  rw [criterion]
  constructor
  · intro h u v ne
    apply Classical.byContradiction
    intro none
    have same : read u = read v :=
      funext fun e => Classical.byContradiction fun d => none ⟨e,d⟩
    exact ne (h u v _ same rfl)
  · intro h u v r hu hv
    apply Classical.byContradiction
    intro ne
    obtain ⟨e,d⟩ := h u v ne
    exact d (congrFun (hu.trans hv.symm) e)

/-- Closed boxes on a common integer grid. E indexes the selected probes.
A common row must fit every coordinate. For correlated feasible sets use
criterion directly. Equality at a boundary does not separate two rows. -/
def Box (lo hi : W → E → Int) (r : Int) (w : W) (answer : E → Int) :=
  ∀ e, lo w e - r ≤ answer e ∧ answer e ≤ hi w e + r

theorem batch (lo hi : W → E → Int) (r : Int) (label : W → L)
    (valid : ∀ w e, lo w e ≤ hi w e) (hr : 0 ≤ r) :
    CanTell (Box lo hi r) label ↔
    ∀ u v, label u ≠ label v → ∃ e,
      hi u e + 2*r < lo v e ∨ hi v e + 2*r < lo u e := by
  rw [criterion]
  constructor
  · intro h u v ne
    apply Classical.byContradiction
    intro none
    let a := fun e => max (lo u e - r) (lo v e - r)
    have both (e : E) :
        (lo u e - r ≤ a e ∧ a e ≤ hi u e + r) ∧
        (lo v e - r ≤ a e ∧ a e ≤ hi v e + r) := by
      have nd : ¬ (hi u e + 2*r < lo v e ∨ hi v e + 2*r < lo u e) :=
        fun d => none ⟨e,d⟩
      have vu := valid u e
      have vv := valid v e
      unfold a
      omega
    exact ne (h u v a (fun e => (both e).1) (fun e => (both e).2))
  · intro h u v a hu hv
    apply Classical.byContradiction
    intro ne
    obtain ⟨e,d⟩ := h u v ne
    have x := hu e
    have y := hv e
    omega

/- Paired experiments. Each input is the COMPLETE repeatable state of one
component. C includes everything redrawn even under joint replay. The only
observation needed here is whether a difference is possible. -/
variable {A B C Y : Type}

def changes (f : A → B → C → Y) (keepA keepB : Bool) : Prop :=
  ∃ a b c a' b' c', (keepA = true → a = a') ∧ (keepB = true → b = b') ∧
    f a b c ≠ f a' b' c'

def Aonly (f : A → B → C → Y) := ∀ a b c b' c', f a b c = f a b' c'
def Bonly (f : A → B → C → Y) := ∀ b a c a' c', f a b c = f a' b c'
def closed (f : A → B → C → Y) := ∀ a b c c', f a b c = f a b c'

theorem keepA_iff (f : A → B → C → Y) :
    ¬ changes f true false ↔ Aonly f := by
  constructor
  · intro h a b c b' c'
    exact Classical.byContradiction fun d =>
      h ⟨a,b,c,a,b',c',fun _ => rfl,by simp,d⟩
  · rintro h ⟨a,b,c,a',b',c',e,_,d⟩
    rw [← e rfl] at d
    exact d (h a b c b' c')

theorem keepB_iff (f : A → B → C → Y) :
    ¬ changes f false true ↔ Bonly f := by
  constructor
  · intro h b a c a' c'
    exact Classical.byContradiction fun d =>
      h ⟨a,b,c,a',b,c',by simp,fun _ => rfl,d⟩
  · rintro h ⟨a,b,c,a',b',c',_,e,d⟩
    rw [← e rfl] at d
    exact d (h b a c a' c')

theorem keepBoth_iff (f : A → B → C → Y) :
    ¬ changes f true true ↔ closed f := by
  constructor
  · intro h a b c c'
    exact Classical.byContradiction fun d =>
      h ⟨a,b,c,a,b,c',fun _ => rfl,fun _ => rfl,d⟩
  · rintro h ⟨a,b,c,a',b',c',e,g,d⟩
    rw [← e rfl, ← g rfl] at d
    exact d (h a b c c')

theorem interaction_iff (f : A → B → C → Y) :
    (closed f ∧ ¬ Aonly f ∧ ¬ Bonly f) ↔
    (¬ changes f true true ∧ changes f true false ∧ changes f false true) := by
  classical
  rw [← keepBoth_iff, ← keepA_iff, ← keepB_iff]
  simp

theorem constant_iff (f : A → B → C → Y) :
    (Aonly f ∧ Bonly f) ↔ ∀ a b c a' b' c', f a b c = f a' b' c' := by
  constructor
  · rintro ⟨ha,hb⟩ a b c a' b' c'
    exact (ha a b c b' c').trans (hb b' a c' a' c')
  · exact fun h => ⟨fun a b c d e => h a b c a d e, fun b a c d e => h a b c d b e⟩

/-- A disagreement with both coordinates repeated rules out every function
of the two complete repeatable inputs, even if either marginal also matters. -/
theorem residual_iff [Inhabited C] (f : A → B → C → Y) :
    changes f true true ↔ ¬ ∃ g : A → B → Y, ∀ a b c, f a b c = g a b := by
  constructor
  · rintro h ⟨g,hg⟩
    exact (keepBoth_iff f).mpr (fun a b c d => (hg a b c).trans (hg a b d).symm) h
  · intro h
    apply Classical.byContradiction
    intro none
    exact h ⟨fun a b => f a b default, fun a b c => (keepBoth_iff f).mp none a b c default⟩

/-- An internal source and an unobserved fresh detector can give identical
answers pointwise, for every permitted pair of component operations. -/
inductive Origin where | link | sensor deriving DecidableEq

def output (o : Origin) (signal seed : Bool) :=
  let internal := signal ^^ (if o = .link then seed else false)
  internal ^^ (if o = .sensor then seed else false)

theorem hidden_stage :
    ¬ CanTell (fun o r => output o = r) (fun o => o) := by
  intro h
  have same : output .link = output .sensor := by
    funext signal seed
    cases signal <;> cases seed <;> decide
  have := (criterion _ _).mp h .link .sensor _ same rfl
  contradiction

#print axioms criterion
#print axioms laws
#print axioms batch
#print axioms keepA_iff
#print axioms keepB_iff
#print axioms keepBoth_iff
#print axioms interaction_iff
#print axioms constant_iff
#print axioms residual_iff
#print axioms hidden_stage
end Attribution
