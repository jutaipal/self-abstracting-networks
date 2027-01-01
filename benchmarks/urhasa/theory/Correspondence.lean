import Std

/-!
Exact, single-sorted interfaces. The two signatures may be different.
Operations are extensional, of any finite arity (including zero).
A derived operation is denoted by a finite term with variables and substitution.
-/
namespace UrHASA

structure Coding (X Y : Type) where
  to : X → Y
  back : Y → X
  undo : ∀ x, back (to x) = x
  redo : ∀ y, to (back y) = y

variable {X Y Z : Type}

def Coding.rev (p : Coding X Y) : Coding Y X :=
  ⟨p.back, p.to, p.redo, p.undo⟩

def Coding.seq (p : Coding X Y) (q : Coding Y Z) : Coding X Z where
  to x := q.to (p.to x)
  back z := p.back (q.back z)
  undo x := by simp only [q.undo, p.undo]
  redo z := by simp only [p.redo, q.redo]

abbrev Op (X : Type) (n : Nat) := (Fin n → X) → X
abbrev Language (X : Type) := (n : Nat) → Op X n → Prop

def push (p : Coding X Y) {n : Nat} (f : Op X n) : Op Y n :=
  fun y => p.to (f (fun i => p.back (y i)))

variable {n : Nat}

theorem push_seq (p : Coding X Y) (q : Coding Y Z) (f : Op X n) :
    push (p.seq q) f = push q (push p f) := rfl

theorem push_back (p : Coding X Y) (f : Op X n) :
    push p.rev (push p f) = f := by
  funext xs
  simp [push, Coding.rev, p.undo]

theorem push_forward (p : Coding X Y) (f : Op Y n) :
    push p (push p.rev f) = f :=
  push_back p.rev f

theorem push_inj (p : Coding X Y) {f g : Op X n} (h : push p f = push p g) :
    f = g := by
  simpa only [push_back] using congrArg (push p.rev) h

inductive TermOp (A : Language X) (n : Nat) : Op X n → Prop
  | var (i : Fin n) : TermOp A n (fun x => x i)
  | app {m : Nat} (f : Op X m) (hf : A m f)
      (g : Fin m → Op X n) (hg : ∀ i, TermOp A n (g i)) :
      TermOp A n (fun x => f (fun i => g i x))

variable {A : Language X} {B : Language Y} {C : Language Z}
  {p q : Coding X Y}

theorem primitive {f : Op X n} (h : A n f) : TermOp A n f :=
  .app f h (fun i x => x i) (fun i => .var i)

theorem substitute {m : Nat} {f : Op X m} (hf : TermOp A m f)
    (g : Fin m → Op X n) (hg : ∀ i, TermOp A n (g i)) :
    TermOp A n (fun x => f (fun i => g i x)) := by
  induction hf with
  | var i => exact hg i
  | app f h k _ ih => exact .app f h (fun i x => k i (fun j => g j x)) ih

def Writes (A : Language X) (B : Language Y) (p : Coding X Y) : Prop :=
  ∀ n f, A n f → TermOp B n (push p f)

theorem lift_terms (h : Writes A B p) {f : Op X n} (hf : TermOp A n f) :
    TermOp B n (push p f) := by
  induction hf with
  | var i =>
    have e : push p (fun x : Fin n → X => x i) = (fun x => x i) := by
      funext x
      exact p.redo (x i)
    rw [e]
    exact .var i
  | app f a g _ ih =>
    have step := substitute (h _ f a) (fun i => push p (g i)) ih
    simpa only [push, p.undo] using step

def Bridge (A : Language X) (B : Language Y) (p : Coding X Y) : Prop :=
  Writes A B p ∧ Writes B A p.rev

theorem bridge_iff (p : Coding X Y) :
    Bridge A B p ↔ ∀ n f, TermOp A n f ↔ TermOp B n (push p f) := by
  constructor
  · intro h n f
    refine ⟨lift_terms h.1, ?_⟩
    intro h'
    simpa only [push_back] using lift_terms h.2 h'
  · intro h
    refine ⟨fun n f hf => (h n f).mp (primitive hf), ?_⟩
    intro n f hf
    apply (h n (push p.rev f)).mpr
    rw [push_forward]
    exact primitive hf

theorem Bridge.reverse (h : Bridge A B p) : Bridge B A p.rev := ⟨h.2, h.1⟩

theorem Bridge.trans {r : Coding Y Z} (h : Bridge A B p) (k : Bridge B C r) :
    Bridge A C (p.seq r) := by
  apply (bridge_iff _).mpr
  intro n f
  exact ((bridge_iff p).mp h n f).trans ((bridge_iff r).mp k n (push p f))

/-- Semantic equality of the induced translator on each source primitive. -/
def Same (A : Language X) (p q : Coding X Y) : Prop :=
  ∀ n f, A n f → push p f = push q f

theorem same_nested (h : Same A p q) {f : Op X n} (hf : TermOp A n f) :
    push p f = push q f := by
  induction hf with
  | var i =>
    funext x
    exact (p.redo _).trans (q.redo _).symm
  | app f a g _ ih =>
    funext x
    have step := congrArg (fun (k : Op Y _) => k (fun i => push p (g i) x)) (h _ _ a)
    have e : (fun i => push p (g i) x) = (fun i => push q (g i) x) :=
      funext (fun i => congrFun (ih i) x)
    conv at step => rhs; rw [e]
    simpa only [push, p.undo, q.undo] using step

theorem same_reverse (hp : Bridge A B p) (h : Same A p q) :
    Same B p.rev q.rev := by
  intro n f hf
  have e := same_nested h (hp.2 n f hf)
  rw [push_forward] at e
  apply push_inj q
  rw [push_forward]
  exact e.symm

/-- A normalizer can change the names of derived operations.
An automorphism must preserve every supplied operation individually. -/
def Auto (A : Language X) (g : Coding X X) : Prop :=
  ∀ n f, A n f → push g f = f

theorem same_iff_auto (A : Language X) (p q : Coding X Y) :
    Same A p q ↔ Auto A (p.seq q.rev) := by
  constructor
  · intro h n f hf
    rw [push_seq, h n f hf, push_back]
  · intro h n f hf
    apply push_inj q.rev
    rw [push_back]
    exact h n f hf

theorem auto_iff_commutes (A : Language X) (g : Coding X X) :
    Auto A g ↔ ∀ n f, A n f → ∀ x, g.to (f x) = f (fun i => g.to (x i)) := by
  constructor
  · intro h n f hf x
    simpa only [push, g.undo] using congrFun (h n f hf) (fun i => g.to (x i))
  · intro h n f hf
    funext x
    simp only [push, h n f hf, g.redo]

/-- Precompose the reference coding with a relabelling of the source. -/
theorem same_pre (A : Language X) (p : Coding X Y) (g : Coding X X) :
    Same A p (g.seq p) ↔ Auto A g := by
  constructor
  · intro h n f hf
    exact push_inj p (h n f hf).symm
  · intro h n f hf
    rw [push_seq, h n f hf]

theorem bridge_pre (hp : Bridge A B p) (g : Coding X X) :
    Bridge A B (g.seq p) ↔ Bridge A A g := by
  refine ⟨?_, fun h => h.trans hp⟩
  intro k
  apply (bridge_iff _).mpr
  intro n f
  exact ((bridge_iff _).mp k n f).trans ((bridge_iff _).mp hp n (push g f)).symm

end UrHASA
