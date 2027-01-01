import adversarial_self_abstractor.proofs.CompositionDuality

/- When does a reversible codec also transport a language?
   One sort, any family of named binary primitives, arbitrary finite terms.
   The two signatures must have already been aligned. -/
namespace SAN.CompositionDuality
set_option autoImplicit false

abbrev Ops (S A : Type) := S → A → A → A
inductive Term (S : Type) where
  | var (i : Nat)
  | app (s : S) (l r : Term S)

variable {S P X : Type}

def eval (op : Ops S X) (env : Nat → X) : Term S → X
  | .var i => env i
  | .app s l r => op s (eval op env l) (eval op env r)

def Preserves (op : Ops S P) (out : Ops S X) (C : P → X) : Prop :=
  ∀ s p q, C (op s p q) = out s (C p) (C q)

/-- Local tests are necessary and sufficient for every depth.
    The reverse direction needs just one binary node and two variables. -/
theorem primitive_test_iff (op : Ops S P) (out : Ops S X) (C : P → X) :
    Preserves op out C ↔
      ∀ env t, C (eval op env t) = eval out (fun i => C (env i)) t := by
  constructor
  · intro h env t
    induction t with
    | var => rfl
    | app s l r hl hr => simp only [eval, h s, hl, hr]
  · intro h s p q
    exact h (fun i => if i = 0 then p else q) (.app s (.var 0) (.var 1))

/-- Any bijection transports the operations, but a fixed target interpreter
    may disagree with the transported one. -/
def transport (op : Ops S P) (C : P → X) (D : X → P) : Ops S X :=
  fun s x y => C (op s (D x) (D y))

/-- A many-to-one composer still supports one algebra on the objects exactly
    when its collisions are interchangeable in every primitive argument. -/
theorem quotient_iff {C : P → X} {D : X → P} (h : SectionOf C D)
    (op : Ops S P) :
    (∃ out, Preserves op out C) ↔
    ∀ s p q u v, C p = C u → C q = C v → C (op s p q) = C (op s u v) := by
  constructor
  · rintro ⟨out, k⟩ s p q u v hp hq
    rw [k s p q, k s u v, hp, hq]
  · intro ok
    exact ⟨transport op C D, fun s p q =>
      ok s p q _ _ (h (C p)).symm (h (C q)).symm⟩

theorem transport_iff {C : P → X} {D : X → P} (h : Dual C D id)
    (op : Ops S P) (out : Ops S X) :
    Preserves op out C ↔ ∀ s x y, out s x y = transport op C D s x y := by
  have back : ∀ p, D (C p) = p := h.2
  constructor
  · intro k s x y
    unfold transport
    rw [k, h.1 x, h.1 y]
  · intro k s p q
    rw [k]
    unfold transport
    rw [back, back]

theorem reverse_preserves {C : P → X} {D : X → P} (h : Dual C D id)
    {op : Ops S P} {out : Ops S X} (k : Preserves op out C) :
    Preserves out op D := by
  intro s x y
  rw [(transport_iff h op out).mp k]
  exact h.2 _

def Law (op : Ops S X) (l r : Term S) : Prop :=
  ∀ env, eval op env l = eval op env r

/-- Injective interpretations reflect equations. -/
theorem reflect_law {C : P → X} {op : Ops S P} {out : Ops S X}
    (inj : ∀ p q, C p = C q → p = q)
    (k : Preserves op out C) (l r : Term S) (law : Law out l r) :
    Law op l r := by
  intro env
  apply inj
  rw [(primitive_test_iff ..).mp k, (primitive_test_iff ..).mp k]
  exact law _

/-- A strict dual preserving primitives preserves and reflects every equation.
    Equal equational theories alone do not identify a particular converter. -/
theorem law_iff {C : P → X} {D : X → P} (h : Dual C D id)
    {op : Ops S P} {out : Ops S X} (k : Preserves op out C) (l r : Term S) :
    Law op l r ↔ Law out l r := by
  have rev : Dual D C id := ⟨h.2,h.1⟩
  exact ⟨reflect_law ((strict_iff_injective rev.1).mp rev) (reverse_preserves h k) l r,
         reflect_law ((strict_iff_injective h.1).mp h) k l r⟩

/-- Positive and negative equational commitments. A negative entry requires
    failure of a universal law, not that the two terms always differ. -/
abbrev Theory (S : Type) := Term S → Term S → Bool → Prop

def Models (op : Ops S X) (T : Theory S) : Prop :=
  ∀ l r b, T l r b → (Law op l r ↔ b = true)

/-- A structure-preserving dual supplies a common model for the two theories. -/
theorem common_model {C : P → X} {D : X → P} (h : Dual C D id)
    {op : Ops S P} {out : Ops S X} (k : Preserves op out C)
    {A B : Theory S} (a : Models op A) (b : Models out B) :
    Models out A ∧ Models out B := by
  exact ⟨fun l r v hv => (law_iff h k l r).symm.trans (a l r v hv), b⟩

/-- A separating equation blocks *every* operation-preserving recoding,
    including recodings that do not appear in a particular search list. -/
theorem separating_law {op : Ops S P} {out : Ops S X} {l r : Term S}
    (a : Law op l r) (b : ¬ Law out l r) :
    ¬ ∃ C D, Dual C D id ∧ Preserves op out C := by
  rintro ⟨C,D,h,k⟩
  exact b ((law_iff h k l r).mp a)

/-- Requiring and refuting the same equation forbids one untagged model,
    regardless of its carrier. -/
theorem no_joint_model {A B : Theory S} {l r : Term S}
    (a : A l r true) (b : B l r false) (op : Ops S X) :
    ¬ (Models op A ∧ Models op B) := by
  intro m
  exact Bool.noConfusion ((m.2 l r false b).mp ((m.1 l r true a).mpr rfl))

section Examples
def joinOp : Ops Unit Bool := fun _ a b => a || b
def meetOp : Ops Unit Bool := fun _ a b => a && b
def parityOp : Ops Unit Bool := fun _ a b => xor a b

/-- Identity round trips miss a convention mismatch. Complement fixes it. -/
theorem or_and :
    (¬ Preserves joinOp meetOp id) ∧
    Dual Bool.not Bool.not id ∧ Preserves joinOp meetOp Bool.not := by
  refine ⟨fun h => Bool.noConfusion (h () true false), swapped_code.1, ?_⟩
  intro s p q
  cases p <;> cases q <;> rfl

def lhs : Term Unit := .app () (.var 0) (.var 0)
def rhs : Term Unit := .var 0

theorem or_idempotent : Law joinOp lhs rhs := by
  intro env
  change (env 0 || env 0) = env 0
  cases env 0 <;> rfl

theorem xor_not_idempotent : ¬ Law parityOp lhs rhs := by
  intro h
  exact Bool.noConfusion (h (fun _ => true))

theorem or_xor_separated :
    ¬ ∃ C D, Dual C D id ∧ Preserves joinOp parityOp C :=
  separating_law or_idempotent xor_not_idempotent

/-- A theory recording the actual equations and failures of the operation. -/
def diagram (op : Ops S X) : Theory S := fun l r b => Law op l r ↔ b = true

theorem or_xor_two_models (op : Ops Unit X) :
    Models joinOp (diagram joinOp) ∧ Models parityOp (diagram parityOp) ∧
    ¬ (Models op (diagram joinOp) ∧ Models op (diagram parityOp)) := by
  refine ⟨fun _ _ _ h => h, fun _ _ _ h => h,
    no_joint_model (l := lhs) (r := rhs) ?_ ?_ op⟩
  · exact ⟨fun _ => rfl, fun _ => or_idempotent⟩
  · exact ⟨fun h => (xor_not_idempotent h).elim, fun h => Bool.noConfusion h⟩

end Examples
end SAN.CompositionDuality
