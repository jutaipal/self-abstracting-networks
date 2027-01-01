import Std

/-!
A universe has states, actions and observations. All types and functions are
arbitrary. Actions include interventions that the observer can actually perform.
The complete response to finite experiments is a canonical visible state.
-/
namespace Universes

structure World (S A Y : Type) where
  read : S → Y
  update : S → A → S

variable {S A Y Z : Type}
abbrev Response (A Y : Type) := List A → Y

def response (W : World S A Y) (s : S) : Response A Y
  | [] => W.read s
  | a :: rest => response W (W.update s a) rest

/-- No hidden coordinates required in the description of *behavior*.
A response tree can cost arbitrarily much to describe or evaluate. -/
def canonical (A Y : Type) : World (Response A Y) A Y where
  read u := u []
  update u a := fun w => u (a :: w)

theorem replay (u : Response A Y) (w : List A) :
    response (canonical A Y) u w = u w := by
  induction w generalizing u with
  | nil => rfl
  | cons a w ih => exact ih (fun t => u (a :: t))

def Encodes (W : World S A Y) (V : World Z A Y) (e : S → Z) : Prop :=
  (∀ s, V.read (e s) = W.read s) ∧
  (∀ s a, V.update (e s) a = e (W.update s a))

theorem canonical_encodes (W : World S A Y) :
    Encodes W (canonical A Y) (response W) :=
  ⟨fun _ => rfl, fun _ _ => rfl⟩

theorem exact (W : World S A Y) (V : World Z A Y) (e : S → Z)
    (h : Encodes W V e) (s : S) (w : List A) :
    response V (e s) w = response W s w := by
  induction w generalizing s with
  | nil => exact h.1 s
  | cons a w ih => rw [response, h.2, response, ih]

/-- Universal minimality in distinctions, with no claim of shortest program.
Every exact state encoder must distinguish different responses. Conversely
the canonical encoder separates only those differences. -/
theorem necessary_iff (W : World S A Y) (s t : S) :
    (∀ (Z : Type) (V : World Z A Y) (e : S → Z), Encodes W V e → e s ≠ e t)
    ↔ response W s ≠ response W t := by
  constructor
  · intro h
    exact h _ _ _ (canonical_encodes W)
  · intro ne Z V e h eq
    apply ne
    funext w
    rw [← exact W V e h s w, ← exact W V e h t w, eq]

/-- Same predictions even when a common policy chooses the next action using
the record so far. Any random tape for a policy can be fixed first. -/
def transcript (W : World S A Y) (s : S) (policy : List Y → A) (past : List Y) :
    Nat → List Y
  | 0 => past
  | n+1 => let now := W.read s :: past
           transcript W (W.update s (policy now)) policy now n

theorem adaptive (W : World S A Y) (V : World Z A Y) (s : S) (z : Z)
    (h : response W s = response V z) (policy : List Y → A) (past : List Y) (n : Nat) :
    transcript W s policy past n = transcript V z policy past n := by
  induction n generalizing s z past with
  | zero => rfl
  | succ n ih =>
    have same : W.read s = V.read z := congrFun h []
    have next (a : A) : response W (W.update s a) = response V (V.update z a) :=
      funext fun t => congrFun h (a :: t)
    simp only [transcript, same]
    exact ih _ _ (next _) _

/-- Construct a coupled world for every response, without presupposing a
particular physical split. Both coordinates update from the other. Their
symmetric combination determines the observation. -/
abbrev Two (A : Type) := Response A Bool × Response A Bool

def coupled (A : Type) : World (Two A) A Bool where
  read s := s.1 [] ^^ s.2 []
  update s a := (fun t => s.2 (a :: t), fun t => s.1 (a :: t))

def merged (s : Two A) : Response A Bool := fun w => s.1 w ^^ s.2 w

theorem merge_exact :
    Encodes (coupled A) (canonical A Bool) (@merged A) := by
  refine ⟨fun _ => rfl, ?_⟩
  intro s a
  funext w
  change (s.1 (a::w) ^^ s.2 (a::w)) = (s.2 (a::w) ^^ s.1 (a::w))
  cases s.1 (a::w) <;> cases s.2 (a::w) <;> decide

/-- Every deterministic binary experiment tree, including all counterfactual
action lists, is reproduced with arbitrary first component. -/
theorem arbitrary_split (u v : Response A Bool) :
    response (coupled A) (v, fun w => u w ^^ v w) = u := by
  funext w
  rw [← exact _ _ _ merge_exact, replay]
  change (v w ^^ (u w ^^ v w)) = u w
  cases v w <;> cases u w <;> decide

/- Independent interventions supply more structure than observing one tree.
Neither-only attribution is equivalent to a shared baseline at which changing
each coordinate separately changes the answer. No arithmetic on Y is assumed. -/
def onlyFirst {P Q Y : Type} (f : P → Q → Y) : Prop :=
  ∀ p q r, f p q = f p r

def onlySecond {P Q Y : Type} (f : P → Q → Y) : Prop :=
  ∀ p q r, f p r = f q r

theorem common_baseline {P Q Y : Type} (f : P → Q → Y) :
    (¬ onlyFirst f ∧ ¬ onlySecond f) ↔
    ∃ p p' q q', f p q ≠ f p' q ∧ f p q ≠ f p q' := by
  constructor
  · rintro ⟨h1,h2⟩
    apply Classical.byContradiction
    intro no
    have varies : ∃ p q r, f p q ≠ f p r := by
      apply Classical.byContradiction
      intro none
      exact h1 (fun p q r => Classical.byContradiction fun d => none ⟨p,q,r,d⟩)
    obtain ⟨base,x,y,d⟩ := varies
    have fixed (p : P) (q : Q) : f base q = f p q := by
      apply Classical.byContradiction
      intro changed
      by_cases hx : f base q = f base x
      · exact no ⟨base,p,q,y,changed,fun hy => d (hx.symm.trans hy)⟩
      · exact no ⟨base,p,q,x,changed,hx⟩
    exact h2 (fun p p' q => (fixed p q).symm.trans (fixed p' q))
  · rintro ⟨p,p',q,q',d,e⟩
    exact ⟨fun h => e (h p q q'), fun h => d (h p p' q)⟩

#print axioms common_baseline
#print axioms replay
#print axioms canonical_encodes
#print axioms exact
#print axioms necessary_iff
#print axioms adaptive
#print axioms merge_exact
#print axioms arbitrary_split

end Universes
