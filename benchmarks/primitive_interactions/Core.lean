import Std

/- Costs are exact signed integers. Include all prices on the same scale.
A list represents a set through a fixed canonical ordering. The identities
below hold even on lists, so no arbitrary permutation invariance is needed. -/
namespace PrimitiveInteraction

variable {P A B S : Type}

/-- Joint savings beyond the sum of the savings of the two independent edits. -/
def bonus (c : A → B → Int) (a x : A) (b y : B) : Int :=
  c x b + c a y - c a b - c x y

/-- Exact criterion for a proposed pair. A coordinated edit may cross a
barrier even if each one-sided edit by itself costs more. -/
theorem joint_iff (c : A → B → Int) (a : A) (b : B) :
    (∀ x y, c a b ≤ c x y) ↔
    (∀ x y, bonus c a x b y ≤ (c x b - c a b) + (c a y - c a b)) := by
  unfold bonus
  constructor <;> intro h x y <;> specialize h x y <;> omega

/-- Sufficient partial-information certificate. Upper bounds on joint
savings and lower bounds on switching losses suffice. -/
theorem certified_pair (c : A → B → Int) (a : A) (b : B)
    (left : A → Int) (right : B → Int) (upper : A → B → Int)
    (hl : ∀ x, left x ≤ c x b - c a b)
    (hr : ∀ y, right y ≤ c a y - c a b)
    (hu : ∀ x y, bonus c a x b y ≤ upper x y)
    (h : ∀ x y, upper x y ≤ left x + right y) :
    ∀ x y, c a b ≤ c x y := by
  apply (joint_iff c a b).mpr
  intro x y
  have h₁ := hl x
  have h₂ := hr y
  have h₃ := hu x y
  have h₄ := h x y
  omega

/-- An interface s can include shared operations, wiring and budget allocation.
It must expose every coupling. Conditional minimization is then exact, even
when no single side would have chosen the winning interface independently. -/
theorem via_interface (c : S → A → B → Int) (l : S → A → Int) (r : S → B → Int)
    (fee : S → Int) (x : S → A) (y : S → B) (s : S)
    (split : ∀ t a b, c t a b = l t a + r t b + fee t)
    (left : ∀ t a, l t (x t) ≤ l t a)
    (right : ∀ t b, r t (y t) ≤ r t b)
    (choose : ∀ t, c s (x s) (y s) ≤ c t (x t) (y t)) :
    ∀ t a b, c s (x s) (y s) ≤ c t a b := by
  intro t a b
  have h := choose t
  rw [split t (x t) (y t)] at h
  rw [split t a b]
  have hl := left t a
  have hr := right t b
  omega

/-- Quantify what a coarse interface costs if the omitted interaction is
bounded on both sides, including at the true optimum. -/
theorem approximation (c surrogate : A → Int) (lo hi : Int) (a : A)
    (bounds : ∀ b, lo ≤ c b - surrogate b ∧ c b - surrogate b ≤ hi)
    (h : ∀ b, surrogate a ≤ surrogate b) :
    ∀ b, c a - c b ≤ hi - lo := by
  intro b
  have h₁ := (bounds a).2
  have h₂ := (bounds b).1
  have h₃ := h b
  omega

/-- Value of adding one part in a context. -/
def diff (p : P) (f : List P → Int) (xs : List P) := f (p :: xs) - f xs

/-- Mixed difference at the empty context, including the constant term. -/
def interaction (f : List P → Int) : List P → Int
  | [] => f []
  | p :: ps => interaction (diff p f) ps

/-- Sum over all sublists, including the empty and full choices. -/
def expand (w : List P → Int) : List P → Int
  | [] => w []
  | p :: ps => expand w ps + expand (fun ys => w (p :: ys)) ps

theorem reconstruct (f : List P → Int) (xs : List P) :
    expand (interaction f) xs = f xs := by
  induction xs generalizing f with
  | nil => rfl
  | cons p ps ih =>
    change expand (interaction f) ps + expand (interaction (diff p f)) ps = _
    rw [ih f, ih (diff p f)]
    unfold diff
    omega

theorem unique_coefficients (w : List P → Int) (xs : List P) :
    interaction (expand w) xs = w xs := by
  induction xs generalizing w with
  | nil => rfl
  | cons p ps ih =>
    have e : diff p (expand w) = expand (fun ys => w (p :: ys)) := by
      funext ys
      unfold diff
      rw [expand]
      omega
    rw [interaction, e]
    exact ih (fun ys => w (p :: ys))

def cut (k : Nat) (w : List P → Int) (xs : List P) : Int :=
  if xs.length ≤ k then w xs else 0

/-- A catalogue restricted to order k reproduces every score iff all
higher mixed differences vanish. A good argmin alone is a weaker claim. -/
theorem exact_order_iff (k : Nat) (f : List P → Int) :
    expand (cut k (interaction f)) = f ↔
    (∀ xs, k < xs.length → interaction f xs = 0) := by
  constructor
  · intro h xs hx
    have u := unique_coefficients (cut k (interaction f)) xs
    rw [h] at u
    simpa [cut, Nat.not_le.mpr hx] using u
  · intro h
    have e : cut k (interaction f) = interaction f := by
      funext xs
      unfold cut
      split
      · rfl
      · exact (h xs (by omega)).symm
    rw [e]
    funext xs
    exact reconstruct f xs

/-- All independent completions in the specified interval box have a
common minimizer exactly under this pointwise separation test. -/
theorem robust_iff (lo hi : A → Int) (valid : ∀ x, lo x ≤ hi x) (a : A) :
    (∀ f : A → Int, (∀ x, lo x ≤ f x ∧ f x ≤ hi x) → ∀ b, f a ≤ f b) ↔
    (∀ b, b ≠ a → hi a ≤ lo b) := by
  classical
  constructor
  · intro h b hb
    let f := fun x => if x = a then hi x else lo x
    have hf : ∀ x, lo x ≤ f x ∧ f x ≤ hi x := by
      intro x
      have hv := valid x
      unfold f
      split <;> omega
    simpa [f, hb] using h f hf b
  · intro h f hf b
    by_cases hb : b = a
    · rw [hb]
      exact Int.le_refl _
    · have hu := (hf a).2
      have hl := (hf b).1
      have he := h b hb
      omega

/-- Even after observing a chosen set of scores adaptively, a hidden bundle
can still defeat the proposed answer. Two indistinguishable transcripts have
incompatible optima. No assumption on the optimizer's implementation. -/
theorem unseen (seen : List A) (x z : A) (hidden : z ∉ seen) (ne : x ≠ z) :
    ∃ f g : A → Int, (∀ y ∈ seen, f y = g y) ∧
      (∀ y, f x ≤ f y) ∧ g z < g x ∧
      ¬ ∃ a, (∀ y, f a ≤ f y) ∧ (∀ y, g a ≤ g y) := by
  classical
  let f := fun y : A => if y = x then (1 : Int) else 2
  let g := fun y : A => if y = z then (0 : Int) else f y
  have gain : g z < g x := by simp [g,f,ne]
  refine ⟨f,g,?_,?_,gain,?_⟩
  · intro y hy
    have hn : y ≠ z := by intro he; subst y; exact hidden hy
    simp [g,hn]
  · intro y
    by_cases he : y = x <;> simp [f,he]
  · rintro ⟨a,ha,hg⟩
    by_cases he : a = x
    · subst a
      exact (Int.not_le.mpr gain) (hg z)
    · have hx := ha x
      simp [f,he] at hx

/-- Frozen evaluation depends only on the atoms actually referenced in
the expression. This statement is about deletion after fitting. -/
inductive Expr (A V : Type) where
  | atom : A → Expr A V
  | node : (V → V → V) → Expr A V → Expr A V → Expr A V

variable {V : Type}

def Expr.eval (v : A → V) : Expr A V → V
  | .atom a => v a
  | .node op l r => op (l.eval v) (r.eval v)

def Expr.refs : Expr A V → List A
  | .atom a => [a]
  | .node _ l r => l.refs ++ r.refs

theorem frozen (e : Expr A V) (v w : A → V)
    (same : ∀ a ∈ e.refs, v a = w a) : e.eval v = e.eval w := by
  induction e with
  | atom a => exact same a (by simp [Expr.refs])
  | node op l r il ir =>
    simp only [Expr.eval]
    rw [il (fun a h => same a (by simp [Expr.refs,h])),
        ir (fun a h => same a (by simp [Expr.refs,h]))]

end PrimitiveInteraction
