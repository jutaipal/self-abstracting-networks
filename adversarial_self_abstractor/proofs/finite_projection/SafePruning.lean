/-
Which terminal answers can be pruned without harming ANY subproblem,
question vocabulary or worst-case budget? Nonnegative integer costs.
The acceptance relation and execution cost of each answer are fixed.
No installation fees, shared resources or cross-answer side effects.
-/
namespace SafePruning
variable {X A Q : Type}

inductive Plan (Q A : Type) where
  | emit (a : A)
  | ask (q : Q) (yes no : Plan Q A)

open Plan

def result (read : X → Q → Bool) (x : X) : Plan Q A → A
  | emit a => a
  | ask q y n => if read x q then result read x y else result read x n

def trace (read : X → Q → Bool) (x : X) : Plan Q A → List Q
  | emit _ => []
  | ask q y n => q :: (if read x q then trace read x y else trace read x n)

def uses (keep : A → Prop) : Plan Q A → Prop
  | emit a => keep a
  | ask _ y n => uses keep y ∧ uses keep n

def covers (ok : X → A → Prop) (price : A → Nat) (b a : A) :=
  price b ≤ price a ∧ ∀ x, ok x a → ok x b

def dominates (ok : X → A → Prop) (price : A → Nat) (keep : A → Prop) :=
  ∀ a, ∃ b, keep b ∧ covers ok price b a

/-- Compile by relabeling leaves. No new observations, even for adaptive plans. -/
theorem relabel (ok : X → A → Prop) (price : A → Nat) (keep : A → Prop)
    (h : dominates ok price keep) (t : Plan Q A) :
    ∃ u : Plan Q A, uses keep u ∧ ∀ (read : X → Q → Bool) x,
      trace read x u = trace read x t ∧
      covers ok price (result read x u) (result read x t) := by
  induction t with
  | emit a =>
    obtain ⟨b, hb, hc⟩ := h a
    exact ⟨emit b, hb, fun _ _ => ⟨rfl, hc⟩⟩
  | ask q y n hy hn =>
    obtain ⟨l, hl, hyl⟩ := hy
    obtain ⟨r, hr, hnr⟩ := hn
    refine ⟨ask q l r, ⟨hl,hr⟩, ?_⟩
    intro read x
    cases hq : read x q
    · simp only [trace, result, hq, Bool.false_eq_true, ↓reduceIte]
      exact ⟨congrArg (List.cons q) (hnr read x).1, (hnr read x).2⟩
    · simp only [trace, result, hq, ↓reduceIte]
      exact ⟨congrArg (List.cons q) (hyl read x).1, (hyl read x).2⟩

/-- Pricing a complete trace allows different query costs, caching and
    repeated tests. The empty trace is free when deriving necessity. -/
def feasible (ok : X → A → Prop) (price : A → Nat) (scope : X → Prop)
    (read : X → Q → Bool) (bill : List Q → Nat) (limit : Nat) (t : Plan Q A) :=
  ∀ x, scope x → ok x (result read x t) ∧
    bill (trace read x t) + price (result read x t) ≤ limit

def robust (ok : X → A → Prop) (price : A → Nat) (keep : A → Prop) :=
  ∀ (Q : Type) (scope : X → Prop) (read : X → Q → Bool)
    (bill : List Q → Nat) (limit : Nat) (t : Plan Q A),
    feasible ok price scope read bill limit t →
    ∃ u : Plan Q A, uses keep u ∧ feasible ok price scope read bill limit u

/-- Exact universal criterion. Remove programs that never pass before
    applying necessity. It is enough to consider the full footprint
    of each program as a subproblem with no queries. -/
theorem robust_iff (ok : X → A → Prop) (price : A → Nat) (keep : A → Prop)
    (live : ∀ a, ∃ x, ok x a) :
    robust ok price keep ↔ dominates ok price keep := by
  constructor
  · intro h a
    have h0 : feasible ok price (fun x => ok x a) (fun _ q => Empty.elim q)
        (fun _ => 0) (price a) (emit a : Plan Empty A) := by
      intro x hx
      exact ⟨hx, Nat.le_of_eq (Nat.zero_add _)⟩
    obtain ⟨u, hu, hv⟩ := h _ _ _ _ _ _ h0
    cases u with
    | ask q _ _ => exact Empty.elim q
    | emit b =>
      obtain ⟨x, hx⟩ := live a
      have hcost : 0 + price b ≤ price a := (hv x hx).2
      rw [Nat.zero_add] at hcost
      exact ⟨b, hu, hcost, fun z hz => (hv z hz).1⟩
  · intro h T scope read bill limit t ht
    obtain ⟨u, hk, hu⟩ := relabel ok price keep h t
    refine ⟨u, hk, ?_⟩
    intro x hx
    have ⟨he, hc, hs⟩ := hu read x
    have ⟨ha, hb⟩ := ht x hx
    refine ⟨hs x ha, ?_⟩
    rw [he]
    exact Nat.le_trans (Nat.add_le_add_left hc _) hb

/-- Any retained library that preserves all budgets must keep an
    equivalent representative for each undominated live answer. -/
theorem keep_frontier (ok : X → A → Prop) (price : A → Nat) (keep : A → Prop)
    (live : ∀ a, ∃ x, ok x a) (safe : robust ok price keep)
    (a : A) (maximal : ∀ b, covers ok price b a → covers ok price a b) :
    ∃ b, keep b ∧ covers ok price b a ∧ covers ok price a b := by
  obtain ⟨b,hb,hc⟩ := (robust_iff ok price keep live).mp safe a
  exact ⟨b,hb,hc,maximal b hc⟩

#print axioms relabel
#print axioms robust_iff
#print axioms keep_frontier
end SafePruning
