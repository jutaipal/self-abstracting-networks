/-!
# Generalized Cycle-Witness Self-Correction, Computational-Graph Obstructions,
  Z2 Odd-Cycle Holonomy, and Red Plenty Joint Synergy/Interference

Standalone Lean 4.16.0 formalization (no Mathlib, no custom axioms, 0 sorry).
Extends `FiniteHASA.lean` (commit 79d9bd4d) from scalar state-potential feasibility to:
  1. Reversible Abstraction Refinement & Witness-Junction Splitting (Thms 1A & 1B)
  2. Certified Safe Forgetting / Reversible Merge Preservation (Thm 2)
  3. Computational-Graph Quotient Fiber Obstruction for Arbitrary Suffixes (Thms 3A & 3B)
  4. Z2 Odd-Cycle Holonomy Obstruction forcing Representation Invention (G11 link, Thm 4)
  5. Disconnected-Component Extrapolation Ambiguity & Single-Bridge Collapse (Thms 5A & 5B)
  6. Red Plenty Joint Quadratic Pricing: Destructive Interference AND Dark-Valley Synergy (Thms 6A–6C)
-/

namespace CycleWitnessGeneralization

-- ===========================================================================
-- PILLAR 1: Witness Traces, Junction Splitting & Unmerged Impossibility
-- ===========================================================================

/-- Signed difference demands over a concrete state space `S`. -/
abbrev Demands (S : Type) := S → S → Int → Prop

/-- A decoder `u : V -> Int` over code labels `V` is `eps`-accurate for abstraction `z : S -> V`
    iff every audited demand `(i, j, d)` is reproduced within `eps`. -/
def Accurate {S V : Type} (D : Demands S) (z : S → V) (u : V → Int) (eps : Int) : Prop :=
  ∀ i j d, D i j d → d - eps ≤ u (z j) - u (z i) ∧ u (z j) - u (z i) ≤ d + eps

/-- Concrete witness trace: a list of audited concrete transitions `(i, j, d)` in `D`. -/
inductive ValidTrace {S : Type} (D : Demands S) : List (S × S × Int) → Prop where
  | nil : ValidTrace D []
  | cons {i j : S} {d : Int} {rest : List (S × S × Int)} :
      D i j d → ValidTrace D rest → ValidTrace D ((i, j, d) :: rest)

/-- Total lower-bound slack sum `sum (d - eps)` along a concrete trace. -/
def traceWeight (eps : Int) : List (S × S × Int) → Int
  | [] => 0
  | (_, _, d) :: rest => (d - eps) + traceWeight eps rest

/-- Every consecutive pair of edges in the trace shares the same code label under `z`. -/
def GluedChain {S V : Type} (z : S → V) : List (S × S × Int) → Prop
  | [] => True
  | [_] => True
  | (_, j1, _) :: (i2, j2, d2) :: rest =>
      z j1 = z i2 ∧ GluedChain z ((i2, j2, d2) :: rest)

/-- A concrete trace is a glued closed cycle under `z` starting at `start` and ending at `last`. -/
def GluedCycle {S V : Type} (z : S → V) (tr : List (S × S × Int)) : Prop :=
  match tr with
  | [] => False
  | (i0, j0, d0) :: rest =>
      GluedChain z ((i0, j0, d0) :: rest) ∧
      z (match rest.getLast? with | none => j0 | some (_, jl, _) => jl) = z i0

/-- Helper: telescoping inequality along any glued chain for an `eps`-accurate decoder. -/
theorem glued_chain_telescope {S V : Type} {D : Demands S} {z : S → V} {u : V → Int} {eps : Int}
    (hacc : Accurate D z u eps) :
    ∀ (i0 j0 : S) (d0 : Int) (rest : List (S × S × Int)),
      ValidTrace D ((i0, j0, d0) :: rest) →
      GluedChain z ((i0, j0, d0) :: rest) →
      u (z i0) + traceWeight eps ((i0, j0, d0) :: rest) ≤
        u (z (match rest.getLast? with | none => j0 | some (_, jl, _) => jl))
  | i0, j0, d0, [], hval, _ => by
      cases hval with
      | cons hd _ =>
        have h := (hacc i0 j0 d0 hd).1
        simp [traceWeight]
        omega
  | i0, j0, d0, (i1, j1, d1) :: rest, hval, hglue => by
      cases hval with
      | cons hd hrest =>
        rcases hglue with ⟨hlink, hchain⟩
        have h1 := (hacc i0 j0 d0 hd).1
        have ih := glued_chain_telescope hacc i1 j1 d1 rest hrest hchain
        have hlast :
            (((i1, j1, d1) :: rest).getLast?) =
              match rest.getLast? with | none => some (i1, j1, d1) | some x => some x := by
          cases rest <;> rfl
        rw [hlast]
        cases hrest_last : rest.getLast? with
        | none =>
          simp [traceWeight] at ih ⊢
          rw [hrest_last] at ih
          simp at ih
          rw [hlink] at h1
          omega
        | some p =>
          rcases p with ⟨il, jl, dl⟩
          simp [traceWeight] at ih ⊢
          rw [hrest_last] at ih
          simp at ih
          rw [hlink] at h1
          omega

/-- Theorem 1A (Cycle-Witness Forces Junction Split):
    If a concrete trace `tr` is a positive-weight glued cycle under `z'`, then NO decoder `u`
    can be `eps`-accurate under `z'`. Contrapositively, ANY refinement `z'` that achieves
    `eps`-accuracy MUST break at least one glued label identification (`z' j_k = z' i_{k+1}`
    or closing identification) along the witness cycle `tr`! -/
theorem witness_persists_without_junction_split {S V' : Type}
    {D : Demands S} {z' : S → V'} {eps : Int} {tr : List (S × S × Int)}
    (hval : ValidTrace D tr)
    (hcyc : GluedCycle z' tr)
    (hpos : traceWeight eps tr > 0) :
    ¬ ∃ u : V' → Int, Accurate D z' u eps := by
  rintro ⟨u, hacc⟩
  cases tr with
  | nil => exact hcyc
  | cons head rest =>
    rcases head with ⟨i0, j0, d0⟩
    rcases hcyc with ⟨hchain, hclose⟩
    have htel := glued_chain_telescope hacc i0 j0 d0 rest hval hchain
    rw [hclose] at htel
    omega

/-- Concrete (unmerged) chain: every consecutive edge already shares the exact underlying state. -/
def ConcreteChain {S : Type} : List (S × S × Int) → Prop
  | [] => True
  | [_] => True
  | (_, j1, _) :: (i2, j2, d2) :: rest =>
      j1 = i2 ∧ ConcreteChain ((i2, j2, d2) :: rest)

def ConcreteCycle {S : Type} (tr : List (S × S × Int)) : Prop :=
  match tr with
  | [] => False
  | (i0, j0, d0) :: rest =>
      ConcreteChain ((i0, j0, d0) :: rest) ∧
      (match rest.getLast? with | none => j0 | some (_, jl, _) => jl) = i0

theorem concrete_chain_implies_glued {S V : Type} (z : S → V) :
    ∀ tr : List (S × S × Int), ConcreteChain tr → GluedChain z tr
  | [], _ => trivial
  | [_], _ => trivial
  | (_, _, _) :: (i2, j2, d2) :: rest, ⟨heq, hrest⟩ =>
      ⟨congrArg z heq, concrete_chain_implies_glued z ((i2, j2, d2) :: rest) hrest⟩

/-- Theorem 1B (Unmerged Positive Cycle Blocks EVERY Abstraction Refinement):
    If the unmerged concrete demand graph ALREADY has a positive cycle, then NO abstraction
    `z' : S -> V'` whatsoever (not even the finest identity encoding!) can admit an `eps`-accurate
    scalar potential decoder. Splitting states CANNOT fix it: the learner must acquire
    discriminating data (to narrow worlds) or invent a richer representation! -/
theorem unmerged_cycle_blocks_every_refinement {S : Type}
    {D : Demands S} {eps : Int} {tr : List (S × S × Int)}
    (hval : ValidTrace D tr)
    (hccyc : ConcreteCycle tr)
    (hpos : traceWeight eps tr > 0) :
    ∀ (V' : Type) (z' : S → V'), ¬ ∃ u : V' → Int, Accurate D z' u eps := by
  intro V' z'
  apply witness_persists_without_junction_split hval _ hpos
  cases tr with
  | nil => exact hccyc
  | cons head rest =>
    rcases head with ⟨i0, j0, d0⟩
    rcases hccyc with ⟨hc, hcl⟩
    exact ⟨concrete_chain_implies_glued z' _ hc, congrArg z' hcl⟩

-- ===========================================================================
-- PILLAR 2: Certified Safe Forgetting / Reversible Merge Preservation
-- ===========================================================================

/-- Merging two labels `a, b` onto `a` via `mergeMap a b`. -/
def mergeMap {V : Type} [DecidableEq V] (a b : V) (v : V) : V :=
  if v = b then a else v

/-- Theorem 2 (Sharp Safe Forgetting Criterion):
    If an `eps`-accurate decoder `u` assigns labels `a` and `b` scores within `delta >= 0`
    (`|u b - u a| <= delta`), then merging `b` into `a` preserves accuracy within `eps + delta`
    (sharp: if both endpoints equal `b`, the shift cancels to `0`; if one equals `b`, shift <= `delta`;
    and exact `eps`-accuracy when `delta = 0`, i.e. `u a = u b`)! -/
theorem safe_merge_preserves_accuracy {S V : Type} [DecidableEq V]
    {D : Demands S} {z : S → V} {u : V → Int} {eps delta : Int}
    (a b : V)
    (hacc : Accurate D z u eps)
    (hclose : u a - u b ≤ delta ∧ u b - u a ≤ delta) :
    Accurate D (fun s => mergeMap a b (z s)) u (eps + delta) := by
  intro i j d hd
  have h := hacc i j d hd
  dsimp only
  unfold mergeMap
  by_cases hi : z i = b <;> by_cases hj : z j = b
  · simp only [hi, hj, ↓reduceIte]
    rw [hi, hj] at h
    omega
  · simp only [hi, hj, ↓reduceIte]
    rw [hi] at h
    omega
  · simp only [hi, hj, ↓reduceIte]
    rw [hj] at h
    omega
  · simp only [hi, hj, ↓reduceIte]
    omega

-- ===========================================================================
-- PILLAR 3: Computational-Graph Quotient Fiber Obstruction (Beyond Potentials!)
-- ===========================================================================

/-- Theorem 3A (Computational-Graph Quotient Fiber Obstruction):
    Consider ANY computational graph `G = h ∘ phi` where an intermediate abstraction
    `phi : X -> Q` feeds an arbitrary downstream suffix `h : Q -> Int` (linear, deep,
    recursive, or non-convex). If two concrete inputs `x1, x2` collide in the abstract
    fiber (`phi x1 = phi x2`) while their target outputs differ by strictly more than `2 * eps`,
    then NO downstream suffix `h : Q -> Int` whatsoever can achieve error `<= eps` on both! -/
theorem comp_graph_fiber_obstruction {X Q : Type}
    (phi : X → Q) (y : X → Int) (x1 x2 : X) (eps : Int)
    (hcollide : phi x1 = phi x2)
    (hgap : y x2 - y x1 > 2 * eps) :
    ¬ ∃ h : Q → Int,
      (y x1 - eps ≤ h (phi x1) ∧ h (phi x1) ≤ y x1 + eps) ∧
      (y x2 - eps ≤ h (phi x2) ∧ h (phi x2) ≤ y x2 + eps) := by
  rintro ⟨h, ⟨h1l, h1u⟩, ⟨h2l, h2u⟩⟩
  rw [hcollide] at h1l h1u
  omega

/-- Theorem 3B (Fiber Witness Forces Abstraction Splitting):
    Contrapositively, ANY refined computational-graph abstraction `phi' : X -> Q'` that
    admits an `eps`-accurate downstream suffix MUST separate the witness pair (`phi' x1 ≠ phi' x2`)! -/
theorem fiber_witness_forces_split {X Q' : Type}
    (phi' : X → Q') (y : X → Int) (x1 x2 : X) (eps : Int)
    (hgap : y x2 - y x1 > 2 * eps)
    (hfeas : ∃ h : Q' → Int,
      (y x1 - eps ≤ h (phi' x1) ∧ h (phi' x1) ≤ y x1 + eps) ∧
      (y x2 - eps ≤ h (phi' x2) ∧ h (phi' x2) ≤ y x2 + eps)) :
    phi' x1 ≠ phi' x2 := by
  intro heq
  exact comp_graph_fiber_obstruction phi' y x1 x2 eps heq hgap hfeas

-- ===========================================================================
-- PILLAR 4: Z2 Odd-Cycle Holonomy Obstruction (Exact Link to Granularity G11!)
-- ===========================================================================

/-- A walk of length `n` in an undirected graph `Adj` from `u` to `v`. -/
inductive GraphWalk {V : Type} (Adj : V → V → Prop) : V → V → Nat → Prop where
  | nil (u : V) : GraphWalk Adj u u 0
  | step {u v w : V} {n : Nat} : GraphWalk Adj u v n → Adj v w → GraphWalk Adj u w (n + 1)

/-- Helper: along any walk of length `n`, a valid Z2 parity potential `p : V -> Bool`
    (flipping on every edge) flips `n` times (parity determined by `n % 2`). -/
theorem z2_walk_parity {V : Type} {Adj : V → V → Prop} {p : V → Bool}
    (hflip : ∀ u v, Adj u v → p v = !(p u)) :
    ∀ {u v : V} {n : Nat}, GraphWalk Adj u v n →
      (n % 2 = 0 → p v = p u) ∧ (n % 2 = 1 → p v = !(p u)) := by
  intro u v n hw
  induction hw with
  | nil =>
    exact ⟨fun _ => rfl, fun h => by omega⟩
  | @step b c k _ hadj ih =>
    have hc := hflip b c hadj
    constructor
    · intro heven
      have hodd : k % 2 = 1 := by omega
      rw [hc, ih.2 hodd, Bool.not_not]
    · intro hodd
      have heven : k % 2 = 0 := by omega
      rw [hc, ih.1 heven]

/-- Theorem 4 (Z2 Odd-Cycle Holonomy Obstruction — Exact Formalization of G11 Wall!):
    If a graph contains ANY closed walk of odd length (`n % 2 = 1`, e.g., a triangle `n = 3`),
    then NO scalar 1-channel Boolean state potential `p : V -> Bool` can satisfy the parity
    transition `p(v) = !p(u)` on all edges. Thus NO scalar refinement can solve non-bipartite
    shortest-path parity (G11): representation invention (lifting to a 2-channel `(even, odd)`
    coupled wave) is mathematically forced! -/
theorem z2_odd_cycle_no_scalar_potential {V : Type} {Adj : V → V → Prop}
    {u : V} {n : Nat}
    (hwalk : GraphWalk Adj u u n)
    (hodd : n % 2 = 1) :
    ¬ ∃ p : V → Bool, ∀ x y, Adj x y → p y = !(p x) := by
  rintro ⟨p, hflip⟩
  have h := (z2_walk_parity hflip hwalk).2 hodd
  cases hpu : p u <;> rw [hpu] at h <;> contradiction

-- ===========================================================================
-- PILLAR 5: Disconnected Evidence Ambiguity & Single-Bridge Collapse
-- ===========================================================================

/-- Theorem 5A (Disconnected Component Extrapolation Ambiguity):
    If concrete states partition into two components (`comp : S -> Bool`) with NO observed
    cross-component edge, then for ANY feasible potential `u` and ANY shift `M`, shifting
    component `true` by `M` preserves exact accuracy on ALL observed edges while changing
    cross-component predictions by `M`! -/
theorem disconnected_component_arbitrary_shift {S : Type}
    (D : Demands S) (comp : S → Bool) (u : S → Int) (eps M : Int)
    (hno_bridge : ∀ i j d, D i j d → comp i = comp j)
    (hacc : Accurate D id u eps) :
    let u' : S → Int := fun s => if comp s then u s + M else u s
    Accurate D id u' eps ∧
    (∀ a b, comp a = false → comp b = true → (u' b - u' a) - (u b - u a) = M) := by
  refine ⟨?_, ?_⟩
  · intro i j d hd
    have h := hacc i j d hd
    have hc := hno_bridge i j d hd
    simp only [id] at h ⊢
    cases hci : comp i <;> rw [hci] at hc <;> simp [hci, ← hc] <;> omega
  · intro a b ha hb
    simp [ha, hb]
    omega

/-- Theorem 5B (Single Active Bridge Collapses Extrapolation Interval):
    Acquiring ONE bridging interval observation `L <= u(b) - u(a) <= U` between components
    immediately bounds the disagreement between ANY two consistent decoders `u1, u2` on `(a, b)`
    by `U - L`! -/
theorem single_bridge_bounds_disagreement {S : Type}
    (u1 u2 : S → Int) (a b : S) (L U : Int)
    (h1 : L ≤ u1 b - u1 a ∧ u1 b - u1 a ≤ U)
    (h2 : L ≤ u2 b - u2 a ∧ u2 b - u2 a ≤ U) :
    (u1 b - u1 a) - (u2 b - u2 a) ≤ U - L ∧ (u2 b - u2 a) - (u1 b - u1 a) ≤ U - L := by
  omega

-- ===========================================================================
-- PILLAR 6: Red Plenty Joint Quadratic Pricing (Interference AND Synergy!)
-- ===========================================================================

/-- Theorem 6A (Exact 2-Rule Joint Quadratic Decomposition with Cross-Hessian `2 * d1 * d2`):
    Generalizes additive pricing on any single observation residual `r` with two simultaneous
    edit effects `d1, d2`. -/
theorem red_plenty_joint_quadratic (r d1 d2 : Int) :
    (r + d1 + d2) * (r + d1 + d2) - r * r =
      ((r + d1) * (r + d1) - r * r) + ((r + d2) * (r + d2) - r * r) + 2 * d1 * d2 := by
  have hc1 : d1 * r = r * d1 := Int.mul_comm d1 r
  have hc2 : d2 * r = r * d2 := Int.mul_comm d2 r
  have hc3 : d2 * d1 = d1 * d2 := Int.mul_comm d2 d1
  have h1 : (r + d1 + d2) * (r + d1 + d2) =
      r * r + d1 * d1 + d2 * d2 + (r * d1 + r * d1) + (r * d2 + r * d2) + (d1 * d2 + d1 * d2) := by
    simp only [Int.add_mul, Int.mul_add, hc1, hc2, hc3]
    omega
  have h2 : (r + d1) * (r + d1) = r * r + (r * d1 + r * d1) + d1 * d1 := by
    simp only [Int.add_mul, Int.mul_add, hc1]
    omega
  have h3 : (r + d2) * (r + d2) = r * r + (r * d2 + r * d2) + d2 * d2 := by
    simp only [Int.add_mul, Int.mul_add, hc2]
    omega
  have h2d : 2 * d1 * d2 = d1 * d2 + d1 * d2 := by
    rw [Int.mul_assoc]
    omega
  omega

/-- Theorem 6B (Destructive Interference: Individually Good Edits Jointly Harm):
    With `r = -2`, `d1 = 3`, `d2 = 3`, each edit individually cuts squared error `4 -> 1`,
    yet applying both together blows up squared error `4 -> 16` via cross-term `+18`! -/
theorem red_plenty_destructive_interference :
    let r : Int := -2
    let d1 : Int := 3
    let d2 : Int := 3
    (r + d1) * (r + d1) < r * r ∧
    (r + d2) * (r + d2) < r * r ∧
    r * r < (r + d1 + d2) * (r + d1 + d2) := by
  decide

/-- Theorem 6C (Constructive Synergy / Dark-Valley Bridge: Individually Harmful Edits Jointly Solve!):
    With `r = 2`, `d1 = -5`, `d2 = 3`, EACH edit individually INCREASES squared error
    (`4 -> 9` and `4 -> 25`), so independent greedy pricing rejects both; yet JOINT quadratic
    pricing (`2 * d1 * d2 = -30`) reduces squared error to EXACT ZERO (`4 -> 0`)! -/
theorem red_plenty_constructive_synergy :
    let r : Int := 2
    let d1 : Int := -5
    let d2 : Int := 3
    r * r < (r + d1) * (r + d1) ∧
    r * r < (r + d2) * (r + d2) ∧
    (r + d1 + d2) * (r + d1 + d2) = 0 ∧
    (r + d1 + d2) * (r + d1 + d2) < r * r := by
  decide

end CycleWitnessGeneralization
