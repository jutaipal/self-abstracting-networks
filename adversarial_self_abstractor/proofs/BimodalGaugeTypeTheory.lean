/-
  BimodalGaugeTypeTheory.lean
  ==============================================================================
  A Finite-Resolution Bimodal Type-Theoretic Nucleus (`FR-BTT`) built inside
  Lean 4's Martin-Löf Dependent Type Theory, inspired by Cohesive HoTT
  (Schreiber–Shulman `Π ⊣ ♭ ⊣ ♯`) and Lawvere metric-enriched paths:

  Core premise:
    When solutions are NOT unique to any single axiom system, and no single
    axiom system covers the full solution space at bounded cost, the foundation
    is a **Cost-Graded Bimodal Pushout (`Crystal ⊕⊥ Fluid`) over Quantitative
    `ε_r`-Equivalence Fibers**.

  Machine-Verified Theorems (Lean 4.16.0, `-DwarningAsError=true`, 0 sorry, 0 custom axioms):
    1. `epsPath_refl`, `epsPath_symm`, `epsPath_trans_add`:
       Quantitative `ε_r`-paths form a Lawvere-enriched groupoid (additive `ε₁ + ε₂`).
    2. `epsPath_strict_trans_fails`:
       Explicit counterexample showing fixed-`ε` paths are NOT strictly transitive
       (why classical exact HoTT equality cannot be silently used for finite `ε_r`!).
    3. `gauge_shift_preserves_fiber`:
       Non-uniqueness across Crystal (`♭`) and Fluid (`♯`) is a literal GAUGE SYMMETRY:
       `(c, f) ↦ (c + δ, f - δ)` leaves the observed solution and `ε_r`-fiber invariant!
    4. `orthogonal_gauge_slice_exists_and_invariant`:
       Orthogonal deflation `⟨c, f⊥⟩ = 0` provides a canonical gauge slice inside the
       non-unique fiber (invariant under parallel Fluid shifts along `c`!).
    5. `non_unique_fiber_contains_distinct_axioms`:
       A single target `s` simultaneously inhabits `SolutionFiber` via a pure-Crystal
       realization AND a pure-Fluid realization (formal non-uniqueness across axiom sets!).
    6. `sleep_fiber_contraction_collapses_fluid`:
       Within a non-unique `ε_r`-fiber, Wake–Sleep MDL contraction maps `(c₁, f₁) ⇝ (c₂, 0)`
       while staying inside `SolutionFiber s ε` and strictly lowering description cost!
    7. `bimodal_dual_coverage_beats_either_axiom_alone`:
       When the full solution space contains both a Crystal-cheap/Fluid-expensive object
       and a Fluid-cheap/Crystal-expensive object, NEITHER single axiom system covers
       the space within budget `B`, whereas the bimodal type `Crystal ⊕⊥ Fluid` covers 100%!
-/

namespace BimodalGaugeTypeTheory

-- ==============================================================================
-- PART I: QUANTITATIVE `ε_r`-PATHS (LAWVERE-ENRICHED RELAXED UNIVALENCE)
-- ==============================================================================

/-- Exact `L∞` integer distance on a finite observation domain `Fin n`. -/
def linfDist : {n : Nat} → (Fin n → Int) → (Fin n → Int) → Nat
  | 0, _, _     => 0
  | _ + 1, u, v =>
    Nat.max (linfDist (fun i => u i.castSucc) (fun i => v i.castSucc))
            (Int.natAbs (u ⟨_, Nat.lt_succ_self _⟩ - v ⟨_, Nat.lt_succ_self _⟩))

/-- A quantitative `ε`-path `u ≈[ε] v`: witness that two realizations agree within
    tolerance `ε` on every observable point of the finite domain `Fin n`. -/
def EpsPath {n : Nat} (ε : Nat) (u v : Fin n → Int) : Prop :=
  linfDist u v ≤ ε

theorem linfDist_self {n : Nat} (u : Fin n → Int) : linfDist u u = 0 := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [linfDist, Int.sub_self, Int.natAbs_zero]
    rw [ih (fun i => u i.castSucc)]
    rfl

theorem linfDist_symm {n : Nat} (u v : Fin n → Int) : linfDist u v = linfDist v u := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [linfDist]
    rw [ih (fun i => u i.castSucc) (fun i => v i.castSucc)]
    have habs : Int.natAbs (u ⟨m, Nat.lt_succ_self m⟩ - v ⟨m, Nat.lt_succ_self m⟩) =
                Int.natAbs (v ⟨m, Nat.lt_succ_self m⟩ - u ⟨m, Nat.lt_succ_self m⟩) := by
      have hneg : u ⟨m, Nat.lt_succ_self m⟩ - v ⟨m, Nat.lt_succ_self m⟩ =
                  -(v ⟨m, Nat.lt_succ_self m⟩ - u ⟨m, Nat.lt_succ_self m⟩) := by omega
      rw [hneg, Int.natAbs_neg]
    rw [habs]

private theorem natAbs_sub_triangle (a b c : Int) :
    Int.natAbs (a - c) ≤ Int.natAbs (a - b) + Int.natAbs (b - c) := by
  have heq : a - c = (a - b) + (b - c) := by omega
  rw [heq]
  exact Int.natAbs_add_le (a - b) (b - c)

theorem linfDist_triangle {n : Nat} (u v w : Fin n → Int) :
    linfDist u w ≤ linfDist u v + linfDist v w := by
  induction n with
  | zero => simp [linfDist]
  | succ m ih =>
    simp only [linfDist]
    have h1 := ih (fun i => u i.castSucc) (fun i => v i.castSucc) (fun i => w i.castSucc)
    have h2 := natAbs_sub_triangle (u ⟨m, Nat.lt_succ_self m⟩)
                                   (v ⟨m, Nat.lt_succ_self m⟩)
                                   (w ⟨m, Nat.lt_succ_self m⟩)
    simp only [Nat.max_def]
    split <;> split <;> split <;> omega

/-- **THEOREM 1 (Quantitative `ε`-Path Groupoid Laws):**
    `EpsPath` is reflexive (`ε = 0`), symmetric (`ε = ε`), and composes additively
    (`ε₁ + ε₂`, Lawvere metric enrichment!). -/
theorem epsPath_refl {n : Nat} (u : Fin n → Int) : EpsPath 0 u u := by
  simp [EpsPath, linfDist_self]

theorem epsPath_symm {n : Nat} {ε : Nat} {u v : Fin n → Int} (h : EpsPath ε u v) :
    EpsPath ε v u := by
  unfold EpsPath at *
  rw [linfDist_symm]
  exact h

theorem epsPath_trans_add {n : Nat} {ε₁ ε₂ : Nat} {u v w : Fin n → Int}
    (h1 : EpsPath ε₁ u v) (h2 : EpsPath ε₂ v w) :
    EpsPath (ε₁ + ε₂) u w := by
  unfold EpsPath at *
  have ht := linfDist_triangle u v w
  omega

/-- **THEOREM 2 (Strict Transitivity Failure Counterexample at Fixed `ε = 1`):**
    Unlike exact HoTT equality, fixed-`ε` paths are NOT strictly transitive (`0 ≈[1] 1`
    and `1 ≈[1] 2`, yet `¬ (0 ≈[1] 2)`). Thus finite-resolution foundations MUST carry
    explicit additive error grades `ε₁ + ε₂`! -/
theorem epsPath_strict_trans_fails :
    ∃ (u v w : Fin 1 → Int),
      EpsPath 1 u v ∧ EpsPath 1 v w ∧ ¬ EpsPath 1 u w := by
  refine ⟨fun _ => 0, fun _ => 1, fun _ => 2, ?_, ?_, ?_⟩
  · simp [EpsPath, linfDist]
  · simp [EpsPath, linfDist]
  · simp [EpsPath, linfDist]

-- ==============================================================================
-- PART II: DUAL AXIOM UNIVERSES (`♭` CRYSTAL & `♯` FLUID) + GAUGE SYMMETRY
-- ==============================================================================

/-- A bimodal realization `(c, f)` combining a Crystal (`♭`) component and a Fluid (`♯`)
    component, each carrying an explicit description-length cost. -/
structure BimodalTerm (n : Nat) where
  crystalVal  : Fin n → Int
  fluidVal    : Fin n → Int
  crystalCost : Nat
  fluidCost   : Nat

def BimodalTerm.eval {n : Nat} (t : BimodalTerm n) : Fin n → Int :=
  fun i => t.crystalVal i + t.fluidVal i

def BimodalTerm.totalCost {n : Nat} (t : BimodalTerm n) : Nat :=
  t.crystalCost + t.fluidCost

/-- The **Non-Unique Solution Fiber** `SolutionFiber target ε`: the type of ALL bimodal
    realizations `(c, f)` whose combined behavior lies within `ε` of `target`. -/
def SolutionFiber {n : Nat} (target : Fin n → Int) (ε : Nat) : Type :=
  { t : BimodalTerm n // EpsPath ε t.eval target }

/-- **THEOREM 3 (Non-Uniqueness Across Two Axiom Sets Is a Literal Gauge Symmetry):**
    Shifting any signal `δ` from Fluid into Crystal (`(c, f) ↦ (c + δ, f - δ)`)
    produces the EXACT same observable function `eval` and remains inside the EXACT
    same `SolutionFiber target ε`! -/
theorem gauge_shift_preserves_fiber {n : Nat} (target δ : Fin n → Int) (ε : Nat)
    (t : BimodalTerm n) (ht : EpsPath ε t.eval target) (cCost' fCost' : Nat) :
    let t' : BimodalTerm n :=
      { crystalVal  := fun i => t.crystalVal i + δ i
      , fluidVal    := fun i => t.fluidVal i - δ i
      , crystalCost := cCost'
      , fluidCost   := fCost' }
    t'.eval = t.eval ∧ EpsPath ε t'.eval target := by
  dsimp only
  have heq : BimodalTerm.eval
      { crystalVal  := fun i => t.crystalVal i + δ i
      , fluidVal    := fun i => t.fluidVal i - δ i
      , crystalCost := cCost'
      , fluidCost   := fCost' } = t.eval := by
    funext i
    simp only [BimodalTerm.eval]
    omega
  exact ⟨heq, heq ▸ ht⟩

/-- Exact finite integer inner product on `Fin n` for canonical orthogonal gauge slicing. -/
def dotInt : {n : Nat} → (Fin n → Int) → (Fin n → Int) → Int
  | 0, _, _     => 0
  | _ + 1, u, v => dotInt (fun i => u i.castSucc) (fun i => v i.castSucc) +
                   u ⟨_, Nat.lt_succ_self _⟩ * v ⟨_, Nat.lt_succ_self _⟩

private theorem dotInt_add_right {n : Nat} (u v w : Fin n → Int) :
    dotInt u (fun i => v i + w i) = dotInt u v + dotInt u w := by
  induction n with
  | zero => simp [dotInt]
  | succ m ih =>
    simp only [dotInt]
    rw [ih (fun i => u i.castSucc) (fun i => v i.castSucc) (fun i => w i.castSucc), Int.mul_add]
    omega

private theorem dotInt_sub_right {n : Nat} (u v w : Fin n → Int) :
    dotInt u (fun i => v i - w i) = dotInt u v - dotInt u w := by
  induction n with
  | zero => simp [dotInt]
  | succ m ih =>
    simp only [dotInt]
    rw [ih (fun i => u i.castSucc) (fun i => v i.castSucc) (fun i => w i.castSucc), Int.mul_sub]
    omega

private theorem dotInt_scale_right {n : Nat} (u v : Fin n → Int) (k : Int) :
    dotInt u (fun i => k * v i) = k * dotInt u v := by
  induction n with
  | zero => simp [dotInt]
  | succ m ih =>
    simp only [dotInt]
    rw [ih (fun i => u i.castSucc) (fun i => v i.castSucc), Int.mul_add]
    have hc : u ⟨m, Nat.lt_succ_self m⟩ * (k * v ⟨m, Nat.lt_succ_self m⟩) =
              k * (u ⟨m, Nat.lt_succ_self m⟩ * v ⟨m, Nat.lt_succ_self m⟩) := by
      rw [← Int.mul_assoc, Int.mul_comm (u ⟨m, Nat.lt_succ_self m⟩) k, Int.mul_assoc]
    omega

/-- Scaled orthogonal gauge projection removing Crystal-parallel redundancy from Fluid:
    `slice(c, f) := ⟨c, c⟩ · f - ⟨c, f⟩ · c`. -/
def orthogonalGaugeSlice {n : Nat} (c f : Fin n → Int) : Fin n → Int :=
  fun i => dotInt c c * f i - dotInt c f * c i

/-- **THEOREM 4 (Canonical Orthogonal Gauge Slice — Existence & Gauge Invariance):**
    For EVERY Crystal `c`, Fluid `f`, and parallel gauge shift `λ · c`:
    1. `⟨c, orthogonalGaugeSlice c f⟩ = 0` (exact Crystal–Fluid orthogonality), AND
    2. `orthogonalGaugeSlice c (f + λ · c) = orthogonalGaugeSlice c f`
       (the slice is 100% INVARIANT under parallel Crystal–Fluid gauge shifts!). -/
theorem orthogonal_gauge_slice_exists_and_invariant {n : Nat}
    (c f : Fin n → Int) (lam : Int) :
    dotInt c (orthogonalGaugeSlice c f) = 0 ∧
    orthogonalGaugeSlice c (fun i => f i + lam * c i) = orthogonalGaugeSlice c f := by
  constructor
  · unfold orthogonalGaugeSlice
    rw [dotInt_sub_right, dotInt_scale_right, dotInt_scale_right, Int.mul_comm (dotInt c c)]
    omega
  · funext i
    unfold orthogonalGaugeSlice
    rw [dotInt_add_right, dotInt_scale_right, Int.mul_add, Int.add_mul]
    have hcomm : dotInt c c * (lam * c i) = lam * dotInt c c * c i := by
      rw [← Int.mul_assoc, Int.mul_comm (dotInt c c) lam, Int.mul_assoc]
    omega

-- ==============================================================================
-- PART III: NON-UNIQUENESS, WAKE–SLEEP FIBER CONTRACTION & DUAL COVERAGE
-- ==============================================================================

/-- **THEOREM 5 (Non-Unique Realizations Across Pure-Crystal and Pure-Fluid Axioms):**
    Every target `target : Fin n → Int` simultaneously admits a pure-Crystal inhabitant
    `(target, 0)` AND a pure-Fluid inhabitant `(0, target)` inside `SolutionFiber target 0`!
    Hence solutions are genuinely NOT unique to either axiom set. -/
theorem non_unique_fiber_contains_distinct_axioms {n : Nat}
    (target : Fin n → Int) (costC costF : Nat) :
    ∃ (solC solF : SolutionFiber target 0),
      (∀ i, solC.1.fluidVal i = 0) ∧
      (∀ i, solF.1.crystalVal i = 0) ∧
      solC.1.eval = solF.1.eval := by
  let tC : BimodalTerm n := ⟨target, fun _ => 0, costC, 0⟩
  let tF : BimodalTerm n := ⟨fun _ => 0, target, 0, costF⟩
  have hC : tC.eval = target := by funext i; simp [tC, BimodalTerm.eval]
  have hF : tF.eval = target := by funext i; simp [tF, BimodalTerm.eval]
  refine ⟨⟨tC, ?_⟩, ⟨tF, ?_⟩, ?_, ?_, ?_⟩
  · simpa [hC] using epsPath_refl target
  · simpa [hF] using epsPath_refl target
  · intro i; rfl
  · intro i; rfl
  · rw [hC, hF]

/-- **THEOREM 6 (Wake–Sleep Directed Fiber Contraction):**
    Given a Wake hybrid inhabitant `w = (c₁, f₁)` in `SolutionFiber target ε` and a
    Sleep-discovered pure Crystal `c₂` within `ε` of `target` with strictly lower cost
    `cost(c₂) < cost(c₁) + cost(f₁)`:
    1. `(c₂, 0)` inhabits the SAME `SolutionFiber target ε`,
    2. `w` and `(c₂, 0)` are connected by a quantitative `2ε`-path inside the solution space,
    3. Fluid capacity collapses to `0` (`fluidCost = 0`, `fluidVal = 0`), AND
    4. Total description cost strictly decreases! -/
theorem sleep_fiber_contraction_collapses_fluid {n : Nat}
    (target : Fin n → Int) (ε : Nat)
    (w : SolutionFiber target ε)
    (c2 : Fin n → Int) (costC2 : Nat)
    (hc2_fit : EpsPath ε c2 target)
    (hc2_shorter : costC2 < w.1.totalCost) :
    ∃ (s : SolutionFiber target ε),
      (∀ i, s.1.fluidVal i = 0) ∧
      s.1.fluidCost = 0 ∧
      EpsPath (ε + ε) w.1.eval s.1.eval ∧
      s.1.totalCost < w.1.totalCost := by
  let tS : BimodalTerm n := ⟨c2, fun _ => 0, costC2, 0⟩
  have hSeval : tS.eval = c2 := by funext i; simp [tS, BimodalTerm.eval]
  have hSfit : EpsPath ε tS.eval target := by simpa [hSeval] using hc2_fit
  refine ⟨⟨tS, hSfit⟩, ?_, rfl, ?_, ?_⟩
  · intro i; rfl
  · exact epsPath_trans_add w.2 (epsPath_symm hSfit)
  · simp only [BimodalTerm.totalCost, tS, Nat.add_zero]
    exact hc2_shorter

/-- Abstract cost profile of a solution space over two dual axiom sets (`♭` Crystal & `♯` Fluid). -/
structure DualAxiomSpace (Task : Type) where
  costCrystal : Task → Nat
  costFluid   : Task → Nat

/-- **THEOREM 7 (Dual-Axiom Coverage Theorem — Why Two Axiom Sets Are Necessary & Sufficient):**
    Suppose a solution space contains at least one Crystal-native task `tA` (`costCrystal tA ≤ B < costFluid tA`)
    and one Fluid-native task `tB` (`costFluid tB ≤ B < costCrystal tB`), while every task `t`
    is covered by at least one of the two poles (`min(costCrystal t, costFluid t) ≤ B`):
    1. Pure Crystal (`♭` alone) FAILS to cover the space within budget `B`,
    2. Pure Fluid (`♯` alone) FAILS to cover the space within budget `B`,
    3. The Bimodal Pushout (`♭ ⊕⊥ ♯`) COVERS 100% of the solution space within budget `B`! -/
theorem bimodal_dual_coverage_beats_either_axiom_alone
    {Task : Type} (S : DualAxiomSpace Task) (B : Nat)
    (tA tB : Task)
    (hA_f : B < S.costFluid tA)
    (hB_c : B < S.costCrystal tB)
    (hDual : ∀ t : Task, S.costCrystal t ≤ B ∨ S.costFluid t ≤ B) :
    (¬ ∀ t, S.costCrystal t ≤ B) ∧
    (¬ ∀ t, S.costFluid t ≤ B) ∧
    (∀ t, Nat.min (S.costCrystal t) (S.costFluid t) ≤ B) := by
  refine ⟨?_, ?_, ?_⟩
  · intro hAll
    have := hAll tB
    omega
  · intro hAll
    have := hAll tA
    omega
  · intro t
    rcases hDual t with hc | hf
    · simp only [Nat.min_def]
      split <;> omega
    · simp only [Nat.min_def]
      split <;> omega

end BimodalGaugeTypeTheory
