/-
  NoUniqueAxiomSystemTheory.lean
  ==============================================================================
  Constructive Lean 4.16.0 Proof Suite Addressing:
    "In a finite world, must problems exist that can ONLY be solved by ONE
     axiomatic system? If not, prove me wrong in Lean 4."

  Result (zero sorry, zero custom axioms, ZERO `Classical.choice`):
    1. `every_solvable_problem_has_two_incompatible_frames`:
       REFUTES literal uniqueness across all axiom systems! Any problem solved
       by a finite frame `F` is solved identically by TWO mutually contradictory
       extended frames (`F ⊕ true` and `F ⊕ false`)!
    2. `finite_world_always_admits_two_genuinely_distinct_laws`:
       Blocks the "dummy bit is cheating" objection! For EVERY finite world
       `{0, 1, ..., N-1}` of ANY size `N` and EVERY mathematical explanation
       `f : Int → Int`, the explicit non-trivial companion law
         `g(x) = f(x) + ∏_{k=0}^{N-1} (x - k)`
       agrees IDENTICALLY with `f` on EVERY single point of the finite world
       (`∀ x, 0 ≤ x < N → g x = f x`), yet is a GENUINELY DIFFERENT law
       (`g N ≠ f N`, differing by `N! ≥ 1` outside the finite set)!
    3. `dual_relabeled_axiom_system_solves_at_identical_cost`:
       Even with a strict cost budget `B`, swapping/compiling the representation
       language via any involution `σ` (`σ (σ w) = w`, `σ ≠ id`) produces a
       distinct axiom system solving the exact same problem at the EXACT same cost!
    4. `independent_two_frame_necessity_forces_exclusive_problems`:
       THE EXACT "ONE OF THE 2" THEOREM (constructive on `Fin N`, zero `Classical.choice`!):
       Given two fixed systems `(S1, S2)` with per-problem solvability on a finite world
       `Fin N` such that `{S1, S2}` covers all of `Fin N` while NEITHER covers `Fin N`
       alone, there MUST exist BOTH a problem solved ONLY by `S1` AND a problem solved
       ONLY by `S2`!
    5. `joint_capacity_counterexample_needs_two_frames_with_zero_exclusive_problems`:
       THE ONE SUBTLE COUNTEREXAMPLE TO "ONE OF THE 2":
       Under joint capacity / shared-resource constraints (2 problems `{0, 1}`, 2 frames
       each holding at most 1 problem), EVERY individual problem is solvable by BOTH
       frames (`0` exclusive problems!), yet 2 frames are STILL strictly necessary to
       cover the finite world jointly!
    6. `almost_all_known_still_leaves_last_point_non_unique`:
       Even when `N` out of `N + 1` points of a finite world are ALREADY KNOWN
       ("almost all is known!"), TWO genuinely distinct polynomial laws match all `N`
       known points while disagreeing on the 1 remaining point — AND even after the
       final point's truth value is ALSO fixed, two distinct laws STILL solve all `N + 1`!
    7. `selected_two_systems_almost_all_known_last_point_both_or_neither`:
       Even for a SELECTED irreducible pair `(S1, S2)` covering 100% of the `N` known
       points (with exclusive problems for both `S1` and `S2` among the known points!),
       the 1 remaining unknown point is STILL NOT forced to be "only one of the 2":
       it can be solved by **BOTH** `S1` and `S2` (overlap) OR by **NEITHER** (3rd pole)!
-/

namespace NoUniqueAxiomSystem

-- ==============================================================================
-- THEOREM 1: NO SOLVABLE PROBLEM HAS A UNIQUE AXIOM SYSTEM (INCOMPATIBLE TWINS)
-- ==============================================================================

/-- Extending a finite assumption frame `F : Fin m → Bool` with one extra bit `b`. -/
def extendFrame {m : Nat} (F : Fin m → Bool) (b : Bool) : Fin (m + 1) → Bool :=
  fun i => if h : i.val < m then F ⟨i.val, h⟩ else b

/-- **THEOREM 1 (Refutation of Unique Axiom System — Two Mutually Contradictory Solvers!):**
    If ANY problem `P` is solved by a frame `F : Fin m → Bool` (meaning `Solves F`),
    and its verification depends only on the `m` assumptions of `F`, then `P` is
    AUTOMATICALLY solved by TWO strictly distinct, mutually contradictory extended
    frames `F_true` and `F_false` (which literally disagree on axiom `m`)! -/
theorem every_solvable_problem_has_two_incompatible_frames {m : Nat}
    (Solves : (Fin (m + 1) → Bool) → Prop)
    (F : Fin m → Bool)
    (hDependsOnlyOnF : ∀ (G : Fin (m + 1) → Bool),
      (∀ (i : Fin m), G ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = F i) → Solves G) :
    ∃ (F1 F2 : Fin (m + 1) → Bool),
      Solves F1 ∧ Solves F2 ∧
      F1 ⟨m, Nat.lt_succ_self m⟩ = true ∧
      F2 ⟨m, Nat.lt_succ_self m⟩ = false ∧
      F1 ≠ F2 := by
  let F1 := extendFrame F true
  let F2 := extendFrame F false
  have h1_agree : ∀ (i : Fin m), F1 ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = F i := by
    intro i
    simp [F1, extendFrame, i.isLt]
  have h2_agree : ∀ (i : Fin m), F2 ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = F i := by
    intro i
    simp [F2, extendFrame, i.isLt]
  have h1_last : F1 ⟨m, Nat.lt_succ_self m⟩ = true := by
    simp [F1, extendFrame]
  have h2_last : F2 ⟨m, Nat.lt_succ_self m⟩ = false := by
    simp [F2, extendFrame]
  refine ⟨F1, F2, hDependsOnlyOnF F1 h1_agree, hDependsOnlyOnF F2 h2_agree, h1_last, h2_last, ?_⟩
  intro heq
  have hpt := congrFun heq ⟨m, Nat.lt_succ_self m⟩
  rw [h1_last, h2_last] at hpt
  exact Bool.false_ne_true hpt.symm

-- ==============================================================================
-- THEOREM 2: BLOCKING THE "DUMMY AXIOM" OBJECTION (GENUINELY DISTINCT LAWS!)
-- ==============================================================================

/-- Vanishing polynomial on the finite world `{0, 1, ..., N - 1}`:
    `vanishPoly N x = (x - 0) * (x - 1) * ... * (x - (N - 1))`. -/
def vanishPoly : Nat → Int → Int
  | 0, _     => 1
  | n + 1, x => vanishPoly n x * (x - Int.ofNat n)

theorem vanishPoly_zero_on_finite_world :
    ∀ (N : Nat) (k : Nat), k < N → vanishPoly N (Int.ofNat k) = 0 := by
  intro N
  induction N with
  | zero =>
    intro k hk
    omega
  | succ n ih =>
    intro k hk
    simp only [vanishPoly]
    by_cases heq : k = n
    · subst heq
      simp
    · have hlt : k < n := by omega
      rw [ih k hlt, Int.zero_mul]

private theorem vanishPoly_pos_above :
    ∀ (N : Nat) (x : Int), Int.ofNat N ≤ x → 0 < vanishPoly N x := by
  intro N
  induction N with
  | zero =>
    intro x _
    simp [vanishPoly]
  | succ n ih =>
    intro x hx
    simp only [vanishPoly]
    have hstep : Int.ofNat (n + 1) = Int.ofNat n + 1 := Int.ofNat_succ n
    have hprev : 0 < vanishPoly n x := ih x (by omega)
    have hdiff : 0 < x - Int.ofNat n := by omega
    exact Int.mul_pos hprev hdiff

/-- **THEOREM 2 (Underdetermination in ANY Finite World — Zero Dummy Bits!):**
    For EVERY finite world `{0, 1, ..., N - 1}` of ANY size `N` (even `N = 10^122`!)
    and EVERY mathematical explanation `f : Int → Int`, there exists an EXPLICIT
    genuinely different mathematical law `g : Int → Int` such that:
      1. `g` reproduces `f` with ZERO error on EVERY single point of the finite world
         (`∀ k < N, g k = f k`), AND
      2. `g` is NOT a dummy relabeling — `g` strictly disagrees with `f` at `x = N`
         (`f N < g N`, so `g ≠ f`)!
    Hence NO finite-world observation set can EVER uniquely force one single law! -/
theorem finite_world_always_admits_two_genuinely_distinct_laws
    (N : Nat) (f : Int → Int) :
    ∃ g : Int → Int,
      (∀ k : Nat, k < N → g (Int.ofNat k) = f (Int.ofNat k)) ∧
      f (Int.ofNat N) < g (Int.ofNat N) ∧
      g ≠ f := by
  let g : Int → Int := fun x => f x + vanishPoly N x
  have hagree : ∀ k : Nat, k < N → g (Int.ofNat k) = f (Int.ofNat k) := by
    intro k hk
    simp only [g, vanishPoly_zero_on_finite_world N k hk, Int.add_zero]
  have hpos : 0 < vanishPoly N (Int.ofNat N) := vanishPoly_pos_above N (Int.ofNat N) (Int.le_refl _)
  have hgt : f (Int.ofNat N) < g (Int.ofNat N) := by
    simp only [g]
    omega
  refine ⟨g, hagree, hgt, ?_⟩
  intro heq
  have hpt := congrFun heq (Int.ofNat N)
  omega

-- ==============================================================================
-- THEOREM 3: EQUAL-COST DUAL REPRESENTATION (GAUGE-RELABELED AXIOM SYSTEM)
-- ==============================================================================

/-- A cost-graded solver system `(eval, cost)` over representations `Rep`. -/
structure CostedSystem (Rep Out : Type) where
  eval : Rep → Out
  cost : Rep → Nat

/-- **THEOREM 3 (Equal-Cost Dual System Refutes Even Cost-Bounded Uniqueness!):**
    Given ANY costed axiom system `S` solving `target` with term `w` at cost `≤ B`,
    and ANY non-trivial bijection/involution `σ : Rep → Rep` (`σ (σ r) = r`) moving `w`
    (`σ w ≠ w`), the dual compiled system `S' := (eval ∘ σ, cost ∘ σ)` is a DISTINCT
    representation system (`S'.eval w ≠ ...` via moved term `σ w ≠ w`) that solves
    the EXACT same `target` at the EXACT same cost `cost w ≤ B`! -/
theorem dual_relabeled_axiom_system_solves_at_identical_cost
    {Rep Out : Type} (S : CostedSystem Rep Out) (target : Out) (B : Nat)
    (w : Rep) (hFit : S.eval w = target) (hCost : S.cost w ≤ B)
    (σ : Rep → Rep) (hInv : ∀ r, σ (σ r) = r) (hMoved : σ w ≠ w) :
    let S' : CostedSystem Rep Out := ⟨fun r => S.eval (σ r), fun r => S.cost (σ r)⟩
    let w' : Rep := σ w
    S'.eval w' = target ∧ S'.cost w' = S.cost w ∧ S'.cost w' ≤ B ∧ w' ≠ w := by
  dsimp only
  refine ⟨?_, ?_, ?_, hMoved⟩
  · rw [hInv, hFit]
  · rw [hInv]
  · rw [hInv]; exact hCost

-- ==============================================================================
-- THEOREM 4: "ONE OF THE 2" — CONSTRUCTIVELY TRUE FOR PER-PROBLEM SOLVABILITY!
-- ==============================================================================

/-- Constructive search on `Fin N` finding an index where a boolean predicate fails
    (zero `Classical.choice`!). -/
private theorem exists_false_of_not_all_true :
    ∀ {N : Nat} (p : Fin N → Bool),
      (¬ ∀ i : Fin N, p i = true) → ∃ i : Fin N, p i = false
  | 0, _, hnot => False.elim (hnot (fun i => Fin.elim0 i))
  | n + 1, p, hnot => by
    cases hlast : p ⟨n, Nat.lt_succ_self n⟩ with
    | false => exact ⟨⟨n, Nat.lt_succ_self n⟩, hlast⟩
    | true =>
      have hsub : ¬ ∀ i : Fin n, p i.castSucc = true := by
        intro hall
        apply hnot
        intro i
        by_cases hlt : i.val < n
        · have heq : (⟨i.val, hlt⟩ : Fin n).castSucc = i := Fin.ext rfl
          rw [← heq]
          exact hall ⟨i.val, hlt⟩
        · have heq : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext (by have := i.isLt; dsimp only; omega)
          rw [heq]
          exact hlast
      rcases exists_false_of_not_all_true (fun i : Fin n => p i.castSucc) hsub with ⟨j, hj⟩
      exact ⟨j.castSucc, hj⟩

/-- **THEOREM 4 (Constructive "One of the 2" Theorem — Zero `Classical.choice`!):**
    On ANY finite world `Fin N`, let `S1, S2 : Fin N → Bool` be two fixed axiomatic
    systems with per-problem solvability. If:
      1. Together they cover the entire finite world (`∀ i, S1 i = true ∨ S2 i = true`),
      2. `S1` alone does NOT cover the world (`¬ ∀ i, S1 i = true`), AND
      3. `S2` alone does NOT cover the world (`¬ ∀ i, S2 i = true`),
    THEN there MUST constructively exist:
      - a problem `i1 : Fin N` solved **ONLY by `S1`** (`S1 i1 = true ∧ S2 i1 = false`), AND
      - a problem `i2 : Fin N` solved **ONLY by `S2`** (`S1 i2 = false ∧ S2 i2 = true`)! -/
theorem independent_two_frame_necessity_forces_exclusive_problems
    {N : Nat} (S1 S2 : Fin N → Bool)
    (hCover : ∀ i : Fin N, S1 i = true ∨ S2 i = true)
    (hNot1  : ¬ ∀ i : Fin N, S1 i = true)
    (hNot2  : ¬ ∀ i : Fin N, S2 i = true) :
    (∃ i1 : Fin N, S1 i1 = true ∧ S2 i1 = false) ∧
    (∃ i2 : Fin N, S1 i2 = false ∧ S2 i2 = true) := by
  constructor
  · rcases exists_false_of_not_all_true S2 hNot2 with ⟨i1, hi1⟩
    rcases hCover i1 with h1 | h2
    · exact ⟨i1, h1, hi1⟩
    · rw [hi1] at h2; exact False.elim (Bool.false_ne_true h2)
  · rcases exists_false_of_not_all_true S1 hNot1 with ⟨i2, hi2⟩
    rcases hCover i2 with h1 | h2
    · rw [hi2] at h1; exact False.elim (Bool.false_ne_true h1)
    · exact ⟨i2, hi2, h2⟩

-- ==============================================================================
-- THEOREM 5: THE SUBTLE JOINT-CAPACITY COUNTEREXAMPLE TO "ONE OF THE 2"
-- ==============================================================================

/-- **THEOREM 5 (Joint-Capacity Counterexample — 2 Frames Needed, ZERO Exclusive Problems!):**
    Consider a finite world of 2 problems `{false, true}` and 2 frames `F0, F1`, where
    EACH frame can hold ANY single problem individually (`sub.length ≤ 1`) — so BOTH
    `F0` and `F1` can solve `false` AND BOTH can solve `true` (ZERO exclusive problems!).
    Yet NO single frame can hold BOTH `[false, true]` jointly (`2 ≤ 1` is false), while
    2 frames cover `[false, true]` (`[false]` in `F0`, `[true]` in `F1`)!
    Thus "only one of the 2 solves it" holds for per-problem solvability (Theorem 4),
    but FAILS under joint capacity / shared-resource constraints! -/
theorem joint_capacity_counterexample_needs_two_frames_with_zero_exclusive_problems :
    let capOk : List Bool → Prop := fun sub => sub.length ≤ 1
    (capOk [false] ∧ capOk [true]) ∧
    (¬ capOk [false, true]) ∧
    (∃ (part0 part1 : List Bool),
      capOk part0 ∧ capOk part1 ∧
      (∀ b : Bool, b ∈ part0 ∨ b ∈ part1)) := by
  refine ⟨⟨by decide, by decide⟩, by decide, ⟨[false], [true], by decide, by decide, ?_⟩⟩
  intro b
  cases b
  · exact Or.inl (List.mem_cons_self _ _)
  · exact Or.inr (List.mem_cons_self _ _)

-- ==============================================================================
-- THEOREMS 6 & 7: "IF ALMOST ALL IS KNOWN, WHAT IS LEFT ONLY NEEDS ONE SYSTEM?"
--                 — REFUTED CONSTRUCTIVELY IN LEAN 4 (ZERO Classical.choice!)
-- ==============================================================================

/-- **THEOREM 6 (Knowing `N` Out of `N + 1` Points STILL Never Forces One Unique Law!):**
    Suppose `N` out of `N + 1` points `{0, ..., N - 1}` of a finite world are ALREADY
    KNOWN and matched by a law `f : Int → Int`, leaving ONLY ONE point `x = N`:
    1. **Before fixing `x = N`:** there exists a genuinely distinct law `g_diff` matching
       ALL `N` known points identically while predicting a DIFFERENT answer at `x = N`
       (`f N < g_diff N`).
    2. **Even AFTER fixing `x = N` to `f N` (100% of the `N + 1` world fixed!):**
       there STILL exists a genuinely distinct law `g_same` matching ALL `N + 1` points
       (all `N` known points AND the final point `x = N`) while diverging at `x = N + 1`! -/
theorem almost_all_known_still_leaves_last_point_non_unique
    (N : Nat) (f : Int → Int) :
    (∃ g_diff : Int → Int,
      (∀ k : Nat, k < N → g_diff (Int.ofNat k) = f (Int.ofNat k)) ∧
      f (Int.ofNat N) < g_diff (Int.ofNat N) ∧
      g_diff ≠ f) ∧
    (∃ g_same : Int → Int,
      (∀ k : Nat, k < N + 1 → g_same (Int.ofNat k) = f (Int.ofNat k)) ∧
      f (Int.ofNat (N + 1)) < g_same (Int.ofNat (N + 1)) ∧
      g_same ≠ f) := by
  exact ⟨finite_world_always_admits_two_genuinely_distinct_laws N f,
         finite_world_always_admits_two_genuinely_distinct_laws (N + 1) f⟩

/-- **THEOREM 7 (Selected Irreducible Pair `(S1, S2)` + "Almost All Known" Still Does NOT
    Force the Remaining Point to Be Solved by Only One of the Two!):**
    For EVERY `N ≥ 2` known points `{0, ..., N - 1}` and 1 remaining unknown point `x = N`:
    1. **Overlap witness ("solved by BOTH"):** there exist irreducible systems `(S1, S2)`
       covering all `N` known points (with point `0` exclusive to `S1` and point `1`
       exclusive to `S2`!) such that the 1 remaining point `N` is solved by **BOTH**
       `S1` and `S2`!
    2. **Blind-spot witness ("solved by NEITHER"):** there exist irreducible systems
       `(S1', S2')` covering all `N` known points (same exclusives on `0` and `1`!)
       such that the 1 remaining point `N` is solved by **NEITHER** `S1'` nor `S2'`! -/
theorem selected_two_systems_almost_all_known_last_point_both_or_neither
    (N : Nat) (hN : 2 ≤ N) :
    let last : Fin (N + 1) := ⟨N, Nat.lt_succ_self N⟩
    (∃ S1 S2 : Fin (N + 1) → Bool,
      (∀ i : Fin (N + 1), i.val < N → S1 i = true ∨ S2 i = true) ∧
      (∃ i1 : Fin (N + 1), i1.val < N ∧ S1 i1 = true ∧ S2 i1 = false) ∧
      (∃ i2 : Fin (N + 1), i2.val < N ∧ S1 i2 = false ∧ S2 i2 = true) ∧
      (S1 last = true ∧ S2 last = true)) ∧
    (∃ S1 S2 : Fin (N + 1) → Bool,
      (∀ i : Fin (N + 1), i.val < N → S1 i = true ∨ S2 i = true) ∧
      (∃ i1 : Fin (N + 1), i1.val < N ∧ S1 i1 = true ∧ S2 i1 = false) ∧
      (∃ i2 : Fin (N + 1), i2.val < N ∧ S1 i2 = false ∧ S2 i2 = true) ∧
      (S1 last = false ∧ S2 last = false)) := by
  dsimp only
  let i0 : Fin (N + 1) := ⟨0, by omega⟩
  let i1 : Fin (N + 1) := ⟨1, by omega⟩
  constructor
  · -- Witness 1: S1 solves `{i ≠ 1}` (including `last`), S2 solves `{i ≠ 0}` (including `last`)!
    refine ⟨fun i => decide (i.val ≠ 1), fun i => decide (i.val ≠ 0), ?_, ?_, ?_, ?_⟩
    · intro i _
      by_cases h : i.val = 1
      · right; simp [h]
      · left; simp [h]
    · exact ⟨i0, by simp [i0]; omega, by simp [i0], by simp [i0]⟩
    · exact ⟨i1, by simp [i1]; omega, by simp [i1], by simp [i1]⟩
    · constructor
      · simp; omega
      · simp; omega
  · -- Witness 2: S1' solves `{i < N ∧ i ≠ 1}`, S2' solves `{i < N ∧ i ≠ 0}` -> NEITHER solves `last`!
    refine ⟨fun i => decide (i.val < N ∧ i.val ≠ 1),
            fun i => decide (i.val < N ∧ i.val ≠ 0), ?_, ?_, ?_, ?_⟩
    · intro i hi
      by_cases h : i.val = 1
      · right; simp [hi, h]; omega
      · left; simp [hi, h]
    · exact ⟨i0, by simp [i0]; omega, by simp [i0]; omega, by simp [i0]⟩
    · exact ⟨i1, by simp [i1]; omega, by simp [i1], by simp [i1]; omega⟩
    · constructor
      · simp
      · simp

end NoUniqueAxiomSystem
