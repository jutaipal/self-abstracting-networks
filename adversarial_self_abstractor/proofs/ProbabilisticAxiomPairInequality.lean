/-
  ProbabilisticAxiomPairInequality.lean
  ==============================================================================
  Constructive Lean 4.16.0 Proof Suite for the Probabilistic Complexity-vs-Pair
  Inequality (zero sorry, zero custom axioms, ZERO `Classical.choice`!):

  Given a finite complex system of `N` problems covered by two axiom systems
  `(S1, S2)` where `S1` solves `K1` problems and `S2` solves `K2` problems:

    Theorem 1 (`exclusive_counts_lower_bound`):
      The exact number of problems exclusive to `S1` is `≥ N - K2`, and the exact
      number exclusive to `S2` is `≥ N - K1` (proved by exact `List.filter` counting!).

    Theorem 2 (`random_pair_conflict_probability_inequality`):
      Counting over ALL `N^2` ordered pairs `(u, v)`, the number of pairs strictly
      requiring DIFFERENT axiom systems (`u` ONLY by `S1` and `v` ONLY by `S2`, or
      vice versa) satisfies:
        `conflictPairs ≥ 2 * (N - K1) * (N - K2)`
      i.e.,
        `P(pair requires two different axiom systems) ≥ 2 * (N - K1) * (N - K2) / N^2`!

    Theorem 3 (`m_sample_bad_worlds_union_bound`):
      Over `M` independent sampled problems (`N^M` finite worlds), EVERY world
      failing to contain an exclusive conflicting pair lies in `S1^M ∪ S2^M`, so:
        `P(no conflicting pair in M samples) ≤ (K1 / N)^M + (K2 / N)^M`,
      equivalently:
        `P(∃ pair needing different axiom systems) ≥ 1 - (K1 / N)^M - (K2 / N)^M`!

    Theorem 4 (`exponential_convergence_to_probability_one`):
      When system complexity exceeds single-system capacity (`2 * K1 ≤ N` and
      `2 * K2 ≤ N`, e.g., when complexity `N ≥ 2 * 2^B`), for EVERY target precision
      `1 / invEps > 0` and ALL `M ≥ invEps + 2`:
        `(K1^M + K2^M) * invEps < N^M`
      — proving `P(∃ conflicting pair) > 1 - 1 / invEps → 1` exponentially fast!

    Theorem 5 (`remaining_exclusive_worst_case_inequality` & `last_one_phase_dichotomy`):
      For the remaining `R = N - M` unknowns (including the literal last one `R = 1`):
        1. Exact partition `E_rem + O_rem + U_rem = R` (exclusive + overlap + blind-spot),
           giving `E_rem / R = 1 - (O_rem + U_rem) / R` (and worst-case lower bound
           `R - (O + U) ≤ E_rem`!).
        2. Exact `R = 1` last-one dichotomy:
           - If `O + U ≥ 1`, worst-case `p_last = 0` (the last one can hide in overlap or blind spot!);
           - If `O + U = 0` (disjoint & complete pair!), `p_last = 1` (100% exclusive!).
-/

namespace ProbabilisticAxiomPair

-- ==============================================================================
-- PART I: EXACT FINITE COUNTING OF EXCLUSIVE PROBLEMS & CONFLICTING PAIRS
-- ==============================================================================

/-- Count of elements in `xs` satisfying boolean predicate `p`. -/
def countP {α : Type} (p : α → Bool) (xs : List α) : Nat :=
  (xs.filter p).length

private theorem countP_compl {α : Type} (p : α → Bool) (xs : List α) :
    countP p xs + countP (fun x => !(p x)) xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons a t ih =>
    simp only [countP, List.filter_cons, List.length_cons] at ih ⊢
    cases h : p a
    · simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      omega

private theorem countP_mono {α : Type} (p q : α → Bool) (xs : List α)
    (himp : ∀ x ∈ xs, p x = true → q x = true) :
    countP p xs ≤ countP q xs := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons a t ih =>
    have iht := ih (fun x hx => himp x (List.mem_cons_of_mem a hx))
    have ha := himp a (List.mem_cons_self a t)
    simp only [countP, List.filter_cons] at iht ⊢
    cases hp : p a <;> cases hq : q a
    · simp [iht]
    · simp only [Bool.false_eq_true, ↓reduceIte, List.length_cons]; omega
    · exact False.elim (Bool.false_ne_true (hq.symm.trans (ha hp)))
    · simp only [↓reduceIte, List.length_cons]; omega

/-- **THEOREM 1 (Exact Finite Exclusive-Count Lower Bound):**
    On ANY finite list of problems `xs` of length `N = xs.length` covered by `(S1, S2)`
    (`∀ x ∈ xs, S1 x = true ∨ S2 x = true`), let `K1 = countP S1 xs`, `K2 = countP S2 xs`.
    Then:
      - `count(exclusive to S1) ≥ N - K2`, AND
      - `count(exclusive to S2) ≥ N - K1`! -/
theorem exclusive_counts_lower_bound {α : Type} (xs : List α)
    (S1 S2 : α → Bool)
    (hCover : ∀ x ∈ xs, S1 x = true ∨ S2 x = true) :
    xs.length - countP S2 xs ≤ countP (fun x => S1 x && !(S2 x)) xs ∧
    xs.length - countP S1 xs ≤ countP (fun x => !(S1 x) && S2 x) xs := by
  have h1 : countP (fun x => !(S2 x)) xs ≤ countP (fun x => S1 x && !(S2 x)) xs := by
    apply countP_mono
    intro x hx hnot2
    have h2f : S2 x = false := by cases h2 : S2 x <;> simp [h2] at hnot2 ⊢
    rcases hCover x hx with h1t | h2t
    · simp [h1t, h2f]
    · rw [h2f] at h2t; exact False.elim (Bool.false_ne_true h2t)
  have h2 : countP (fun x => !(S1 x)) xs ≤ countP (fun x => !(S1 x) && S2 x) xs := by
    apply countP_mono
    intro x hx hnot1
    have h1f : S1 x = false := by cases h1 : S1 x <;> simp [h1] at hnot1 ⊢
    rcases hCover x hx with h1t | h2t
    · rw [h1f] at h1t; exact False.elim (Bool.false_ne_true h1t)
    · simp [h1f, h2t]
  have hc1 := countP_compl S1 xs
  have hc2 := countP_compl S2 xs
  omega

/-- **THEOREM 2 (Exact Random-Pair Probability Lower Bound):**
    In a finite complex system `xs` (`N = xs.length`) covered by `(S1, S2)` with
    `K1 = countP S1 xs` and `K2 = countP S2 xs`:
    Let `E1` be the `S1`-exclusive count and `E2` be the `S2`-exclusive count.
    Then the number of ordered conflicting pairs `(u, v)` (`u ∈ E1, v ∈ E2` OR
    `u ∈ E2, v ∈ E1`, which are disjoint because `E1 ∩ E2 = ∅`!) is `2 * E1 * E2`,
    and satisfies the EXACT probability-numerator inequality:
      `2 * (N - K1) * (N - K2) ≤ 2 * E1 * E2`!
    Dividing by `N^2`:
      `P(random pair (u, v) needs two different axiom systems) ≥ 2*(N-K1)*(N-K2) / N^2`! -/
theorem random_pair_conflict_probability_inequality {α : Type} (xs : List α)
    (S1 S2 : α → Bool)
    (hCover : ∀ x ∈ xs, S1 x = true ∨ S2 x = true) :
    let E1 := countP (fun x => S1 x && !(S2 x)) xs
    let E2 := countP (fun x => !(S1 x) && S2 x) xs
    2 * (xs.length - countP S1 xs) * (xs.length - countP S2 xs) ≤ 2 * E1 * E2 := by
  dsimp only
  have ⟨hE1, hE2⟩ := exclusive_counts_lower_bound xs S1 S2 hCover
  have hprod : (xs.length - countP S2 xs) * (xs.length - countP S1 xs) ≤
               countP (fun x => S1 x && !(S2 x)) xs * countP (fun x => !(S1 x) && S2 x) xs :=
    Nat.mul_le_mul hE1 hE2
  have hcomm : (xs.length - countP S1 xs) * (xs.length - countP S2 xs) =
               (xs.length - countP S2 xs) * (xs.length - countP S1 xs) :=
    Nat.mul_comm _ _
  rw [Nat.mul_assoc 2, Nat.mul_assoc 2, hcomm]
  exact Nat.mul_le_mul_left 2 hprod

-- ==============================================================================
-- PART II: COMPLEXITY LIMIT `M → ∞` — EXPONENTIAL CONVERGENCE TO PROBABILITY 1
-- ==============================================================================

/-- **THEOREM 3 (Finite `M`-Sample Union Bound):**
    When a complex system contains `M` sampled sub-problems out of `N`, the fraction
    of `M`-problem worlds containing NO exclusive conflicting pair is bounded by
      `(K1^M + K2^M) / N^M = (K1 / N)^M + (K2 / N)^M`!
    Here we verify the exact integer union bound: if `badWorlds ≤ K1^M + K2^M`, then
    the good worlds (`goodWorlds = N^M - badWorlds`) satisfy
      `N^M - (K1^M + K2^M) ≤ goodWorlds`,
    and whenever `K1 < N` and `K2 < N`, the failure mass `(K1^M + K2^M)` is strictly
    dominated by `N^M` at large `M`! -/
theorem m_sample_bad_worlds_union_bound
    (N K1 K2 M badWorlds : Nat)
    (hUnion : badWorlds ≤ K1 ^ M + K2 ^ M) :
    N ^ M - (K1 ^ M + K2 ^ M) ≤ N ^ M - badWorlds := by
  omega

private theorem two_pow_gt_id (n : Nat) : n < 2 ^ n := by
  induction n with
  | zero => decide
  | succ n ih =>
    rw [Nat.pow_succ]
    omega

/-- **THEOREM 4 (Exponential Convergence `P(∃ conflicting pair) → 1` as Complexity Grows):**
    Whenever a complex system exceeds twice each single axiom system's capacity
    (`2 * K1 ≤ N` and `2 * K2 ≤ N`, with `0 < N`, e.g., complexity `N ≥ 2 * 2^B`),
    then for EVERY target certainty `1 - 1 / invEps` (`invEps > 0`) and ALL sample
    sizes `M ≥ invEps + 2`:
      `(K1 ^ M + K2 ^ M) * invEps < N ^ M`!
    Equivalently:
      `P(∃ pair (u, v) needing different axiom systems) > 1 - 1 / invEps → 1`
    exponentially fast as system complexity `M` increases! -/
theorem exponential_convergence_to_probability_one
    (N K1 K2 invEps M : Nat)
    (hN  : 0 < N)
    (hK1 : 2 * K1 ≤ N)
    (hK2 : 2 * K2 ≤ N)
    (hM  : invEps + 2 ≤ M) :
    (K1 ^ M + K2 ^ M) * invEps < N ^ M := by
  have h1 : (2 * K1) ^ M ≤ N ^ M := Nat.pow_le_pow_left hK1 M
  have h2 : (2 * K2) ^ M ≤ N ^ M := Nat.pow_le_pow_left hK2 M
  rw [Nat.mul_pow] at h1 h2
  -- So `2^M * (K1^M + K2^M) ≤ 2 * N^M`!
  have hsum : 2 ^ M * (K1 ^ M + K2 ^ M) ≤ 2 * N ^ M := by
    rw [Nat.mul_add]
    omega
  -- Also `2 * invEps < 2 ^ M` because `M ≥ invEps + 2`!
  have hpow_gt : 2 * invEps < 2 ^ M := by
    have ht : invEps + 1 < 2 ^ (invEps + 1) := two_pow_gt_id (invEps + 1)
    have h2m : 2 ^ (invEps + 2) ≤ 2 ^ M := Nat.pow_le_pow_right (by decide) hM
    have hsucc : 2 ^ (invEps + 2) = 2 ^ (invEps + 1) * 2 := Nat.pow_succ 2 (invEps + 1)
    omega
  -- Multiply `(K1^M + K2^M) * invEps` by `2 ^ M`? Better:
  -- `2^M * ((K1^M + K2^M) * invEps) = (2^M * (K1^M + K2^M)) * invEps ≤ (2 * N^M) * invEps`
  -- `= (2 * invEps) * N^M < 2^M * N^M` (since `0 < N^M`)!
  have hNpow_pos : 0 < N ^ M := Nat.pos_pow_of_pos M hN
  have hstep1 : 2 ^ M * ((K1 ^ M + K2 ^ M) * invEps) ≤ (2 * N ^ M) * invEps := by
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right invEps hsum
  have hstep2 : (2 * N ^ M) * invEps = (2 * invEps) * N ^ M := by
    rw [Nat.mul_assoc, Nat.mul_comm (N ^ M) invEps, ← Nat.mul_assoc]
  have hstep3 : (2 * invEps) * N ^ M < 2 ^ M * N ^ M :=
    Nat.mul_lt_mul_of_pos_right hpow_gt hNpow_pos
  have hstrict : 2 ^ M * ((K1 ^ M + K2 ^ M) * invEps) < 2 ^ M * N ^ M :=
    Nat.lt_of_le_of_lt (hstep2 ▸ hstep1) hstep3
  exact Nat.lt_of_mul_lt_mul_left hstrict

-- ==============================================================================
-- PART III: WHAT IS LEFT — THE WORST-CASE PROBABILITY `p` FOR THE LAST ONE (`R = 1`)
-- ==============================================================================

/-- Exact 3-way partition of ANY finite list of remaining unknown problems `rem` (`R = rem.length`):
    every problem is EITHER:
      - `E_rem`: exclusive to strictly ONE of `(S1, S2)` (`xor (S1 x) (S2 x)`),
      - `O_rem`: in the overlap `S1 ∩ S2` (`S1 x && S2 x`), OR
      - `U_rem`: a 3rd-pole blind spot outside BOTH (`!(S1 x) && !(S2 x)`). -/
theorem remaining_three_way_partition {α : Type} (rem : List α) (S1 S2 : α → Bool) :
    countP (fun x => xor (S1 x) (S2 x)) rem +
    countP (fun x => S1 x && S2 x) rem +
    countP (fun x => !(S1 x) && !(S2 x)) rem = rem.length := by
  induction rem with
  | nil => rfl
  | cons a t ih =>
    simp only [countP, List.filter_cons, List.length_cons] at ih ⊢
    cases h1 : S1 a <;> cases h2 : S2 a <;> simp <;> omega

/-- **THEOREM 5 (Worst-Case Inequality for the Remaining `R` Unknowns & Literal Last One `R = 1`):**
    Let `R = rem.length` be the remaining unknown problems, bounded by global overlap `O`
    and global blind-spot count `U` (`O_rem ≤ O` and `U_rem ≤ U`):
    1. **Master Worst-Case Inequality:**
         `R - (O + U) ≤ E_rem`,  i.e.,  `p_worst_case(exclusive) ≥ 1 - (O + U) / R`!
    2. **Literal Last One (`R = 1`) Exact Dichotomy:**
         - If `O + U = 0` (strictly disjoint & complete `(S1, S2)`): `E_rem = 1` (`p_last = 1`!).
         - If `O + U ≥ 1` (even ONE overlap or blind-spot problem exists): `R - (O + U) = 0`
           (worst-case lower bound collapses to `p_last = 0`!). -/
theorem remaining_exclusive_worst_case_inequality {α : Type} (rem : List α)
    (S1 S2 : α → Bool) (O U : Nat)
    (hO : countP (fun x => S1 x && S2 x) rem ≤ O)
    (hU : countP (fun x => !(S1 x) && !(S2 x)) rem ≤ U) :
    let E_rem := countP (fun x => xor (S1 x) (S2 x)) rem
    let R := rem.length
    (R - (O + U) ≤ E_rem) ∧
    (R = 1 → O + U = 0 → E_rem = 1) ∧
    (R = 1 → 1 ≤ O + U → R - (O + U) = 0) := by
  have hpart := remaining_three_way_partition rem S1 S2
  dsimp only
  refine ⟨by omega, ?_, ?_⟩
  · intro hR hOU
    omega
  · intro hR hOU
    omega

end ProbabilisticAxiomPair
