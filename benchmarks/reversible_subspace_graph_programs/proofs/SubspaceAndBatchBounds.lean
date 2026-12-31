/-
  SubspaceAndBatchBounds.lean
  Lean 4.16.0 formalization of reversible subspace reopening, Hadamard row-mixing
  invariance, flat-spectrum equal-dimension obstruction, rare-sample rank ceiling,
  and GPU batching / learned-subroutine branching bounds.

  Zero external dependencies, zero sorry, standard axioms only.
-/

namespace ReversibleSubspaceAndGraphPrograms

/-! ### 1. Reversible Sequential Projection & Block-Subset Dimension -/

/-- Sequentially peeling archived projections and adding them back recovers the exact input. -/
def peelResid (x : Int) : List Int → Int
  | [] => x
  | c :: cs => peelResid (x - c) cs

def restoreResid (r : Int) : List Int → Int
  | [] => r
  | c :: cs => restoreResid r cs + c

theorem reversible_archive_exact (x : Int) (cs : List Int) :
    restoreResid (peelResid x cs) cs = x := by
  induction cs generalizing x with
  | nil => rfl
  | cons c cs ih =>
    simp only [peelResid, restoreResid]
    rw [ih (x - c)]
    omega

/-- Prefix sum of widths strictly overcounts whenever an earlier block is inactive. -/
def maskedWidth : List (Nat × Bool) → Nat
  | [] => 0
  | (w, true) :: rest => w + maskedWidth rest
  | (_, false) :: rest => maskedWidth rest

def prefixWidth : List (Nat × Bool) → Nat
  | [] => 0
  | (w, _) :: rest => w + prefixWidth rest

theorem masked_le_prefix (blocks : List (Nat × Bool)) :
    maskedWidth blocks ≤ prefixWidth blocks := by
  induction blocks with
  | nil => exact Nat.le_refl 0
  | cons hd tl ih =>
    cases hd with
    | mk w active =>
      cases active with
      | true =>
        simp only [maskedWidth, prefixWidth]
        omega
      | false =>
        simp only [maskedWidth, prefixWidth]
        omega

theorem unused_block_causes_strict_prefix_overcount
    (w : Nat) (hw : 0 < w) (rest : List (Nat × Bool)) :
    maskedWidth ((w, false) :: rest) < prefixWidth ((w, false) :: rest) := by
  simp only [maskedWidth, prefixWidth]
  have h := masked_le_prefix rest
  omega

/-! ### 2. Equal-Dimension Flat-Spectrum Obstruction & Hadamard Row-Mixing -/

/-- Two disjoint equal-dimension subspaces with identical per-axis energy λ have zero
    internal spectral gap everywhere inside their union (0 .. 2d - 1). -/
def flatUnionSpectrum (d lam : Nat) (i : Nat) : Nat :=
  if i < 2 * d then lam else 0

theorem equal_dim_zero_internal_gap (d lam i : Nat) (hi : i + 1 < 2 * d) :
    flatUnionSpectrum d lam i = flatUnionSpectrum d lam (i + 1) := by
  have hi0 : i < 2 * d := by omega
  simp [flatUnionSpectrum, hi0, hi]

/-- Signed 2×2 Hadamard mixing preserves exact feature-by-feature Gram sums (up to scale 2):
    (x₁ + x₂)(y₁ + y₂) + (x₁ - x₂)(y₁ - y₂) = 2(x₁y₁ + x₂y₂). -/
theorem hadamard_2x2_preserves_gram (x1 x2 y1 y2 : Int) :
    (x1 + x2) * (y1 + y2) + (x1 - x2) * (y1 - y2) = 2 * (x1 * y1 + x2 * y2) := by
  have h1 : (x1 + x2) * (y1 + y2) = x1 * y1 + x1 * y2 + x2 * y1 + x2 * y2 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  have h2 : (x1 - x2) * (y1 - y2) = x1 * y1 - x1 * y2 - x2 * y1 + x2 * y2 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  rw [h1, h2]
  omega

/-- Yet mixing a pure block-1 vector (u, 0) with an orthogonal block-2 vector (0, v)
    dilutes block-1 concentration from 100% (u²) to u² / (u² + v²), strictly below
    full concentration whenever v ≠ 0. -/
theorem hadamard_mix_dilutes_block_concentration (u v : Int) (hv : v ≠ 0) :
    u * u < u * u + v * v := by
  have hpos : 0 < v * v := by
    cases Int.lt_trichotomy v 0 with
    | inl hlt =>
      have : 0 < (-v) * (-v) := Int.mul_pos (Int.neg_pos_of_neg hlt) (Int.neg_pos_of_neg hlt)
      have heq : (-v) * (-v) = v * v := Int.neg_mul_neg v v
      omega
    | inr hrest =>
      cases hrest with
      | inl heq => exact absurd heq hv
      | inr hgt => exact Int.mul_pos hgt hgt
  omega

/-! ### 3. Rare-Component Rank Ceiling -/

/-- If a rare component contributes n < d_extra independent rows, its empirical residual
    span dimension (at most n) strictly cannot reach d_extra without active acquisition. -/
theorem rare_span_insufficient_without_queries (n d_extra span_dim : Nat)
    (h_span : span_dim ≤ n) (h_rare : n < d_extra) :
    span_dim < d_extra := by
  omega

/-! ### 4. GPU Batching Breakeven & Learned Subroutine Branching Tradeoffs -/

/-- Ceiling division ceil(K / P) for P > 0. -/
def ceilDiv (K P : Nat) : Nat := (K + P - 1) / P

/-- Astra's finite batching cost condition: h + ceil(K / P) * t < K * c. -/
def gpuBatchWins (K P t h c : Nat) : Prop :=
  h + ceilDiv K P * t < K * c

/-- Small-frontier theorem: whenever K * c ≤ h (frontier too small to amortize setup/transfer h),
    scalar CPU strictly wins regardless of GPU parallelism P or batch time t. -/
theorem small_frontier_cpu_wins (K P t h c : Nat) (hsmall : K * c ≤ h) :
    ¬ gpuBatchWins K P t h c := by
  unfold gpuBatchWins
  omega

/-- Monotonicity of power: adding d ≥ 1 unused distractor subroutines strictly inflates
    the depth-L search frontier (b + d)^L > b^L for all b ≥ 1, L ≥ 1. -/
theorem pow_strict_mono_base (a b L : Nat) (hab : a < b) (hL : 0 < L) :
    a ^ L < b ^ L := by
  induction L with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
      exact hab
    | succ m =>
      have hk : 0 < m + 1 := Nat.succ_pos m
      have hih : a ^ (m + 1) < b ^ (m + 1) := ih hk
      have h1 : a ^ (m + 1) * a ≤ a ^ (m + 1) * b := Nat.mul_le_mul_left _ (Nat.le_of_lt hab)
      have h2 : a ^ (m + 1) * b < b ^ (m + 1) * b := Nat.mul_lt_mul_of_pos_right hih (by omega)
      show a ^ (m + 1) * a < b ^ (m + 1) * b
      exact Nat.lt_of_le_of_lt h1 h2

theorem distractor_branching_drag (b d L : Nat) (hd : 0 < d) (hL : 0 < L) :
    b ^ L < (b + d) ^ L :=
  pow_strict_mono_base b (b + d) L (by omega) hL

/-- Concrete witness that a reusable subroutine cutting depth by 2 beats the +1 branching cost:
    with b = 6 elementary ops, depth 4 gives 6^4 = 1296 leaves, whereas adding 1 subroutine
    (b = 7) that cuts depth to 2 gives 7^2 = 49 < 1296 leaves (26.4x reduction). -/
theorem subroutine_depth_compression_witness :
    (6 + 1) ^ 2 < 6 ^ 4 := by
  decide

end ReversibleSubspaceAndGraphPrograms
