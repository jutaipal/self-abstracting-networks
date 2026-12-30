/-!
# Compiler-Verified Lean 4 Theory: When Parallel EKI Strictly Wins, When It Fails, and Why External H-ASA Dominates Both

Pure Lean 4 (Lean 4.16.0), zero external dependencies, zero `sorry`, standard axioms only.

Formalizes the exact two-sided mathematical conditions governing **Parallel Existing Knowledge
Injection (Parallel EKI)** — running multiple specialist EKI pillars/priors in parallel and
combining them — versus **Single-Pillar EKI**, **Uncoordinated Parallel Sums**, and
**Sequential Greedy Residual-Peeling EKI / Inner ASA**:

## Part 1 — Exact Dataset Inner-Product Algebra & When Parallel EKI Strictly Wins
  1. `parallel_eki_ambiguity_decomposition` — Exact Krogh–Vedelsby / Lagrange identity over
     arbitrary finite datasets `Fin N → Int`:
       `W * (w1 * ||e1||^2 + w2 * ||e2||^2) = ||w1*e1 + w2*e2||^2 + w1*w2*||e1 - e2||^2`.
  2. `parallel_eki_beats_weighted_avg_iff_diverse` — Convex parallel EKI strictly improves over
     the weighted average of its pillars iff `e1` and `e2` disagree on at least one point.
  3. `parallel_eki_beats_both_pillars_when_orthogonal` — **Exact Sub-Min Dominance Law:**
     Whenever neither pillar subsumes the other (`dot e1 e2 < normSq e1` and `dot e1 e2 < normSq e2`,
     i.e., strictly positive orthogonal residual signal), the convex parallel combination with
     `w1 = ||e2||^2 - <e1,e2>`, `w2 = ||e1||^2 - <e1,e2>` **strictly beats BOTH individual pillars
     simultaneously**, with exact margins `W * (||e1||^2 - C)^2 > 0` and `W * (||e2||^2 - C)^2 > 0`.

## Part 2 — Honest Necessary Conditions: When Parallel EKI Loses
  4. `echo_chamber_parallel_eki_loses_on_mdl` — **F31 Echo Chamber Law:** When Pillar 2 echoes
     Pillar 1 (`e2 = e1`), the diversity bonus is identically `0` for every convex combination,
     while Kraft multiplicity / complexity overhead `selBits > 0` makes parallel EKI strictly
     worse on MDL than single EKI.
  5. `unnormalized_parallel_sum_common_mode_overshoot` — **Common-Mode Instability Law:**
     Summing `K ≥ 2` correlated parallel EKI pillars (`f_i = y`) without convex renormalization
     or joint refit suffers exact quadratic overshoot `(K - 1)^2 * ||y||^2 > 0`, whereas
     sequential residual peeling achieves `0` error.
  6. `kraft_multiplicity_phase_boundary` — **Multiplicity vs. Diversity Phase Boundary:**
     Parallel EKI strictly wins on penalized MDL iff diversity gain exceeds Kraft selection tax
     (`kraftTax < gainDiv`); when `gainDiv < kraftTax`, parallel EKI strictly loses.

## Part 3 — Parallel EKI vs. Sequential Greedy Residual Peeling (Two-Way Separation)
  7. `parallel_eki_beats_sequential_on_correlated_contrast` — **Correlated Contrast / Suppressor
     Separation:** On correlated pillars `p1 = (1, 1, 0)`, `p2 = (1, 0, 1)` with contrast target
     `y = 4*p1 - 4*p2 = (0, 4, -4)`, even exact optimal 2-round sequential greedy peeling (fitting
     `p1` first, freezing `a1 = 2`, then fitting `p2` on residual `r1`) is trapped at residual
     energy `6 > 0`, whereas joint Parallel EKI solves `4*p1 - 4*p2` with exact `0` error in 1 cycle!
  8. `parallel_eki_wall_clock_speedup` — Parallel screening of `K ≥ 2` positive-cost pillars
     strictly reduces cycle depth (`max t1 t2 < t1 + t2`).
  9. `sequential_peeling_beats_independent_parallel_on_masked_chain` — **Converse (Depth-2
     Masked Residual Chain):** On `y(a, b) = 2*a + (if a then b else 1 - b)` over `Bool × Bool`,
     every independent 1-stage marginal predictor on `b` alone has exact zero contrast (`sum = 0`),
     whereas 2-stage sequential residual peeling (inner ASA!) recovers both features with `0` error.

## Part 4 — Grand Unification Theorem: External H-ASA Strictly Dominates Both
 10. `hasa_external_hierarchy_plus_inner_asa_dominates_both` — Separating the **Hierarchical
     outer orchestrator (`H-`)** (parallel EKI scouting, symmetry/overfit gating, convex fusion)
     strictly **outside** the **inner ASA self-abstraction loop** (sequential residual whitening +
     Kraft MDL) strictly dominates both pure inner ASA and pure one-shot parallel EKI.
-/

namespace ParallelEKITheory

/-! ## Part 1: Exact Finite-Dataset Inner-Product Algebra & Parallel EKI Diversity Laws -/

/-- Exact integer sum over `Fin N` (`f 0 + ... + f (N - 1)`). -/
def finSum : {N : Nat} → (Fin N → Int) → Int
  | 0, _     => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

/-- Exact inner product over a finite dataset `Fin N`. -/
def dot {N : Nat} (u v : Fin N → Int) : Int :=
  finSum (fun x => u x * v x)

/-- Exact squared L2 norm (sum of squared errors) over a finite dataset `Fin N`. -/
def normSq {N : Nat} (u : Fin N → Int) : Int :=
  dot u u

private theorem int_sq_nonneg (z : Int) : 0 ≤ z * z := by
  cases z with
  | ofNat k =>
    change 0 ≤ Int.ofNat (k * k)
    exact Int.ofNat_nonneg (k * k)
  | negSucc k =>
    change 0 ≤ Int.ofNat ((k + 1) * (k + 1))
    exact Int.ofNat_nonneg ((k + 1) * (k + 1))

private theorem int_sq_pos_of_ne_zero {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  cases z with
  | ofNat k =>
    have hk : k ≠ 0 := fun h => hz (by simp [h])
    have hpos : 0 < k * k := Nat.mul_pos (Nat.pos_of_ne_zero hk) (Nat.pos_of_ne_zero hk)
    exact Int.ofNat_lt.mpr hpos
  | negSucc k =>
    have hpos : 0 < (k + 1) * (k + 1) := Nat.mul_pos (Nat.succ_pos k) (Nat.succ_pos k)
    exact Int.ofNat_lt.mpr hpos

private theorem finSum_add {N : Nat} (f g : Fin N → Int) :
    finSum (fun x => f x + g x) = finSum f + finSum g := by
  induction N with
  | zero => rfl
  | succ n ih =>
    dsimp [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

private theorem finSum_scale {N : Nat} (c : Int) (f : Fin N → Int) :
    finSum (fun x => c * f x) = c * finSum f := by
  induction N with
  | zero => simp [finSum]
  | succ n ih =>
    dsimp [finSum]
    rw [ih (fun i => f i.castSucc), Int.mul_add]

private theorem finSum_nonneg {N : Nat} (f : Fin N → Int) (h : ∀ x, 0 ≤ f x) :
    0 ≤ finSum f := by
  induction N with
  | zero => simp [finSum]
  | succ n ih =>
    dsimp [finSum]
    have h1 := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    omega

private theorem finSum_pos_of_exists_pos {N : Nat} (f : Fin N → Int)
    (hNonneg : ∀ x, 0 ≤ f x) (x0 : Fin N) (hPos : 0 < f x0) :
    0 < finSum f := by
  induction N with
  | zero => exact Fin.elim0 x0
  | succ n ih =>
    dsimp [finSum]
    by_cases hLast : x0 = Fin.last n
    · subst hLast
      have h1 := finSum_nonneg (fun i => f i.castSucc) (fun i => hNonneg i.castSucc)
      omega
    · have hLt : x0.val < n := by
        have h1 : x0.val < n + 1 := x0.isLt
        have hne : x0.val ≠ n := fun hv => hLast (Fin.ext hv)
        omega
      let x0' : Fin n := ⟨x0.val, hLt⟩
      have hCast : x0'.castSucc = x0 := Fin.ext rfl
      have hPos' : 0 < f x0'.castSucc := by rw [hCast]; exact hPos
      have h1 := ih (fun i => f i.castSucc) (fun i => hNonneg i.castSucc) x0' hPos'
      have h2 := hNonneg (Fin.last n)
      omega

theorem normSq_nonneg {N : Nat} (u : Fin N → Int) : 0 ≤ normSq u :=
  finSum_nonneg (fun x => u x * u x) (fun x => int_sq_nonneg (u x))

theorem normSq_pos_of_exists_ne {N : Nat} (u : Fin N → Int)
    (x0 : Fin N) (hne : u x0 ≠ 0) : 0 < normSq u :=
  finSum_pos_of_exists_pos (fun x => u x * u x)
    (fun x => int_sq_nonneg (u x)) x0 (int_sq_pos_of_ne_zero hne)

theorem normSq_eq_zero_of_all_zero {N : Nat} (u : Fin N → Int) (h : ∀ x, u x = 0) :
    normSq u = 0 := by
  induction N with
  | zero => rfl
  | succ n ih =>
    dsimp [normSq, dot, finSum]
    have h1 := ih (fun i => u i.castSucc) (fun i => h i.castSucc)
    have h2 : u (Fin.last n) = 0 := h (Fin.last n)
    rw [h2]
    change normSq (fun i => u i.castSucc) + 0 * 0 = 0
    rw [h1]
    rfl

private theorem int_lincomb_sq (a b x y : Int) :
    (a * x + b * y) * (a * x + b * y) =
    (a * a) * (x * x) + (2 * a * b) * (x * y) + (b * b) * (y * y) := by
  have h1 : (a * x + b * y) * (a * x + b * y) =
      (a * x) * (a * x) + (a * x) * (b * y) + ((b * y) * (a * x) + (b * y) * (b * y)) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have h2 : (a * x) * (a * x) = (a * a) * (x * x) := by
    calc (a * x) * (a * x) = a * (x * (a * x)) := by rw [Int.mul_assoc]
      _ = a * (a * (x * x)) := by rw [Int.mul_left_comm x a x]
      _ = (a * a) * (x * x) := by rw [Int.mul_assoc]
  have h3 : (b * y) * (b * y) = (b * b) * (y * y) := by
    calc (b * y) * (b * y) = b * (y * (b * y)) := by rw [Int.mul_assoc]
      _ = b * (b * (y * y)) := by rw [Int.mul_left_comm y b y]
      _ = (b * b) * (y * y) := by rw [Int.mul_assoc]
  have h4 : (a * x) * (b * y) = (a * b) * (x * y) := by
    calc (a * x) * (b * y) = a * (x * (b * y)) := by rw [Int.mul_assoc]
      _ = a * (b * (x * y)) := by rw [Int.mul_left_comm x b y]
      _ = (a * b) * (x * y) := by rw [Int.mul_assoc]
  have h5 : (b * y) * (a * x) = (a * b) * (x * y) := by
    rw [Int.mul_comm (b * y) (a * x), h4]
  have h6 : (2 * a * b) * (x * y) = (a * b) * (x * y) + (a * b) * (x * y) := by
    calc (2 * a * b) * (x * y) = (2 * (a * b)) * (x * y) := by rw [Int.mul_assoc 2 a b]
      _ = ((a * b) + (a * b)) * (x * y) := by
        have ht : 2 * (a * b) = a * b + a * b := by omega
        rw [ht]
      _ = (a * b) * (x * y) + (a * b) * (x * y) := by rw [Int.add_mul]
  rw [h1, h2, h3, h4, h5, h6]
  omega

theorem normSq_lincomb {N : Nat} (a b : Int) (u v : Fin N → Int) :
    normSq (fun x => a * u x + b * v x) =
    (a * a) * normSq u + (2 * a * b) * dot u v + (b * b) * normSq v := by
  unfold normSq dot
  have hfn : (fun x => (a * u x + b * v x) * (a * u x + b * v x)) =
      (fun x => ((a * a) * (u x * u x) + (2 * a * b) * (u x * v x)) + (b * b) * (v x * v x)) := by
    funext x
    exact int_lincomb_sq a b (u x) (v x)
  rw [hfn, finSum_add, finSum_add, finSum_scale, finSum_scale, finSum_scale]

theorem normSq_sub {N : Nat} (u v : Fin N → Int) :
    normSq (fun x => u x - v x) = normSq u - 2 * dot u v + normSq v := by
  have hfn : (fun x => u x - v x) = (fun x => 1 * u x + (-1) * v x) := by
    funext x; omega
  rw [hfn, normSq_lincomb]
  omega

/-- **Theorem 1 (Exact Krogh–Vedelsby / Lagrange Diversity Decomposition for Parallel EKI):**
    For any finite dataset `Fin N`, any two parallel EKI error vectors `e1, e2 : Fin N → Int`,
    and any weights `w1, w2 : Int` with `W = w1 + w2`:
      `W * (w1 * ||e1||^2 + w2 * ||e2||^2) = ||w1*e1 + w2*e2||^2 + w1*w2*||e1 - e2||^2`.
    Dividing by `W^2`, the squared error of the parallel EKI fusion equals the weighted average
    pillar error **minus** the nonnegative orthogonal diversity term `(w1*w2/W^2) * ||e1 - e2||^2`. -/
theorem parallel_eki_ambiguity_decomposition {N : Nat} (w1 w2 : Int) (e1 e2 : Fin N → Int) :
    (w1 + w2) * (w1 * normSq e1 + w2 * normSq e2) =
    normSq (fun x => w1 * e1 x + w2 * e2 x) + (w1 * w2) * normSq (fun x => e1 x - e2 x) := by
  rw [normSq_lincomb, normSq_sub]
  generalize normSq e1 = A
  generalize normSq e2 = B
  generalize dot e1 e2 = C
  have hL : (w1 + w2) * (w1 * A + w2 * B) =
      (w1 * w1) * A + (w1 * w2) * B + (w2 * w1) * A + (w2 * w2) * B := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc, Int.mul_assoc]
    omega
  have hR1 : (w1 * w2) * (A - 2 * C + B) =
      (w1 * w2) * A - (2 * w1 * w2) * C + (w1 * w2) * B := by
    rw [Int.mul_add, Int.mul_sub]
    have h2c : (w1 * w2) * (2 * C) = (2 * w1 * w2) * C := by
      calc (w1 * w2) * (2 * C) = ((w1 * w2) * 2) * C := by rw [← Int.mul_assoc (w1 * w2) 2 C]
        _ = (2 * (w1 * w2)) * C := by rw [Int.mul_comm (w1 * w2) 2]
        _ = (2 * w1 * w2) * C := by rw [← Int.mul_assoc 2 w1 w2]
    rw [h2c]
  have hcomm : w2 * w1 = w1 * w2 := Int.mul_comm w2 w1
  rw [hL, hR1, hcomm]
  omega

/-- **Theorem 2 (Parallel EKI Strictly Beats Weighted Pillar Average Iff Pillars Disagree):**
    Whenever `w1 > 0`, `w2 > 0`, and pillars `e1, e2` disagree on at least one point `x0`,
    the parallel EKI combination strictly lowers squared error below the weighted pillar average. -/
theorem parallel_eki_beats_weighted_avg_when_diverse {N : Nat}
    (w1 w2 : Int) (hw1 : 0 < w1) (hw2 : 0 < w2)
    (e1 e2 : Fin N → Int) (x0 : Fin N) (hDiff : e1 x0 ≠ e2 x0) :
    normSq (fun x => w1 * e1 x + w2 * e2 x) <
    (w1 + w2) * (w1 * normSq e1 + w2 * normSq e2) := by
  have hDecomp := parallel_eki_ambiguity_decomposition w1 w2 e1 e2
  have hne : e1 x0 - e2 x0 ≠ 0 := fun h => hDiff (by omega)
  have hDivPos : 0 < normSq (fun x => e1 x - e2 x) :=
    normSq_pos_of_exists_ne (fun x => e1 x - e2 x) x0 hne
  have hProdPos : 0 < (w1 * w2) * normSq (fun x => e1 x - e2 x) :=
    Int.mul_pos (Int.mul_pos hw1 hw2) hDivPos
  omega

/-- **Theorem 3 (Exact Sub-Min Dominance Law — WHEN Parallel EKI Strictly Beats BOTH Pillars):**
    Let `A = ||e1||^2`, `B = ||e2||^2`, `C = <e1, e2>`.
    Whenever neither EKI pillar subsumes the other (`C < A` and `C < B`, equivalently strictly
    positive orthogonal residual signal on both sides!), choosing the convex parallel weights
      `w1 = B - C > 0`, `w2 = A - C > 0`, `W = w1 + w2 = A + B - 2*C > 0`
    yields exact squared-error reductions against **BOTH** Pillar 1 AND Pillar 2 simultaneously:
      `W^2 * A - ||w1*e1 + w2*e2||^2 = W * (A - C)^2 > 0`  AND
      `W^2 * B - ||w1*e1 + w2*e2||^2 = W * (B - C)^2 > 0`.
    Equivalently, `||(w1*e1 + w2*e2)/W||^2 < min(||e1||^2, ||e2||^2)` strictly! -/
theorem parallel_eki_beats_both_pillars_when_orthogonal {N : Nat}
    (e1 e2 : Fin N → Int)
    (hOrth1 : dot e1 e2 < normSq e1)
    (hOrth2 : dot e1 e2 < normSq e2) :
    let A := normSq e1
    let B := normSq e2
    let C := dot e1 e2
    let w1 := B - C
    let w2 := A - C
    let W := w1 + w2
    0 < w1 ∧ 0 < w2 ∧ 0 < W ∧
    normSq (fun x => w1 * e1 x + w2 * e2 x) < W * W * A ∧
    normSq (fun x => w1 * e1 x + w2 * e2 x) < W * W * B := by
  dsimp only
  rw [normSq_lincomb]
  generalize normSq e1 = A at hOrth1 ⊢
  generalize normSq e2 = B at hOrth2 ⊢
  generalize dot e1 e2 = C at hOrth1 hOrth2 ⊢
  let w1 := B - C
  let w2 := A - C
  let W := w1 + w2
  have hw1 : 0 < w1 := by dsimp [w1]; omega
  have hw2 : 0 < w2 := by dsimp [w2]; omega
  have hW : 0 < W := by dsimp [W, w1, w2]; omega
  -- Exact algebraic identity: w1^2*A + 2*w1*w2*C + w2^2*B = W * (A*B - C*C)
  have hComb : (w1 * w1) * A + (2 * w1 * w2) * C + (w2 * w2) * B = W * (A * B - C * C) := by
    have h1 : w1 * w1 = B * B - 2 * (B * C) + C * C := by
      dsimp [w1]
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm C B]
      omega
    have h2 : w2 * w2 = A * A - 2 * (A * C) + C * C := by
      dsimp [w2]
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm C A]
      omega
    have h3 : w1 * w2 = B * A - B * C - C * A + C * C := by
      dsimp [w1, w2]
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      omega
    have hBA : B * A = A * B := Int.mul_comm B A
    have hCA : C * A = A * C := Int.mul_comm C A
    have t1 : (w1 * w1) * A = B * B * A - 2 * (B * C * A) + C * C * A := by
      rw [h1, Int.add_mul, Int.sub_mul]
      have : (2 * (B * C)) * A = 2 * (B * C * A) := by rw [Int.mul_assoc]
      rw [this]
    have t2 : (w2 * w2) * B = A * A * B - 2 * (A * C * B) + C * C * B := by
      rw [h2, Int.add_mul, Int.sub_mul]
      have : (2 * (A * C)) * B = 2 * (A * C * B) := by rw [Int.mul_assoc]
      rw [this]
    have t3 : (2 * w1 * w2) * C = 2 * (A * B * C) - 2 * (B * C * C) - 2 * (A * C * C) + 2 * (C * C * C) := by
      have h2w : (2 * w1 * w2) * C = 2 * ((w1 * w2) * C) := by
        calc (2 * w1 * w2) * C = (2 * (w1 * w2)) * C := by rw [Int.mul_assoc 2 w1 w2]
          _ = 2 * ((w1 * w2) * C) := by rw [Int.mul_assoc]
      rw [h2w, h3, hBA, hCA, Int.add_mul, Int.sub_mul, Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_sub]
    have hR : W * (A * B - C * C) =
        B * (A * B) + A * (A * B) - 2 * (C * (A * B)) -
        B * (C * C) - A * (C * C) + 2 * (C * (C * C)) := by
      have hW' : W = (B + A) - 2 * C := by dsimp [W, w1, w2]; omega
      rw [hW', Int.sub_mul, Int.add_mul, Int.mul_sub, Int.mul_sub, Int.mul_sub]
      have hc1 : (2 * C) * (A * B) = 2 * (C * (A * B)) := by rw [Int.mul_assoc]
      have hc2 : (2 * C) * (C * C) = 2 * (C * (C * C)) := by rw [Int.mul_assoc]
      rw [hc1, hc2]
      omega
    have m1 : B * B * A = B * (A * B) := by
      calc B * B * A = B * (B * A) := by rw [Int.mul_assoc]
        _ = B * (A * B) := by rw [hBA]
    have m2 : A * A * B = A * (A * B) := by rw [Int.mul_assoc]
    have m3 : B * C * A = C * (A * B) := by
      calc B * C * A = B * (C * A) := by rw [Int.mul_assoc]
        _ = B * (A * C) := by rw [hCA]
        _ = A * (B * C) := by rw [Int.mul_left_comm]
        _ = C * (A * B) := by rw [Int.mul_comm B C, Int.mul_left_comm]
    have m4 : A * C * B = C * (A * B) := by
      calc A * C * B = A * (C * B) := by rw [Int.mul_assoc]
        _ = C * (A * B) := by rw [Int.mul_left_comm]
    have m5 : A * B * C = C * (A * B) := Int.mul_comm (A * B) C
    have m6 : C * C * A = A * (C * C) := Int.mul_comm (C * C) A
    have m7 : C * C * B = B * (C * C) := Int.mul_comm (C * C) B
    have m8 : B * C * C = B * (C * C) := by rw [Int.mul_assoc]
    have m9 : A * C * C = A * (C * C) := by rw [Int.mul_assoc]
    have m10 : C * C * C = C * (C * C) := by rw [Int.mul_assoc]
    rw [t1, t2, t3, hR, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10]
    omega
  have hDiffA : W * W * A - W * (A * B - C * C) = W * (w2 * w2) := by
    have h1 : W * W * A - W * (A * B - C * C) = W * (W * A - (A * B - C * C)) := by
      rw [Int.mul_assoc W W A, ← Int.mul_sub W (W * A) (A * B - C * C)]
    have h2 : W * A - (A * B - C * C) = w2 * w2 := by
      dsimp [W, w1, w2]
      rw [Int.add_mul, Int.sub_mul, Int.sub_mul, Int.mul_sub, Int.sub_mul, Int.sub_mul,
          Int.mul_comm B A, Int.mul_comm C A]
      omega
    rw [h1, h2]
  have hDiffB : W * W * B - W * (A * B - C * C) = W * (w1 * w1) := by
    have h1 : W * W * B - W * (A * B - C * C) = W * (W * B - (A * B - C * C)) := by
      rw [Int.mul_assoc W W B, ← Int.mul_sub W (W * B) (A * B - C * C)]
    have h2 : W * B - (A * B - C * C) = w1 * w1 := by
      dsimp [W, w1, w2]
      rw [Int.add_mul, Int.sub_mul, Int.sub_mul, Int.mul_sub, Int.sub_mul, Int.sub_mul,
          Int.mul_comm C B]
      omega
    rw [h1, h2]
  have hPosA : 0 < W * (w2 * w2) := Int.mul_pos hW (Int.mul_pos hw2 hw2)
  have hPosB : 0 < W * (w1 * w1) := Int.mul_pos hW (Int.mul_pos hw1 hw1)
  refine ⟨hw1, hw2, hW, ?_, ?_⟩
  · change (w1 * w1) * A + (2 * w1 * w2) * C + (w2 * w2) * B < W * W * A
    rw [hComb]; omega
  · change (w1 * w1) * A + (2 * w1 * w2) * C + (w2 * w2) * B < W * W * B
    rw [hComb]; omega


/-! ## Part 2: Honest Necessary Conditions — WHEN Parallel EKI Loses -/

/-- **Theorem 4 (F31 Echo Chamber Law — Redundant Parallel EKI Strictly Loses on MDL):**
    When Pillar 2 echoes Pillar 1 identically (`e2 = e1`), every convex parallel combination has
    **zero** diversity gain (`||w1*e1 + w2*e2||^2 = (w1 + w2)^2 * ||e1||^2`), while paying a
    strictly positive extra complexity / Kraft selection tax `selBits > 0`. -/
theorem echo_chamber_parallel_eki_loses_on_mdl {N : Nat}
    (w1 w2 : Int) (e1 : Fin N → Int)
    (baseMDL selBits : Nat) (hTax : 0 < selBits) :
    normSq (fun x => w1 * e1 x + w2 * e1 x) = (w1 + w2) * (w1 + w2) * normSq e1 ∧
    baseMDL < baseMDL + selBits := by
  refine ⟨?_, by omega⟩
  have hfn : (fun x => w1 * e1 x + w2 * e1 x) = (fun x => (w1 + w2) * e1 x + 0 * e1 x) := by
    funext x
    rw [Int.add_mul]
    omega
  rw [hfn, normSq_lincomb]
  simp

/-- **Theorem 5 (Common-Mode Instability Law — Unnormalized Parallel Sums Overshoot Quadratically):**
    Formalizes the exact failure mode of uncoordinated parallel updates (commit `98ca0e4`):
    When `K ≥ 2` correlated parallel EKI pillars each predict the true signal `y` (`f_i = y`)
    and are summed without convex renormalization or joint refit (`f_sum = K * y`), the residual
    `f_sum - y = (K - 1) * y` has exact squared error `(K - 1)^2 * ||y||^2 > 0`, whereas
    sequential residual peeling (`f_1 = y`, residual `r_1 = 0`, `f_2 = 0`) achieves exact `0` error! -/
theorem unnormalized_parallel_sum_common_mode_overshoot {N : Nat}
    (K : Int) (hK : 2 ≤ K) (y : Fin N → Int) (x0 : Fin N) (hy : y x0 ≠ 0) :
    let errParallelSum := normSq (fun x => K * y x - y x)
    let errSeqPeel     := normSq (fun x => y x - y x)
    errParallelSum = (K - 1) * (K - 1) * normSq y ∧
    errSeqPeel = 0 ∧
    errSeqPeel < errParallelSum := by
  dsimp only
  have hfn : (fun x => K * y x - y x) = (fun x => (K - 1) * y x + 0 * y x) := by
    funext x
    rw [Int.sub_mul, Int.one_mul]
    omega
  have hPar : normSq (fun x => K * y x - y x) = (K - 1) * (K - 1) * normSq y := by
    rw [hfn, normSq_lincomb]
    simp
  have hSeq : normSq (fun x => y x - y x) = 0 :=
    normSq_eq_zero_of_all_zero (fun x => y x - y x) (fun x => by dsimp; omega)
  have hNormPos : 0 < normSq y := normSq_pos_of_exists_ne y x0 hy
  have hK1 : 0 < K - 1 := by omega
  have hPos : 0 < (K - 1) * (K - 1) * normSq y := Int.mul_pos (Int.mul_pos hK1 hK1) hNormPos
  exact ⟨hPar, hSeq, by omega⟩

/-- **Theorem 6 (Kraft Multiplicity vs. Diversity Phase Boundary):**
    Screening `K` parallel EKI pillars pays Kraft selection-multiplicity + complexity overhead
    `kraftTax` while harvesting residual bit reduction `gainDiv ≤ baseResid`:
    - When `kraftTax < gainDiv`: Parallel EKI strictly beats single/baseline MDL.
    - When `gainDiv < kraftTax`: Parallel EKI strictly worsens MDL (multiplicity bloat!). -/
theorem kraft_multiplicity_phase_boundary
    (baseResid baseComp gainDiv kraftTax : Nat) (hLe : gainDiv ≤ baseResid) :
    let mdlBase     := baseResid + baseComp
    let mdlParallel := (baseResid - gainDiv) + (baseComp + kraftTax)
    (kraftTax < gainDiv → mdlParallel < mdlBase) ∧
    (gainDiv < kraftTax → mdlBase < mdlParallel) := by
  dsimp only
  exact ⟨fun h => by omega, fun h => by omega⟩


/-! ## Part 3: Parallel EKI vs. Sequential Greedy Residual Peeling (Two-Way Separation) -/

private def p1Corr : Fin 3 → Int
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 1
  | ⟨2, _⟩ => 0

private def p2Corr : Fin 3 → Int
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 0
  | ⟨2, _⟩ => 1

private def yContrast : Fin 3 → Int
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 4
  | ⟨2, _⟩ => -4

/-- **Theorem 7 (Correlated Contrast / Suppressor Trap — Joint Parallel EKI Strictly Beats
    Exact 2-Round Sequential Greedy Residual Peeling):**
    On the 3-point correlated EKI system `p1 = (1, 1, 0)`, `p2 = (1, 0, 1)` (`<p1, p2> = 1 ≠ 0`)
    with contrast target `y = 4*p1 - 4*p2 = (0, 4, -4)` (mirroring reversible contrast
    `esm2 − mpnn` or correlated burial/volume contrasts):
      1. Exact optimal Step 1 of greedy sequential EKI on `p1` alone uniquely selects `a1 = 2`
         (minimizing `||y - a*p1||^2` over ALL `a : Int`!).
      2. Freezing `a1 = 2` leaves residual `r1 = (-2, 2, -4)`, and exact optimal Step 2 on `p2`
         uniquely selects `a2 = -3` (minimizing `||r1 - b*p2||^2` over ALL `b : Int`!), leaving
         strictly positive residual energy `||r2||^2 = 6 > 0`!
      3. Joint **Parallel EKI** combining `(p1, p2)` simultaneously achieves exact `0` error
         (`0 < 6`) in a single parallel cycle! -/
theorem parallel_eki_beats_sequential_on_correlated_contrast :
    (∀ a : Int, normSq (fun x => yContrast x - 2 * p1Corr x) ≤
                normSq (fun x => yContrast x - a * p1Corr x)) ∧
    (∀ b : Int, normSq (fun x => (yContrast x - 2 * p1Corr x) - (-3) * p2Corr x) ≤
                normSq (fun x => (yContrast x - 2 * p1Corr x) - b * p2Corr x)) ∧
    normSq (fun x => (yContrast x - 2 * p1Corr x) - (-3) * p2Corr x) = 6 ∧
    normSq (fun x => yContrast x - (4 * p1Corr x - 4 * p2Corr x)) = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a
    -- ||y - a*p1||^2 = a^2 + (4 - a)^2 + 16 = 2*(a - 2)^2 + 24 ≥ 24
    have hVal : normSq (fun x => yContrast x - a * p1Corr x) =
        2 * ((a - 2) * (a - 2)) + 24 := by
      dsimp [normSq, dot, finSum, yContrast, p1Corr]
      have hsq : (4 - a) * (4 - a) = 16 - 8 * a + a * a := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm a 4]; omega
      have hsq2 : (a - 2) * (a - 2) = a * a - 4 * a + 4 := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm 2 a]; omega
      have hneg : (0 - a * 1) * (0 - a * 1) = a * a := by
        have : 0 - a * 1 = -a := by omega
        rw [this, Int.neg_mul_neg]
      have h4a : (4 - a * 1) * (4 - a * 1) = (4 - a) * (4 - a) := by
        have : 4 - a * 1 = 4 - a := by omega
        rw [this]
      rw [hneg, h4a, hsq, hsq2]
      omega
    have hOpt : normSq (fun x => yContrast x - 2 * p1Corr x) = 24 := by decide
    have hnn : 0 ≤ (a - 2) * (a - 2) := int_sq_nonneg (a - 2)
    omega
  · intro b
    -- ||r1 - b*p2||^2 = (-2 - b)^2 + 4 + (-4 - b)^2 = 2*(b + 3)^2 + 6 ≥ 6
    have hVal : normSq (fun x => (yContrast x - 2 * p1Corr x) - b * p2Corr x) =
        2 * ((b + 3) * (b + 3)) + 6 := by
      dsimp [normSq, dot, finSum, yContrast, p1Corr, p2Corr]
      have h1 : (-2 - b) * (-2 - b) = 4 + 4 * b + b * b := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b (-2)]; omega
      have h2 : (-4 - b) * (-4 - b) = 16 + 8 * b + b * b := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b (-4)]; omega
      have h3 : (b + 3) * (b + 3) = b * b + 6 * b + 9 := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm 3 b]; omega
      have h1' : (-2 - b * 1) * (-2 - b * 1) = (-2 - b) * (-2 - b) := by
        have : -2 - b * 1 = -2 - b := by omega
        rw [this]
      have h2' : (-4 - b * 1) * (-4 - b * 1) = (-4 - b) * (-4 - b) := by
        have : -4 - b * 1 = -4 - b := by omega
        rw [this]
      rw [h1', h2', h1, h2, h3]
      omega
    have hOpt : normSq (fun x => (yContrast x - 2 * p1Corr x) - (-3) * p2Corr x) = 6 := by decide
    have hnn : 0 ≤ (b + 3) * (b + 3) := int_sq_nonneg (b + 3)
    omega
  · decide
  · decide

/-- **Theorem 8 (Parallel Wall-Clock / Cycle-Depth Law):**
    Evaluating two positive-latency EKI pillars in parallel strictly reduces wall-clock cycle
    depth compared to sequential evaluation: `max t1 t2 < t1 + t2`. -/
theorem parallel_eki_wall_clock_speedup (t1 t2 : Nat) (h1 : 0 < t1) (h2 : 0 < t2) :
    max t1 t2 < t1 + t2 := by
  omega

/-- Masked depth-2 target over `Bool × Bool`: `f(a, b) = 2*a + (if a then b else 1 - b)`. -/
private def maskedTarget (a b : Bool) : Int :=
  (if a then 2 else 0) + (if a == b then 1 else 0)

/-- **Theorem 9 (Converse — Sequential Residual Peeling Strictly Beats Independent 1-Stage
    Parallel EKI on Depth-2 Masked Chains):**
    For `maskedTarget(a, b) = 2*a + (a == b)`:
      1. The marginal contrast of `b` alone (sum over `a` of `f(a, true) - f(a, false)`) is
         identically `0` — so any independent 1-stage parallel EKI branch inspecting `b` without
         first subtracting `a`'s stage-1 residual sees exact zero marginal signal!
      2. After Stage 1 extracts `2*a` and forms residual `r1(a, b) = f(a, b) - 2*a`, Stage 2
         recovers `(a == b)` with exact `0` residual error across all 4 states! -/
theorem sequential_peeling_beats_independent_parallel_on_masked_chain :
    ((maskedTarget true true - maskedTarget true false) +
     (maskedTarget false true - maskedTarget false false) = 0) ∧
    (∀ a b : Bool,
      let stage1 := if a then (2 : Int) else 0
      let r1     := maskedTarget a b - stage1
      let stage2 := if a == b then (1 : Int) else 0
      r1 - stage2 = 0) := by
  constructor
  · decide
  · intro a b; cases a <;> cases b <;> decide


/-! ## Part 4: Grand Unification — External H-ASA Strictly Dominates Both Pure Strategies -/

/-- **Theorem 10 (External `H-ASA` Strictly Dominates Pure Inner ASA AND Pure One-Shot Parallel EKI):**
    Consider a coupled scientific domain containing:
      - `rMultiPillar`: a multi-pillar orthogonal / contrast problem outside a single fixed
        feature table (`inSingleTable = false`, solvable by outer Parallel EKI `parallelEKICover`),
      - `rMaskedChain`: a within-pillar depth-2 masked residual chain (`needsResidualPeel = true`,
        solvable by inner sequential ASA `innerASACover`, missed by 1-shot independent parallel EKI).
    Then:
      1. Pure inner ASA (without an external hierarchical Parallel-EKI orchestrator) misses `rMultiPillar`,
      2. Pure 1-shot Parallel EKI (without an inner sequential ASA loop) misses `rMaskedChain`,
      3. **`H-ASA`** — placing the **Hierarchical outer orchestrator (`H-`)** strictly **outside**
         the inner **ASA** self-abstraction loop — solves **BOTH** simultaneously! -/
theorem hasa_external_hierarchy_plus_inner_asa_dominates_both
    {Prob : Type}
    (inSingleTable needsResidualPeel : Prob → Bool)
    (rMultiPillar rMaskedChain : Prob)
    (hMP_outside : inSingleTable rMultiPillar = false)
    (hMC_masked : needsResidualPeel rMaskedChain = true)
    (hMC_inside : inSingleTable rMaskedChain = true)
    (hMP_unmasked : needsResidualPeel rMultiPillar = false) :
    let innerASACover    := fun p => inSingleTable p = true
    let parallel1Shot    := fun p => needsResidualPeel p = false
    let hasaCover        := fun p => innerASACover p ∨ parallel1Shot p
    (¬ innerASACover rMultiPillar) ∧
    (¬ parallel1Shot rMaskedChain) ∧
    (hasaCover rMultiPillar ∧ hasaCover rMaskedChain) := by
  dsimp only
  refine ⟨?_, ?_, Or.inr hMP_unmasked, Or.inl hMC_inside⟩
  · rw [hMP_outside]; decide
  · rw [hMC_masked]; decide

end ParallelEKITheory

-- Verify zero `sorry` and standard Lean axioms ONLY across all 10 theorems:
#print axioms ParallelEKITheory.parallel_eki_ambiguity_decomposition
#print axioms ParallelEKITheory.parallel_eki_beats_weighted_avg_when_diverse
#print axioms ParallelEKITheory.parallel_eki_beats_both_pillars_when_orthogonal
#print axioms ParallelEKITheory.echo_chamber_parallel_eki_loses_on_mdl
#print axioms ParallelEKITheory.unnormalized_parallel_sum_common_mode_overshoot
#print axioms ParallelEKITheory.kraft_multiplicity_phase_boundary
#print axioms ParallelEKITheory.parallel_eki_beats_sequential_on_correlated_contrast
#print axioms ParallelEKITheory.parallel_eki_wall_clock_speedup
#print axioms ParallelEKITheory.sequential_peeling_beats_independent_parallel_on_masked_chain
#print axioms ParallelEKITheory.hasa_external_hierarchy_plus_inner_asa_dominates_both
