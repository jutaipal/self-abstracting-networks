/-
  HypersphereSubtraction.lean
  Machine-verified Lean 4.16.0 foundations for Signed Hypersphere-Subtraction
  Graph Algebra (HSS-GraphLang): noisy finite Math <-> Graph round-trip theory.

  Proves 13 theorems across four pillars with zero external dependencies and 0 sorry:
    A. Signed Hypersphere-Subtraction & Nerve-Graph Compilation / Red Plenty Pruning
    B. Noise Hypersphere Separation, Residual Peeling & Cycle-Witness Exclusion
    C. Falsification Multi-Lobe Non-Convexity (Why Greedy Averaging Fails)
    D. Finite-Graph Mass Conservation & Constructive Finite-Resolution Decidability
-/

namespace HSSGraphLang

/-! ### Metric Abstraction over Exact Finite / Integer-Scaled Coordinates -/

class MetricSpaceInt (X : Type) where
  dist : X → X → Int
  dist_nonneg : ∀ x y, 0 ≤ dist x y
  dist_self : ∀ x, dist x x = 0
  dist_symm : ∀ x y, dist x y = dist y x
  dist_triangle : ∀ x y z, dist x z ≤ dist x y + dist y z

open MetricSpaceInt

def inBall {X : Type} [MetricSpaceInt X] (c : X) (r : Int) (x : X) : Prop :=
  dist x c ≤ r

def inSub {X : Type} (A B : X → Prop) (x : X) : Prop :=
  A x ∧ ¬ B x

/-! ### Pillar A: Hypersphere Subtraction & Nerve-Graph Compilation / Pruning -/

/-- Theorem 1: Subtracting a hypersphere from itself yields the empty set. -/
theorem ball_sub_self_empty {X : Type} [MetricSpaceInt X] (c : X) (r : Int) :
    ∀ x, ¬ inSub (inBall c r) (inBall c r) x := by
  intro x h
  exact h.2 h.1

/-- Theorem 2: A concentric shell B(c, r2) \ B(c, r1) is strictly disjoint from B(c, r1). -/
theorem concentric_shell_disjoint_from_inner {X : Type} [MetricSpaceInt X]
    (c : X) (r1 r2 : Int) :
    ∀ x, inSub (inBall c r2) (inBall c r1) x → ¬ inBall c r1 x := by
  intro x h
  exact h.2

/-- Theorem 3: Exact telescoping partition of concentric hyperspheres. -/
theorem concentric_shell_partition {X : Type} [MetricSpaceInt X]
    (c : X) (r1 r2 : Int) (h12 : r1 ≤ r2) :
    ∀ x, inBall c r2 x ↔ (inBall c r1 x ∨ inSub (inBall c r2) (inBall c r1) x) := by
  intro x
  constructor
  · intro hx2
    by_cases hx1 : inBall c r1 x
    · exact Or.inl hx1
    · exact Or.inr ⟨hx2, hx1⟩
  · intro h
    cases h with
    | inl hx1 =>
      unfold inBall at *
      omega
    | inr hsub =>
      exact hsub.1

/-- Theorem 4: Absence of a nerve-graph edge (d(c1, c2) > r1 + r2) certifies disjoint balls. -/
theorem nerve_graph_no_edge_disjoint {X : Type} [MetricSpaceInt X]
    (c1 c2 : X) (r1 r2 : Int) (hfar : dist c1 c2 > r1 + r2) :
    ∀ x, ¬ (inBall c1 r1 x ∧ inBall c2 r2 x) := by
  intro x ⟨h1, h2⟩
  have htri : dist c1 c2 ≤ dist c1 x + dist x c2 := dist_triangle c1 x c2
  have hsym : dist c1 x = dist x c1 := dist_symm c1 x
  unfold inBall at h1 h2
  omega

/-- Theorem 5: Red Plenty nerve pruning of a non-overlapping negative ball is semantically exact. -/
theorem nerve_pruning_preserves_subtraction {X : Type} [MetricSpaceInt X]
    (c1 c2 : X) (r1 r2 : Int) (hfar : dist c1 c2 > r1 + r2) :
    ∀ x, inSub (inBall c1 r1) (inBall c2 r2) x ↔ inBall c1 r1 x := by
  intro x
  constructor
  · intro h; exact h.1
  · intro h1
    refine ⟨h1, ?_⟩
    intro h2
    exact nerve_graph_no_edge_disjoint c1 c2 r1 r2 hfar x ⟨h1, h2⟩

structure Ball (X : Type) where
  center : X
  radius : Int

structure SignedBallExpr (X : Type) where
  pos : List (Ball X)
  neg : List (Ball X)

def evalBallList {X : Type} [MetricSpaceInt X] (bs : List (Ball X)) (x : X) : Prop :=
  ∃ b ∈ bs, inBall b.center b.radius x

def evalExpr {X : Type} [MetricSpaceInt X] (e : SignedBallExpr X) (x : X) : Prop :=
  evalBallList e.pos x ∧ ¬ evalBallList e.neg x

/-- Nerve-graph edge predicate: two balls overlap in metric space iff d(c1,c2) ≤ r1 + r2. -/
def nerveEdge {X : Type} [MetricSpaceInt X] (b1 b2 : Ball X) : Prop :=
  dist b1.center b2.center ≤ b1.radius + b2.radius

instance decNerveEdge {X : Type} [MetricSpaceInt X] (b1 b2 : Ball X) :
    Decidable (nerveEdge b1 b2) :=
  inferInstanceAs (Decidable (dist b1.center b2.center ≤ b1.radius + b2.radius))

/-- Compiled Signed Nerve Graph: keeps only negative balls connected by a nerve edge
    to at least one positive support ball (Red Plenty exact nerve sparsification). -/
structure SignedNerveGraph (X : Type) where
  posNodes : List (Ball X)
  activeNegNodes : List (Ball X)

def hasPosNeighbor {X : Type} [MetricSpaceInt X] (pos : List (Ball X)) (bn : Ball X) : Bool :=
  pos.any (fun bp => decide (nerveEdge bp bn))

def compileToNerve {X : Type} [MetricSpaceInt X] (e : SignedBallExpr X) : SignedNerveGraph X :=
  { posNodes := e.pos
    activeNegNodes := e.neg.filter (hasPosNeighbor e.pos) }

def evalNerve {X : Type} [MetricSpaceInt X] (g : SignedNerveGraph X) (x : X) : Prop :=
  evalBallList g.posNodes x ∧ ¬ evalBallList g.activeNegNodes x

/-- Theorem 6: Exact Math -> Signed Nerve Graph -> Eval round-trip equivalence,
    including Red Plenty pruning of all disconnected negative balls. -/
theorem signed_nerve_compile_roundtrip {X : Type} [MetricSpaceInt X]
    (e : SignedBallExpr X) :
    ∀ x, evalNerve (compileToNerve e) x ↔ evalExpr e x := by
  intro x
  unfold evalNerve evalExpr compileToNerve
  simp only
  constructor
  · intro ⟨hpos, hneg_act⟩
    refine ⟨hpos, ?_⟩
    intro ⟨bn, hbn_mem, hbn_in⟩
    rcases hpos with ⟨bp, hbp_mem, hbp_in⟩
    have hedge : nerveEdge bp bn := by
      unfold nerveEdge
      have htri : dist bp.center bn.center ≤ dist bp.center x + dist x bn.center :=
        dist_triangle bp.center x bn.center
      have hsym : dist bp.center x = dist x bp.center := dist_symm bp.center x
      unfold inBall at hbp_in hbn_in
      omega
    have hfilt : hasPosNeighbor e.pos bn = true := by
      unfold hasPosNeighbor
      rw [List.any_eq_true]
      exact ⟨bp, hbp_mem, decide_eq_true hedge⟩
    have hmem_act : bn ∈ e.neg.filter (hasPosNeighbor e.pos) := by
      rw [List.mem_filter]
      exact ⟨hbn_mem, hfilt⟩
    exact hneg_act ⟨bn, hmem_act, hbn_in⟩
  · intro ⟨hpos, hneg⟩
    refine ⟨hpos, ?_⟩
    intro ⟨bn, hbn_act, hbn_in⟩
    rw [List.mem_filter] at hbn_act
    exact hneg ⟨bn, hbn_act.1, hbn_in⟩

/-! ### Pillar B: Noise Hypersphere Separation, Residual Peeling & Cycle-Witness Exclusion -/

/-- Theorem 7: Any true signal strictly outside 2*τ escapes the τ-noise hypersphere. -/
theorem signal_escapes_noise_ball {X : Type} [MetricSpaceInt X]
    (origin s y : X) (τ : Int)
    (hsig : dist s origin > 2 * τ)
    (hnoise : dist y s ≤ τ) :
    dist y origin > τ := by
  have htri : dist s origin ≤ dist s y + dist y origin := dist_triangle s y origin
  have hsym : dist s y = dist y s := dist_symm s y
  omega

/-- Theorem 8: Stopping residual peeling inside the τ-noise ball bounds noiseless model error by 2*τ. -/
theorem residual_in_noise_ball_bounds_error {X : Type} [MetricSpaceInt X]
    (s y yHat : X) (τ : Int)
    (hres : dist y yHat ≤ τ)
    (hnoise : dist y s ≤ τ) :
    dist s yHat ≤ 2 * τ := by
  have htri : dist s yHat ≤ dist s y + dist y yHat := dist_triangle s y yHat
  have hsym : dist s y = dist y s := dist_symm s y
  omega

/-- Path sum along consecutive vertices (u0 -> u1 -> ... -> uk). -/
def pathSum {V : Type} (f : V → V → Int) : V → List V → Int
  | _, [] => 0
  | u, v :: rest => f u v + pathSum f v rest

/-- Closed cycle sum u0 -> u1 -> ... -> uk -> u0. -/
def cycleSum {V : Type} (f : V → V → Int) : List V → Int
  | [] => 0
  | u :: rest => pathSum f u (rest ++ [u])

private theorem pathSum_exact_potential {V : Type} (phi : V → Int) :
    ∀ (u : V) (vs : List V) (w : V),
      pathSum (fun a b => phi b - phi a) u (vs ++ [w]) = phi w - phi u := by
  intro u vs w
  induction vs generalizing u with
  | nil =>
    simp [pathSum]
  | cons v rest ih =>
    simp only [List.cons_append, pathSum]
    rw [ih v]
    omega

private theorem pathSum_sub_bound {V : Type} (f g : V → V → Int) (δ : Nat)
    (hbd : ∀ a b, Int.natAbs (f a b - g a b) ≤ δ) :
    ∀ (u : V) (vs : List V),
      Int.natAbs (pathSum f u vs - pathSum g u vs) ≤ vs.length * δ := by
  intro u vs
  induction vs generalizing u with
  | nil =>
    simp [pathSum]
  | cons v rest ih =>
    simp only [pathSum, List.length_cons]
    have hstep : Int.natAbs (f u v - g u v) ≤ δ := hbd u v
    have hrest : Int.natAbs (pathSum f v rest - pathSum g v rest) ≤ rest.length * δ := ih v
    have hsplit :
        (f u v + pathSum f v rest) - (g u v + pathSum g v rest) =
        (f u v - g u v) + (pathSum f v rest - pathSum g v rest) := by omega
    rw [hsplit]
    have htri : Int.natAbs ((f u v - g u v) + (pathSum f v rest - pathSum g v rest)) ≤
        Int.natAbs (f u v - g u v) + Int.natAbs (pathSum f v rest - pathSum g v rest) :=
      Int.natAbs_add_le _ _
    have hmul : (rest.length + 1) * δ = rest.length * δ + δ := Nat.succ_mul rest.length δ
    omega

/-- Theorem 9: Exact Cycle-Witness Noise Bound — any scalar potential field corrupted by
    edgewise noise ≤ δ has cycle sum bounded by L * δ (where L is cycle length). -/
theorem cycle_curl_noise_lower_bound {V : Type}
    (f_obs : V → V → Int) (phi : V → Int) (δ : Nat)
    (hnoise : ∀ a b, Int.natAbs (f_obs a b - (phi b - phi a)) ≤ δ)
    (vs : List V) :
    Int.natAbs (cycleSum f_obs vs) ≤ vs.length * δ := by
  cases vs with
  | nil =>
    simp [cycleSum]
  | cons u rest =>
    simp only [cycleSum]
    have hzero : pathSum (fun a b => phi b - phi a) u (rest ++ [u]) = 0 := by
      rw [pathSum_exact_potential]
      omega
    have hbd := pathSum_sub_bound f_obs (fun a b => phi b - phi a) δ hnoise u (rest ++ [u])
    rw [hzero, Int.sub_zero] at hbd
    have hlen : (rest ++ [u]).length = (u :: rest).length := by simp
    rw [hlen] at hbd
    exact hbd

/-- Theorem 10: Constructive Cycle-Witness Exclusion — if observed cycle curl exceeds L * δ,
    NO scalar potential phi can explain the noisy graph within noise bound δ. -/
theorem cycle_witness_excludes_all_potentials {V : Type}
    (f_obs : V → V → Int) (δ : Nat) (vs : List V)
    (hcurl : Int.natAbs (cycleSum f_obs vs) > vs.length * δ) :
    ¬ ∃ phi : V → Int, ∀ a b, Int.natAbs (f_obs a b - (phi b - phi a)) ≤ δ := by
  intro ⟨phi, hphi⟩
  have hle := cycle_curl_noise_lower_bound f_obs phi δ hphi vs
  omega

/-! ### Pillar C: Falsification Multi-Lobe Non-Convexity -/

instance instMetricIntLine : MetricSpaceInt Int where
  dist a b := Int.ofNat (Int.natAbs (a - b))
  dist_nonneg a b := Int.ofNat_zero_le (Int.natAbs (a - b))
  dist_self x := by simp
  dist_symm x y := by
    dsimp only
    have h : Int.natAbs (x - y) = Int.natAbs (y - x) := by
      have hneg : x - y = -(y - x) := by omega
      rw [hneg, Int.natAbs_neg]
    exact congrArg Int.ofNat h
  dist_triangle x y z := by
    dsimp only
    have hsplit : x - z = (x - y) + (y - z) := by omega
    have hle : Int.natAbs ((x - y) + (y - z)) ≤ Int.natAbs (x - y) + Int.natAbs (y - z) :=
      Int.natAbs_add_le _ _
    rw [hsplit]
    simp only [Int.ofNat_eq_coe]
    exact_mod_cast hle

/-- Theorem 11: Subtracting an exclusion ball B(0, 1) from B(0, 3) creates two surviving lobes
    (-2 and +2) whose midpoint 0 lies strictly OUTSIDE the surviving version space — proving
    why greedy point averaging fails after falsification and HASA must track separate lobes. -/
theorem hypersphere_subtraction_creates_two_lobes :
    let S : Int → Prop := inSub (inBall (0 : Int) 3) (inBall (0 : Int) 1)
    S (-2) ∧ S 2 ∧ ¬ S (((-2 : Int) + 2) / 2) := by
  dsimp only [inSub, inBall, dist]
  decide

/-! ### Pillar D: Finite-Graph Conservation & Constructive Finite-Resolution Decidability -/

def sumFin {n : Nat} (f : Fin n → Int) : Int :=
  (List.finRange n).foldl (fun acc i => acc + f i) 0

private theorem foldl_add_shift {α : Type} (xs : List α) (f : α → Int) (init : Int) :
    xs.foldl (fun acc a => acc + f a) init = init + xs.foldl (fun acc a => acc + f a) 0 := by
  induction xs generalizing init with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [ih (init + f x), ih (f x)]
    omega

private theorem foldl_add_add {α : Type} (xs : List α) (f g : α → Int) :
    xs.foldl (fun acc a => acc + (f a + g a)) 0 =
    xs.foldl (fun acc a => acc + f a) 0 + xs.foldl (fun acc a => acc + g a) 0 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift rest (fun a => f a + g a) (f x + g x)]
    rw [foldl_add_shift rest f (f x)]
    rw [foldl_add_shift rest g (g x)]
    rw [ih]
    omega

private theorem foldl_zero {α : Type} (xs : List α) (f : α → Int) (hz : ∀ a, f a = 0) :
    xs.foldl (fun acc a => acc + f a) 0 = 0 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.foldl_cons, hz x, Int.zero_add]
    exact ih

private theorem foldl_swap {α β : Type} (xs : List α) (ys : List β) (F : α → β → Int) :
    xs.foldl (fun acc a => acc + ys.foldl (fun acc2 b => acc2 + F a b) 0) 0 =
    ys.foldl (fun acc2 b => acc2 + xs.foldl (fun acc a => acc + F a b) 0) 0 := by
  induction xs with
  | nil =>
    simp only [List.foldl_nil]
    symm
    exact foldl_zero ys (fun _ => 0) (fun _ => rfl)
  | cons x rest ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift rest (fun a => ys.foldl (fun acc2 b => acc2 + F a b) 0)]
    rw [ih]
    have hrhs :
        ys.foldl (fun acc2 b => acc2 + (rest.foldl (fun acc a => acc + F a b) (F x b))) 0 =
        ys.foldl (fun acc2 b => acc2 + (F x b + rest.foldl (fun acc a => acc + F a b) 0)) 0 := by
      congr 1
      funext acc2 b
      rw [foldl_add_shift rest (fun a => F a b) (F x b)]
    rw [hrhs, foldl_add_add ys (fun b => F x b) (fun b => rest.foldl (fun acc a => acc + F a b) 0)]

/-- Theorem 12: Exact Finite-Graph Mass Conservation — for any antisymmetric edge flux
    J(i, j) + J(j, i) = 0 on a finite graph of n nodes, total divergence ∑_i ∑_j J(i, j) = 0. -/
theorem antisymmetric_flux_conserves_total_mass {n : Nat} (J : Fin n → Fin n → Int)
    (hanti : ∀ i j, J i j + J j i = 0) :
    sumFin (fun i => sumFin (fun j => J i j)) = 0 := by
  unfold sumFin
  dsimp only
  have hswap :
      (List.finRange n).foldl (fun acc i => acc + (List.finRange n).foldl (fun acc2 j => acc2 + J i j) 0) 0 =
      (List.finRange n).foldl (fun acc j => acc + (List.finRange n).foldl (fun acc2 i => acc2 + J i j) 0) 0 :=
    foldl_swap (List.finRange n) (List.finRange n) J
  have hsum :
      (List.finRange n).foldl (fun acc i => acc + (List.finRange n).foldl (fun acc2 j => acc2 + J i j) 0) 0 +
      (List.finRange n).foldl (fun acc i => acc + (List.finRange n).foldl (fun acc2 j => acc2 + J j i) 0) 0 = 0 := by
    rw [← foldl_add_add]
    have hinner : ∀ i,
        (List.finRange n).foldl (fun acc2 j => acc2 + J i j) 0 +
        (List.finRange n).foldl (fun acc2 j => acc2 + J j i) 0 = 0 := by
      intro i
      rw [← foldl_add_add]
      exact foldl_zero (List.finRange n) (fun j => J i j + J j i) (fun j => hanti i j)
    exact foldl_zero (List.finRange n) _ hinner
  omega

/-- Decidable membership for any signed hypersphere-subtraction expression. -/
def decEvalBallListAux {X : Type} [MetricSpaceInt X] (x : X) :
    (bs : List (Ball X)) → Decidable (evalBallList bs x)
  | [] => isFalse (by intro ⟨b, hb, _⟩; cases hb)
  | b :: rest =>
    match inferInstanceAs (Decidable (dist x b.center ≤ b.radius)), decEvalBallListAux x rest with
    | isTrue h1, _ => isTrue ⟨b, List.Mem.head rest, h1⟩
    | isFalse _, isTrue hrest =>
      isTrue (by
        rcases hrest with ⟨b', hb', hin⟩
        exact ⟨b', List.Mem.tail b hb', hin⟩)
    | isFalse h1, isFalse hrest =>
      isFalse (by
        intro ⟨b', hb', hin⟩
        cases hb' with
        | head => exact h1 hin
        | tail _ hmem => exact hrest ⟨b', hmem, hin⟩)

instance decEvalBallList {X : Type} [MetricSpaceInt X] (bs : List (Ball X)) (x : X) :
    Decidable (evalBallList bs x) :=
  decEvalBallListAux x bs

instance decEvalExpr {X : Type} [MetricSpaceInt X] (e : SignedBallExpr X) (x : X) :
    Decidable (evalExpr e x) := by
  unfold evalExpr
  exact inferInstance

private def decForallList {α : Type} (P : α → Prop) [DecidablePred P] :
    (xs : List α) → Decidable (∀ x ∈ xs, P x)
  | [] => isTrue (by intro x hx; cases hx)
  | a :: rest =>
    match inferInstanceAs (Decidable (P a)), decForallList P rest with
    | isTrue ha, isTrue hrest =>
      isTrue (by
        intro x hx
        cases hx with
        | head => exact ha
        | tail _ hm => exact hrest x hm)
    | isFalse ha, _ =>
      isFalse (fun h => ha (h a (List.Mem.head rest)))
    | _, isFalse hrest =>
      isFalse (fun h => hrest (fun x hx => h x (List.Mem.tail a hx)))

private def allFins : (n : Nat) → List (Fin n)
  | 0 => []
  | n + 1 => ⟨0, Nat.zero_lt_succ n⟩ :: (allFins n).map Fin.succ

private theorem mem_allFins : ∀ {n : Nat} (x : Fin n), x ∈ allFins n
  | 0, x => Fin.elim0 x
  | n + 1, ⟨0, _⟩ => List.Mem.head _
  | n + 1, ⟨k + 1, hk⟩ => by
    apply List.Mem.tail
    exact List.mem_map.mpr ⟨⟨k, Nat.lt_of_succ_lt_succ hk⟩, mem_allFins _, rfl⟩

/-- Theorem 13: Constructive Finite-Resolution Decidability — on any finite domain Fin n,
    semantic equivalence between arbitrary signed hypersphere-subtraction expressions
    is constructively decidable (no Rice/Turing barrier on bounded finite-resolution grids). -/
def finite_ball_algebra_equiv_decidable {n : Nat} [MetricSpaceInt (Fin n)]
    (e1 e2 : SignedBallExpr (Fin n)) :
    Decidable (∀ x : Fin n, evalExpr e1 x ↔ evalExpr e2 x) :=
  match decForallList (fun x : Fin n => evalExpr e1 x ↔ evalExpr e2 x) (allFins n) with
  | isTrue h => isTrue (fun x => h x (mem_allFins x))
  | isFalse h => isFalse (fun hall => h (fun x _ => hall x))

end HSSGraphLang
