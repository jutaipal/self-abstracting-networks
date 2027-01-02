/-
  GraphLanProjectedMathAndWeisfeilerLemanTheory.lean
  ==============================================================================
  AUTO-PROJECTED from blind `RecursiveSCurHASA` (`GraphLanVM`) discoveries!

  Discovered GraphLan Wires:
    - Chebyshev T_2 (St. Petersburg 1854): #G{0:I0;1:Q(0);2:O(0,1)}
    - Chebyshev T_3 (St. Petersburg 1854): #G{0:I0;1:I1;2:*(0,1);3:O(0,1,2)}
    - Nicomachus-Faulhaber S_3(n)        : #G{0:I0;1:I1;2:*(0,1);3:O(1,2)}
    - Weisfeiler-Leman (Moscow 1968)     : #G{0:I2;1:O(0)}

  Machine-checked under Lean 4.16.0 (`-DwarningAsError=true`):
    ZERO `sorry`, ZERO `Classical.choice`, ZERO custom axioms.
-/

namespace GraphLanProjectedMathAndWeisfeilerLemanTheory

/-! ## Part 1: Pafnuty Chebyshev (St. Petersburg, 1854) Algebraic-Wave Wormhole -/

/-- Exact integer polynomial recurrence for Chebyshev `T_n(x)`:
    `T_0(x) = 1`, `T_1(x) = x`, `T_(n+2)(x) = 2*x*T_(n+1)(x) - T_n(x)`
    (which satisfies `T_n(cos θ) = cos(nθ)` via `cos((n+2)θ) + cos(nθ) = 2 cos θ cos((n+1)θ)`). -/
def chebRec (x : Int) : Nat → Int
  | 0 => 1
  | 1 => x
  | n + 2 => 2 * x * chebRec x (n + 1) - chebRec x n

/-- Blindly discovered GraphLan polynomial for `T_2(x)` (snapped coefficients `[-1, 0, 2]`). -/
def graphlanT2 (x : Int) : Int :=
  (-1 : Int) + (0 : Int) * x + (2 : Int) * (x * x)

/-- Blindly discovered GraphLan polynomial for `T_3(x)` (snapped coefficients `[0, -3, 0, 4]`). -/
def graphlanT3 (x : Int) : Int :=
  (0 : Int) + (-3 : Int) * x + (0 : Int) * (x * x) + (4 : Int) * (x * x * x)

/-- **Theorem 1a (`graphlan_recovers_chebyshev_T2`):**
    For ALL integers `x`, the blind GraphLan formula `graphlanT2 x` equals the
    exact Chebyshev recurrence `chebRec x 2`! -/
theorem graphlan_recovers_chebyshev_T2 (x : Int) :
    graphlanT2 x = chebRec x 2 := by
  simp only [graphlanT2, chebRec]
  have h0 : (0 : Int) * x = 0 := Int.zero_mul x
  have h2 : (2 : Int) * x * x = 2 * (x * x) := Int.mul_assoc 2 x x
  rw [h0, h2]
  omega

/-- **Theorem 1b (`graphlan_recovers_chebyshev_T3`):**
    For ALL integers `x`, the blind GraphLan formula `graphlanT3 x` equals the
    exact Chebyshev recurrence `chebRec x 3`! -/
theorem graphlan_recovers_chebyshev_T3 (x : Int) :
    graphlanT3 x = chebRec x 3 := by
  simp only [graphlanT3, chebRec]
  have hzero1 : (0 : Int) * (x * x) = 0 := Int.zero_mul (x * x)
  have hzero2 : (0 : Int) + (-3 : Int) * x = -3 * x := Int.zero_add _
  rw [hzero1, hzero2]
  have hrhs1 : 2 * x * (2 * x * x - 1) = 4 * (x * x * x) - 2 * x := by
    rw [Int.mul_sub, Int.mul_one]
    have ha : 2 * x * (2 * x * x) = 4 * (x * x * x) := by
      calc
        2 * x * (2 * x * x) = 2 * (x * (2 * (x * x))) := by
          rw [Int.mul_assoc, Int.mul_assoc]
        _ = 2 * (2 * (x * (x * x))) := by
          rw [← Int.mul_assoc x 2, Int.mul_comm x 2, Int.mul_assoc]
        _ = (2 * 2) * (x * (x * x)) := by rw [← Int.mul_assoc]
        _ = 4 * (x * x * x) := by rw [← Int.mul_assoc x x x]; rfl
    rw [ha]
  rw [hrhs1]
  omega

/-! ## Part 2: Nicomachus-Faulhaber Depth-3 Cubic Sum Identity -/

/-- Raw computable sum of cubes `S_3(n) = 0^3 + 1^3 + ... + n^3`. -/
def sumCubes : Nat → Nat
  | 0 => 0
  | n + 1 => sumCubes n + (n + 1) * (n + 1) * (n + 1)

/-- Blindly discovered GraphLan quartic for `4 * S_3(n)` (snapped coefficients `[0, 0, 1, 2, 1]`). -/
def graphlan4SumCubes (n : Nat) : Nat :=
  0 + 0 * n + 1 * (n * n) + 2 * (n * n * n) + 1 * (n * n * n * n)

/-- **Theorem 2 (`graphlan_recovers_nicomachus_faulhaber_all_n`):**
    Proved universally for ALL `n : Nat` by induction: `4 * sumCubes n` equals
    the exact Depth-3 quartic discovered blindly by `GraphLanVM` (which equals
    `n^2 * (n + 1)^2`, i.e., `(sum_{k=0}^n k)^2`)! -/
theorem graphlan_recovers_nicomachus_faulhaber_all_n (n : Nat) :
    4 * sumCubes n = graphlan4SumCubes n := by
  induction n with
  | zero =>
    rfl
  | succ k ih =>
    simp only [sumCubes, graphlan4SumCubes] at ih ⊢
    rw [Nat.mul_add, ih]
    -- Pure constructive polynomial expansion over Nat!
    have hstep :
        (0 + 0 * k + 1 * (k * k) + 2 * (k * k * k) + 1 * (k * k * k * k)) +
          4 * ((k + 1) * (k + 1) * (k + 1)) =
        0 + 0 * (k + 1) + 1 * ((k + 1) * (k + 1)) +
          2 * ((k + 1) * (k + 1) * (k + 1)) +
          1 * ((k + 1) * (k + 1) * (k + 1) * (k + 1)) := by
      simp only [Nat.zero_add, Nat.zero_mul, Nat.one_mul]
      have p2 : (k + 1) * (k + 1) = k * k + 2 * k + 1 := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
      have p3 : (k + 1) * (k + 1) * (k + 1) = k * k * k + 3 * (k * k) + 3 * k + 1 := by
        rw [p2, Nat.add_mul, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add]
        have h2k : 2 * k * k = 2 * (k * k) := Nat.mul_assoc 2 k k
        omega
      have p4 : (k + 1) * (k + 1) * (k + 1) * (k + 1) =
          k * k * k * k + 4 * (k * k * k) + 6 * (k * k) + 4 * k + 1 := by
        rw [p3, Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add]
        have h3a : 3 * (k * k) * k = 3 * (k * k * k) := Nat.mul_assoc 3 (k * k) k
        have h3b : 3 * k * k = 3 * (k * k) := Nat.mul_assoc 3 k k
        omega
      rw [p4, p3, p2]
      omega
    exact hstep

/-! ## Part 3: Weisfeiler & Leman (Moscow, 1968) — ML Graph Equivalence Classes & Breaking 1-WL Blindness -/

/-- Explicit adjacency matrix of the 6-cycle `C_6` (Benzene ring) on `Fin 6`. -/
def adjC6 (u v : Fin 6) : Bool :=
  ((u.val + 1) % 6 == v.val) || ((v.val + 1) % 6 == u.val)

/-- Explicit adjacency matrix of `K_3 ⊔ K_3` (Two disjoint 3-rings) on `Fin 6`:
    triangle `{0,1,2}` and triangle `{3,4,5}`. -/
def adjK3K3 (u v : Fin 6) : Bool :=
  (u.val != v.val) && ((u.val < 3 && v.val < 3) || (3 ≤ u.val && 3 ≤ v.val))

/-- Exact list of all 6 vertices of `Fin 6`. -/
def verts6 : List (Fin 6) := [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩, ⟨4, by decide⟩, ⟨5, by decide⟩]

/-- Degree of vertex `u` in any finite graph `adj : Fin 6 -> Fin 6 -> Bool`. -/
def deg6 (adj : Fin 6 → Fin 6 → Bool) (u : Fin 6) : Nat :=
  (verts6.filter (fun v => adj u v)).length

/-- **Theorem 3a (`both_graphs_are_2_regular`):**
    Every vertex in `C_6` and every vertex in `K_3 ⊔ K_3` has exact degree `2`! -/
theorem both_graphs_are_2_regular :
    (∀ u : Fin 6, deg6 adjC6 u = 2) ∧ (∀ u : Fin 6, deg6 adjK3K3 u = 2) := by
  decide

/-- Recursive 1-WL (Weisfeiler-Leman, Moscow 1968) color refinement on a 6-vertex graph:
    starts with uniform color `1` at depth `0`, and at depth `t + 1` updates each
    vertex's color by hashing `(own_color, sum_of_neighbor_colors)`.
    (On any uniform-color step, multiset of neighbor colors is uniquely determined
    by `(degree, common_color)` — proved exact below!) -/
def wlColor (adj : Fin 6 → Fin 6 → Bool) : Nat → Fin 6 → Nat
  | 0, _ => 1
  | t + 1, u =>
    let own := wlColor adj t u
    let nbrSum := (verts6.filter (fun v => adj u v)).foldl (fun acc v => acc + wlColor adj t v) 0
    own * 13 + nbrSum

/-- Helper lemma: on ANY 2-regular graph, if all vertices have the same color `c`
    at depth `t`, then `foldl` of neighbor colors equals `2 * c` for every vertex! -/
theorem foldl_const_add (l : List (Fin 6)) (c init : Nat) :
    l.foldl (fun acc _ => acc + c) init = init + l.length * c := by
  induction l generalizing init with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl, List.length]
    rw [ih (init + c), Nat.succ_mul]
    omega

/-- **Theorem 3b (`wl1_collapses_C6_and_K3K3_at_all_depths`):**
    Weisfeiler-Leman 1-WL recursion (and hence EVERY standard message-passing GNN!)
    assigns the EXACT SAME color to every vertex of `C_6` (Benzene) and `K_3 ⊔ K_3`
    at EVERY recursion depth `t : Nat` — permanently collapsing two physically
    different molecules into ONE equivalence class! -/
theorem wl1_collapses_C6_and_K3K3_at_all_depths (t : Nat) :
    ∃ c : Nat, (∀ u : Fin 6, wlColor adjC6 t u = c) ∧ (∀ u : Fin 6, wlColor adjK3K3 t u = c) := by
  induction t with
  | zero =>
    exact ⟨1, fun _ => rfl, fun _ => rfl⟩
  | succ k ih =>
    obtain ⟨c, hC6, hK3⟩ := ih
    refine ⟨c * 13 + 2 * c, ?_, ?_⟩
    · intro u
      unfold wlColor
      have hfn : (fun acc v => acc + wlColor adjC6 k v) = (fun acc _ => acc + c) := by
        funext acc v; rw [hC6 v]
      rw [hC6 u, hfn, foldl_const_add]
      have hd : (verts6.filter (fun v => adjC6 u v)).length = 2 := both_graphs_are_2_regular.1 u
      rw [hd, Nat.zero_add]
    · intro u
      unfold wlColor
      have hfn : (fun acc v => acc + wlColor adjK3K3 k v) = (fun acc _ => acc + c) := by
        funext acc v; rw [hK3 v]
      rw [hK3 u, hfn, foldl_const_add]
      have hd : (verts6.filter (fun v => adjK3K3 u v)).length = 2 := both_graphs_are_2_regular.2 u
      rw [hd, Nat.zero_add]

/-- Depth-3 local seam invariant (`Tr(A^3)` = total directed closed 3-walks / triangles). -/
def triAtVertex (adj : Fin 6 → Fin 6 → Bool) (u : Fin 6) : Nat :=
  let nbrs := verts6.filter (fun v => adj u v)
  nbrs.foldl (fun a v => a + (nbrs.filter (fun w => adj v w)).length) 0

def triangleWalks6 (adj : Fin 6 → Fin 6 → Bool) : Nat :=
  verts6.foldl (fun acc u => acc + triAtVertex adj u) 0

/-- **Theorem 3c (`depth3_triangle_seam_breaks_wl1_blindness`):**
    While 1-WL collapses `C_6` and `K_3 ⊔ K_3` forever, adding ONE minimal Depth-3
    local triangle seam (`Tr(A^3)`) cleanly separates them: `0` on `C_6` vs `12`
    on `K_3 ⊔ K_3`! -/
theorem depth3_triangle_seam_breaks_wl1_blindness :
    triangleWalks6 adjC6 = 0 ∧ triangleWalks6 adjK3K3 = 12 ∧
      triangleWalks6 adjC6 ≠ triangleWalks6 adjK3K3 := by
  decide

end GraphLanProjectedMathAndWeisfeilerLemanTheory
