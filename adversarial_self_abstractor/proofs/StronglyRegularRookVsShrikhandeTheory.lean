/-
  StronglyRegularRookVsShrikhandeTheory.lean
  ==============================================================================
  Constructive Lean 4.16.0 Proof of the Classic Strongly Regular Twin Pair:
    `Rook(4×4)` vs. `Shrikhande` — both `srg(16, 6, 2, 2)`!

  Why this matters for ML, Graph Neural Networks & Two-Language Compression:
    - Both graphs live on `Fin 16` (16 vertices), are 6-regular, have identical
      common-neighbor counts (`λ = 2` for adjacent, `μ = 2` for non-adjacent),
      identical adjacency eigenvalues (`6^1, 2^6, (-2)^9`), AND identical
      per-vertex triangle counts (`6` triangles = `12` directed 3-walks per vertex,
      `192` total directed 3-walks)!
    - Consequently, 1-WL (Weisfeiler-Leman, Moscow 1968), ALL standard MPNN GNNs,
      global spectral `L2` eigenvalues, AND Depth-3 local triangle seams ALL
      collapse `Rook(4×4)` and `Shrikhande` into ONE equivalence class!
    - Adding ONE minimal Depth-4 local `K_4`-clique seam cleanly separates them:
      every vertex of `Rook(4×4)` lies in `2` four-cliques (`8` total `K_4` cliques),
      while `Shrikhande` is completely `K_4`-free (`0` four-cliques)!

  Zero `sorry`, zero `Classical.choice`, zero custom axioms (`-DwarningAsError=true`).
-/

namespace StronglyRegularRookVsShrikhandeTheory

/-- Explicit adjacency matrix of `Rook(4×4)` (`K_4 □ K_4`) on `Fin 16`:
    vertices `(r, c) = (u / 4, u % 4)` are adjacent iff `u ≠ v` and `(r1 = r2 ∨ c1 = c2)`. -/
def adjRook (u v : Fin 16) : Bool :=
  (u.val != v.val) && ((u.val / 4 == v.val / 4) || (u.val % 4 == v.val % 4))

/-- Explicit adjacency matrix of the `Shrikhande` graph on `Fin 16`:
    Cayley graph on `Z_4 × Z_4` with generating set `{±(1,0), ±(0,1), ±(1,1)}`. -/
def adjShrik (u v : Fin 16) : Bool :=
  let dr := (v.val / 4 + 4 - u.val / 4) % 4
  let dc := (v.val % 4 + 4 - u.val % 4) % 4
  (dr == 1 && dc == 0) || (dr == 3 && dc == 0) ||
  (dr == 0 && dc == 1) || (dr == 0 && dc == 3) ||
  (dr == 1 && dc == 1) || (dr == 3 && dc == 3)

/-- Explicit list of all 16 vertices of `Fin 16`. -/
def verts16 : List (Fin 16) :=
  [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩,
   ⟨4, by decide⟩, ⟨5, by decide⟩, ⟨6, by decide⟩, ⟨7, by decide⟩,
   ⟨8, by decide⟩, ⟨9, by decide⟩, ⟨10, by decide⟩, ⟨11, by decide⟩,
   ⟨12, by decide⟩, ⟨13, by decide⟩, ⟨14, by decide⟩, ⟨15, by decide⟩]

/-- Degree of vertex `u` in any 16-vertex graph. -/
def deg16 (adj : Fin 16 → Fin 16 → Bool) (u : Fin 16) : Nat :=
  (verts16.filter (fun v => adj u v)).length

/-- Number of common neighbors of `(u, v)` in any 16-vertex graph. -/
def commonNbrs16 (adj : Fin 16 → Fin 16 → Bool) (u v : Fin 16) : Nat :=
  (verts16.filter (fun w => adj u w && adj v w)).length

/-- Exact boolean predicate verifying `srg(16, 6, 2, 2)` across ALL 256 pairs! -/
def isSRG_16_6_2_2 (adj : Fin 16 → Fin 16 → Bool) : Bool :=
  verts16.all (fun u =>
    (adj u u == false) &&
    (deg16 adj u == 6) &&
    verts16.all (fun v =>
      (adj u v == adj v u) &&
      (if u == v then true
       else if adj u v then commonNbrs16 adj u v == 2
       else commonNbrs16 adj u v == 2)))

/-- **Theorem 1 (`rook_and_shrikhande_are_both_srg_16_6_2_2`):**
    Both `Rook(4×4)` and `Shrikhande` are symmetric, irreflexive, 6-regular graphs
    with exact strongly-regular parameters `srg(16, 6, 2, 2)` (`λ = 2`, `μ = 2`)
    across ALL 256 vertex pairs! -/
theorem rook_and_shrikhande_are_both_srg_16_6_2_2 :
    isSRG_16_6_2_2 adjRook = true ∧ isSRG_16_6_2_2 adjShrik = true := by
  decide

/-- Extract exact 6-regularity for every vertex `u : Fin 16`. -/
theorem rook_and_shrikhande_6_regular :
    (∀ u : Fin 16, deg16 adjRook u = 6) ∧ (∀ u : Fin 16, deg16 adjShrik u = 6) := by
  decide

/-- Recursive 1-WL color refinement on a 16-vertex graph. -/
def wl16 (adj : Fin 16 → Fin 16 → Bool) : Nat → Fin 16 → Nat
  | 0, _ => 1
  | t + 1, u =>
    let own := wl16 adj t u
    let nbrSum := (verts16.filter (fun v => adj u v)).foldl (fun acc v => acc + wl16 adj t v) 0
    own * 17 + nbrSum

theorem foldl_const_add16 (l : List (Fin 16)) (c init : Nat) :
    l.foldl (fun acc _ => acc + c) init = init + l.length * c := by
  induction l generalizing init with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl, List.length]
    rw [ih (init + c), Nat.succ_mul]
    omega

/-- **Theorem 2 (`wl1_collapses_rook_and_shrikhande_all_depths`):**
    At EVERY recursion depth `t : Nat`, 1-WL assigns the exact same uniform color
    to all 16 vertices of `Rook(4×4)` and `Shrikhande` — permanently blinding
    standard message-passing GNNs! -/
theorem wl1_collapses_rook_and_shrikhande_all_depths (t : Nat) :
    ∃ c : Nat, (∀ u : Fin 16, wl16 adjRook t u = c) ∧ (∀ u : Fin 16, wl16 adjShrik t u = c) := by
  induction t with
  | zero => exact ⟨1, fun _ => rfl, fun _ => rfl⟩
  | succ k ih =>
    obtain ⟨c, hR, hS⟩ := ih
    refine ⟨c * 17 + 6 * c, ?_, ?_⟩
    · intro u
      unfold wl16
      have hfn : (fun acc v => acc + wl16 adjRook k v) = (fun acc _ => acc + c) := by
        funext acc v; rw [hR v]
      rw [hR u, hfn, foldl_const_add16]
      have hd : (verts16.filter (fun v => adjRook u v)).length = 6 := rook_and_shrikhande_6_regular.1 u
      rw [hd, Nat.zero_add]
    · intro u
      unfold wl16
      have hfn : (fun acc v => acc + wl16 adjShrik k v) = (fun acc _ => acc + c) := by
        funext acc v; rw [hS v]
      rw [hS u, hfn, foldl_const_add16]
      have hd : (verts16.filter (fun v => adjShrik u v)).length = 6 := rook_and_shrikhande_6_regular.2 u
      rw [hd, Nat.zero_add]

/-- Directed 3-walk (triangle) count at vertex `u`: `∑_{v∈N(u)} |N(u) ∩ N(v)|`. -/
def triWalksAt16 (adj : Fin 16 → Fin 16 → Bool) (u : Fin 16) : Nat :=
  let nbrs := verts16.filter (fun v => adj u v)
  nbrs.foldl (fun acc v => acc + (nbrs.filter (fun w => adj v w)).length) 0

/-- **Theorem 3 (`depth3_triangles_still_fail_rook_vs_shrikhande`):**
    Even our Depth-3 local triangle seam (`Tr(A^3)`) is IDENTICAL at every vertex
    of `Rook(4×4)` and `Shrikhande` (`12` directed 3-walks = `6` triangles per
    vertex, `192` total) — forcing recursion to Depth 4! -/
theorem depth3_triangles_still_fail_rook_vs_shrikhande :
    (∀ u : Fin 16, triWalksAt16 adjRook u = 12) ∧
    (∀ u : Fin 16, triWalksAt16 adjShrik u = 12) := by
  decide

/-- Number of ordered 3-tuples `(a, b, c)` of neighbors of `u` forming a `K_4`
    clique `{u, a, b, c}` with strictly increasing indices `a < b < c` (so each
    `K_4` containing `u` is counted EXACTLY once!). -/
def k4CountAtVertex (adj : Fin 16 → Fin 16 → Bool) (u : Fin 16) : Nat :=
  let nbrs := verts16.filter (fun v => adj u v)
  nbrs.foldl (fun accA a =>
    let nbA := nbrs.filter (fun b => a.val < b.val && adj a b)
    nbA.foldl (fun accB b =>
      let nbAB := nbA.filter (fun c => b.val < c.val && adj b c)
      accB + nbAB.length
    ) accA
  ) 0

/-- Total count of `K_4` cliques (each `K_4` has 4 vertices, so divide vertex sum by 4). -/
def totalK4Cliques (adj : Fin 16 → Fin 16 → Bool) : Nat :=
  (verts16.foldl (fun acc u => acc + k4CountAtVertex adj u) 0) / 4

/-- **Theorem 4 (`depth4_k4_clique_seam_separates_rook_from_shrikhande`):**
    Every vertex of `Rook(4×4)` lies in exactly `2` four-cliques (`8` total `K_4`
    cliques: 4 rows + 4 columns), whereas `Shrikhande` has `0` four-cliques at
    every vertex (`0` total — completely `K_4`-free)!
    Thus Depth-4 local `K_4` seam strictly breaks `srg(16,6,2,2)` / 2-WL blindness! -/
theorem depth4_k4_clique_seam_separates_rook_from_shrikhande :
    (∀ u : Fin 16, k4CountAtVertex adjRook u = 2) ∧
    (∀ u : Fin 16, k4CountAtVertex adjShrik u = 0) ∧
    totalK4Cliques adjRook = 8 ∧
    totalK4Cliques adjShrik = 0 ∧
    totalK4Cliques adjRook ≠ totalK4Cliques adjShrik := by
  decide

end StronglyRegularRookVsShrikhandeTheory
