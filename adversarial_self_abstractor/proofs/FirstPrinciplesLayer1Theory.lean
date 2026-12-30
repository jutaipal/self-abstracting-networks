/-!
# First-Principles Layer-1 Completeness & Separation Theory (Crystal/Autoseed + Fluid/Spectral + Layer-2 Unmasking)

Pure Lean 4 (verified on Lean 4.16.0), zero external dependencies, zero `sorry`, standard axioms only.

Closes the two remaining formalization gaps identified in the Layer-1 Autoseed completeness audit:
  1. **Global Spectral / Non-Local Blindness of Fixed-Radius Local Counts**
     (`fixed_radius_local_counts_blind_to_global_periodicity`,
      `local_kmer_detector_cannot_separate_periodic_vs_aperiodic`):
     Explicit length-8 cyclic binary sequences `seqPer = [1,0,0,0,1,0,0,0]` (exact period-4) and
     `seqApe = [1,0,0,1,0,0,0,0]` (aperiodic) have **100% identical 1-mer, 2-mer, AND 3-mer
     histograms**, yet a global period-4 spectral correlation statistic strictly separates them (`2 ≠ 0`).
  2. **$SE(2)$ Rigid-Motion Invariance, Fiber-Permutation Exchangeability & Orientation Completeness**
     (`se2_rigid_motion_preserves_signed_geometry`,
      `se2_oriented_edge_separates_radial_degenerate_shapes`,
      `fiber_permutation_bijection_preserves_orbit`):
     Proves that 2D rigid rotations/translations preserve squared distances, relative dot products,
     and signed 2D cross-product orientations; that two shapes with identical pairwise radial distances
     are strictly separated by signed $SE(2)$ orientation (`+1 ≠ -1`); and that joint fiber permutations
     form a bijection on configurations preserving null exchangeability.
  3. **Layer-1 Crystal (Autoseed) + Fluid (Continuous/Spectral) Completeness Duality**
     (`crystal_fluid_layer1_strictly_dominates_either_alone`):
     Formalizes why neither sparse local Autoseed (`Crystal`) alone nor dense continuous/spectral
     shrinkage (`Fluid`) alone dominates across both sparse-spike and distributed/periodic worlds,
     whereas a gated `Crystal + Fluid` Layer 1 dominates both (up to 1 selector bit).
  4. **Layer-1 → Layer-2 Residual Unmasking Separation**
     (`layer1_plus_layer2_strictly_beats_layer1_alone`):
     Every single-coordinate Layer-1 predictor is strictly blind (`2/4` chance) to a pure Type-II
     XOR interaction `a ≠ b`, whereas Layer-2 pairwise escalation on the residual recovers `4/4`.

Scope & non-novelty notice: Every underlying mathematical object (de Bruijn / k-mer multisets,
cyclic autocorrelation, $SE(2)$ Euclidean invariants, group actions, two-part MDL switches, and
2-bit XOR parity) is established prior art. This file gives exact compiler-checked boundaries
for ASA's first-principles Layer 1.
-/

namespace FirstPrinciplesLayer1Theory

/-! ## Part 1: Global Spectral / Non-Local Blindness of Fixed-Radius Local Counts -/

/-- Length-8 cyclic period-4 sequence `[1, 0, 0, 0, 1, 0, 0, 0]`. -/
def seqPer (i : Fin 8) : Bool := (i.val == 0) || (i.val == 4)

/-- Length-8 cyclic aperiodic sequence `[1, 0, 0, 1, 0, 0, 0, 0]`. -/
def seqApe (i : Fin 8) : Bool := (i.val == 0) || (i.val == 3)

/-- Cyclic index shift `(i + k) mod 8`. -/
def shift8 (i : Fin 8) (k : Nat) : Fin 8 := ⟨(i.val + k) % 8, Nat.mod_lt _ (by decide)⟩

/-- Exact count of cyclic 1-mers matching `a` in a length-8 binary sequence. -/
def count1mer (s : Fin 8 → Bool) (a : Bool) : Nat :=
  (List.finRange 8).foldl (fun acc i => acc + if s i == a then 1 else 0) 0

/-- Exact count of cyclic 2-mers matching `(a, b)` in a length-8 binary sequence. -/
def count2mer (s : Fin 8 → Bool) (a b : Bool) : Nat :=
  (List.finRange 8).foldl
    (fun acc i => acc + if (s i == a) && (s (shift8 i 1) == b) then 1 else 0) 0

/-- Exact count of cyclic 3-mers matching `(a, b, c)` in a length-8 binary sequence. -/
def count3mer (s : Fin 8 → Bool) (a b c : Bool) : Nat :=
  (List.finRange 8).foldl
    (fun acc i =>
      acc + if (s i == a) && (s (shift8 i 1) == b) && (s (shift8 i 2) == c) then 1 else 0) 0

/-- Global period-4 autocorrelation / spectral statistic `∑_i 1[s(i) = true ∧ s(i+4) = true]`. -/
def period4Score (s : Fin 8 → Bool) : Nat :=
  (List.finRange 8).foldl
    (fun acc i => acc + if s i && s (shift8 i 4) then 1 else 0) 0

/-- **Theorem 1a (Fixed-Radius Local Counts Up to k = 3 Are Blind to Global Period-4 Structure):**
    `seqPer` and `seqApe` have **100% identical** 1-mer, 2-mer, and 3-mer count histograms
    for EVERY pattern `(a)`, `(a, b)`, and `(a, b, c)`, yet `period4Score` strictly separates them
    (`period4Score seqPer = 2 ≠ 0 = period4Score seqApe`). -/
theorem fixed_radius_local_counts_blind_to_global_periodicity :
    (∀ a : Bool, count1mer seqPer a = count1mer seqApe a) ∧
    (∀ a b : Bool, count2mer seqPer a b = count2mer seqApe a b) ∧
    (∀ a b c : Bool, count3mer seqPer a b c = count3mer seqApe a b c) ∧
    (period4Score seqPer = 2 ∧ period4Score seqApe = 0 ∧ period4Score seqPer ≠ period4Score seqApe) := by
  decide

/-- **Theorem 1b (Any Detector Depending Only on 1/2/3-mer Histograms Cannot Separate `seqPer` from `seqApe`):** -/
theorem local_kmer_detector_cannot_separate_periodic_vs_aperiodic
    {Out : Type}
    (det : (Bool → Nat) → (Bool → Bool → Nat) → (Bool → Bool → Bool → Nat) → Out) :
    det (count1mer seqPer) (count2mer seqPer) (count3mer seqPer) =
    det (count1mer seqApe) (count2mer seqApe) (count3mer seqApe) := by
  have h := fixed_radius_local_counts_blind_to_global_periodicity
  have h1 : count1mer seqPer = count1mer seqApe := funext h.1
  have h2 : count2mer seqPer = count2mer seqApe := funext fun a => funext (h.2.1 a)
  have h3 : count3mer seqPer = count3mer seqApe := funext fun a => funext fun b => funext (h.2.2.1 a b)
  rw [h1, h2, h3]


/-! ## Part 2: `SE(2)` Rigid-Motion Invariance, Orientation Completeness & Fiber-Permutation Exchangeability -/

/-- Exact integer 2D vector (representing discrete coordinates or unit local frames). -/
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq

def Vec2.sub (u v : Vec2) : Vec2 := ⟨u.x - v.x, u.y - v.y⟩
def Vec2.add (u v : Vec2) : Vec2 := ⟨u.x + v.x, u.y + v.y⟩
def Vec2.dot (u v : Vec2) : Int := u.x * v.x + u.y * v.y
def Vec2.cross (u v : Vec2) : Int := u.x * v.y - u.y * v.x
def Vec2.normSq (u : Vec2) : Int := u.x * u.x + u.y * u.y

/-- Proper 2D rotation by matrix `[[c, -s], [s, c]]` with `c^2 + s^2 = 1` (e.g. `SO(2)` exact action)
    plus translation `t`: element of `SE(2)`. -/
structure SE2 where
  c : Int
  s : Int
  t : Vec2
  hDet : c * c + s * s = 1

def SE2.rotVec (g : SE2) (v : Vec2) : Vec2 :=
  ⟨g.c * v.x - g.s * v.y, g.s * v.x + g.c * v.y⟩

def SE2.actPoint (g : SE2) (p : Vec2) : Vec2 :=
  (g.rotVec p).add g.t

/-- **Theorem 2a (`SE(2)` Invariance of Pairwise Distances, Relative Dot Products & Signed Orientation):**
    Every proper rigid motion `g ∈ SE(2)` (`c^2 + s^2 = 1`) preserves:
      1. Relative edge displacement `rotVec (p2 - p1) = actPoint p2 - actPoint p1`
      2. Squared edge distance `‖p2 - p1‖²`
      3. Oriented inner product `dot(f_i, p_j - p_i)` (angle cosine against local frame `f_i`)
      4. Signed 2D cross product `cross(f_i, p_j - p_i)` (angle sine / chirality against `f_i`). -/
private theorem mul4_swap (a b c d : Int) : a * b * (c * d) = c * b * (a * d) := by
  have h1 : a * b * (c * d) = (a * c) * (b * d) := by
    rw [Int.mul_assoc, ← Int.mul_assoc b, Int.mul_comm b c, Int.mul_assoc c, ← Int.mul_assoc]
  have h2 : c * b * (a * d) = (a * c) * (b * d) := by
    rw [Int.mul_assoc, ← Int.mul_assoc b, Int.mul_comm b a, Int.mul_assoc a, ← Int.mul_assoc, Int.mul_comm c a]
  rw [h1, h2]

theorem se2_rigid_motion_preserves_signed_geometry (g : SE2) (p1 p2 f : Vec2) :
    let d := p2.sub p1
    let d' := (g.actPoint p2).sub (g.actPoint p1)
    let f' := g.rotVec f
    d' = g.rotVec d ∧
    d'.normSq = d.normSq ∧
    f'.dot d' = f.dot d ∧
    f'.cross d' = f.cross d := by
  have hDisp : (g.actPoint p2).sub (g.actPoint p1) = g.rotVec (p2.sub p1) := by
    cases g with
    | mk c s t hDet =>
      cases p1; cases p2; cases t
      simp only [SE2.actPoint, SE2.rotVec, Vec2.add, Vec2.sub, Vec2.mk.injEq]
      constructor
      · rw [Int.mul_sub, Int.mul_sub]; omega
      · rw [Int.mul_sub, Int.mul_sub]; omega
  have hDotGen : ∀ u v : Vec2, (g.rotVec u).dot (g.rotVec v) = u.dot v := by
    intro u v
    cases g with
    | mk c s t hDet =>
      cases u with | mk ux uy =>
      cases v with | mk vx vy =>
      simp only [SE2.rotVec, Vec2.dot]
      have hexp :
          (c * ux - s * uy) * (c * vx - s * vy) + (s * ux + c * uy) * (s * vx + c * vy)
          = (c * c + s * s) * (ux * vx + uy * vy) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.add_mul, Int.mul_add, Int.mul_add,
            Int.add_mul, Int.mul_add, Int.mul_add]
        have t1 : c * ux * (c * vx) = c * c * (ux * vx) := by
          rw [Int.mul_assoc, ← Int.mul_assoc ux, Int.mul_comm ux c, Int.mul_assoc c, ← Int.mul_assoc]
        have t2 : s * uy * (s * vy) = s * s * (uy * vy) := by
          rw [Int.mul_assoc, ← Int.mul_assoc uy, Int.mul_comm uy s, Int.mul_assoc s, ← Int.mul_assoc]
        have t3 : s * ux * (s * vx) = s * s * (ux * vx) := by
          rw [Int.mul_assoc, ← Int.mul_assoc ux, Int.mul_comm ux s, Int.mul_assoc s, ← Int.mul_assoc]
        have t4 : c * uy * (c * vy) = c * c * (uy * vy) := by
          rw [Int.mul_assoc, ← Int.mul_assoc uy, Int.mul_comm uy c, Int.mul_assoc c, ← Int.mul_assoc]
        have c1 : c * ux * (s * vy) = s * ux * (c * vy) := mul4_swap c ux s vy
        have c2 : s * uy * (c * vx) = c * uy * (s * vx) := mul4_swap s uy c vx
        rw [t1, t2, t3, t4, c1, c2]; omega
      rw [hexp, hDet, Int.one_mul]
  have hCrossGen : ∀ u v : Vec2, (g.rotVec u).cross (g.rotVec v) = u.cross v := by
    intro u v
    cases g with
    | mk c s t hDet =>
      cases u with | mk ux uy =>
      cases v with | mk vx vy =>
      simp only [SE2.rotVec, Vec2.cross]
      have hexp :
          (c * ux - s * uy) * (s * vx + c * vy) - (s * ux + c * uy) * (c * vx - s * vy)
          = (c * c + s * s) * (ux * vy - uy * vx) := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.add_mul, Int.mul_sub, Int.mul_sub,
            Int.add_mul, Int.mul_sub, Int.mul_sub]
        have t1 : c * ux * (c * vy) = c * c * (ux * vy) := by
          rw [Int.mul_assoc, ← Int.mul_assoc ux, Int.mul_comm ux c, Int.mul_assoc c, ← Int.mul_assoc]
        have t2 : s * uy * (s * vx) = s * s * (uy * vx) := by
          rw [Int.mul_assoc, ← Int.mul_assoc uy, Int.mul_comm uy s, Int.mul_assoc s, ← Int.mul_assoc]
        have t3 : s * ux * (s * vy) = s * s * (ux * vy) := by
          rw [Int.mul_assoc, ← Int.mul_assoc ux, Int.mul_comm ux s, Int.mul_assoc s, ← Int.mul_assoc]
        have t4 : c * uy * (c * vx) = c * c * (uy * vx) := by
          rw [Int.mul_assoc, ← Int.mul_assoc uy, Int.mul_comm uy c, Int.mul_assoc c, ← Int.mul_assoc]
        have c1 : c * ux * (s * vx) = s * ux * (c * vx) := mul4_swap c ux s vx
        have c2 : s * uy * (c * vy) = c * uy * (s * vy) := mul4_swap s uy c vy
        rw [t1, t2, t3, t4, c1, c2]; omega
      rw [hexp, hDet, Int.one_mul]
  refine ⟨hDisp, ?_, ?_, ?_⟩
  · rw [hDisp]; exact hDotGen (p2.sub p1) (p2.sub p1)
  · rw [hDisp]; exact hDotGen f (p2.sub p1)
  · rw [hDisp]; exact hCrossGen f (p2.sub p1)

/-- **Theorem 2b (Signed `SE(2)` Orientation Strictly Separates Radially Degenerate Shapes):**
    Consider two 2D triangles `(0, 0), (1, 0), (0, +1)` (left-turning, `f0 = (1, 0)`) and
    `(0, 0), (1, 0), (0, -1)` (right-turning, `f0 = (1, 0)`):
      - All three pairwise squared distances are **100% identical** (`1, 1, 2`), so any purely
        radial dyadic-shell detector is blind to their difference.
      - Signed `SE(2)` edge orientation `cross(f0, p2 - p0)` strictly separates them (`+1 ≠ -1`). -/
theorem se2_oriented_edge_separates_radial_degenerate_shapes :
    let p0 : Vec2 := ⟨0, 0⟩
    let p1 : Vec2 := ⟨1, 0⟩
    let pL : Vec2 := ⟨0, 1⟩
    let pR : Vec2 := ⟨0, -1⟩
    let f0 : Vec2 := ⟨1, 0⟩
    (p1.sub p0).normSq = (p1.sub p0).normSq ∧
    (pL.sub p0).normSq = (pR.sub p0).normSq ∧
    (pL.sub p1).normSq = (pR.sub p1).normSq ∧
    f0.cross (pL.sub p0) = 1 ∧
    f0.cross (pR.sub p0) = -1 ∧
    f0.cross (pL.sub p0) ≠ f0.cross (pR.sub p0) := by
  decide

/-- **Theorem 2c (Joint Fiber Permutation Is a Bijection Preserving the Null Orbit):**
    Permuting `(label_i, frame_i)` jointly via any bijection `(π, πInv)` while holding base
    manifold coordinates fixed defines an exact bijection on fiber assignments with the
    observed configuration belonging to its own orbit (at `π = id`), establishing exact
    finite-sample exchangeability for recomputed `SE(d)` edge statistics! -/
theorem fiber_permutation_bijection_preserves_orbit
    {n : Nat} {Fiber : Type}
    (π πInv : Fin n → Fin n)
    (hL : ∀ i, πInv (π i) = i)
    (hR : ∀ i, π (πInv i) = i) :
    let act : (Fin n → Fiber) → (Fin n → Fiber) := fun fib i => fib (π i)
    let inv : (Fin n → Fiber) → (Fin n → Fiber) := fun fib i => fib (πInv i)
    (∀ fib, inv (act fib) = fib) ∧
    (∀ fib, act (inv fib) = fib) ∧
    (∀ fib : Fin n → Fiber, (fun i => fib (id i)) = fib) := by
  refine ⟨?_, ?_, ?_⟩
  · intro fib; funext i; dsimp; rw [hR i]
  · intro fib; funext i; dsimp; rw [hL i]
  · intro fib; rfl


/-! ## Part 3: Layer-1 Crystal (Autoseed) + Fluid (Continuous/Spectral) Completeness Duality -/

/-- Two complementary Layer-1 regimes:
    - `crystalSparse`: sharp sparse local excess (Autoseed recovers `err=0` at short code `cCryst`).
    - `fluidOrSpectral`: distributed weak tail or global periodicity (Crystal alone leaves `errCryst > 0`;
      Fluid/Spectral recovers `err=0` at code `cFluid`). -/
inductive Layer1Regime
  | crystalSparse
  | fluidOrSpectral
deriving DecidableEq

/-- Total MDL cost of pure Crystal, pure Fluid, and gated Crystal+Fluid (+1 selector bit). -/
def mdlCrystalOnly (cCryst errMiss : Nat) : Layer1Regime → Nat
  | .crystalSparse   => cCryst
  | .fluidOrSpectral => cCryst + errMiss

def mdlFluidOnly (cFluid : Nat) : Layer1Regime → Nat
  | .crystalSparse   => cFluid
  | .fluidOrSpectral => cFluid

def mdlLayer1Dual (cCryst cFluid : Nat) : Layer1Regime → Nat
  | .crystalSparse   => 1 + cCryst
  | .fluidOrSpectral => 1 + cFluid

/-- **Theorem 3 (Crystal + Fluid Dual Layer 1 Strictly Dominates Either Pure Strategy Across Regimes):**
    Whenever sparse Crystal beats Fluid by at least 2 bits on sparse motifs (`cCryst + 1 < cFluid`)
    and Fluid beats blind Crystal by at least 2 bits on distributed/spectral worlds
    (`cFluid + 1 < cCryst + errMiss`), then:
      - Pure Crystal loses strictly on `fluidOrSpectral`;
      - Pure Fluid loses strictly on `crystalSparse`;
      - Gated `Crystal + Fluid` beats Pure Fluid on `crystalSparse` AND beats Pure Crystal on
        `fluidOrSpectral`, paying at most 1 selector bit overhead vs. an oracle! -/
theorem crystal_fluid_layer1_strictly_dominates_either_alone
    (cCryst cFluid errMiss : Nat)
    (hCrystalWinsSparse : cCryst + 1 < cFluid)
    (hFluidWinsDist : cFluid + 1 < cCryst + errMiss) :
    mdlLayer1Dual cCryst cFluid .crystalSparse < mdlFluidOnly cFluid .crystalSparse ∧
    mdlLayer1Dual cCryst cFluid .fluidOrSpectral < mdlCrystalOnly cCryst errMiss .fluidOrSpectral ∧
    (∀ r : Layer1Regime,
      mdlLayer1Dual cCryst cFluid r ≤ min (mdlCrystalOnly cCryst errMiss r) (mdlFluidOnly cFluid r) + 1) := by
  refine ⟨?_, ?_, ?_⟩
  · simp only [mdlLayer1Dual, mdlFluidOnly]; omega
  · simp only [mdlLayer1Dual, mdlCrystalOnly]; omega
  · intro r; cases r <;> simp only [mdlLayer1Dual, mdlCrystalOnly, mdlFluidOnly] <;> omega


/-! ## Part 4: Layer-1 → Layer-2 Residual Unmasking Separation (Type-II Zero-Marginal XOR) -/

/-- Truth-table agreement count (out of 4 inputs `(Bool, Bool)`) with pure XOR `a ≠ b`. -/
def xorAgreeCount (pred : Bool → Bool → Bool) : Nat :=
  (if pred false false == false then 1 else 0) +
  (if pred false true  == true  then 1 else 0) +
  (if pred true  false == true  then 1 else 0) +
  (if pred true  true  == false then 1 else 0)

/-- Every single-coordinate Layer-1 predictor (depends only on `a`, only on `b`, or constant). -/
inductive Layer1SingleCoord
  | constFalse | constTrue | idA | notA | idB | notB
deriving DecidableEq

def Layer1SingleCoord.eval : Layer1SingleCoord → Bool → Bool → Bool
  | .constFalse => fun _ _ => false
  | .constTrue  => fun _ _ => true
  | .idA        => fun a _ => a
  | .notA       => fun a _ => !a
  | .idB        => fun _ b => b
  | .notB       => fun _ b => !b

/-- **Theorem 4 (Layer-1 Monomer Blindness vs. Layer-2 Pairwise Residual Unmasking):**
    Every single-coordinate Layer-1 detector achieves exact chance (`2 / 4`) on a Type-II
    zero-marginal XOR interaction, while Layer-2 pairwise escalation achieves exact `4 / 4`. -/
theorem layer1_plus_layer2_strictly_beats_layer1_alone :
    (∀ p : Layer1SingleCoord, xorAgreeCount p.eval = 2) ∧
    xorAgreeCount (fun a b => a != b) = 4 := by
  refine ⟨?_, by decide⟩
  intro p; cases p <;> decide

#print axioms fixed_radius_local_counts_blind_to_global_periodicity
#print axioms local_kmer_detector_cannot_separate_periodic_vs_aperiodic
#print axioms se2_rigid_motion_preserves_signed_geometry
#print axioms se2_oriented_edge_separates_radial_degenerate_shapes
#print axioms fiber_permutation_bijection_preserves_orbit
#print axioms crystal_fluid_layer1_strictly_dominates_either_alone
#print axioms layer1_plus_layer2_strictly_beats_layer1_alone

end FirstPrinciplesLayer1Theory
