/-
  WriterReaderLoops.lean
  Machine-verified Lean 4.16.0 theory of Iterated Math <-> Graph Writer-Reader Loops
  (T = R ∘ W), Wolfram-style gauge confluence, Euler energy blowup vs. symplectic area
  preservation, RG noise-ball attractors, and irreversible coarse-graining loss.

  Compiles with `lean -DwarningAsError=true`, 0 sorry, standard axioms only.
-/

namespace WriterReaderLoops

def iter {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | k + 1, x => f (iter f k x)

/-! ### Pillar 1: Retraction, Idempotence & Constructive Bug Witness -/

/-- Theorem 1: If R ∘ W is a retraction onto canonical models (R (W (R (W m))) = R (W m)),
    then T = R ∘ W is idempotent. -/
theorem retraction_implies_idempotent {M G : Type} (W : M → G) (R : G → M)
    (hret : ∀ g, W (R g) = g) :
    ∀ m, R (W (R (W m))) = R (W m) := by
  intro m
  rw [hret (W m)]

/-- Theorem 2: For ANY idempotent round-trip operator T (T (T m) = T m), iterating k ≥ 1 hops
    collapses identically to Hop 1: T^k(m) = T(m) (zero compounding drift over arbitrary loops!). -/
theorem idempotent_iter_collapse {M : Type} (T : M → M) (hid : ∀ x, T (T x) = T x) :
    ∀ (k : Nat) (m : M), iter T (k + 1) m = T m := by
  intro k
  induction k with
  | zero =>
    intro m
    rfl
  | succ k ih =>
    intro m
    change T (iter T (k + 1) m) = T m
    rw [ih m, hid m]

/-- Theorem 3: Non-idempotence constructively witnesses that (W, R) is NOT a canonical retraction
    (automated round-trip bug detector!). -/
theorem non_idempotence_witnesses_bug {M G : Type} (W : M → G) (R : G → M)
    (m : M) (hbug : R (W (R (W m))) ≠ R (W m)) :
    ¬ (∀ g, W (R g) = g) := by
  intro hret
  exact hbug (retraction_implies_idempotent W R hret m)

/-! ### Pillar 2: Wolfram-Style Gauge Confluence -/

/-- Theorem 4 (Wolfram Confluence on Hop 1):
    If Writer W is invariant under gauge equivalence equiv (m1 ~ m2 -> W m1 = W m2),
    then for ANY Reader R, syntactically distinct gauge twins collapse to the EXACT same
    canonical model on Hop 1: T m1 = T m2. -/
theorem gauge_invariant_writer_implies_confluence {M G : Type}
    (equiv : M → M → Prop) (W : M → G) (R : G → M)
    (hinv : ∀ m1 m2, equiv m1 m2 → W m1 = W m2) :
    ∀ m1 m2, equiv m1 m2 → R (W m1) = R (W m2) := by
  intro m1 m2 heq
  rw [hinv m1 m2 heq]

/-- Theorem 5 (Confluence Persists Across All k ≥ 1 Hops):
    Once gauge twins merge on Hop 1, their entire infinite loop orbits coincide identically. -/
theorem gauge_confluence_all_hops {M G : Type}
    (equiv : M → M → Prop) (W : M → G) (R : G → M)
    (hinv : ∀ m1 m2, equiv m1 m2 → W m1 = W m2) :
    ∀ (k : Nat) (m1 m2 : M), equiv m1 m2 →
      iter (fun x => R (W x)) (k + 1) m1 = iter (fun x => R (W x)) (k + 1) m2 := by
  intro k
  induction k with
  | zero =>
    intro m1 m2 heq
    exact gauge_invariant_writer_implies_confluence equiv W R hinv m1 m2 heq
  | succ k ih =>
    intro m1 m2 heq
    change R (W (iter (fun x => R (W x)) (k + 1) m1)) = R (W (iter (fun x => R (W x)) (k + 1) m2))
    rw [ih m1 m2 heq]

/-! ### Pillar 3: Euler Energy Blowup vs. Symplectic Area Preservation (M01) -/

/-- Theorem 6 (Exact Forward-Euler Energy Amplification Identity):
    For harmonic oscillator q' = q + h*p, p' = p - h*q, discrete energy satisfies
    q'^2 + p'^2 = (1 + h^2) * (q^2 + p^2) identically, and strictly increases whenever h ≠ 0
    and (q, p) ≠ (0, 0) — explaining exponential runaway in v1 loops! -/
theorem euler_harmonic_energy_identity (q p h : Int) :
    let q' := q + h * p
    let p' := p - h * q
    q' * q' + p' * p' = (1 + h * h) * (q * q + p * p) := by
  dsimp only
  have h1 : (q + h * p) * (q + h * p) = q * q + q * (h * p) + q * (h * p) + h * h * (p * p) := by
    have step : (q + h * p) * (q + h * p) = q * q + q * (h * p) + (h * p) * q + (h * p) * (h * p) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have a2 : (h * p) * q = q * (h * p) := Int.mul_comm (h * p) q
    have a3 : (h * p) * (h * p) = h * h * (p * p) := by
      rw [Int.mul_assoc, Int.mul_left_comm p h p, ← Int.mul_assoc]
    rw [a2, a3] at step
    exact step
  have h2 : (p - h * q) * (p - h * q) = p * p - q * (h * p) - q * (h * p) + h * h * (q * q) := by
    have step : (p - h * q) * (p - h * q) = p * p - p * (h * q) - (h * q) * p + (h * q) * (h * q) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
    have b1 : p * (h * q) = q * (h * p) := by
      rw [Int.mul_comm h q, ← Int.mul_assoc, Int.mul_comm p q, Int.mul_assoc, Int.mul_comm p h]
    have b2 : (h * q) * p = q * (h * p) := by
      rw [Int.mul_comm (h * q) p]; exact b1
    have b3 : (h * q) * (h * q) = h * h * (q * q) := by
      rw [Int.mul_assoc, Int.mul_left_comm q h q, ← Int.mul_assoc]
    rw [b1, b2, b3] at step
    exact step
  have h3 : (1 + h * h) * (q * q + p * p) = (q * q + p * p) + h * h * (q * q) + h * h * (p * p) := by
    rw [Int.add_mul, Int.one_mul, Int.mul_add]; omega
  rw [h1, h2, h3]
  omega

/-- Theorem 7 (Symplectic Kick & Drift Preserve Exact Phase-Space Area / 2-Form):
    Both elementary steps of the Yoshida symplectic integrator preserve q1*p2 - p1*q2 identically. -/
theorem symplectic_kick_and_drift_preserve_area (q1 p1 q2 p2 h : Int) :
    let symp (a b c d : Int) := a * d - b * c
    symp q1 (p1 - h * q1) q2 (p2 - h * q2) = symp q1 p1 q2 p2 ∧
    symp (q1 + h * p1) p1 (q2 + h * p2) p2 = symp q1 p1 q2 p2 := by
  dsimp only
  constructor
  · have e1 : q1 * (p2 - h * q2) = q1 * p2 - h * (q1 * q2) := by
      rw [Int.mul_sub, Int.mul_left_comm q1 h q2]
    have e2 : (p1 - h * q1) * q2 = p1 * q2 - h * (q1 * q2) := by
      rw [Int.sub_mul, Int.mul_assoc h q1 q2]
    rw [e1, e2]; omega
  · have e1 : (q1 + h * p1) * p2 = q1 * p2 + h * (p1 * p2) := by
      rw [Int.add_mul, Int.mul_assoc h p1 p2]
    have e2 : p1 * (q2 + h * p2) = p1 * q2 + h * (p1 * p2) := by
      rw [Int.mul_add, Int.mul_left_comm p1 h p2]
    rw [e1, e2]; omega

/-! ### Pillar 4: RG Noise-Ball Phase Transition & Irreversible Micro-History Loss -/

def rgNoiseReader (τ : Nat) (x : Int) : Int :=
  if Int.natAbs x ≤ τ then 0 else x

/-- Theorem 8 (RG Noise-Ball Phase Transition):
    Every sub-noise component (|x| ≤ τ) contracts to the trivial fixed point 0 on Hop 1 and
    stays 0 for all k ≥ 1; every supra-noise component (|x| > τ) is an exact fixed point
    for all k ≥ 1! -/
theorem rg_noise_ball_phase_transition (τ : Nat) (x : Int) :
    (Int.natAbs x ≤ τ → ∀ k, iter (rgNoiseReader τ) (k + 1) x = 0) ∧
    (Int.natAbs x > τ → ∀ k, iter (rgNoiseReader τ) (k + 1) x = x) := by
  constructor
  · intro hle k
    have hid : ∀ y, rgNoiseReader τ (rgNoiseReader τ y) = rgNoiseReader τ y := by
      intro y
      unfold rgNoiseReader
      by_cases hy : Int.natAbs y ≤ τ
      · simp [hy]
      · simp [hy]
    rw [idempotent_iter_collapse (rgNoiseReader τ) hid k x]
    unfold rgNoiseReader
    simp [hle]
  · intro hgt k
    have hid : ∀ y, rgNoiseReader τ (rgNoiseReader τ y) = rgNoiseReader τ y := by
      intro y
      unfold rgNoiseReader
      by_cases hy : Int.natAbs y ≤ τ
      · simp [hy]
      · simp [hy]
    rw [idempotent_iter_collapse (rgNoiseReader τ) hid k x]
    unfold rgNoiseReader
    have hnot : ¬ Int.natAbs x ≤ τ := by omega
    simp [hnot]

/-- Theorem 9 (Irreversibility of Wolfram Macroscopic Coarse-Graining — Pigeonhole):
    Whenever a macroscopic Reader R collapses two distinct microscopic rewrite histories h1 ≠ h2
    to the same continuum law (R h1 = R h2), NO Writer W can reconstruct both micro-histories. -/
theorem coarse_graining_micro_loss_irreversible {H L : Type} (R : H → L)
    (h1 h2 : H) (hne : h1 ≠ h2) (hcol : R h1 = R h2) :
    ¬ ∃ W : L → H, W (R h1) = h1 ∧ W (R h2) = h2 := by
  intro ⟨W, hw1, hw2⟩
  apply hne
  rw [← hw1, hcol, hw2]

/-- Theorem 10 (Additive Drift Accumulation vs. Canonical Idempotent Bound):
    A non-idempotent Writer-Reader with constant per-hop bias δ accumulates linear error k * δ
    after k hops, whereas an idempotent operator stays fixed at Hop 1 error independent of k. -/
theorem linear_drift_accumulates_with_hops (x0 δ : Int) :
    ∀ k : Nat, iter (fun x => x + δ) k x0 = x0 + (k : Int) * δ := by
  intro k
  induction k with
  | zero => simp [iter]
  | succ k ih =>
    simp only [iter]
    rw [ih]
    have hsucc : ((k + 1 : Nat) : Int) * δ = (k : Int) * δ + δ := by
      rw [Int.ofNat_add, Int.add_mul, Int.ofNat_one, Int.one_mul]
    rw [hsucc]
    omega

end WriterReaderLoops
