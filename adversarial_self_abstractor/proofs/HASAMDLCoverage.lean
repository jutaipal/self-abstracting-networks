import HASASimulationResidue

/-!
# How large is the residue under a fixed description language?

Lean 4.16.0, Std only. All probability bounds use exact dyadic integers.
They apply to the specified questions and code, without a uniform distribution
over all mathematics. See HASAMDLCoverage.md for assumptions and examples.
-/
namespace HASAMDLCoverage
open HASASimulationResidue

/-! ## 1. Density can vanish

Pad a hard question p with a natural number. At j = 0 ask the original
question. For j > 0 ask a decidable true statement. The lifted solver
retains the original unsolved set exactly on column zero. -/
section Density
variable (E : Engine) (s : Code)

def paddedTrue (p : Code) (j : Nat) := j ≠ 0 ∨ Safe E p
def paddedSolved (p : Code) (j : Nat) := j ≠ 0 ∨ Signals E s p
def paddedGap (p : Code) (j : Nat) := paddedTrue E p j ∧ ¬ paddedSolved E s p j

theorem padded_sound (hs : Sound E s) (p : Code) (j : Nat) :
    paddedSolved E s p j → paddedTrue E p j := by
  exact Or.imp id (hs p)

theorem gap_column (p : Code) (j : Nat) :
    paddedGap E s p j ↔ j = 0 ∧ Missed E s p := by
  by_cases h : j = 0 <;> simp [paddedGap, paddedTrue, paddedSolved, Missed, h]

theorem still_infinite (hs : Sound E s) (n : Nat) :
    ∃ p, n ≤ depth p ∧ paddedGap E s p 0 := by
  obtain ⟨p, h, gap⟩ := unbounded_residue E s hs n
  exact ⟨p, h, (gap_column E s p 0).2 ⟨rfl, gap⟩⟩

open Classical in
noncomputable def gaps (ps : List Code) (width : Nat) : Nat :=
  match ps with
  | [] => 0
  | p :: rest =>
    ((List.range width).filter (fun j => decide (paddedGap E s p j))).length +
      gaps rest width

open Classical in
theorem one_per_row (ps : List Code) (w : Nat) : gaps E s ps w ≤ ps.length := by
  induction ps with
  | nil => simp [gaps]
  | cons p ps ih =>
    rw [gaps, List.length_cons]
    have row (n : Nat) :
        ((List.range n).filter (fun j => decide (paddedGap E s p j))).length ≤ 1 := by
      induction n with
      | zero => simp
      | succ n ih =>
        cases n with
        | zero => exact List.length_filter_le _ [0]
        | succ n =>
          simp only [List.range_succ (n+1), List.filter_append]
          have no : ¬ paddedGap E s p (n+1) := by simp [gap_column]
          simp [no, ih]
    have := row w
    omega

/-- For any desired tolerance 1/k, every sufficiently wide rectangle
meets it uniformly in the rows. Nonempty, distinct rows give ordinary
counting fractions. The result applies along any square exhaustion. -/
theorem density_zero (k : Nat) :
    ∃ n, ∀ w ≥ n, ∀ ps, k * gaps E s ps w ≤ w * ps.length := by
  exact ⟨k, fun w hw ps => Nat.mul_le_mul hw (one_per_row E s ps w)⟩
end Density

/-! ## 2. Exact finite and countable MDL comparisons

For a fixed prefix length L, each question has mass 2^(-L).
Packet masses are measured in units 2^(-N). Validity prevents truncation
of long descriptions and multiple counting of the same question. -/

variable {α : Type} (L : α → Nat)

def total (v : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => v x + total v xs

def weight (N : Nat) (x : α) : Nat := 2 ^ (N - L x)
def mass (N : Nat) := total (weight L N)

def Valid (D : α → Prop) (N : Nat) (xs : List α) : Prop :=
  xs.Nodup ∧ ∀ x ∈ xs, D x ∧ L x ≤ N

def Kraft : Prop :=
  ∀ N xs, Valid L (fun _ => True) N xs → mass L N xs ≤ 2^N

/-- A real-free sufficient certificate for mu(D ∩ A) / mu(D) ≥ a/b.
Each finite part of D is matched by a finite part of D ∩ A after
cross-multiplication. Taking suprema gives the ordinary mass bound for
a nonempty D under a Kraft code and b > 0. No effective tail is assumed. -/
def ShareLB (D A : α → Prop) (a b : Nat) : Prop :=
  ∀ N xs, Valid L D N xs →
  ∃ M ys, Valid L (fun x => D x ∧ A x) M ys ∧
    a * mass L N xs * 2^M ≤ b * mass L M ys * 2^N

/-- An upper bound a/b by a lower bound on the complement. -/
def ShareUB (D A : α → Prop) (a b : Nat) : Prop :=
  a ≤ b ∧ ShareLB L D (fun x => ¬ A x) (b-a) b

theorem packet_bound (hk : Kraft L) (D A : α → Prop) {M a : Nat} {ys : List α}
    (valid : Valid L (fun x => D x ∧ A x) M ys) (h : a ≤ mass L M ys) :
    ShareLB L D A a (2^M) := by
  intro N xs ok
  have cap := hk N xs ⟨ok.1, fun x hx => ⟨trivial, (ok.2 x hx).2⟩⟩
  refine ⟨M, ys, valid, ?_⟩
  have mul := Nat.mul_le_mul_right (2^M) (Nat.mul_le_mul h cap)
  simpa only [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using mul

theorem single_atom (hk : Kraft L) (D A : α → Prop) (x : α) (hx : D x) (ha : A x) :
    ShareLB L D A 1 (2^(L x)) := by
  apply packet_bound L hk D A (ys := [x])
  · simp [Valid, hx, ha]
  · simp [mass, total, weight]

/-- A set of measure zero under any full-support dyadic code is empty.
Zero mass means every valid finite subsum vanishes. -/
theorem null_iff_empty (A : α → Prop) :
    (∀ N xs, Valid L A N xs → mass L N xs = 0) ↔ ∀ x, ¬ A x := by
  constructor
  · intro zero x hx
    have h := zero (L x) [x] (by simp [Valid, hx])
    simp [mass, total, weight] at h
  · intro empty N xs valid
    cases xs with
    | nil => rfl
    | cons x rest => exact (empty x (valid.2 x (by simp)).1).elim


theorem nodup_image (f : α → α) (inj : ∀ x y, f x = f y → x = y)
    (xs : List α) (hd : xs.Nodup) : (xs.map f).Nodup := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨notin, rest⟩ := List.nodup_cons.mp hd
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih rest⟩
    rintro h
    obtain ⟨y, hy, e⟩ := List.mem_map.mp h
    exact notin (inj y x e ▸ hy)

theorem mass_image (f : α → α) (d : Nat) (short : ∀ x, L (f x) ≤ L x + d)
    (N : Nat) (xs : List α) :
    mass L N xs ≤ mass L (N+d) (xs.map f) := by
  unfold mass
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rw [List.map_cons, total, total]
    apply Nat.add_le_add _ ih
    unfold weight
    have := short x
    exact Nat.pow_le_pow_right (by decide) (by omega)

/-- A fixed additive description overhead gives a multiplicative bound.
No computability of L, D, A or summation oracle is required. -/
theorem injection_bound (D A : α → Prop) (f : α → α) (d : Nat)
    (inj : ∀ x y, f x = f y → x = y)
    (short : ∀ x, L (f x) ≤ L x + d) (lands : ∀ x, D x → D (f x) ∧ A (f x)) :
    ShareLB L D A 1 (2^d) := by
  intro N xs valid
  refine ⟨N+d, xs.map f, ⟨nodup_image f inj xs valid.1, ?_⟩, ?_⟩
  · intro y hy
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
    exact ⟨lands x (valid.2 x hx).1,
      Nat.le_trans (short x) (Nat.add_le_add_right (valid.2 x hx).2 d)⟩
  · have h := Nat.mul_le_mul_right (2^(N+d)) (mass_image L f d short N xs)
    simpa only [Nat.one_mul, Nat.pow_add, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using h

section Programs
variable (E : Engine) (s : Code) (bits : Code → Nat)

/-- All true non-firing questions have an injective copy among the gaps. -/
theorem permanent_floor (hs : Sound E s) (d : Nat)
    (cost : ∀ p, bits (.race s p) ≤ bits p + d) :
    ShareLB bits (Safe E) (Missed E s) 1 (2^d) := by
  apply injection_bound bits _ _ (Code.race s) d (reduction_injective s) cost
  intro p hp
  have gap := (safe_to_missed E s hs p).mp hp
  exact ⟨gap.1, gap⟩

/-- B can represent any resource cutoff. Only actual certificates of this
solver may be credited. The overhead bound is in bits, independent of B. -/
theorem budget_ceiling (hs : Sound E s) (d : Nat)
    (cost : ∀ p, bits (.race s p) ≤ bits p + d)
    (done : Nat → Code → Prop) (credit : ∀ B p, done B p → Signals E s p)
    (B : Nat) :
    ShareUB bits (Safe E) (done B) (2^d-1) (2^d) := by
  have hpos := Nat.two_pow_pos d
  refine ⟨by omega, ?_⟩
  rw [show 2^d - (2^d-1) = 1 by omega]
  apply injection_bound bits _ _ (Code.race s) d (reduction_injective s) cost
  intro p hp
  have gap := (safe_to_missed E s hs p).mp hp
  exact ⟨gap.1, fun issued => gap.2 (credit B _ issued)⟩

/-- A 3-bit constructor tag, followed by unary native IDs (n ones and a
zero) or by the indicated number of recursively encoded children. -/
def treeBits : Code → Nat
  | .native n => 3 + (n + 1)
  | .only p => 3 + treeBits p
  | .join a b | .pin a b | .race a b => 3 + treeBits a + treeBits b

/-- A uniform bound for a family of solvers with a separate size cap K.
A time budget alone need not imply this cap. -/
theorem capped_solver (hs : Sound E s) (K : Nat) (fits : treeBits s ≤ K)
    (done : Nat → Code → Prop) (credit : ∀ B p, done B p → Signals E s p)
    (B : Nat) :
    ShareUB treeBits (Safe E) (done B) (2^(K+3)-1) (2^(K+3)) := by
  apply budget_ceiling E s treeBits hs (K+3) _ done credit B
  intro p
  simp only [treeBits]
  omega

/-- Sharper for a normalized Kraft subpopulation containing s itself. No
assumption about the wrapper cost is needed for this single-atom bound. -/
theorem diagonal_ceiling (hs : Sound E s) (hk : Kraft bits)
    (covered : Code → Prop) (credit : ∀ p, covered p → Signals E s p) :
    ShareUB bits (Safe E) covered (2^(bits s)-1) (2^(bits s)) := by
  have hpos := Nat.two_pow_pos (bits s)
  have gap := diagonal E s hs
  refine ⟨by omega, ?_⟩
  rw [show 2^(bits s) - (2^(bits s)-1) = 1 by omega]
  exact single_atom bits hk _ _ s gap.1 (fun h => gap.2 (credit s h))
end Programs

end HASAMDLCoverage
