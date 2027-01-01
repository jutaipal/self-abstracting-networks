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


/-! ## 3. A shared budget across many questions

Use a finite, duplicate-free audit list from the target population. The
best subset by MDL mass subject to additive charges is a 0/1 knapsack.
The recurrence is a specification, intended only for tiny exact examples.
-/

def best (v c : α → Nat) : List α → Nat → Nat
  | [], _ => 0
  | x :: xs, B =>
    if c x ≤ B then max (best v c xs B) (v x + best v c xs (B-c x))
    else best v c xs B

theorem best_upper (v c : α → Nat) {xs ys : List α} (sub : ys.Sublist xs)
    (B : Nat) (paid : total c ys ≤ B) : total v ys ≤ best v c xs B := by
  induction sub generalizing B with
  | slnil => simp [total, best]
  | cons x sub ih =>
    have h := ih B paid
    rw [best]
    split <;> omega
  | cons₂ x sub ih =>
    rw [total] at paid
    have h := ih (B-c x) (by omega)
    rw [total, best, if_pos (by omega)]
    omega

theorem best_attained (v c : α → Nat) (xs : List α) (B : Nat) :
    ∃ ys, ys.Sublist xs ∧ total c ys ≤ B ∧ total v ys = best v c xs B := by
  induction xs generalizing B with
  | nil => exact ⟨[], .slnil, Nat.zero_le _, rfl⟩
  | cons x xs ih =>
    obtain ⟨ys, sub, paid, val⟩ := ih B
    rw [best]
    split
    next fit =>
      obtain ⟨zs, sub', paid', val'⟩ := ih (B-c x)
      by_cases better : best v c xs B ≤ v x + best v c xs (B-c x)
      · exact ⟨x :: zs, .cons₂ x sub', by rw [total]; omega, by rw [total]; omega⟩
      · exact ⟨ys, .cons x sub, paid, by omega⟩
    next => exact ⟨ys, .cons x sub, paid, val⟩

theorem total_sub (v : α → Nat) {xs ys : List α} (sub : ys.Sublist xs) :
    total v ys ≤ total v xs := by
  induction sub with
  | slnil => exact Nat.le_refl _
  | cons x sub ih => rw [total]; omega
  | cons₂ x sub ih => rw [total, total]; omega

theorem mass_split (N : Nat) (xs : List α) (f : α → Bool) :
    mass L N (xs.filter f) + mass L N (xs.filter (fun x => !(f x))) = mass L N xs := by
  unfold mass
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases h : f x <;> simp [h, total] <;> omega

variable {Plan : Type}

/-- A lower bound on the best feasible coverage. The premise is a
constructive route or a verified cost upper bound for each chosen batch.
A single shared setup charge may be reserved by subtracting it from B. -/
theorem achievable (hk : Kraft L) (D : α → Prop) (N : Nat) (xs : List α)
    (audit : Valid L D N xs) (B : Nat) (hi : α → Nat)
    (feasible : Plan → Prop) (done : Plan → α → Bool)
    (sufficesCost : ∀ ys, ys.Sublist xs → total hi ys ≤ B →
      ∃ u, feasible u ∧ ∀ x ∈ ys, done u x = true) :
    ∃ u, feasible u ∧ ShareLB L D (fun x => done u x = true)
      (best (weight L N) hi xs B) (2^N) := by
  obtain ⟨ys, sub, paid, optimum⟩ := best_attained (weight L N) hi xs B
  obtain ⟨u, feas, covers⟩ := sufficesCost ys sub paid
  refine ⟨u, feas, packet_bound L hk D _ (ys := ys) ?_ (Nat.le_of_eq optimum.symm)⟩
  refine ⟨audit.1.sublist sub, ?_⟩
  intro x hx
  have ok := audit.2 x (sub.subset hx)
  exact ⟨⟨ok.1, covers x hx⟩, ok.2⟩

/-- Upper bound for any plan. The necessary charges must hold JOINTLY for
this plan after all proof reuse. Individual stand-alone costs need not do so.
For safety we grant every unaudited question to the solver. -/
theorem ceiling (hk : Kraft L) (D : α → Prop) (N : Nat) (xs : List α)
    (audit : Valid L D N xs) (B : Nat) (lo : α → Nat)
    (done : α → Bool) (necessary : total lo (xs.filter done) ≤ B) :
    ShareUB L D (fun x => done x = true)
      (2^N - (mass L N xs - best (weight L N) lo xs B)) (2^N) := by
  have cap := hk N xs ⟨audit.1, fun x hx => ⟨trivial, (audit.2 x hx).2⟩⟩
  have bound : mass L N (xs.filter done) ≤ best (weight L N) lo xs B :=
    best_upper _ _ (List.filter_sublist xs) B necessary
  have part := mass_split L N xs done
  refine ⟨by omega, ?_⟩
  apply packet_bound L hk D _ (ys := xs.filter (fun x => !(done x)))
  · refine ⟨audit.1.sublist (List.filter_sublist _), ?_⟩
    intro x hx
    obtain ⟨mem, off⟩ := List.mem_filter.mp hx
    have ok := audit.2 x mem
    exact ⟨⟨ok.1, by simpa using off⟩, ok.2⟩
  · omega


/-- Independent regression checks. Four weights 8,4,2,1 at resolution 16,
two price lists and budget 4. The implied inclusive interval is [8,13]/16
after allowing one unexamined unit. -/
private def exampleLo (n : Nat) : Nat := if n = 0 then 3 else 1
private def exampleHi (n : Nat) : Nat := if n = 0 then 4 else 2

example : mass Nat.succ 4 [0,1,2,3] = 15 := by decide
example : best (weight Nat.succ 4) exampleHi [0,1,2,3] 4 = 8 := by decide
example : best (weight Nat.succ 4) exampleLo [0,1,2,3] 4 = 12 := by decide
example : best (weight Nat.succ 4) exampleLo [0,1,2,3] 0 = 0 := by decide
example : best (weight Nat.succ 4) exampleHi [0,1,2,3] 10 = 15 := by decide


/-! ## 4. An exact infinite example, with B observations per question

The hidden trace is quiet or has a single spike. Code 0 denotes quiet.
Code 1 followed by i ones and a zero denotes spike i. These codewords
specify a distribution on hidden instances, not extra input to the solver.
A solver sees only queried bits, with unlimited internal computation.
Answers are some true (all clear), some false (witness exists), or none.
-/

abbrev Method := Trace → Option Bool

def Honest (a : Method) : Prop :=
  ∀ f, (f = quiet ∨ ∃ i, f = spike i) → ∀ b, a f = some b → (b = true ↔ Clear f)

/-- A relaxation of B-probe adaptive computation. Each run has a transcript
of at most B positions fixing its output. The matching optimum below is
actually implemented by a fixed B-probe scan. -/
def Probes (a : Method) (B : Nat) : Prop :=
  ∀ f, ∃ qs : List Nat, qs.length ≤ B ∧
    ∀ g, (∀ j ∈ qs, g j = f j) → a g = a f

theorem quiet_open {a : Method} {B : Nat} (ha : Honest a) (hb : Probes a B) :
    a quiet = none := by
  obtain ⟨qs, _, eq⟩ := hb quiet
  obtain ⟨i, gap⟩ := hidden_spike qs
  obtain ⟨clean, bad⟩ := gap i (Nat.le_refl i)
  cases out : a quiet with
  | none => rfl
  | some b =>
    have yes := (ha quiet (.inl rfl) b out).2 (fun _ => rfl)
    have same : a (spike i) = some b := Eq.trans (eq _ clean) out
    exact (bad ((ha _ (.inr ⟨i, rfl⟩) b same).1 yes)).elim

def found (a : Method) (i : Nat) := (a (spike i)).isSome

theorem support_on_quiet_path {a : Method} {B : Nat} (ha : Honest a) (hb : Probes a B) :
    ∃ qs : List Nat, qs.length ≤ B ∧ ∀ i, found a i = true → i ∈ qs := by
  obtain ⟨qs, size, eq⟩ := hb quiet
  refine ⟨qs, size, ?_⟩
  intro i hit
  by_cases mem : i ∈ qs
  · exact mem
  · have same : a (spike i) = a quiet := by
      apply eq
      intro j hj
      have ne : j ≠ i := by intro e; exact mem (e ▸ hj)
      simp [quiet, spike, ne]
    simp [found, same, quiet_open ha hb] at hit

/-- For start 0, the first n spike masses in units 2^(-(n+1)).
At general start k the units are 2^(-(k+n+1)). -/
def score (f : Nat → Bool) (start : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => (if f start then 2^n else 0) + score f (start+1) n

theorem score_all (n k : Nat) :
    score (fun _ => true) k n + 1 = 2^n := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
    simp only [score, if_true, Nat.pow_succ]
    have := ih (k+1)
    omega

theorem score_le (f : Nat → Bool) (n k : Nat) : score f k n ≤ 2^n := by
  induction n generalizing k with
  | zero => simp [score]
  | succ n ih =>
    rw [score, Nat.pow_succ]
    have := ih (k+1)
    split <;> omega

theorem score_bound (f : Nat → Bool) (n k B : Nat) (hB : B ≤ n)
    (qs : List Nat) (size : qs.length ≤ B)
    (support : ∀ i ≥ k, f i = true → i ∈ qs) :
    score f k n + 2^(n-B) ≤ 2^n := by
  induction n generalizing k B qs with
  | zero => simp [score]
  | succ n ih =>
    rw [score]
    cases hit : f k with
    | true =>
      have mem := support k (Nat.le_refl k) hit
      have pos := List.length_pos_of_mem mem
      have shorter := List.length_erase_of_mem mem
      have small := ih (k+1) (B-1) (by omega) (qs.erase k) (by omega)
        (fun i hi ok => (List.mem_erase_of_ne (by omega : i ≠ k)).2
          (support i (by omega) ok))
      rw [if_pos rfl, Nat.pow_succ, show n+1-B = n-(B-1) by omega]
      omega
    | false =>
      rw [if_neg (by decide : false ≠ true)]
      have tail : ∀ i ≥ k+1, f i = true → i ∈ qs :=
        fun i hi h => support i (by omega) h
      by_cases z : B = 0
      · subst B
        have small := ih (k+1) 0 (by omega) qs size tail
        simp only [Nat.sub_zero] at small ⊢
        omega
      · have ceiling := score_le f n (k+1)
        have tailWeight : 2^(n+1-B) ≤ 2^n :=
          Nat.pow_le_pow_right (by decide) (by omega)
        rw [Nat.pow_succ]
        omega

theorem optimum_upper {a : Method} {B : Nat} (ha : Honest a) (hb : Probes a B) :
    a quiet = none ∧ ∀ n ≥ B, score (found a) 0 n + 2^(n-B) ≤ 2^n := by
  obtain ⟨qs, size, support⟩ := support_on_quiet_path ha hb
  exact ⟨quiet_open ha hb, fun n hn =>
    score_bound _ n 0 B hn qs size (fun i _ => support i)⟩

def scan (B : Nat) (f : Trace) : Option Bool :=
  if check (List.range B) f then none else some false

theorem scan_honest (B : Nat) : Honest (scan B) := by
  intro f _ b h
  unfold scan at h
  split at h
  · contradiction
  next miss =>
    have bad : ¬ Clear f := fun hc => miss ((check_spec _ f).2 (fun i _ => hc i))
    simp at h
    simp [bad, ← h]

theorem scan_cost (B : Nat) : Probes (scan B) B := by
  intro f
  refine ⟨List.range B, by simp, ?_⟩
  intro g agree
  have iffCheck : check (List.range B) g = true ↔ check (List.range B) f = true := by
    rw [check_spec, check_spec]
    exact ⟨fun h i hi => (agree i hi).symm.trans (h i hi),
           fun h i hi => (agree i hi).trans (h i hi)⟩
  simp only [scan, iffCheck]

theorem scan_found (B i : Nat) : found (scan B) i = true ↔ i < B := by
  have clear : check (List.range B) (spike i) = true ↔ ¬ i < B := by
    rw [check_spec]
    constructor
    · intro h hi
      have contra := h i (List.mem_range.mpr hi)
      simp [spike] at contra
    · intro h j hj
      have := List.mem_range.mp hj
      simp [spike, show j ≠ i by omega]
  simp [found, scan, clear]

theorem scan_score (B n k : Nat) (width : B ≤ n+k) :
    score (found (scan B)) k n + 2^(n-(B-k)) = 2^n := by
  induction n generalizing k with
  | zero => simp [score]
  | succ n ih =>
    simp only [score, scan_found, Nat.pow_succ]
    have rest := ih (k+1) (by omega)
    by_cases hit : k < B
    · rw [if_pos hit, show n+1-(B-k) = n-(B-(k+1)) by omega]
      omega
    · rw [if_neg hit, show B-k = 0 by omega, Nat.sub_zero]
      rw [show B-(k+1) = 0 by omega, Nat.sub_zero] at rest
      omega

/-- For every n ≥ B, exactly 2^n - 2^(n-B) units out of 2^(n+1).
This is (1 - 2^(-B))/2 of the full prior including quiet. -/
theorem optimum_attained (B : Nat) :
    Honest (scan B) ∧ Probes (scan B) B ∧
    ∀ n ≥ B, score (found (scan B)) 0 n + 2^(n-B) = 2^n :=
  ⟨scan_honest B, scan_cost B, fun n hn => scan_score B n 0 hn⟩

example : score (found (scan 0)) 0 4 = 0 := by decide
example : score (found (scan 4)) 0 4 = 15 := by decide
example : score (found (scan 4)) 0 8 = 240 := by decide
example : score (found (scan 10)) 0 10 = 1023 := by decide

/-! ## 5. The coding choice alone can reverse the answer

Use prefix 0 for a chosen instance, then 1, k zeroes and a unary index for
every other instance. The unused prefix space is discarded by conditioning.
In units of 2^(-(k+n+1)), the heavy atom weighs 2^k * 2^n, and the other
atoms together weigh 2^n. Their first n weigh 2^n - 1 by score_all.
These are full-support distributions on exactly the same hidden traces.
-/

def tilted (a : Method) (heavy : Trace) (rest : Nat → Trace) (k n : Nat) : Nat :=
  (if (a heavy).isSome then 2^k * 2^n else 0) +
    score (fun i => (a (rest i)).isSome) 0 n

def restAfterFirst : Nat → Trace
  | 0 => quiet
  | i+1 => spike (i+1)

def normalizer (k n : Nat) := (2^k + 1) * 2^n

theorem tilted_total (k n : Nat) :
    2^k * 2^n + score (fun _ => true) 0 n + 1 = normalizer k n := by
  rw [Nat.add_assoc, score_all, normalizer, Nat.add_mul, Nat.one_mul]

/-- For any integer tolerance denominator m and B ≥ 1, two fixed codes
make the optimum at most 1/m or at least 1-1/m. The inequalities hold
at every truncation n using the full denominator. For the first bound
every finite subsum lies in some truncation. For the second, the heavy
atom alone suffices. -/
theorem no_code_free_fraction (B m : Nat) (pos : 0 < B) (hm : 0 < m) :
    ∃ k, (∀ a, Honest a → Probes a B → ∀ n,
      m * tilted a quiet spike k n ≤ normalizer k n) ∧
    (Honest (scan B) ∧ Probes (scan B) B ∧ ∀ n,
      (m-1) * normalizer k n ≤ m * tilted (scan B) (spike 0) restAfterFirst k n) := by
  have big : m < 2^m := Nat.lt_pow_self (by decide)
  refine ⟨m, ?_, scan_honest B, scan_cost B, ?_⟩
  · intro a ha hb n
    simp only [tilted, quiet_open ha hb, Option.isSome_none, Bool.false_eq_true,
      if_false, Nat.zero_add, normalizer]
    exact Nat.mul_le_mul (by omega) (score_le _ _ _)
  · intro n
    have foundZero : (scan B (spike 0)).isSome = true := (scan_found B 0).2 pos
    rw [tilted, if_pos foundZero, normalizer]
    have arith : (m-1)*(2^m+1) ≤ m*2^m := by
      rw [Nat.mul_add, Nat.mul_one]
      have expand := Nat.add_mul (m-1) 1 (2^m)
      rw [Nat.sub_add_cancel hm, Nat.one_mul] at expand
      omega
    have h := Nat.mul_le_mul_right (2^n) arith
    rw [Nat.mul_assoc, Nat.mul_assoc m] at h
    exact Nat.le_trans h (Nat.mul_le_mul_left m (Nat.le_add_right _ _))

end HASAMDLCoverage
