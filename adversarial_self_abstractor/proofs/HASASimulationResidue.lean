import Std

/-!
# What can H-ASA certify from numerical simulation?

Two distinct interfaces. In section 1 a director sees exact samples only.
In section 2 it may inspect an entire program, rewrite it and search for proofs.
Both sections concern exact truth of "no counterexample ever occurs".
No stochastic or resource bound is assumed. Lean 4.16.0, no Mathlib.
-/

namespace HASASimulationResidue

abbrev Trace := Nat → Bool
def quiet : Trace := fun _ => false
def Clear (f : Trace) : Prop := ∀ i, f i = false
def CleanOn (f : Trace) (qs : List Nat) : Prop := ∀ i ∈ qs, f i = false

/-! ## 1. Observations only

A positive verdict is binding. Negative instances may be rejected or left
open. The decision function below describes whether a certificate is EVER
issued. Only its behaviour at the all-clear trace needs a finite witness.
-/

def FiniteAtZero (accept : Trace → Prop) : Prop :=
  accept quiet → ∃ qs : List Nat, ∀ g, CleanOn g qs → accept g

def Exact (H : Trace → Prop) (accept : Trace → Prop) : Prop :=
  ∀ f, H f → (accept f ↔ Clear f)

def Covers (H : Trace → Prop) (qs : List Nat) : Prop :=
  ∀ f, H f → CleanOn f qs → Clear f

/-- A director can base each new query on the entire (reversed) answer history.
`none` certifies. A failed search can just keep querying forever. -/
abbrev Director := List Bool → Option Nat

inductive Certifies (d : Director) (f : Trace) : List Bool → Prop where
  | done {h} (stop : d h = none) : Certifies d f h
  | step {h i} (ask : d h = some i)
      (rest : Certifies d f (f i :: h)) : Certifies d f h

theorem replay {d : Director} {h : List Bool} (run : Certifies d quiet h) :
    ∃ qs : List Nat, ∀ f, CleanOn f qs → Certifies d f h := by
  induction run with
  | done stop => exact ⟨[], fun _ _ => .done stop⟩
  | @step h i ask _ ih =>
    obtain ⟨qs, hqs⟩ := ih
    refine ⟨i :: qs, ?_⟩
    intro f matchLog
    apply Certifies.step ask
    rw [matchLog i (by simp)]
    exact hqs f (fun j hj => matchLog j (List.mem_cons_of_mem i hj))

theorem adaptive_finite (d : Director) : FiniteAtZero (fun f => Certifies d f []) :=
  fun h => replay h

/-- A finite, executable check for an explicitly supplied list of probes. -/
def check (qs : List Nat) (f : Trace) : Bool := qs.all (fun i => !(f i))

theorem check_spec (qs : List Nat) (f : Trace) :
    check qs f = true ↔ CleanOn f qs := by
  simp [check, List.all_eq_true, CleanOn]

/-- Sharp boundary. Necessity uses only the terminating path on zero.
Sufficiency actually gives a fixed finite check, even if discovery was adaptive. -/
theorem finite_iff_cover (H : Trace → Prop) (zero : H quiet) :
    (∃ accept, FiniteAtZero accept ∧ Exact H accept) ↔ ∃ qs, Covers H qs := by
  constructor
  · rintro ⟨accept, finite, correct⟩
    obtain ⟨qs, replayLog⟩ := finite ((correct quiet zero).2 (fun _ => rfl))
    exact ⟨qs, fun f hf clean => (correct f hf).1 (replayLog f clean)⟩
  · rintro ⟨qs, covers⟩
    refine ⟨fun f => check qs f = true, ?_, ?_⟩
    · exact fun _ => ⟨qs, fun f clean => (check_spec qs f).2 clean⟩
    · intro f hf
      exact (check_spec qs f).trans ⟨covers f hf, fun h i _ => h i⟩

def spike (n : Nat) : Trace := fun i => decide (i = n)

/-- Even an arbitrarily late *single* exception defeats the same finite log. -/
theorem hidden_spike (qs : List Nat) :
    ∃ b, ∀ n ≥ b, CleanOn (spike n) qs ∧ ¬ Clear (spike n) := by
  induction qs with
  | nil =>
    refine ⟨0, fun n _ => ⟨by simp [CleanOn], ?_⟩⟩
    intro h
    simpa [spike] using h n
  | cons i qs ih =>
    obtain ⟨b, hb⟩ := ih
    refine ⟨max (i+1) b, ?_⟩
    intro n hn
    obtain ⟨clean, bad⟩ := hb n (by omega)
    refine ⟨?_, bad⟩
    intro j hj
    rcases List.mem_cons.mp hj with rfl | hj
    · simp [spike, show j ≠ n by omega]
    · exact clean j hj

theorem no_exact_director (H : Trace → Prop) (hz : H quiet)
    (hs : ∀ n, H (spike n)) (d : Director) :
    ¬ Exact H (fun f => Certifies d f []) := by
  intro h
  obtain ⟨qs, cov⟩ := (finite_iff_cover H hz).1 ⟨_, adaptive_finite d, h⟩
  obtain ⟨b, gap⟩ := hidden_spike qs
  exact (gap b (Nat.le_refl b)).2 (cov _ (hs b) (gap b (Nat.le_refl b)).1)

/-- Positive control. A known positive period reduces an infinite law to
one period. Observing repetitions alone does not establish the premise. -/
theorem period_covers (k : Nat) (hk : 0 < k) :
    Covers (fun f => ∀ n, f (n + k) = f n) (List.range k) := by
  intro f periodic clean n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : n < k
    · exact clean n (List.mem_range.mpr h)
    · have eq := periodic (n-k)
      rw [Nat.sub_add_cancel (by omega)] at eq
      exact eq.trans (ih (n-k) (by omega))


/-! ## 2. Source code and search for proof

Fix an arbitrary table of bounded native computations. A native procedure
can read the entire finite syntax tree of its input. It can use any internal
representation, training, proof search, revision, etc. A signal means a
certificate has been issued at this stage. No monotonicity is needed.

The wrappers below are ordinary finite programs. `only p` recognizes the
finite code p by equality. `join` runs two probes on
the same input, `pin` fixes the input, and `race a b` tests a on its input
and b on b. We explicitly implement the wrappers to avoid assuming the
existence of a compiler or a fixed point. A stage need not cost one CPU step.
-/
inductive Code where
  | native (id : Nat)
  | only (p : Code)
  | join (a b : Code)
  | pin (a x : Code)
  | race (a b : Code)
  deriving Repr, DecidableEq

abbrev Engine := Nat → Code → Nat → Bool

variable (E : Engine)

def run : Code → Code → Nat → Bool
  | .native i, x, t => E i x t
  | .only p, x, _ => decide (x = p)
  | .join a b, x, t => run a x t || run b x t
  | .pin a y, _, t => run a y t
  | .race a b, x, t => run a x t || run b b t

/-- A positive signal has a finite numerical witness. -/
def Signals (a x : Code) : Prop := ∃ t, run E a x t = true
def Safe (p : Code) : Prop := Clear (run E p p)
def Sound (s : Code) : Prop := ∀ p, Signals E s p → Safe E p
def Missed (s p : Code) : Prop := Safe E p ∧ ¬ Signals E s p

theorem safe_iff (p : Code) : Safe E p ↔ ¬ Signals E p p := by
  simp [Safe, Clear, Signals]

/-- A search accepting all and only true non-firing claims cannot exist.
Its own code gives a specific true claim it misses. -/
theorem diagonal (s : Code) (hs : Sound E s) : Missed E s s := by
  have silent : ¬ Signals E s s := fun fires => (safe_iff E s).1 (hs s fires) fires
  exact ⟨(safe_iff E s).2 silent, silent⟩

theorem no_complete_search (s : Code) :
    ¬ (∀ p, Signals E s p ↔ Safe E p) := by
  intro h
  have gap := diagonal E s (fun p => (h p).1)
  exact gap.2 ((h s).2 gap.1)

/-- If s were to accept this particular wrapper, it would cause precisely
the event its certificate rules out. -/
theorem wrapper_silent (s p : Code) (hs : Sound E s) :
    ¬ Signals E s (.race s p) := by
  rintro ⟨t, hit⟩
  have h := hs (.race s p) ⟨t, hit⟩ t
  simp [run, hit] at h

/-- Forward reduction. For every original question p, we construct a new
question on which s is silent. Its truth is exactly the truth for p. -/
theorem safe_to_missed (s : Code) (hs : Sound E s) (p : Code) :
    Safe E p ↔ Missed E s (.race s p) := by
  have silent := wrapper_silent E s p hs
  constructor
  · intro clear
    refine ⟨?_, silent⟩
    intro t
    have off : run E s (.race s p) t = false := by
      cases h : run E s (.race s p) t with
      | false => rfl
      | true => exact (silent ⟨t, h⟩).elim
    simp [run, off, clear t]
  · intro h t
    have off := h.1 t
    simp [run] at off
    exact off.2

/-- Reverse reduction. This wrapper fires if the input question is false
or if the solver ever certifies it. Its silence means exactly "missed". -/
theorem missed_to_safe (s p : Code) :
    Missed E s p ↔ Safe E (.race (.pin s p) p) := by
  simp [Missed, Safe, Clear, Signals, run, forall_and, and_comm]

theorem reduction_injective (s p q : Code) :
    Code.race s p = Code.race s q → p = q := by
  intro h
  exact (Code.race.inj h).2

/-- The residue contains distinct finite programs of arbitrarily high depth. -/
def depth : Code → Nat
  | .native _ => 0
  | .only p => depth p + 1
  | .join a b | .pin a b | .race a b => max (depth a) (depth b) + 1

theorem unbounded_residue (s : Code) (hs : Sound E s) (n : Nat) :
    ∃ p, n ≤ depth p ∧ Missed E s p := by
  induction n with
  | zero => exact ⟨s, Nat.zero_le _, diagonal E s hs⟩
  | succ n ih =>
    obtain ⟨p, big, gap⟩ := ih
    exact ⟨.race s p, by simp only [depth]; omega, (safe_to_missed E s hs p).1 gap.1⟩

/-- The quantifier order matters. Every fixed sound method has gaps, yet
each individually justified truth can be included by a finite equality test.
Constructing the test does not justify its answer. -/
theorem no_absolute_gap (p : Code) (hp : Safe E p) :
    ∃ s, Sound E s ∧ Signals E s p := by
  refine ⟨.only p, ?_, ⟨0, by simp [run]⟩⟩
  rintro q ⟨t, h⟩
  simp [run] at h
  rw [h]
  exact hp

/-- Given an external soundness justification for s, one can keep all its
successes and add its diagonal case. The new solver still has its own gap. -/
theorem strict_extension (s : Code) (hs : Sound E s) :
    ∃ u, Sound E u ∧ (∀ p, Signals E s p → Signals E u p) ∧
      Missed E s s ∧ Signals E u s ∧ Missed E u u := by
  let u := Code.join s (.only s)
  have gap := diagonal E s hs
  have hu : Sound E u := by
    rintro p ⟨t, hit⟩
    simp [u, run] at hit
    rcases hit with fired | eq
    · exact hs p ⟨t, fired⟩
    · rw [eq]
      exact gap.1
  refine ⟨u, hu, ?_, gap, ⟨0, by simp [u, run]⟩, diagonal E u hu⟩
  rintro p ⟨t, hit⟩
  exact ⟨t, by simp [u, run, hit]⟩

/-- Even a second search need only cover the first one's gaps. Allow
overlap. Their union still misses a common true statement. -/
theorem common_gap (s u : Code) (hs : Sound E s) (hu : Sound E u) :
    ∃ p, Missed E s p ∧ Missed E u p := by
  have soundBoth : Sound E (.join s u) := by
    rintro p ⟨t, hit⟩
    simp [run] at hit
    exact hit.elim (fun h => hs p ⟨t, h⟩) (fun h => hu p ⟨t, h⟩)
  have gap := diagonal E (.join s u) soundBoth
  refine ⟨.join s u, ⟨gap.1, ?_⟩, ⟨gap.1, ?_⟩⟩
  · rintro ⟨t, hit⟩
    exact gap.2 ⟨t, by simp [run, hit]⟩
  · rintro ⟨t, hit⟩
    exact gap.2 ⟨t, by simp [run, hit]⟩

theorem no_residue_recognizer (s : Code) (hs : Sound E s) :
    ¬ ∃ u, ∀ p, Signals E u p ↔ Missed E s p := by
  rintro ⟨u, hu⟩
  obtain ⟨p, gs, gu⟩ := common_gap E s u hs (fun q h => ((hu q).1 h).1)
  exact gu.2 ((hu p).2 gs)


/-- Arbitrary input x, not just self-application. For a universal effective
native table this includes ordinary program nonhalting. -/
theorem input_to_residue (s : Code) (hs : Sound E s) (a x : Code) :
    (∀ t, run E a x t = false) ↔ Missed E s (.race s (.pin a x)) := by
  rw [← safe_to_missed E s hs (.pin a x)]
  simp [Safe, Clear, run]

/-- A changing sequence of methods is covered if its entire stream of
certificates can be searched by a single program, for example by dovetailing. -/
theorem gap_across_rounds (method : Nat → Code) (hs : ∀ n, Sound E (method n))
    (combined : Code) (aggregate : ∀ p, Signals E combined p ↔
       ∃ n, Signals E (method n) p) :
    ∃ p, Safe E p ∧ ∀ n, ¬ Signals E (method n) p := by
  have sound : Sound E combined := by
    intro p h
    obtain ⟨n, ok⟩ := (aggregate p).1 h
    exact hs n p ok
  have gap := diagonal E combined sound
  exact ⟨combined, gap.1, fun n h => gap.2 ((aggregate combined).2 ⟨n, h⟩)⟩

/-! ## 3. What if the answer can change indefinitely?

The first level (a universal test) admits correct guesses in the limit.
One more quantifier suffices to defeat all convergent guessers in the model.
-/

def Eventually (f : Trace) (b : Bool) : Prop := ∃ n, ∀ t ≥ n, f t = b
def guess (f : Trace) (t : Nat) : Bool := check (List.range (t+1)) f

theorem guess_clear {f : Trace} (h : Clear f) : Eventually (guess f) true := by
  exact ⟨0, fun t _ => (check_spec _ f).2 (fun i _ => h i)⟩

theorem guess_refuted {f : Trace} (i : Nat) (h : f i = true) :
    Eventually (guess f) false := by
  refine ⟨i, ?_⟩
  intro t ht
  cases g : guess f t with
  | false => rfl
  | true =>
    have off := (check_spec (List.range (t+1)) f).1 g i (List.mem_range.mpr (by omega))
    simp [h] at off

theorem guess_correct (f : Trace) :
    (Clear f ∧ Eventually (guess f) true) ∨
    (¬ Clear f ∧ Eventually (guess f) false) := by
  by_cases h : Clear f
  · exact .inl ⟨h, guess_clear h⟩
  · refine .inr ⟨h, ?_⟩
    simp [Clear] at h
    obtain ⟨i, hi⟩ := h
    exact guess_refuted i hi

/-- A concrete family of two-quantifier questions. Are there arbitrarily
late false bits on the specified program's own trace? -/
def LateZeros (p : Code) : Prop := ∀ n, ∃ t ≥ n, run E p p t = false

theorem late_iff (p : Code) : LateZeros E p ↔ ¬ Eventually (run E p p) true := by
  simp [LateZeros, Eventually]

/-- Even allowing arbitrarily many retractions before eventual correctness
cannot cover all of these questions. No modulus of convergence is requested. -/
theorem no_universal_limit (s : Code) :
    ¬ (∀ p, Eventually (run E s p) true ↔ LateZeros E p) := by
  intro h
  have paradox := (h s).trans (late_iff E s)
  exact (fun hn => hn (paradox.mpr hn)) (fun y => paradox.mp y y)

/-! Small exact controls. Native 0 is silent, 1 fires late, 2 alternates.
The toy table is for regression checks only. The theorems quantify over E. -/
private def demo : Engine
  | 0, _, _ => false
  | 1, _, t => decide (t = 37)
  | 2, _, t => decide (t % 2 = 0)
  | _, _, _ => true

example : guess (run demo (.native 1) (.native 0)) 36 = true := by decide
example : guess (run demo (.native 1) (.native 0)) 37 = false := by decide
example : guess (run demo (.native 1) (.native 0)) 38 = false := by decide
example : run demo (.race (.native 0) (.native 1)) (.native 2) 37 = true := by decide
example : run demo (.race (.pin (.native 2) (.native 0)) (.native 1))
    (.native 0) 35 = false := by decide
example : Sound demo (.native 0) := by
  rintro p ⟨t, hit⟩
  simp [run, demo] at hit
example : ¬ Sound demo (.native 3) := by
  intro sound
  have off := sound (.native 1) ⟨0, rfl⟩ 37
  contradiction

end HASASimulationResidue
