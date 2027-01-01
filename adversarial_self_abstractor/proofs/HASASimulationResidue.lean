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

