import Std

/-! Finite experiments with adversarial response errors. The measurement
allowance is separate from the per-expression prediction tolerance. -/
namespace UrHASA.Uncertain

variable {W I T Q R : Type}

/-- A state lists possible completed worlds and the number of wrong
measurements still available in each. Missing rows contribute no observations. -/
abbrev State (W : Type) := List (W × Nat)

structure Lab (W Q R : Type) where
  experiments : List Q
  answers : Q → List R
  price : Q → Nat
  truth : W → Q → R
  positive : ∀ q, 0 < price q
  honest : ∀ w q, truth w q ∈ answers q

variable [DecidableEq R]

def wrong (L : Lab W Q R) (w : W) (q : Q) (r : R) : Nat :=
  if L.truth w q = r then 0 else 1

def update (L : Lab W Q R) (v : State W) (q : Q) (r : R) : State W :=
  v.filterMap fun (w,k) =>
    if wrong L w q r ≤ k then some (w, k - wrong L w q r) else none

theorem update_iff (L : Lab W Q R) (v : State W) (q : Q) (r : R) (w : W) (k : Nat) :
    (w,k) ∈ update L v q r ↔ (w,k + wrong L w q r) ∈ v := by
  rw [update, List.mem_filterMap]
  constructor
  · rintro ⟨⟨u,j⟩, h, e⟩
    dsimp at e
    split at e
    · simp only [Option.some.injEq, Prod.mk.injEq] at e
      rcases e with ⟨rfl, rfl⟩
      rw [Nat.sub_add_cancel (by assumption)]
      exact h
    · contradiction
  · intro h
    refine ⟨(w,k + wrong L w q r), h, ?_⟩
    simp [Nat.le_add_left]

def replay (L : Lab W Q R) (v : State W) (d : List (Q × R)) : State W :=
  d.foldl (fun s a => update L s a.1 a.2) v

def spent (L : Lab W Q R) (w : W) (d : List (Q × R)) : Nat :=
  (d.map fun a => wrong L w a.1 a.2).sum

theorem replay_iff (L : Lab W Q R) (v : State W) (d : List (Q × R)) (w : W) (k : Nat) :
    (w,k) ∈ replay L v d ↔ (w,k + spent L w d) ∈ v := by
  induction d generalizing v with
  | nil => simp [replay, spent]
  | cons a d ih =>
    change (w,k) ∈ replay L (update L v a.1 a.2) d ↔ _
    rw [ih, update_iff]
    simp [spent, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

theorem honest_survives (L : Lab W Q R) {v : State W} {w : W} {k : Nat}
    (h : (w,k) ∈ v) (q : Q) : (w,k) ∈ update L v q (L.truth w q) := by
  simpa [update_iff, wrong] using h

/-- Each task has a finite catalogue of executable target terms. A witness
is a single syntax tree that works simultaneously in every surviving world.
For Hamming error p/d use loss = d * mismatches and cap = p * rows. -/
structure Workload (W I T : Type) where
  tasks : List I
  terms : I → List T
  loss : W → I → T → Nat
  cap : I → Nat

def safe (M : Workload W I T) (v : State W) (i : I) (t : T) : Bool :=
  v.all (fun a => decide (M.loss a.1 i t ≤ M.cap i))

def covered (M : Workload W I T) (v : State W) (i : I) : Bool :=
  (M.terms i).any (safe M v i)

def count (M : Workload W I T) (v : State W) : Nat :=
  (M.tasks.filter (covered M v)).length

theorem covered_iff (M : Workload W I T) (v : State W) (i : I) :
    covered M v i = true ↔
      ∃ t ∈ M.terms i, ∀ a ∈ v, M.loss a.1 i t ≤ M.cap i := by
  simp [covered, safe]

theorem true_bound (M : Workload W I T) {v : State W} {i : I} {t : T}
    (h : safe M v i t = true) {w : W} {k : Nat} (alive : (w,k) ∈ v) :
    M.loss w i t ≤ M.cap i := by
  simp [safe] at h
  exact h w k alive

theorem count_dominates (M : Workload W I T) (v : State W) (emit : I → Bool)
    (valid : ∀ i, emit i = true → ∃ t ∈ M.terms i, ∀ a ∈ v, M.loss a.1 i t ≤ M.cap i) :
    (M.tasks.filter emit).length ≤ count M v := by
  unfold count
  induction M.tasks with
  | nil => simp
  | cons i xs ih =>
    have h := fun e => (covered_iff M v i).mpr (valid i e)
    cases he : emit i <;> cases hc : covered M v i <;> simp [he, hc] at *
    all_goals omega

theorem evidence_mono (L : Lab W Q R) (M : Workload W I T) (v : State W)
    (q : Q) (r : R) : count M v ≤ count M (update L v q r) := by
  apply count_dominates
  intro i hi
  obtain ⟨t,ht,h⟩ := (covered_iff M v i).mp hi
  exact ⟨t, ht, fun (w,k) hk => h (w,k+wrong L w q r) ((update_iff ..).mp hk)⟩

/-- Positive tolerance does not license unchecked composition. Each map
agrees with the identity on two of three inputs. The composition agrees
on only one. -/
def mismatches (f : Nat → Nat) : Nat :=
  ([0,1,2].filter fun x => f x != x).length

theorem approximate_nesting_fails :
    ∃ f g, mismatches f ≤ 1 ∧ mismatches g ≤ 1 ∧ mismatches (g ∘ f) > 1 := by
  exact ⟨fun x => if x = 0 then 2 else x, fun x => if x = 1 then 2 else x, by decide⟩

/-- Replacing the entire target syntax by representatives is exact when
they preserve the simultaneous profile, even after later observations.
The same representative must work across all worlds, not one per world. -/
theorem catalogue_iff {S : Type} (M : Workload W I T) (v : State W) (i : I)
    (loss : W → S → Nat)
    (real : ∀ t ∈ M.terms i, ∃ s, ∀ a ∈ v, loss a.1 s = M.loss a.1 i t)
    (full : ∀ s, ∃ t ∈ M.terms i, ∀ a ∈ v, loss a.1 s = M.loss a.1 i t) :
    covered M v i = true ↔ ∃ s, ∀ a ∈ v, loss a.1 s ≤ M.cap i := by
  rw [covered_iff]
  constructor
  · rintro ⟨t,ht,h⟩
    obtain ⟨s,hs⟩ := real t ht
    exact ⟨s, fun a ha => by rw [hs a ha]; exact h a ha⟩
  · rintro ⟨s,hs⟩
    obtain ⟨t,ht,h⟩ := full s
    exact ⟨t,ht, fun a ha => by rw [← h a ha]; exact hs a ha⟩

end UrHASA.Uncertain
