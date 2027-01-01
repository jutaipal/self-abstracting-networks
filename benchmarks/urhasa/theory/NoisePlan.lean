import Uncertain

namespace UrHASA.Uncertain

variable {W I T Q R A : Type} [DecidableEq R]

def high (base : Nat) (xs : List A) (f : A → Nat) :=
  xs.foldr (fun x z => max (f x) z) base

def low (base : Nat) (xs : List A) (f : A → Nat) :=
  xs.foldr (fun x z => min (f x) z) base

theorem high_iff (g b : Nat) (xs : List A) (f : A → Nat) :
    g ≤ high b xs f ↔ g ≤ b ∨ ∃ x ∈ xs, g ≤ f x := by
  induction xs with
  | nil => simp [high]
  | cons x xs ih =>
    change g ≤ max (f x) (high b xs f) ↔ _
    have z : g ≤ max (f x) (high b xs f) ↔ g ≤ f x ∨ g ≤ high b xs f := by omega
    rw [z, ih]
    simp only [List.mem_cons, or_and_right, exists_or, exists_eq_left]
    simp [or_comm, or_left_comm]

theorem low_iff (g b : Nat) (xs : List A) (f : A → Nat) :
    g ≤ low b xs f ↔ g ≤ b ∧ ∀ x ∈ xs, g ≤ f x := by
  induction xs with
  | nil => simp [low]
  | cons x xs ih =>
    change g ≤ min (f x) (low b xs f) ↔ _
    have z : g ≤ min (f x) (low b xs f) ↔ g ≤ f x ∧ g ≤ low b xs f := by omega
    rw [z, ih]
    simp [and_comm, and_left_comm]

def available (L : Lab W Q R) (b : Nat) :=
  L.experiments.filter (fun q => decide (L.price q ≤ b))

def possible (L : Lab W Q R) (v : State W) (q : Q) :=
  (L.answers q).filter (fun r => !(update L v q r).isEmpty)

theorem exists_outcome (L : Lab W Q R) {v : State W} (hv : v ≠ []) (q : Q) :
    ∃ r ∈ possible L v q, update L v q r ≠ [] := by
  obtain ⟨⟨w,k⟩, h⟩ := List.exists_mem_of_ne_nil v hv
  have alive := honest_survives L h q
  have ne := List.ne_nil_of_mem alive
  exact ⟨L.truth w q, by simp [possible, L.honest, ne], ne⟩

/-- A decision tree certificate, defined without a value function. Every
affordable query must budget for each outcome that is still possible. -/
inductive Guarantees (L : Lab W Q R) (M : Workload W I T) (g : Nat) :
    Nat → State W → Prop
  | stop {b v} (h : g ≤ count M v) : Guarantees L M g b v
  | ask {b v} (q : Q) (legal : q ∈ L.experiments) (pay : L.price q ≤ b)
      (next : ∀ r ∈ possible L v q,
        Guarantees L M g (b - L.price q) (update L v q r)) :
      Guarantees L M g b v

variable {L : Lab W Q R} {M : Workload W I T} {v : State W} {g b : Nat}

theorem guarantee_bound (h : Guarantees L M g b v) (live : v ≠ []) :
    g ≤ M.tasks.length := by
  induction h with
  | stop h => exact Nat.le_trans h (List.length_filter_le ..)
  | ask q _ _ _ ih =>
    obtain ⟨r,hr,ne⟩ := exists_outcome L live q
    exact ih r hr ne

/-- Executable backward induction. Fuel is a depth bound. Later we prove
that fuel equal to the budget suffices for all positive integer prices. -/
def value (L : Lab W Q R) (M : Workload W I T) : Nat → Nat → State W → Nat
  | 0, _, s => count M s
  | d+1, budget, s =>
    high (count M s) (available L budget) fun q =>
      low M.tasks.length (possible L s q) fun r =>
        value L M d (budget - L.price q) (update L s q r)

theorem sound {d : Nat} (h : g ≤ value L M d b v) :
    Guarantees L M g b v := by
  induction d generalizing b v with
  | zero => exact .stop h
  | succ d ih =>
    rw [value, high_iff] at h
    rcases h with done | ⟨q,hq,worst⟩
    · exact .stop done
    · simp only [available, List.mem_filter, decide_eq_true_eq] at hq
      rw [low_iff] at worst
      exact .ask q hq.1 hq.2 (fun r hr => ih (worst.2 r hr))

theorem complete {d : Nat} (tree : Guarantees L M g b v)
    (hv : v ≠ []) (fuel : b ≤ d) : g ≤ value L M d b v := by
  induction tree generalizing d with
  | @stop b v h =>
    cases d with
    | zero => exact h
    | succ d => rw [value, high_iff]; exact Or.inl h
  | @ask b v q legal pay next ih =>
    have pos := L.positive q
    cases d with
    | zero => omega
    | succ d =>
      rw [value, high_iff]
      refine Or.inr ⟨q, by simp [available, legal, pay], ?_⟩
      rw [low_iff]
      refine ⟨guarantee_bound (.ask q legal pay next) hv, ?_⟩
      intro r hr
      have ne : update L v q r ≠ [] := by
        simp [possible] at hr
        exact hr.2
      exact ih r hr ne (by omega)

theorem optimal_iff (hv : v ≠ []) :
    Guarantees L M g b v ↔ g ≤ value L M b b v :=
  ⟨fun tree => complete tree hv (Nat.le_refl _), sound⟩

theorem achievable (L : Lab W Q R) (M : Workload W I T) (b : Nat) (v : State W) :
    Guarantees L M (value L M b b v) b v := sound (Nat.le_refl _)

theorem stopping_floor (L : Lab W Q R) (M : Workload W I T) (b : Nat)
    {v : State W} (hv : v ≠ []) : count M v ≤ value L M b b v :=
  (optimal_iff hv).mp (.stop (Nat.le_refl _))

/-- A specified first experiment attains g exactly when every possible
outcome has an affordable continuation attaining g. -/
def firstValue (L : Lab W Q R) (M : Workload W I T) (b : Nat) (v : State W) (q : Q) :=
  low M.tasks.length (possible L v q) fun r =>
    value L M (b - L.price q) (b - L.price q) (update L v q r)

theorem first_iff (hv : v ≠ []) {q : Q} (legal : q ∈ L.experiments)
    (pay : L.price q ≤ b) :
    g ≤ firstValue L M b v q ↔
    ∀ r ∈ possible L v q, Guarantees L M g (b - L.price q) (update L v q r) := by
  rw [firstValue, low_iff]
  constructor
  · exact fun h r hr => sound (h.2 r hr)
  · intro h
    refine ⟨guarantee_bound (.ask q legal pay h) hv, ?_⟩
    intro r hr
    have ne : update L v q r ≠ [] := by
      simp [possible] at hr
      exact hr.2
    exact (optimal_iff ne).mp (h r hr)

/-- If stopping cannot attain the requested score, these are precisely
the eligible next experiments. At the optimal score any such test is optimal. -/
theorem choose_next (hv : v ≠ []) (need : count M v < g) :
    g ≤ value L M b b v ↔
      ∃ q ∈ L.experiments, L.price q ≤ b ∧ g ≤ firstValue L M b v q := by
  rw [← optimal_iff hv]
  constructor
  · intro h
    cases h with
    | stop done => omega
    | ask q legal pay next =>
      exact ⟨q,legal,pay,(first_iff hv legal pay).mpr next⟩
  · rintro ⟨q,hq,pay,ok⟩
    exact .ask q hq pay ((first_iff hv hq pay).mp ok)

end UrHASA.Uncertain
