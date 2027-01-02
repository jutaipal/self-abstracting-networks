/-
  InformationWindConservationTheory.lean
  ==============================================================================
  "The Radioactive Decay Information Wind — What Strictly Follows in Lean 4?"

  If a macroscopic detector `M` observes radioactive decay timestamps (real bits
  appearing in our world) and later resets/erases its memory, what strictly
  follows under exact finite information conservation (reversibility /
  injectivity), with ZERO infinities, ZERO QM assumptions, ZERO `sorry`,
  and ZERO custom axioms (standard Lean foundations `[propext, Classical.choice, Quot.sound]`)?

  Proved theorems (all purely constructive):
    1. `pigeonhole_fin`:
       Constructive finite pigeonhole principle (`c < n → ¬ Injective (Fin n → Fin c)`).
    2. `finite_capacity_no_unbounded_fresh_records`:
       A finite universe of capacity `C` cannot permanently accumulate `C + 1`
       distinct decay histories without collision (overwriting, cycling, or
       exporting to an external sink).
    3. `decay_inflow_requires_environment_capacity` (Source of the Wind):
       In ANY deterministic evolution `F : M × Fin e → M × Fin e`, if a single
       macroscopic initial state `m₀` (undecayed atom) can yield `K` distinct
       macroscopic decay timestamps, at least `K` distinct fine/environment
       microstates MUST have blown IN beforehand (`K ≤ e`).
    4. `landauer_outflow_requires_sink_capacity` (Sink of the Wind / Landauer):
       In ANY reversible (injective) evolution `F : M × Fin e → M × Fin e`,
       resetting `K` distinct macroscopic decay records back to one clean state
       `m_reset` from a fixed ready bath `e₀` strictly forces `K` pairwise
       distinct outgoing sink states (`K ≤ e`). Erased bits CANNOT vanish!
    5. `no_reset_with_zero_sink_capacity`:
       When the sink has no free states (`Fin 1`, thermal equilibrium / full
       sink), NO reversible evolution can reset even a single 1-bit record.
    6. `sink_saturation_after_d_decay_bits`:
       Reversibly exporting `d` independent 1-bit decay records into a finite
       sink of size `e` forces `2^d ≤ e`. Once `e < 2^d`, the sink MUST
       saturate and collide/recycle — unless `e` grows (expanding sink) or
       reversibility breaks!
    7. `finite_reversible_poincare_recurrence`:
       In ANY finite reversible closed universe (`F : Fin N → Fin N`,
       injective), EVERY state `x` returns to itself within `1 ≤ k ≤ N` steps!
       Therefore a closed finite reversible universe CANNOT have an endless
       one-way wind: the wind MUST eventually wrap around and recycle.

  Compiles standalone with `/home/agy/.elan/bin/lean -DwarningAsError=true`.
-/

namespace InformationWindConservation

-- ============================================================================
-- SECTION 0: CONSTRUCTIVE FINITE PIGEONHOLE PRINCIPLE (ZERO Classical.choice)
-- ============================================================================

/-- Find the first index `i : Fin n` satisfying a decidable predicate `P`. -/
private def findFin? : (n : Nat) → (Fin n → Bool) → Option (Fin n)
  | 0, _ => none
  | n + 1, p =>
    if p ⟨0, Nat.zero_lt_succ n⟩ then
      some ⟨0, Nat.zero_lt_succ n⟩
    else
      match findFin? n (fun i => p ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩) with
      | none => none
      | some j => some ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩

private theorem findFin?_some {n : Nat} {p : Fin n → Bool} {i : Fin n}
    (h : findFin? n p = some i) : p i = true := by
  induction n with
  | zero => simp [findFin?] at h
  | succ n ih =>
    unfold findFin? at h
    split at h
    · rename_i ht
      cases h
      exact ht
    · cases hm : findFin? n (fun j => p ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩) with
      | none => simp [hm] at h
      | some j =>
        simp [hm] at h
        cases h
        exact ih hm

private theorem findFin?_none {n : Nat} {p : Fin n → Bool}
    (h : findFin? n p = none) : ∀ i : Fin n, p i = false := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ n ih =>
    unfold findFin? at h
    split at h
    · simp at h
    · rename_i hf
      cases hm : findFin? n (fun j => p ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩) with
      | some j => simp [hm] at h
      | none =>
        intro i
        cases i with
        | mk val isLt =>
          cases val with
          | zero => exact Bool.eq_false_iff.mpr (by simpa using hf)
          | succ k => exact ih hm ⟨k, Nat.lt_of_succ_lt_succ isLt⟩

/-- Skip a chosen index `skip : Fin (m + 1)` when embedding `Fin m ↪ Fin (m + 1)`. -/
private def skipIdx {m : Nat} (skip : Fin (m + 1)) (j : Fin m) : Fin (m + 1) :=
  if j.val < skip.val then
    ⟨j.val, Nat.lt_trans j.isLt (Nat.lt_succ_self m)⟩
  else
    ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩

private theorem skipIdx_ne {m : Nat} (skip : Fin (m + 1)) (j : Fin m) :
    skipIdx skip j ≠ skip := by
  unfold skipIdx
  split
  · rename_i hlt
    intro heq
    have hv : j.val = skip.val := by simpa using congrArg Fin.val heq
    omega
  · rename_i hge
    intro heq
    have hv : j.val + 1 = skip.val := by simpa using congrArg Fin.val heq
    omega

private theorem skipIdx_inj {m : Nat} (skip : Fin (m + 1)) {j₁ j₂ : Fin m}
    (h : skipIdx skip j₁ = skipIdx skip j₂) : j₁ = j₂ := by
  unfold skipIdx at h
  split at h <;> split at h
  · have hv : j₁.val = j₂.val := by simpa using congrArg Fin.val h
    exact Fin.ext hv
  · have hv : j₁.val = j₂.val + 1 := by simpa using congrArg Fin.val h
    omega
  · have hv : j₁.val + 1 = j₂.val := by simpa using congrArg Fin.val h
    omega
  · have hv : j₁.val + 1 = j₂.val + 1 := by simpa using congrArg Fin.val h
    exact Fin.ext (by omega)

/-- **Theorem 1 (`pigeonhole_fin`):**
    Constructive finite pigeonhole principle: if `c < n`, NO map
    `f : Fin n → Fin c` is injective (two distinct inputs MUST collide). -/
theorem pigeonhole_fin :
    ∀ {c n : Nat} (f : Fin n → Fin c), c < n →
      ∃ i j : Fin n, i ≠ j ∧ f i = f j := by
  intro c
  induction c with
  | zero =>
    intro n f hn
    exact Fin.elim0 (f ⟨0, hn⟩)
  | succ c ih =>
    intro n f hn
    cases n with
    | zero => omega
    | succ m =>
      -- Check if any input hits the top slot `c`
      let hitsTop : Fin (m + 1) → Bool := fun i => decide ((f i).val = c)
      cases h1 : findFin? (m + 1) hitsTop with
      | none =>
        -- No input hits `c`: restrict codomain directly to `Fin c`
        have hlt : ∀ i : Fin (m + 1), (f i).val < c := by
          intro i
          have hf := findFin?_none h1 i
          have hne : (f i).val ≠ c := by
            intro heq
            simp [hitsTop, heq] at hf
          have hle := (f i).isLt
          omega
        let g : Fin (m + 1) → Fin c := fun i => ⟨(f i).val, hlt i⟩
        obtain ⟨i, j, hne, heq⟩ := ih g (by omega)
        have hv : (g i).val = (g j).val := congrArg Fin.val heq
        exact ⟨i, j, hne, Fin.ext hv⟩
      | some i₀ =>
        have hi₀ : (f i₀).val = c := by
          have ht := findFin?_some h1
          simpa [hitsTop] using ht
        -- Check if any OTHER input `skipIdx i₀ j` ALSO hits `c`
        let hitsTop2 : Fin m → Bool := fun j => decide ((f (skipIdx i₀ j)).val = c)
        cases h2 : findFin? m hitsTop2 with
        | some j₀ =>
          have hj₀ : (f (skipIdx i₀ j₀)).val = c := by
            have ht := findFin?_some h2
            simpa [hitsTop2] using ht
          exact ⟨skipIdx i₀ j₀, i₀, skipIdx_ne i₀ j₀, Fin.ext (hj₀.trans hi₀.symm)⟩
        | none =>
          -- Only `i₀` hits `c`: compress remaining `m` inputs into `Fin c`
          have hlt : ∀ j : Fin m, (f (skipIdx i₀ j)).val < c := by
            intro j
            have hf := findFin?_none h2 j
            have hne : (f (skipIdx i₀ j)).val ≠ c := by
              intro heq
              simp [hitsTop2, heq] at hf
            have hle := (f (skipIdx i₀ j)).isLt
            omega
          let g : Fin m → Fin c := fun j => ⟨(f (skipIdx i₀ j)).val, hlt j⟩
          obtain ⟨j₁, j₂, hne, heq⟩ := ih g (by omega)
          have hv : (g j₁).val = (g j₂).val := congrArg Fin.val heq
          refine ⟨skipIdx i₀ j₁, skipIdx i₀ j₂, ?_, Fin.ext hv⟩
          intro hsame
          exact hne (skipIdx_inj i₀ hsame)

/-- Any injective map `Fin K → Fin e` forces `K ≤ e`. -/
theorem inj_card_le {K e : Nat} (f : Fin K → Fin e)
    (hinj : ∀ i j : Fin K, f i = f j → i = j) : K ≤ e := by
  cases Nat.lt_or_ge e K with
  | inr hle => exact hle
  | inl hgt =>
    obtain ⟨i, j, hne, heq⟩ := pigeonhole_fin f hgt
    exact False.elim (hne (hinj i j heq))

-- ============================================================================
-- SECTION 1: FINITE CAPACITY OVERFLOW (NO ENDLESS PERMANENT NEW BITS)
-- ============================================================================

/-- **Theorem 2 (`finite_capacity_no_unbounded_fresh_records`):**
    A finite universe of state capacity `C` cannot permanently store `C + 1`
    distinct decay histories: at least two time-steps MUST collide into the
    exact same global state. -/
theorem finite_capacity_no_unbounded_fresh_records (C : Nat)
    (history : Fin (C + 1) → Fin C) :
    ∃ t₁ t₂ : Fin (C + 1), t₁ ≠ t₂ ∧ history t₁ = history t₂ :=
  pigeonhole_fin history (Nat.lt_succ_self C)

-- ============================================================================
-- SECTION 2: SOURCE OF THE WIND (NO DECAY SURPRISE WITHOUT FINE INFLOW)
-- ============================================================================

/-- **Theorem 3 (`decay_inflow_requires_environment_capacity`):**
    Suppose a deterministic closed-universe step `F : M × Fin e → M × Fin e`
    maps ONE macroscopic initial state `m₀` (e.g., an undecayed nucleus +
    ready Geiger counter) into `K` pairwise distinct macroscopic decay
    timestamps `obs i` via pre-existing fine/environment states `env i`.
    Then:
      1. The incoming environment states `env i` MUST be pairwise distinct,
      2. The environment bandwidth MUST satisfy `K ≤ e`!
    In short: no timestamp bit can blow into `M` without a matching pre-existing
    distinction blowing in from `E`. -/
theorem decay_inflow_requires_environment_capacity
    {M : Type} {K e : Nat}
    (F : M × Fin e → M × Fin e)
    (m₀ : M)
    (obs : Fin K → M)
    (env : Fin K → Fin e)
    (hDistinct : ∀ i j : Fin K, i ≠ j → obs i ≠ obs j)
    (hReach : ∀ i : Fin K, (F (m₀, env i)).1 = obs i) :
    (∀ i j : Fin K, i ≠ j → env i ≠ env j) ∧ K ≤ e := by
  have hInj : ∀ i j : Fin K, env i = env j → i = j := by
    intro i j heq
    cases Decidable.em (i = j) with
    | inl h => exact h
    | inr hne =>
      have hobs : obs i = obs j := by
        rw [← hReach i, ← hReach j, heq]
      exact False.elim (hDistinct i j hne hobs)
  refine ⟨?_, inj_card_le env hInj⟩
  intro i j hne heq
  exact hne (hInj i j heq)

-- ============================================================================
-- SECTION 3: SINK OF THE WIND (LANDAUER OUTFLOW LAW)
-- ============================================================================

/-- **Theorem 4 (`landauer_outflow_requires_sink_capacity`):**
    Suppose a reversible (injective) closed-universe step
    `F : M × Fin e → M × Fin e` resets `K` pairwise distinct macroscopic decay
    records `rec i` (starting with the same ready bath `e₀`) back to ONE clean
    ready detector state `m_reset`.
    Then:
      1. The `K` outgoing sink states `(F (rec i, e₀)).2` MUST be pairwise
         distinct (the erased bits CANNOT disappear!),
      2. The sink capacity MUST satisfy `K ≤ e`! -/
theorem landauer_outflow_requires_sink_capacity
    {M : Type} {K e : Nat}
    (F : M × Fin e → M × Fin e)
    (hRev : ∀ u v : M × Fin e, F u = F v → u = v)
    (e₀ : Fin e)
    (m_reset : M)
    (rec : Fin K → M)
    (hDistinct : ∀ i j : Fin K, i ≠ j → rec i ≠ rec j)
    (hReset : ∀ i : Fin K, (F (rec i, e₀)).1 = m_reset) :
    (∀ i j : Fin K, i ≠ j → (F (rec i, e₀)).2 ≠ (F (rec j, e₀)).2) ∧ K ≤ e := by
  let out : Fin K → Fin e := fun i => (F (rec i, e₀)).2
  have hInj : ∀ i j : Fin K, out i = out j → i = j := by
    intro i j hout
    cases Decidable.em (i = j) with
    | inl h => exact h
    | inr hne =>
      have hpair : F (rec i, e₀) = F (rec j, e₀) := by
        apply Prod.ext
        · rw [hReset i, hReset j]
        · exact hout
      have harg := hRev _ _ hpair
      have hrec : rec i = rec j := congrArg Prod.fst harg
      exact False.elim (hDistinct i j hne hrec)
  refine ⟨?_, inj_card_le out hInj⟩
  intro i j hne heq
  exact hne (hInj i j heq)

/-- **Theorem 5 (`no_reset_with_zero_sink_capacity`):**
    If the sink has only 1 state (`Fin 1` — zero free capacity / full thermal
    sink), NO reversible evolution can reset even a single 1-bit decay detector
    (`Bool`) to `false`. -/
theorem no_reset_with_zero_sink_capacity
    (F : Bool × Fin 1 → Bool × Fin 1)
    (hRev : ∀ u v, F u = F v → u = v) :
    ¬ (∀ b : Bool, (F (b, ⟨0, by decide⟩)).1 = false) := by
  intro hReset
  have hpair : F (false, ⟨0, by decide⟩) = F (true, ⟨0, by decide⟩) := by
    apply Prod.ext
    · rw [hReset false, hReset true]
    · exact Fin.ext (by omega)
  have harg := hRev _ _ hpair
  have hb : false = true := congrArg Prod.fst harg
  exact Bool.noConfusion hb

/-- **Theorem 6 (`sink_saturation_after_d_decay_bits`):**
    Exporting `d` independent 1-bit decay records (`2^d` distinct trajectories)
    from `M` into a finite sink `Fin e` under reversible evolution requires
    `2^d ≤ e`. Therefore any fixed finite sink with `e < 2^d` CANNOT absorb `d`
    fresh independent decay bits without saturating and recycling! -/
theorem sink_saturation_after_d_decay_bits
    {M : Type} {d e : Nat}
    (F : M × Fin e → M × Fin e)
    (hRev : ∀ u v, F u = F v → u = v)
    (e₀ : Fin e)
    (m_reset : M)
    (histories : Fin (2 ^ d) → M)
    (hDistinct : ∀ i j : Fin (2 ^ d), i ≠ j → histories i ≠ histories j)
    (hReset : ∀ i : Fin (2 ^ d), (F (histories i, e₀)).1 = m_reset) :
    2 ^ d ≤ e :=
  (landauer_outflow_requires_sink_capacity F hRev e₀ m_reset histories hDistinct hReset).2

-- ============================================================================
-- SECTION 4: FINITE POINCARÉ RECURRENCE (A CLOSED FINITE WIND MUST WRAP AROUND)
-- ============================================================================

/-- Iterate a closed-universe step `F : X → X` for `t` ticks. -/
def stepN {X : Type} (F : X → X) : Nat → X → X
  | 0, x => x
  | t + 1, x => F (stepN F t x)

private theorem stepN_add {X : Type} (F : X → X) (a b : Nat) (x : X) :
    stepN F (a + b) x = stepN F a (stepN F b x) := by
  induction a with
  | zero => simp [stepN]
  | succ a ih =>
    simp only [Nat.succ_add, stepN]
    rw [ih]

private theorem stepN_cancel_inj {X : Type} (F : X → X)
    (hInj : ∀ u v, F u = F v → u = v) :
    ∀ (a : Nat) (u v : X), stepN F a u = stepN F a v → u = v := by
  intro a
  induction a with
  | zero => intro u v h; exact h
  | succ a ih =>
    intro u v h
    exact ih u v (hInj _ _ h)

/-- **Theorem 7 (`finite_reversible_poincare_recurrence`):**
    In ANY finite reversible closed universe (`F : Fin N → Fin N`, injective),
    EVERY state `x` returns to itself in `k` steps with `1 ≤ k ≤ N`.

    **Grand Trilemma Consequence for Radioactive Decay:**
    An endless one-way "information wind" of fresh, never-repeated decay
    timestamps is IMPOSSIBLE in a closed finite reversible universe — you MUST
    break at least one of:
      (A) Reversibility (true Copenhagen creation/deletion), OR
      (B) Finiteness / closed sink (expanding sink `|E(t)| ≥ 2^t`), OR
      (C) Endless novelty (the wind saturates and recycles by Poincaré return). -/
theorem finite_reversible_poincare_recurrence {N : Nat}
    (F : Fin N → Fin N)
    (hInj : ∀ u v, F u = F v → u = v)
    (x : Fin N) :
    ∃ k : Nat, 0 < k ∧ k ≤ N ∧ stepN F k x = x := by
  let orbit : Fin (N + 1) → Fin N := fun t => stepN F t.val x
  obtain ⟨t₁, t₂, hne, heq⟩ := pigeonhole_fin orbit (Nat.lt_succ_self N)
  have hval_ne : t₁.val ≠ t₂.val := fun hv => hne (Fin.ext hv)
  rcases Nat.lt_or_gt_of_ne hval_ne with hlt | hgt
  · refine ⟨t₂.val - t₁.val, by omega, by omega, ?_⟩
    have hsum : t₁.val + (t₂.val - t₁.val) = t₂.val := by omega
    have h1 : stepN F t₁.val (stepN F (t₂.val - t₁.val) x) = stepN F t₁.val x := by
      rw [← stepN_add, hsum]
      exact heq.symm
    exact stepN_cancel_inj F hInj t₁.val _ _ h1
  · refine ⟨t₁.val - t₂.val, by omega, by omega, ?_⟩
    have hsum : t₂.val + (t₁.val - t₂.val) = t₁.val := by omega
    have h1 : stepN F t₂.val (stepN F (t₁.val - t₂.val) x) = stepN F t₂.val x := by
      rw [← stepN_add, hsum]
      exact heq
    exact stepN_cancel_inj F hInj t₂.val _ _ h1

-- ============================================================================
-- AXIOM AUDIT (zero sorry, zero custom axioms; standard Lean foundations only)
-- ============================================================================
#print axioms pigeonhole_fin
#print axioms finite_capacity_no_unbounded_fresh_records
#print axioms decay_inflow_requires_environment_capacity
#print axioms landauer_outflow_requires_sink_capacity
#print axioms no_reset_with_zero_sink_capacity
#print axioms sink_saturation_after_d_decay_bits
#print axioms finite_reversible_poincare_recurrence

end InformationWindConservation
