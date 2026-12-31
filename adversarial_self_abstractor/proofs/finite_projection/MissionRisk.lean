/-
A finite accounting rule for an adaptive search. A trace represents one
entire run including the data, adviser decisions and any random coins.
Repeating traces represents rational weights. Keep the sampling law fixed
within a theorem. There is no independence assumption.
-/
namespace SAN.MissionRisk

variable {T : Type}

def count (e : T → Bool) : List T → Nat
  | [] => 0
  | t :: ts => (if e t then 1 else 0) + count e ts

def total (ts : List T) : List (T → Bool) → Nat
  | [] => 0
  | e :: es => count e ts + total ts es

def occurs : List (T → Bool) → T → Bool
  | [], _ => false
  | e :: es, t => e t || occurs es t

theorem union_two (a b : T → Bool) (ts : List T) :
    count (fun t => a t || b t) ts ≤ count a ts + count b ts := by
  induction ts with
  | nil => simp [count]
  | cons t ts ih =>
    simp only [count]
    by_cases ha : a t = true <;> by_cases hb : b t = true <;> simp [ha, hb] <;> omega

/-- Index by possible FINAL claim slots, padding unused slots with false.
    Event i means a false claim is actually issued in slot i. The caller
    must establish the budget on the law of the adaptive run. -/
theorem family_control (es : List (T → Bool)) (ts : List T) (budget : Nat)
    (bound : total ts es ≤ budget) : count (occurs es) ts ≤ budget := by
  apply Nat.le_trans _ bound
  clear bound
  induction es with
  | nil =>
    induction ts with
    | nil => simp [count]
    | cons t ts ih => simpa [count, occurs, total] using ih
  | cons e es ih =>
    change count (fun t => e t || occurs es t) ts ≤ count e ts + total ts es
    exact Nat.le_trans (union_two _ _ _) (Nat.add_le_add (Nat.le_refl _) ih)

/-- On a true mechanism, "reached" means ANY adequate joint representation
    got to verification, including rescue routes and dormant proposals.
    No positive claim can be made without such a representation. -/
theorem miss_partition (reached issued : T → Bool) (ts : List T)
    (route : ∀ t, issued t = true → reached t = true) :
    count (fun t => !issued t) ts =
    count (fun t => !reached t) ts + count (fun t => reached t && !issued t) ts := by
  induction ts with
  | nil => simp [count]
  | cons t ts ih =>
    have h := route t
    simp only [count]
    by_cases hr : reached t = true <;> by_cases hi : issued t = true <;> simp_all <;> omega

theorem sum_by_trace (es : List (T → Bool)) (t : T) (ts : List T) :
    total (t :: ts) es = count (fun e => e t) es + total ts es := by
  induction es with
  | nil => simp [total, count]
  | cons e es ih => simp only [total, count, ih]; omega

/-- Each event is one hypothesis being retained. Under the common early
    observation law, all k hypotheses must survive on at least r traces
    each to attain the uniform recall requirement. Apply this also to the
    k-1 wrong hypotheses in any given world. -/
theorem retention_floor (es : List (T → Bool)) (ts : List T) (r : Nat)
    (hrec : ∀ e ∈ es, r ≤ count e ts) :
    es.length * r ≤ total ts es := by
  induction es with
  | nil => simp [total]
  | cons e es ih =>
    have h := hrec e (by simp)
    have hi := ih (fun f hf => hrec f (by simp [hf]))
    simp only [List.length_cons, Nat.succ_mul, total]
    omega

theorem capacity_ceiling (es : List (T → Bool)) (ts : List T) (b : Nat)
    (cap : ∀ t ∈ ts, count (fun e => e t) es ≤ b) :
    total ts es ≤ ts.length * b := by
  induction ts with
  | nil =>
    induction es with
    | nil => simp [total]
    | cons e es ih =>
      have h := ih (by simp)
      simpa [total, count] using h
  | cons t ts ih =>
    have h := cap t (by simp)
    have hi := ih (fun u hu => cap u (by simp [hu]))
    rw [sum_by_trace, List.length_cons, Nat.succ_mul]
    omega

/-- k * recall ≤ capacity, after dividing by the common trace count.
    Individual re-entry after the early screen invalidates a no-rescue
    interpretation, so in that case count eventual opportunities. -/
theorem capacity_recall (es : List (T → Bool)) (ts : List T) (r b : Nat)
    (hrec : ∀ e ∈ es, r ≤ count e ts)
    (cap : ∀ t ∈ ts, count (fun e => e t) es ≤ b) :
    es.length * r ≤ ts.length * b :=
  Nat.le_trans (retention_floor es ts r hrec) (capacity_ceiling es ts b cap)

/-- A margin in decision units, not a probability. Provided a valid
    simultaneous envelope holds, positives clear the lower endpoint.
    Every gain above twice the uncertainty is accepted if it reaches
    this gate. Upper-endpoint pruning cannot lose positive gains. -/
theorem interval_gate (gain estimate radius : Int)
    (cover : -radius ≤ estimate - gain ∧ estimate - gain ≤ radius) :
    (estimate > radius → gain > 0) ∧
    (gain > 2 * radius → estimate > radius) ∧
    (estimate + radius ≤ 0 → gain ≤ 0) := by
  omega

theorem count_mono (a b : T → Bool) (ts : List T) (h : ∀ t, a t = true → b t = true) :
    count a ts ≤ count b ts := by
  induction ts with
  | nil => simp [count]
  | cons t ts ih =>
    have hh := h t
    simp only [count]
    by_cases ha : a t = true <;> by_cases hb : b t = true <;> simp_all <;> omega

/-- Define the final decision after all proposal paths, mergers and rescues. -/
def issue (reached : T → Bool) (estimate radius : T → Int) (t : T) : Bool :=
  reached t && decide (estimate t > radius t)

def uncovered (gain estimate radius : T → Int) (t : T) : Bool :=
  decide (estimate t - gain t < -radius t ∨ radius t < estimate t - gain t)

/-- Null runs. A false claim requires a failure of coverage. -/
theorem null_bound (reach : T → Bool) (g z b : T → Int) (ts : List T)
    (null : ∀ t, g t ≤ 0) :
    count (issue reach z b) ts ≤ count (uncovered g z b) ts := by
  apply count_mono
  intro t h
  simp only [issue, Bool.and_eq_true, decide_eq_true_eq] at h
  simp only [uncovered, decide_eq_true_eq]
  have := null t
  omega

/-- True runs. A miss requires no opportunity, a small margin, or an
    envelope failure. These three events can overlap. -/
theorem miss_bound (reach : T → Bool) (g z b : T → Int) (ts : List T) :
    count (fun t => !issue reach z b t) ts ≤
      count (fun t => !reach t) ts + (count (fun t => decide (g t ≤ 2 * b t)) ts +
      count (uncovered g z b) ts) := by
  let missed := fun t => !reach t
  let weak := fun t => decide (g t ≤ 2 * b t)
  let bad := uncovered g z b
  have h : ∀ t, (!issue reach z b t) = true → (missed t || (weak t || bad t)) = true := by
    intro t hn
    by_cases hr : reach t = true
    · simp [issue, hr] at hn
      simp [missed, hr, weak, bad, uncovered]
      omega
    · simp [missed, hr]
  exact Nat.le_trans (count_mono _ _ ts h)
    (Nat.le_trans (union_two missed (fun t => weak t || bad t) ts)
      (Nat.add_le_add (Nat.le_refl _) (union_two weak bad ts)))

end SAN.MissionRisk

#print axioms SAN.MissionRisk.union_two
#print axioms SAN.MissionRisk.family_control
#print axioms SAN.MissionRisk.miss_partition
#print axioms SAN.MissionRisk.sum_by_trace
#print axioms SAN.MissionRisk.retention_floor
#print axioms SAN.MissionRisk.capacity_ceiling
#print axioms SAN.MissionRisk.capacity_recall
#print axioms SAN.MissionRisk.interval_gate
#print axioms SAN.MissionRisk.count_mono
#print axioms SAN.MissionRisk.null_bound
#print axioms SAN.MissionRisk.miss_bound
