import NoisePlan

/-! Bounds from measurements. Deterministic statements, including a finite
rank count. The sampling law needed to use the count is a separate premise. -/
namespace UrHASA.Uncertain.Calibration

variable {W Q R : Type} [DecidableEq R]

/-- The smallest hard upper bound must cover every compatible explanation. -/
theorem sharp_upper (L : Lab W Q R) (ws : List W) (d : List (Q × R)) (u : Nat) :
    high 0 ws (fun w => spent L w d) ≤ u ↔ ∀ w ∈ ws, spent L w d ≤ u := by
  constructor
  · intro hup w hw
    exact Nat.le_trans ((high_iff _ _ _ _).mpr (Or.inr ⟨w, hw, Nat.le_refl _⟩)) hup
  · intro hu
    apply Nat.le_of_not_lt
    intro bad
    rcases (high_iff (u+1) 0 ws (fun w => spent L w d)).mp bad with lt | ⟨w, hw, lt⟩
    · omega
    · exact Nat.not_lt.mpr (hu w hw) lt

def constantLab : Lab Bool Unit Bool where
  experiments := [()]
  answers := fun _ => [false, true]
  price := fun _ => 1
  truth := fun w _ => w
  positive := fun _ => Nat.zero_lt_succ _
  honest := by intro w _; cases w <;> simp

/-- Unanimous repeat readings do not identify the number of errors. -/
theorem indistinguishable (n : Nat) :
    let d := List.replicate n ((),false)
    spent constantLab false d = 0 ∧ spent constantLab true d = n := by
  induction n with
  | zero => decide
  | succ n ih =>
    simp [spent, List.replicate_succ, wrong, constantLab, Nat.add_comm] at ih ⊢
    omega

/-- For outcome weights from independent draws, if the truth has modal
weight m, the total agreement weight is at most m times the total.
Thus disagreement dominates the error probability of one draw. -/
theorem modal_agreement (xs : List Nat) (m : Nat) (modal : ∀ x ∈ xs, x ≤ m) :
    (xs.map (fun x => x*x)).sum ≤ xs.sum * m := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, Nat.add_mul]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (modal _ (by simp)))
      (ih (fun y hy => modal y (by simp [hy])))

def below (xs : List Nat) (y : Nat) := (xs.filter (fun x => decide (x < y))).length

/-- One-indexed order statistic clipped at H. If k exceeds sample size,
the only bound returned is the full horizon. -/
def cap (xs : List Nat) (k H : Nat) :=
  high 0 ((List.range (H+1)).filter fun y => decide (below xs y < k)) id

theorem below_mono (xs : List Nat) {x y : Nat} (le : x ≤ y) : below xs x ≤ below xs y := by
  induction xs with
  | nil => simp [below]
  | cons a xs ih =>
    simp only [below, List.filter_cons] at *
    split <;> split <;> simp_all <;> omega

theorem rank_iff (xs : List Nat) {k H y : Nat} (pos : 0 < k) (hy : y ≤ H) :
    y ≤ cap xs k H ↔ below xs y < k := by
  rw [cap, high_iff]
  constructor
  · rintro (z | ⟨a, ha, le⟩)
    · have : y = 0 := by omega
      have hz : below xs 0 = 0 := by
        clear z this
        induction xs with
        | nil => rfl
        | cons a xs ih => simp [below] at ih ⊢
      rwa [this, hz]
    · simp only [List.mem_filter, decide_eq_true_eq] at ha
      exact Nat.lt_of_le_of_lt (below_mono xs le) ha.2
  · intro h
    exact Or.inr ⟨y, by simp [h, Nat.lt_succ_of_le hy], Nat.le_refl _⟩

def misses (xs : List Nat) (k : Nat) :=
  xs.filter fun y => decide (k ≤ below xs y)

/-- If the real error count is dominated by a held-out score, then a
bound failure forces this held-out index into the exceptional ranks. -/
theorem miss_implies_rank (l r : List Nat) {w y k H : Nat}
    (pos : 0 < k) (hy : y ≤ H) (dom : w ≤ y) (miss : cap (l++r) k H < w) :
    k ≤ below (l ++ y :: r) y := by
  have h : ¬ below (l++r) y < k :=
    fun t => Nat.not_le.mpr (Nat.lt_of_lt_of_le miss dom) ((rank_iff _ pos hy).mpr t)
  simpa [below] using h

private theorem least (xs : List Nat) (h : xs ≠ []) :
    ∃ m ∈ xs, ∀ x ∈ xs, m ≤ x := by
  induction xs with
  | nil => contradiction
  | cons a xs ih =>
    by_cases z : xs = []
    · exact ⟨a, by simp, by simp [z]⟩
    obtain ⟨m, hm, lo⟩ := ih z
    by_cases lt : a ≤ m
    · exact ⟨a, by simp, by
        intro x hx
        rcases List.mem_cons.mp hx with eq | mem
        · omega
        · exact Nat.le_trans lt (lo _ mem)⟩
    · exact ⟨m, by simp [hm], by
        intro x hx
        rcases List.mem_cons.mp hx with eq | mem
        · omega
        · exact lo _ mem⟩

private theorem disjoint_counts (xs : List Nat) (p q : Nat → Bool)
    (h : ∀ x ∈ xs, p x → q x → False) :
    (xs.filter p).length + (xs.filter q).length ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    have t := ih (fun x hx => h x (by simp [hx]))
    have z := h a (by simp)
    simp only [List.filter_cons, List.length_cons]
    split <;> split <;> simp_all <;> omega

/-- At most N-k exceptional indices among N exchangeable positions.
Tied scores contribute their full multiplicity. No distinctness needed. -/
theorem rank_count (xs : List Nat) (k : Nat) :
    (misses xs k).length ≤ xs.length - k := by
  by_cases z : misses xs k = []
  · simp [z]
  obtain ⟨m, hm, lo⟩ := least _ z
  have b : k ≤ below xs m := of_decide_eq_true (List.mem_filter.mp hm).2
  have d : below xs m + (misses xs k).length ≤ xs.length := by
    apply disjoint_counts
    intro x hx lt bad
    exact Nat.not_lt.mpr (lo x (List.mem_filter.mpr ⟨hx,bad⟩)) (of_decide_eq_true lt)
  omega

/-- The true interpretation survives every purchased prefix if the
full-horizon error count respects the bound. -/
theorem prefix_survives (L : Lab W Q R) (w : W) (pre rest : List (Q × R))
    (s : State W) (b : Nat) (member : (w,b) ∈ s) (ok : spent L w (pre ++ rest) ≤ b) :
    ∃ left, (w,left) ∈ replay L s pre := by
  have le : spent L w pre ≤ b := by
    apply Nat.le_trans _ ok
    clear ok member
    induction pre with
    | nil => simp [spent]
    | cons a pre ih => simpa [spent] using Nat.add_le_add_left ih (wrong L w a.1 a.2)
  exact ⟨b - spent L w pre, by rwa [replay_iff, Nat.sub_add_cancel le]⟩

end UrHASA.Uncertain.Calibration
