import StopProof

/-! No distribution over returns. The adversary may reveal any reduction
between zero and the remaining gap. The score of stopping is the regret
against buying any affordable prefix, including the empty prefix. -/
namespace Wormhole.Nested.Single

/-- a = current paid loss minus its best past value, g = maximum remaining
improvement before search charges. c is the next block's full priced cost. -/
def stopRisk (a g : Nat) : List Nat → Nat
  | [] => a
  | c::_ => max a (g-c)

def worst (a g : Nat) : List Nat → Nat
  | [] => a
  | c::cs => min (stopRisk a g (c::cs)) (worst (a+c) g cs)

/-- A guaranteed regret ceiling. A strategy chooses whether to stop before
seeing the reduction x. Its continuation may depend on x. -/
def attainable (r a g : Nat) : List Nat → Prop
  | [] => a ≤ r
  | c::cs => stopRisk a g (c::cs) ≤ r ∨
      ∀ x, x ≤ g → attainable r (a+c-x) (g-x) cs

theorem debt_update (j m c x : Nat) (hm : m ≤ j) (hx : x ≤ j+c) :
    j+c-x - min m (j+c-x) = j-m+c-x := by omega

/-- Even hindsight cannot gain more than this by continuing. -/
theorem stop_bound (a g c x paid : Nat) (h : x ≤ g) (hp : c ≤ paid) :
    max a (x-paid) ≤ stopRisk a g (c::[]) := by
  simp only [stopRisk]
  omega

/-- The bound is attained by the immediate drop to the floor. -/
theorem stop_tight (a g c : Nat) (cs : List Nat) :
    max a (g-c) = stopRisk a g (c::cs) := rfl

theorem monotone {a b g k : Nat} (ha : a ≤ b) (hg : g ≤ k) (cs : List Nat) :
    worst a g cs ≤ worst b k cs := by
  induction cs generalizing a b with
  | nil => exact ha
  | cons c cs ih =>
    have h := ih (Nat.add_le_add_right ha c)
    simp only [worst,stopRisk]
    omega

/-- Necessary and sufficient for any history-dependent strategy. The
worst return after buying is zero. After stopping it is an immediate jump. -/
theorem game (r a g : Nat) (cs : List Nat) :
    attainable r a g cs ↔ worst a g cs ≤ r := by
  induction cs generalizing a g with
  | nil => rfl
  | cons c cs ih =>
    rw [attainable,worst]
    constructor
    · rintro (h|h)
      · omega
      · have hz := (ih _ _).mp (h 0 (Nat.zero_le _))
        simp only [Nat.sub_zero] at hz
        omega
    · intro h
      by_cases stop : stopRisk a g (c::cs) ≤ r
      · exact Or.inl stop
      · right
        intro x _
        apply (ih _ _).mpr
        exact Nat.le_trans (monotone (Nat.sub_le _ x) (Nat.sub_le _ x) cs) (by omega)

theorem unavoidable (a g : Nat) (cs : List Nat) : a ≤ worst a g cs := by
  induction cs generalizing a with
  | nil => exact Nat.le_refl _
  | cons c cs ih =>
    have h := ih (a+c)
    rw [worst,stopRisk]
    omega

def buy (a g c : Nat) := decide (a+c < g-c)

theorem buy_iff (a g c : Nat) : buy a g c = true ↔ a+2*c < g := by
  simp only [buy,decide_eq_true_eq]
  omega

/-- The next block can be chosen without solving all the future games.
A tie at the threshold stops. -/
theorem decline {a g c : Nat} (h : buy a g c = false) (cs : List Nat) :
    worst a g (c::cs) = stopRisk a g (c::cs) := by
  have lo := unavoidable (a+c) g cs
  simp [buy] at h
  rw [worst,stopRisk]
  omega

def nextAtLeast (c : Nat) : List Nat → Prop
  | [] => True
  | d::_ => c ≤ d

theorem purchase {a g c : Nat} {cs : List Nat} (h : buy a g c = true)
    (inc : nextAtLeast c cs) :
    worst a g (c::cs) = worst (a+c) g cs := by
  have h1 := (buy_iff ..).mp h
  rw [worst,stopRisk]
  cases cs with
  | nil => simp only [worst]; omega
  | cons d ds =>
    change c ≤ d at inc
    rw [worst,stopRisk]
    omega

/-- The adversary is exhaustive over the integer interval, with no
independence, smoothness, diminishing return or prior assumptions. -/
def increasing : List Nat → Prop
  | [] => True
  | c::cs => nextAtLeast c cs ∧ increasing cs

def follows (r a g : Nat) : List Nat → Prop
  | [] => a ≤ r
  | c::cs => if buy a g c then
      ∀ x, x ≤ g → follows r (a+c-x) (g-x) cs
    else stopRisk a g (c::cs) ≤ r

theorem minimax (r a g : Nat) (cs : List Nat) (h : increasing cs) :
    follows r a g cs ↔ attainable r a g cs := by
  rw [game]
  induction cs generalizing a g with
  | nil => rfl
  | cons c cs ih =>
    rw [follows]
    cases dec : buy a g c with
    | false => rw [decline dec]; simp
    | true =>
      rw [purchase dec h.1]
      simp only [↓reduceIte]
      constructor
      · intro u
        simpa using (ih _ _ h.2).mp (u 0 (Nat.zero_le _))
      · intro u x _
        apply (ih _ _ h.2).mpr
        exact Nat.le_trans (monotone (Nat.sub_le _ _) (Nat.sub_le _ _) cs) u

/-- Paying for an informative scan precedes the first block. If the
size-only test rejects, even a perfectly revealing refinement need not
improve the worst case. Otherwise the refined game stays inside the
original bound, even if it stops immediately after the scan. -/
theorem scan_risk {g small fee c : Nat} {cs : List Nat} (le : small ≤ g)
    (yes : buy 0 g (fee+c) = true) (inc : nextAtLeast (fee+c) cs) :
    worst fee small (c::cs) ≤ worst 0 g ((fee+c)::cs) := by
  rw [purchase yes inc,Nat.zero_add,worst]
  exact Nat.le_trans (Nat.min_le_right _ _) (monotone (Nat.le_refl _) le cs)

end Wormhole.Nested.Single
