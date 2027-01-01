import EntryBarrier

namespace Wormhole.Nested.Entry
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single

/-- Two units per assessed row plus the decision, including on a veto.
The same probe surcharge and construction prices apply as before. -/
def feeFor (d : Problem) := d.data.length * tick d + 1
def reserve (d : Problem) := d.data.length + (1+d.buildExtra)*d.data.length

def admitted (d : Problem) (p : Price) :=
  decide (d.data.length + feeFor d + reserve d ≤ d.budget) &&
    decide (floorCost d p 0 + p.work*feeFor d < literalValue d p)

def seed (d : Problem) (p : Price) : Meter :=
  let s := direct d p
  let r : Run := ⟨d.data.length + feeFor d,s,[start d.data.length]⟩
  {r:=r, base:=floorOf d p, low:=min (baseline d p) (total d p r), setup:=feeFor d}

/-- The read and literal fallback are common to all arms. The model
must still beat the original immediate output after every optional block. -/
def protectedWin (d : Problem) (p : Price) (m : Meter) (k : Nat) :=
  decide (total d p m.r + p.work*rate d k < baseline d p)

def enterBlock (d : Problem) (p : Price) (protect : Bool) (k : Nat) (m : Meter) :=
  active d k m && willing d p k m && (!protect || protectedWin d p m k)

def explore (d : Problem) (p : Price) (protect : Bool) : Nat → Nat → Meter → Meter
  | 0,_,m => m
  | n+1,k,m =>
    if enterBlock d p protect k m then explore d p protect n (k+k) (advance d p k m)
    else m

inductive Mode where
  | directOnly
  | guarded
  | unguarded

def runJob (d : Problem) (p : Price) (mode : Mode) : Meter :=
  if admitted d p then
    let m := seed d p
    match mode with
    | .directOnly => m
    | .guarded => explore d p true d.budget (first d) m
    | .unguarded => explore d p false d.budget (first d) m
  else plain d p

theorem seeded {d p} (ok : admitted d p = true) : Good d p (seed d p) := by
  have cash : d.data.length + feeFor d + reserve d ≤ d.budget :=
    of_decide_eq_true (Bool.and_eq_true_iff.mp ok).1
  obtain ⟨model,le,empty⟩ := valid_program d p
  have fits : deploy d (direct d p) ≤ reserve d := by
    unfold deploy reserve
    rw [empty]
    simp only [List.length_nil,Nat.mul_zero,Nat.add_zero]
    exact Nat.add_le_add_left (Nat.mul_le_mul_left _ le) _
  refine ⟨⟨model,Nat.le_trans (Nat.add_le_add_left fits _) cash,?_,?_⟩,Nat.le_refl _,
    Nat.min_le_right _ _,by simp [seed],Nat.le_refl _⟩
  · intro x hx
    have eq := List.mem_singleton.mp hx
    subst x
    exact .root
  · exact fun t _ ht _ _ => ⟨_,List.mem_singleton.mpr rfl,root_path ht.1⟩

theorem size_veto {d p} (budget : d.data.length + feeFor d + reserve d ≤ d.budget)
    (no : admitted d p = false) {s f} (ok : Represents d s f) :
    baseline d p ≤ value d p s f + p.work*(d.data.length + feeFor d) := by
  have h := Nat.le_trans (floor_refines d p) (sound_floor ok p)
  simp [admitted,budget] at no
  unfold baseline total
  rw [initial_price,Nat.mul_add]
  simp only [init]
  omega

/-- Compare charged direct output to cost-free entry into immediate
literal output. The comparison uses the data-derived sum of row prices. -/
theorem seed_win (d : Problem) (p : Price) :
    total d p (seed d p).r < baseline d p ↔
      estimate d p + p.work * feeFor d < literalValue d p := by
  unfold baseline total
  simp only [seed,exact_price,initial_price,Nat.mul_add]
  change estimate d p + (p.work * d.data.length + p.work * feeFor d) <
    literalValue d p + p.work * d.data.length ↔ _
  omega

/-- Exact affordability criterion for strict improvement under *every*
possible return x in the interval, including a completely wasted block. -/
theorem insurance_iff (d : Problem) (p : Price) (m : Meter) (k : Nat) :
    protectedWin d p m k = true ↔
    ∀ x, x ≤ gap d p m →
      total d p m.r + p.work*rate d k - x < baseline d p := by
  rw [protectedWin,decide_eq_true_eq]
  constructor
  · intro h x _
    omega
  · intro h
    simpa using h 0 (Nat.zero_le _)

theorem entry_iff (d : Problem) (p : Price) (m : Meter) (k : Nat) :
    enterBlock d p true k m = true ↔
      active d k m = true ∧
      debt d p m + 2*(p.work * rate d k) < gap d p m ∧
      total d p m.r + p.work * rate d k < baseline d p := by
  simp only [enterBlock,Bool.and_eq_true,willing,buy_iff,Bool.not_true,Bool.false_or,
    protectedWin,decide_eq_true_eq,and_assoc]

theorem active_of_entry {d p protect k m} (h : enterBlock d p protect k m = true) :
    active d k m = true :=
  (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp h).1).1

theorem safe_search {d p m} (v : Good d p m) (protect : Bool) (n k : Nat) :
    Good d p (explore d p protect n k m) := by
  induction n generalizing k m with
  | zero => exact v
  | succ n ih =>
    rw [explore]
    split
    next h => exact ih (advanced v (active_of_entry h)).1 _
    · exact v

theorem safe {d : Problem} (p : Price) (mode : Mode)
    (budget : d.data.length + d.data.length ≤ d.budget) :
    Good d p (runJob d p mode) := by
  unfold runJob
  split
  next h =>
    have v := seeded h
    cases mode with
    | directOnly => exact v
    | guarded => exact safe_search v _ _ _
    | unguarded => exact safe_search v _ _ _
  · exact begin_ok p false (by simpa [fee] using budget)

/-- If any guarded search is purchased, output is strictly cheaper than
raw even if all further proposals fail. -/
theorem block_win {d p m k} (v : Good d p m) (yes : enterBlock d p true k m = true) :
    total d p (advance d p k m).r < baseline d p := by
  obtain ⟨_,eq,le⟩ := advanced v (active_of_entry yes)
  have bound := ((entry_iff ..).mp yes).2.2
  unfold total at bound ⊢
  rw [eq,Nat.mul_add]
  omega

theorem win_preserved {d p m} (v : Good d p m) (n k : Nat)
    (win : total d p m.r < baseline d p) :
    total d p (explore d p true n k m).r < baseline d p := by
  induction n generalizing m k with
  | zero => exact win
  | succ n ih =>
    rw [explore]
    split
    next yes => exact ih (advanced v (active_of_entry yes)).1 _ (block_win v yes)
    · exact win

/-- Identify the exact strict-win region of the guarded algorithm,
including vetoes, from this job alone. -/
theorem wins_iff (d : Problem) (p : Price) :
    total d p (runJob d p .guarded).r < baseline d p ↔
      admitted d p = true ∧ estimate d p + p.work * feeFor d < literalValue d p := by
  rw [← seed_win]
  unfold runJob
  split
  next yes =>
    have v := seeded yes
    simp only [yes,true_and]
    constructor
    · intro h
      cases n : d.budget with
      | zero =>
        change total d p (explore d p true d.budget (first d) (seed d p)).r < _ at h
        rw [n,explore] at h
        exact h
      | succ n =>
        change total d p (explore d p true d.budget (first d) (seed d p)).r < _ at h
        rw [n,explore] at h
        split at h
        next go => have := ((entry_iff ..).mp go).2.2; omega
        · exact h
    · exact win_preserved v _ _
  next no =>
    have eq : total d p (plain d p).r = baseline d p := by
      simp [total,plain,bootstrap,fee,prepay,baseline]
    simp [eq,no]

end Wormhole.Nested.Entry
