import CheckpointGame

namespace Wormhole.Nested.Checkpoint
open Wormhole.Nested.Stop Wormhole.Nested.Single

/-- The initial pool and saved lengths are bounded by 2n. Hold this
amount fixed across all schedules so that the same probes are comparable. -/
def reserve (d : Problem) := pairWork d (2*d.data.length,2*d.data.length)
def free (d : Problem) := d.budget - (d.data.length + reserve d)

/-- Largest single investment permitted by the previous minimax entry
test with price p, setup already debited, two work units per probe. -/
def horizon (w p setup g : Nat) :=
  let budget := (w-setup-1)/2
  if p = 0 then budget else min budget ((g-p*setup-2*p-1)/(4*p))

def Eligible (w p setup g h : Nat) :=
  setup + 1 + 2*h ≤ w ∧ (p = 0 ∨ p*setup + 2*(p*(1+2*h)) < g)

theorem horizon_iff {w p setup g h : Nat} (pos : 0 < h) :
    h ≤ horizon w p setup g ↔ Eligible w p setup g h := by
  unfold horizon Eligible
  by_cases zero : p = 0
  · simp [zero]; omega
  · simp only [if_neg zero,Nat.le_min,Nat.le_div_iff_mul_le (show 0 < 4*p by omega)]
    rw [Nat.mul_add p 1,Nat.mul_one, Nat.mul_left_comm p 2 h,
      Nat.mul_comm h (4*p),Nat.mul_assoc 4 p h]
    have term : 0 < p*h := Nat.mul_pos (by omega) pos
    omega

theorem horizon_mono {w p s g t f : Nat} (hs : s ≤ t) (hg : f ≤ g) :
    horizon w p t f ≤ horizon w p s g := by
  by_cases h : 0 < horizon w p t f
  · obtain ⟨a,b⟩ := (horizon_iff h).mp (Nat.le_refl _)
    have mul := Nat.mul_le_mul_left p hs
    exact (horizon_iff h).mpr ⟨by omega,by omega⟩
  · omega

def rounds (d : Problem) (p : Price) :=
  (2 * horizon (free d) p.work 0 (coarseGap d p)).log2 + 1

/-- Each of the two fixed-length binary searches uses one charged
arithmetic comparison round per level, including midpoint and capacity. -/
def setupPrice (d : Problem) (p : Price) (scan : Bool) :=
  fee d scan + 2 * rounds d p

def target (d : Problem) (p : Price) (scan : Bool) (g : Nat) :=
  horizon (free d) p.work (setupPrice d p scan) g

def limit (d : Problem) (p : Price) (scan : Bool) (h : Nat) :=
  min h (free d - setupPrice d p scan - 2*h)

def cursor (d : Problem) (p : Price) (scan : Bool) (h : Nat) :=
  choose (rounds d p) (limit d p scan h) h

theorem design {d : Problem} {p : Price} {scan : Bool} {g : Nat}
    (bound : g ≤ coarseGap d p) (pos : 0 < target d p scan g) :
    let h := target d p scan g
    let m := limit d p scan h
    let z := cursor d p scan h
    Eligible (free d) p.work (setupPrice d p scan) g h ∧
    (∀ t, Eligible (free d) p.work (setupPrice d p scan) g t → t ≤ h) ∧
    Exact z ∧ Schedule h m (blocks z) ∧
    setupPrice d p scan + z.n + 2*h ≤ free d ∧
    ∀ ks, Schedule h m ks → tax (blocks z) ≤ tax ks ∧
      (tax ks = tax (blocks z) → z.n ≤ ks.length) := by
  let h := target d p scan g
  have ok := (horizon_iff (w:=free d) (p:=p.work)
    (setup:=setupPrice d p scan) (g:=g) pos).mp (Nat.le_refl _)
  have enough : 2*h < 2^rounds d p :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2 (horizon_mono (Nat.zero_le _) bound))
      Nat.lt_log2_self
  have paid : setupPrice d p scan + 1 + 2*h ≤ free d := ok.1
  have slot : 0 < limit d p scan h := by unfold limit; change 0 < h at pos; omega
  obtain ⟨exactPlan,valid,best⟩ := chosen enough slot (Nat.min_le_left _ _)
  refine ⟨ok,?_,exactPlan,valid,?_,best⟩
  · intro t good
    by_cases hp : 0 < t
    · exact (horizon_iff hp).mpr good
    · omega
  · have cap := Nat.le_trans valid.2.1 (Nat.min_le_right _ _)
    rw [exactPlan.1] at cap
    change setupPrice d p scan + (choose (rounds d p) (limit d p scan h) h).n + 2*h ≤ free d
    omega

def chargePlan (d : Problem) (p : Price) (m : Meter) : Meter :=
  {m with r := prepay m.r (2*rounds d p), setup := m.setup + 2*rounds d p}

def live (d : Problem) (p : Price) (auto : Bool) : Nat → Cursor → Meter → Meter
  | 0,_,m => m
  | n+1,z,m =>
    let k := headSize z
    if z.h != 0 && active d k m &&
        (!auto || takeBlock p (debt d p m) (gap d p m) z) then
      live d p auto n (tail z) (advance d p k m)
    else m

/-- Neither the size gate nor the scan looks at a future search state.
Build no list and compute no hindsight costs on the live path. -/
def solve (d : Problem) (p : Price) (scan auto : Bool) : Meter :=
  if target d p scan (coarseGap d p) = 0 then plain d p else
  let a := bootstrap d p scan
  let h := target d p scan (gap d p a)
  if h = 0 then a else
  let z := cursor d p scan h
  live d p auto z.n z (chargePlan d p a)

theorem live_ok {d p m} (v : Good d p m) (auto : Bool) (n : Nat) (z : Cursor) :
    Good d p (live d p auto n z m) := by
  induction n generalizing z m with
  | zero => exact v
  | succ n ih =>
    rw [live]
    split
    next h =>
      have a := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp h).1).2
      exact ih (advanced v a).1 _
    · exact v

theorem charged {d p m} (v : Good d p m)
    (enough : m.r.paid + 2*rounds d p + deploy d m.r.best ≤ d.budget) :
    Good d p (chargePlan d p m) := by
  refine ⟨paid_valid v.valid enough,v.bound,Nat.le_trans v.minimum ?_,?_,v.counted⟩
  · unfold total
    exact Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.le_add_right _ _)) _
  · simp only [chargePlan,prepay]
    rw [v.ledger]
    omega

theorem deployment {d : Problem} {s f} (ok : Represents d s f) :
    deploy d s ≤ reserve d := by
  obtain ⟨lt,sum⟩ := count_bound ok.1
  have b : s.pool.length ≤ 2*d.data.length := by omega
  exact Nat.add_le_add (Nat.add_le_add_left (Nat.mul_le_mul_left _ b) _)
    (Nat.mul_le_mul_left _ (Nat.le_trans lt b))

theorem funded_plan {d : Problem} {p : Price} {scan : Bool}
    (pos : target d p scan (coarseGap d p) ≠ 0) :
    d.data.length + fee d scan + 2*rounds d p + d.data.length ≤ d.budget := by
  have h : 0 < target d p scan (coarseGap d p) := by omega
  have base := (design (Nat.le_refl _) h).1.1
  have reserveEnough : d.data.length ≤ reserve d := by unfold reserve pairWork; omega
  unfold free setupPrice at base
  omega

theorem safe {d : Problem} (p : Price) (scan auto : Bool)
    (ok : d.data.length + d.data.length ≤ d.budget) :
    Good d p (solve d p scan auto) := by
  unfold solve
  split
  · exact begin_ok p false (by simpa [fee] using ok)
  next pos =>
    have funded := funded_plan pos
    have v := begin_ok (d:=d) p scan (by omega)
    dsimp only
    split
    · exact v
    · apply live_ok
      exact charged v (by simpa [bootstrap,prepay,init,lit,deploy] using funded)

end Wormhole.Nested.Checkpoint
