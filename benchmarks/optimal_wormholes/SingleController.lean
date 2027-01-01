import SingleBlock

namespace Wormhole.Nested.Single
open Wormhole.Nested.Stop

def fee (d : Problem) (scan : Bool) := if scan then d.data.length+1 else 0

def rate (d : Problem) (k : Nat) := 1 + tick d * k
def first (d : Problem) := d.data.length + 1

/-- base is the incumbent lower bound, low the best paid checkpoint observed.
Keep both. Deploying a previously seen model cannot refund the probes. -/
structure Meter where
  r : Run
  base : Nat
  low : Nat
  setup : Nat := 0
  slots : Nat := 0
  unused : Nat := 0
  blocks : Nat := 0

def gap (d : Problem) (p : Price) (m : Meter) := val d p m.r.best - m.base
def debt (d : Problem) (p : Price) (m : Meter) := total d p m.r - m.low

def bootstrap (d : Problem) (p : Price) (scan : Bool) : Meter :=
  { r := prepay (init d) (fee d scan)
    base := if scan then floorOf d p else floorCost d p 0
    low := total d p (init d)
    setup := fee d scan }

def advance (d : Problem) (p : Price) (k : Nat) (m : Meter) : Meter :=
  let z := execute d p k (prepay m.r (rate d k))
  { m with r := z.1, low := min m.low (total d p z.1),
           slots := m.slots + k, unused := m.unused + z.2, blocks := m.blocks + 1 }

abbrev funded (d : Problem) (k : Nat) (m : Meter) :=
  m.r.paid + rate d k + deploy d m.r.best ≤ d.budget

def active (d : Problem) (k : Nat) (m : Meter) :=
  !m.r.todo.isEmpty && decide (funded d k m)

def willing (d : Problem) (p : Price) (k : Nat) (m : Meter) :=
  buy (debt d p m) (gap d p m) (p.work * rate d k)

/-- Automatic mode only reads the current checkpoint. The other mode is
for an independent hindsight comparison using the same paid blocks. -/
def drive (d : Problem) (p : Price) (auto : Bool) : Nat → Nat → Meter → Meter
  | 0,_,m => m
  | n+1,k,m =>
    if active d k m && (!auto || willing d p k m) then
      drive d p auto n (k+k) (advance d p k m)
    else m

def startCost (d : Problem) (scan : Bool) := fee d scan + rate d (first d)
abbrev room (d : Problem) (scan : Bool) :=
  d.data.length + startCost d scan + d.data.length ≤ d.budget

def enter (d : Problem) (p : Price) (scan : Bool) :=
  buy 0 (literalValue d p - floorCost d p 0) (p.work * startCost d scan)

def plain (d : Problem) (p : Price) : Meter := bootstrap d p false

/-- Use only on jobs that can at least pay for reading and deploying literals. -/
def solveOne (d : Problem) (p : Price) (scan auto : Bool) :=
  if decide (room d scan) && (!auto || enter d p scan) then
    drive d p auto d.budget (first d) (bootstrap d p scan)
  else plain d p

structure Good (d : Problem) (p : Price) (m : Meter) : Prop where
  valid : Valid d p m.r
  bound : m.base ≤ floorOf d p
  minimum : m.low ≤ total d p m.r
  ledger : m.r.paid = d.data.length + m.setup + m.blocks + tick d*m.slots
  counted : m.unused ≤ m.slots

theorem begin_ok {d : Problem} (p : Price) (scan : Bool)
    (budget : d.data.length + fee d scan + d.data.length ≤ d.budget) :
    Good d p (bootstrap d p scan) := by
  refine ⟨paid_valid (raw_valid p (by omega)) ?_,?_,?_,?_,Nat.le_refl _⟩
  · simpa [deploy,init,lit] using budget
  · simp only [bootstrap]
    split
    · exact Nat.le_refl _
    · exact floor_refines _ _
  · simp only [bootstrap,total,prepay]
    exact Nat.add_le_add_left (Nat.mul_le_mul_left _ (by omega)) _
  · simp [bootstrap,prepay,init]

theorem active_funds {d k m} (h : active d k m = true) : funded d k m :=
  of_decide_eq_true (Bool.and_eq_true_iff.mp h).2

theorem advanced {d p m k} (v : Good d p m) (h : active d k m = true) :
    Good d p (advance d p k m) ∧
    (advance d p k m).r.paid = m.r.paid + rate d k ∧
    val d p (advance d p k m).r.best ≤ val d p m.r.best := by
  obtain ⟨w,time,improve,count,_⟩ := executed (paid_valid v.valid (active_funds h)) k
  refine ⟨⟨w,v.bound,Nat.min_le_right _ _,?_,Nat.add_le_add v.counted count⟩,time,improve⟩
  simp only [advance,Nat.mul_add]
  rw [time]
  simp only [prepay]
  rw [v.ledger]
  unfold rate
  omega

theorem driven {d p m} (v : Good d p m) (auto : Bool) (n k : Nat) :
    Good d p (drive d p auto n k m) := by
  induction n generalizing k m with
  | zero => exact v
  | succ n ih =>
    rw [drive]
    split
    next h => exact ih (advanced v (Bool.and_eq_true_iff.mp h).1).1 _
    · exact v

theorem solve_ok {d : Problem} (p : Price) (scan auto : Bool)
    (budget : d.data.length + d.data.length ≤ d.budget) :
    Good d p (solveOne d p scan auto) := by
  unfold solveOne
  split
  next h =>
    have cash : room d scan := of_decide_eq_true (Bool.and_eq_true_iff.mp h).1
    unfold room startCost at cash
    exact driven (begin_ok p scan (by omega)) _ _ _
  · exact begin_ok p false (by simpa [fee] using budget)

theorem no_free_probe {d p m} (v : Good d p m) :
    d.data.length + m.setup + m.blocks + tick d * m.slots + deploy d m.r.best ≤ d.budget :=
  v.ledger ▸ v.valid.cash

theorem decoded_error {d p m} (v : Good d p m) {q row j}
    (hr : (q,row) ∈ pairs d m.r.best) (hj : j < d.width) :
    let y := emit (fit d m.r.best) q row j
    Wormhole.Synthesis.atCol row j ≤ y + d.e ∧ y ≤ Wormhole.Synthesis.atCol row j + d.e :=
  error_bound v.valid.ok.2.2.2.1 hr hj

end Wormhole.Nested.Single
