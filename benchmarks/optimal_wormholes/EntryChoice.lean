import EntryFocus

/-! Whether to buy the data-dependent pass. Only public dimensions and
prices precede this decision. Regret is measured against immediate
literals or the complete paid independent fit, whichever is cheaper. -/
namespace Wormhole.Nested.Entry
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single

def cheapest (d : Problem) (p : Price) :=
  min (rawPrice d p) (p.bits*(2+d.width) + p.work*(1+d.buildExtra))

def potential (d : Problem) (p : Price) :=
  d.data.length * (rawPrice d p - cheapest d p)

def saving (d : Problem) (p : Price) (rows : List Row) :=
  (rows.map fun r => rawPrice d p - bestRow d p r).sum

theorem body_floor (w : Nat) (x : Body) : w ≤ bodyBits w x := by
  suffices h : ∀ js : List Nat, js.length ≤ (js.map (fun j => x j + 1)).sum by
    simpa [bodyBits] using h (List.range w)
  intro js
  induction js with
  | nil => simp
  | cons a xs ih => simp only [List.length_cons,List.map_cons,List.sum_cons]; omega

theorem cheapest_le (d : Problem) (p : Price) (r : Row) :
    cheapest d p ≤ bestRow d p r := by
  unfold bestRow
  split
  · exact Nat.le_trans (Nat.min_le_right ..) (Nat.add_le_add_right
      (Nat.mul_le_mul_left _ (Nat.add_le_add_left (body_floor ..) _)) _)
  · exact Nat.min_le_left ..

theorem account (d : Problem) (p : Price) (rows : List Row) :
    (rows.map (bestRow d p)).sum + saving d p rows = rawPrice d p * rows.length ∧
    saving d p rows ≤ rows.length * (rawPrice d p - cheapest d p) := by
  induction rows with
  | nil => simp [saving]
  | cons r rs ih =>
    have lo := cheapest_le d p r
    have hi := row_literal d p r
    simp only [saving,List.map_cons,List.sum_cons,List.length_cons,Nat.mul_succ,Nat.succ_mul] at ih ⊢
    omega

theorem actual_saving (d : Problem) (p : Price) :
    estimate d p + saving d p d.data = literalValue d p := by
  unfold estimate literalValue
  rw [Nat.add_assoc, (account d p d.data).1]
  unfold rawPrice
  simp only [Nat.mul_add,Nat.add_mul,Nat.mul_assoc]
  omega

def cheapRows (d : Problem) := List.replicate d.data.length (List.replicate d.width 0)
def hardRows (d : Problem) :=
  List.replicate d.data.length ((d.e+1)::List.replicate (d.width-1) 0)

theorem zero_at (w j : Nat) : atCol (List.replicate w 0) j = 0 := by
  induction w generalizing j with
  | zero => simp [atCol]
  | succ w ih =>
    cases j with
    | zero => simp [atCol,List.replicate_succ]
    | succ j => simpa [atCol,List.replicate_succ,List.getD_eq_getElem?_getD] using ih j

theorem zero_size (w : Nat) : bodyBits w (fun _ => 0) = w := by
  suffices h : ∀ js : List Nat, (js.map (fun _ => 1)).sum = js.length by
    simpa [bodyBits] using h (List.range w)
  intro js
  induction js with
  | nil => simp
  | cons a xs ih => simp only [List.length_cons,List.map_cons,List.sum_cons]; omega

theorem cheap_row (d : Problem) (p : Price) :
    bestRow d p (List.replicate d.width 0) = cheapest d p := by
  refine Nat.le_antisymm (Nat.le_min.mpr ⟨row_literal .., ?_⟩) (cheapest_le ..)
  have fits : Fits d.width d.e [List.replicate d.width 0] (fun _ => 0) := by
    intro r hr j _
    rw [List.mem_singleton.mp hr]
    simp [base,zero_at]
  simpa only [leafPrice,zero_size] using row_leaf (d:=d) p fits

theorem hard_row (d : Problem) (p : Price) (wide : 2 ≤ d.width) :
    bestRow d p ((d.e+1)::List.replicate (d.width-1) 0) = rawPrice d p := by
  let r := (d.e+1)::List.replicate (d.width-1) 0
  have no : takeLeaf d p r = false := by
    apply Bool.eq_false_iff.mpr
    intro yes
    have fit := check_iff.mp (Bool.and_eq_true_iff.mp yes).1
    have h := (fit r (List.mem_singleton_self _) 1 wide).2
    have a : atCol r 1 = 0 := by
      simpa [r,atCol,List.getD_eq_getElem?_getD] using zero_at (d.width-1) 0
    have b : base r = d.e+1 := rfl
    omega
  exact if_neg (by rw [show (d.e+1)::List.replicate (d.width-1) 0 = r from rfl,no]; decide)

theorem endpoints (d : Problem) (p : Price) (wide : 2 ≤ d.width) :
    saving d p (hardRows d) = 0 ∧ saving d p (cheapRows d) = potential d p := by
  simp only [hardRows,cheapRows,saving,List.map_replicate,hard_row d p wide,
    cheap_row,potential,Nat.sub_self]
  generalize d.data.length = n
  induction n with
  | zero => simp
  | succ n ih => simp only [List.replicate_succ,List.sum_cons,Nat.succ_mul]; omega

/-- Paying the decision unit is compulsory on both branches of the
comparison. The oracle may instead emit literals with no such charge. -/
def riskAt (fee decision gain : Nat) (go : Bool) :=
  if go then fee - gain else decision + (gain - fee)

def risk (fee decision maxGain : Nat) (go : Bool) :=
  if go then fee else decision + (maxGain-fee)

def takePass (d : Problem) (p : Price) :=
  let c := p.work*feeFor d
  decide (c < p.work + (potential d p - c))

theorem regret_exact {raw gain fee decision : Nat} (bound : gain ≤ raw) (go : Bool) :
    (if go then raw - gain + fee else raw + decision) - min raw (raw - gain + fee)
      = riskAt fee decision gain go := by
  cases go <;> simp only [riskAt,Bool.false_eq_true,if_false,if_true] <;> omega

theorem sharp (d : Problem) (p : Price) (wide : 2 ≤ d.width) (go : Bool) (r : Nat) :
    (∀ rows : List Row, rows.length = d.data.length →
      riskAt (p.work*feeFor d) p.work (saving d p rows) go ≤ r) ↔
    risk (p.work*feeFor d) p.work (potential d p) go ≤ r := by
  constructor
  · intro h
    cases go
    · simpa [risk,riskAt,(endpoints d p wide).2] using
        h (cheapRows d) (by simp [cheapRows])
    · simpa [risk,riskAt,(endpoints d p wide).1] using
        h (hardRows d) (by simp [hardRows])
  · intro h rows len
    have mx := (account d p rows).2
    rw [len] at mx
    cases go <;> simp [risk,riskAt,potential] at h ⊢ <;> omega

theorem optimal_choice (d : Problem) (p : Price) (other : Bool) :
    risk (p.work*feeFor d) p.work (potential d p) (takePass d p) ≤
    risk (p.work*feeFor d) p.work (potential d p) other := by
  simp only [takePass,risk,decide_eq_true_eq]
  split <;> cases other <;> simp <;> omega

end Wormhole.Nested.Entry
