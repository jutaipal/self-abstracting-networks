import EntryCompile

namespace Wormhole.Nested.Entry
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single

def baseline (d : Problem) (p : Price) := total d p (init d)

/-- A veto leaves a previous strict loss a loss on either branch,
provided search has the same outcome and declining costs extra. -/
theorem veto_limit {old raw fee : Nat} (lost : raw < old) (extra : 0 < fee)
    (go : Bool) : raw < (if go then old else raw + fee) := by
  cases go <;> simp <;> omega

/-- If no legal deployment can improve the literal model, even the
smallest positive extra decision charge precludes a tie. -/
theorem decision_barrier {d : Problem} {p : Price}
    (minimal : ∀ t g, Represents d t g → val d p (init d).best ≤ value d p t g)
    (positive : 0 < p.work) {s f} (ok : Represents d s f)
    {paid : Nat} (extra : d.data.length < paid) :
    baseline d p < value d p s f + p.work*paid :=
  Nat.add_lt_add_of_le_of_lt (minimal _ _ ok) (Nat.mul_lt_mul_of_pos_left extra positive)

/-- Finite syntactic certificate for the four-row obstruction. Payload
lengths are bounded from below by using all-zero bodies. -/
def minWire (s : State) : Nat :=
  s.saved.length + groupBits 3 (fun _ _ => 0) s.saved +
     groupBits 3 (fun _ _ => 0) (s.stack.map Block.wire)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
theorem four_tags :
    (allStates true 4).all (fun s => decide (s.room ≠ 0 ∨ 8 ≤ minWire s)) = true := by
  decide +kernel

theorem forced_four {d : Problem} (width : d.width = 3) (n : d.data.length = 4)
    (all : escapes d.width d.e d.data = 4) (p : Price) (s : State) (f : Curves)
    (ok : Represents d s f) : val d p (init d).best ≤ value d p s f := by
  obtain ⟨hr,room,len,hf,_⟩ := ok
  have raw : 4 ≤ (tape s).count none := by
    rw [← all]
    refine compulsory len ?_
    intro i r mem j hj
    have hi := (hf i r (assigned_iff.mpr mem) j hj).2
    omega
  have reach : Reach true 4 s := by
    rw [n] at hr
    cases h : d.nest with
    | true => rw [h] at hr; exact hr
    | false => rw [h] at hr; exact flat_included hr
  have size0 : 8 ≤ minWire s :=
    (of_decide_eq_true (List.all_eq_true.mp four_tags s (allStates_iff.mpr reach)) :
      s.room ≠ 0 ∨ 8 ≤ minWire s).resolve_left (by simp [room])
  have body : ∀ i, bodyBits 3 ((fun _ _ => 0 : Curves) i) ≤ bodyBits 3 (f i) := by
    intro i
    simp [bodyBits,List.range_succ]
    omega
  have dict := group_le body s.saved
  have root := group_le body (s.stack.map Block.wire)
  rw [initial_price]
  unfold literalValue value
  apply Nat.add_le_add
  · apply Nat.mul_le_mul_left
    unfold charge size stored
    rw [width,n]
    unfold minWire at size0
    omega
  · exact Nat.mul_le_mul_left _ (by unfold deploy; omega)

/-- Same metadata. Either inspect the input (a strict loss on a forced
job) or bypass inspection and emit literals (no strict wins in that class). -/
theorem common_entry_limit {d : Problem} (width : d.width = 3) (n : d.data.length = 4)
    (all : escapes d.width d.e d.data = 4) (p : Price) (pp : 0 < p.work)
    (inspect : Bool) (otherLoss otherRaw : Nat)
    (skip : inspect = false → otherLoss = otherRaw)
    {s f} (ok : Represents d s f) {paid : Nat}
    (charge : inspect = true → d.data.length < paid) :
    ¬ (value d p s f + p.work*paid ≤ baseline d p ∧ otherLoss < otherRaw) := by
  rintro ⟨free,win⟩
  cases h : inspect with
  | false => exact Nat.ne_of_lt win (skip h)
  | true => exact (Nat.not_lt_of_ge free) (decision_barrier (forced_four width n all p) pp ok (charge h))

def hardRowJob : Problem :=
  {data := [[10,9,10],[20,19,20],[30,29,30],[40,39,40]],
   width:=3, budget:=2048, e:=0, rent:=0, capacity:=99}

theorem word80 {s f} (ok : Represents hardRowJob s f) {paid : Nat} (extra : 4 < paid) :
    218 < value hardRowJob ⟨2,1⟩ s f + paid := by
  have h := decision_barrier
    (forced_four (d:=hardRowJob) rfl rfl (by decide) ⟨2,1⟩) (by decide) ok extra
  rw [show baseline hardRowJob ⟨2,1⟩ = 218 by decide] at h
  simpa using h

end Wormhole.Nested.Entry
