import Transfer
namespace Warning

variable {X H : Type}

-- X is a set of possible trajectories and H is the available causal history.
theorem exactAlarm (past : X → H) (fails : X → Bool) :
    (∃ alarm : H → Bool, ∀ x, alarm (past x) = fails x) ↔
    (∀ x z, past x = past z → fails x = fails z) := by
  constructor
  · rintro ⟨a,ha⟩ x z eq
    rw [← ha x, ← ha z, eq]
  · intro h
    classical
    let alarm := fun s => decide (∃ x, past x = s ∧ fails x = true)
    refine ⟨alarm, ?_⟩
    intro x
    cases he : fails x with
    | true => exact decide_eq_true ⟨x,rfl,he⟩
    | false =>
      apply decide_eq_false
      rintro ⟨z,hz,t⟩
      have w := h z x hz
      simp [he,t] at w

-- One informative binary distinction suffices to reveal the failure label.
-- This is an information bound, not a causal way to obtain that bit.
theorem alarmBit (past : X → H) (fails : X → Bool)
    (x z : X) (same : past x = past z) (diff : fails x ≠ fails z) :
    (¬ ∃ a : H → Bool, ∀ t, a (past t) = fails t) ∧
    (∃ a : H → Bool → Bool, ∀ t, a (past t) (fails t) = fails t) := by
  exact ⟨fun a => diff ((exactAlarm past fails).mp a x z same),
         fun _ b => b,fun _ => rfl⟩

-- Even unlimited bits describing the same history cannot separate such futures.
theorem unavoidable {M : Type} (past : X → H) (y : X → Int)
    (x z : X) (same : past x = past z) (e : Int) (apart : y x + 2*e < y z)
    (send : H → M) (read : M → Int) :
    ¬ ∀ t, y t - e ≤ read (send (past t)) ∧ read (send (past t)) ≤ y t + e := by
  intro h
  have a := h x
  have b := h z
  rw [same] at a
  omega

-- Either the old forecast covers the whole cell, or acquire a new centre.
-- In the latter contract any centre 0..63 with actual error up to r is possible.
def Safe (oldOK : Prop) (r e b : Nat) :=
  oldOK ∨ Transfer.Covers 64 r e (2^b)

theorem needExtra (oldOK : Prop) (r e b w gap : Nat)
    (pos : 0 < w) (span : 64 ≤ w * 2^b) (margin : r+w/2 ≤ e)
    (away : 2*e < gap+2*r) (room : ∀ a : Nat, a < b → 2^a*gap < 64) :
    ∃ k : Nat, Safe oldOK r e k ∧ (∀ i, Safe oldOK r e i → k ≤ i) ∧
      (oldOK → k = 0) ∧ (¬ oldOK → k = b) := by
  obtain ⟨up,low⟩ := Transfer.minimum pos span margin away room
  by_cases ok : oldOK
  · exact ⟨0,.inl ok,fun i _ => Nat.zero_le i,fun _ => rfl,fun no => (no ok).elim⟩
  · exact ⟨b,.inr up,fun i safe => low i (safe.resolve_left ok),
           fun h => (ok h).elim,fun _ => rfl⟩

theorem failedReserve {r e : Nat} (h : e < r) (b : Nat) :
    ¬ Safe False r e b := by
  intro s
  exact Transfer.noResolution (by decide : 0 < 64) h (s.resolve_left id)

-- For e=3 and r=1, four bits suffice and three do not.
theorem exampleRate : Transfer.Covers 64 1 3 (2^4) ∧ ¬ Transfer.Covers 64 1 3 (2^3) :=
  ⟨Transfer.midpoint (w:=4) (by decide) (by decide) (by decide),
   Transfer.packing (gap:=5) (by decide) (by decide)⟩

def cost (program model steps flags calls bits : Nat) :=
  program + model + 6*steps + flags + calls*bits

theorem priceThreshold (p m n f q b a : Nat) :
    cost p m n f q b < cost p a n 0 n b ↔ m + f + q*b < a + n*b := by
  unfold cost
  omega

-- Exact lower certificate for any finite menu of priced policies.
theorem optimal {P : Type} (ok : P → Prop) (price : P → Nat)
    (pick : P) (safe : ok pick) (rank : ∀ p, ok p → price pick ≤ price p)
    (budget : Nat) :
    (∃ p, ok p ∧ price p ≤ budget) ↔ price pick ≤ budget := by
  constructor
  · rintro ⟨p,h,hp⟩
    exact Nat.le_trans (rank p h) hp
  · exact fun h => ⟨pick,safe,h⟩

#print axioms exactAlarm
#print axioms alarmBit
#print axioms unavoidable
#print axioms needExtra
#print axioms failedReserve
#print axioms exampleRate
#print axioms priceThreshold
#print axioms optimal
end Warning
