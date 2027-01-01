import Std

namespace Wormhole.Archive

/-- Error can be a measured value or a certified upper bound.
    Bits include any shared dictionary once for the whole plan.
    Resource can count families, charged work, or another fixed currency. -/
structure Bill (E : Type) where
  error : E
  bits : Nat
  resource : Nat

variable {E : Type} [LE E]

def Fits (p cap : Bill E) : Prop :=
  p.error ≤ cap.error ∧ p.bits ≤ cap.bits ∧ p.resource ≤ cap.resource

def Attains (xs : List (Bill E)) (cap : Bill E) : Prop :=
  ∃ p ∈ xs, Fits p cap

def Covers (kept original : List (Bill E)) : Prop :=
  ∀ p ∈ original, ∃ q ∈ kept, Fits q p

/-- A finite certificate for every simultaneous cap, including tight ones.
    Only reflexivity and transitivity on the error scale are needed. -/
theorem preserve_iff (original kept : List (Bill E))
    (refl : ∀ x : E, x ≤ x)
    (trans : ∀ x y z : E, x ≤ y → y ≤ z → x ≤ z) :
    (∀ cap, Attains original cap → Attains kept cap) ↔ Covers kept original := by
  constructor
  · intro h p hp
    exact h p ⟨p, hp, refl _, Nat.le_refl _, Nat.le_refl _⟩
  · intro h cap ha
    obtain ⟨p, hp, pe, pb, pr⟩ := ha
    obtain ⟨q, hq, qe, qb, qr⟩ := h p hp
    exact ⟨q, hq, trans _ _ _ qe pe, Nat.le_trans qb pb, Nat.le_trans qr pr⟩

/-- The charged outcome includes all work done before a candidate is retained.
    One pointwise replacement per item suffices, even if several map to one. -/
theorem compile_covers (xs : List (Bill E)) (compile : Bill E → Bill E)
    (h : ∀ p ∈ xs, Fits (compile p) p) : Covers (xs.map compile) xs := by
  intro p hp
  exact ⟨compile p, List.mem_map.mpr ⟨p, hp, rfl⟩, h p hp⟩

/-- A deployment core need not be a sufficient search vocabulary.
    True supplies temporary scaffolding. False keeps the same raw input. -/
def learn (extra : Bool) : Bill Nat :=
  if extra then ⟨0, 8, 2⟩ else ⟨1, 7, 1⟩

def emit (p : Bill Nat) : Bill Nat := { p with resource := 1 }

theorem execution_does_not_imply_relearning :
    Fits (emit (learn true)) (learn true) ∧
    ¬ Fits (learn false) (emit (learn true)) := by
  simp [Fits, emit, learn]

end Wormhole.Archive

#print axioms Wormhole.Archive.preserve_iff
#print axioms Wormhole.Archive.compile_covers
#print axioms Wormhole.Archive.execution_does_not_imply_relearning
