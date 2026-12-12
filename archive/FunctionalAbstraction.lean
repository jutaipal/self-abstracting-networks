import Mathlib

universe u v w z

namespace FunctionalAbstraction

variable {X : Type u} {Y : Type v} {O : Type w}

-- Two inputs are equivalent when no context distinguishes them.
def observational (F : X → Y → O) : Setoid X where
  r a b := ∀ y, F a y = F b y
  iseqv := ⟨fun a y => rfl,
    fun h y => (h y).symm,
    fun h₁ h₂ y => (h₁ y).trans (h₂ y)⟩

def encodeClass (F : X → Y → O) : X → Quotient (observational F) :=
  Quotient.mk (observational F)

def evaluate (F : X → Y → O) : Quotient (observational F) → Y → O :=
  Quotient.lift F (by
    intro a b h
    funext y
    exact h y)

theorem preservation (F : X → Y → O) (x : X) (y : Y) :
    evaluate F (encodeClass F x) y = F x y := rfl

-- Every exact representation must distinguish at least the observational classes.
theorem necessary_distinction {Z : Type z} (F : X → Y → O)
    (encode : X → Z) (decode : Z → Y → O)
    (h : ∀ x y, decode (encode x) y = F x y)
    (a b : X) (e : encode a = encode b) :
    encodeClass F a = encodeClass F b := by
  apply Quotient.sound
  intro y
  calc
    F a y = decode (encode a) y := (h a y).symm
    _ = decode (encode b) y := by rw [e]
    _ = F b y := h b y

end FunctionalAbstraction
