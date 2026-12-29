import Std

namespace Visibility

/- The observations in P and Q are coupled by a bijective permutation after
projection. No cardinality or architectural assumption on the output.
The conclusion concerns the list of paired outputs after that alignment. -/
theorem common_view {X Z Y : Type} (view : X → Z) (score : Z → Y)
    (pairs : List (X × X))
    (same : ∀ p ∈ pairs, view p.1 = view p.2) :
    pairs.map (fun p => score (view p.1)) =
    pairs.map (fun p => score (view p.2)) := by
  exact List.map_congr_left (fun p hp => congrArg score (same p hp))

/-- For a fixed observed sign and magnitude, the two hidden states
contribute weights 17 and 3 in real draws, and 10 and 10 in generated
draws. A critic constant across the hidden coordinate has zero contrast. -/
theorem hidden (a b : Int) (blind : a = b) :
    17*a + 3*b = 10*a + 10*b := by omega

/-- Equivalently, all observable gain in this cell requires a direction
which distinguishes the two completions. -/
theorem separates (a b : Int) :
    17*a + 3*b > 10*a + 10*b ↔ a > b := by omega

/-- In a balanced test per cell, unrestricted optimal decisions distinguish
27/40 draws, shared decisions exactly 20/40. -/
def hits (a b : Bool) : Nat :=
  (if a then 17 else 10) + (if b then 3 else 10)

theorem optimal : (∀ a b, hits a b ≤ 27) ∧ hits true false = 27 ∧
    (∀ a, hits a a = 20) := by decide

/-- With t in tenths of a negative-bit count and an input perturbation
bounded by 0.1 per coordinate, |t - 10k| ≤ 2 on four coordinates.
One unit implements the linear term. The other three are hinges.
The output is scaled by ten. -/
def relu (x : Int) : Int := max x 0

def four (t : Int) : Int :=
  30 - 2*relu (t+10) + 4*relu (t-10) - 4*relu (t-20) + 4*relu (t-30)

theorem four_margin (k t : Int) (hk : 0 ≤ k) (hk' : k ≤ 4)
    (lo : 10*k - 2 ≤ t) (hi : t ≤ 10*k + 2) :
    (if k % 2 = 0 then four t else -(four t)) ≥ 6 := by
  unfold four relu
  split <;> omega

/-- Directly useful form for arbitrarily fine integer scaling. -/
def scaled (u t : Int) : Int :=
  3*u - 2*relu (t+u) + 4*relu (t-u) - 4*relu (t-2*u) + 4*relu (t-3*u)

theorem margin (u t : Int) (pos : u > 0) :
    ((-u ≤ 5*t ∧ 5*t ≤ u) → 5*scaled u t ≥ 3*u) ∧
    ((4*u ≤ 5*t ∧ 5*t ≤ 6*u) → 5*scaled u t ≤ -3*u) ∧
    ((9*u ≤ 5*t ∧ 5*t ≤ 11*u) → 5*scaled u t ≥ 3*u) ∧
    ((14*u ≤ 5*t ∧ 5*t ≤ 16*u) → 5*scaled u t ≤ -3*u) ∧
    ((19*u ≤ 5*t ∧ 5*t ≤ 21*u) → 5*scaled u t ≥ 3*u) := by
  unfold scaled relu
  omega

end Visibility
