/- An input edit with exact attribution completeness and bounded credits.
   We represent an input by the number s of its active bits. The single
   nonlinear unit has output 6*relu(s-5); the reference is the zero vector.
   With uniform weights, each active bit receives (6*relu(s-5))/s and each
   inactive bit zero. On six bits this equals 1 iff s=6, else 0.
   This example does not contradict an identity for spliced credit arrays. -/
namespace MixerCheck
def score (s : Nat) : Nat := 6 * (s - 5)
def credit (s : Nat) : Nat := if s = 6 then 1 else 0

theorem complete_and_bounded (s : Nat) (hs : s ≤ 6) :
    s * credit s = score s ∧ credit s ≤ 1 := by
  unfold score credit
  split <;> omega

-- A single change from five active bits to six flips a margin of 5.
-- The edited bit's change is 1 and the five unchanged bits contribute 5.
theorem input_edit_flips :
    5 > score 5 + 4 * 1 * 1 ∧ score 6 > 5 ∧
    score 6 - score 5 = 6 ∧ credit 6 = 1 ∧ 5 * (credit 6 - credit 5) = 5 := by
  decide

-- If a comparison reports only a local change, this is the missing term.
theorem with_spillover (localDelta spillover margin cap spillBound : Int)
    (h : localDelta ≤ cap) (hs : spillover ≤ spillBound)
    (safe : cap + spillBound < margin) :
    localDelta + spillover < margin := by
  omega

-- Difference in squared edit-response error for scalar targets.
theorem response_gain (err change : Int) :
    err * err - (err - change) * (err - change) =
    (2 * err - change) * change := by
  simp only [Int.sub_mul, Int.mul_sub]
  rw [Int.mul_comm change err, Int.mul_assoc 2 err change]
  omega
end MixerCheck
