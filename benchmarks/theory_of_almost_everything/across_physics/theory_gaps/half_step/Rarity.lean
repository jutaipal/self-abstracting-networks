import Information
import CompositionalPhysicsClosureTheory

namespace CodeTest
open CompositionalPhysicsClosure

/-- At most m encoder successes are under consideration, each on a
    distinct record. They must actually decode under ONE agreed receiver.
    Shorter prefix packets can be padded to a common cap if decoding ignores
    trailing padding. The receiver is fixed before seeing the target. -/
theorem rarity {N B m : Nat} (budget : B ≤ N)
    (record : Fin m → Fin (2^N)) (packet : Fin m → Fin (2^(N-B)))
    (decode : Fin (2^(N-B)) → Fin (2^N))
    (different : ∀ i j, record i = record j → i = j)
    (correct : ∀ i, decode (packet i) = record i) :
    m * 2^B ≤ 2^N := by
  have limit := CarrierInfo.inject_bound packet (by
    intro i j same
    apply different
    rw [← correct i,← correct j,same])
  have bound := Nat.mul_le_mul_right (2^B) limit
  rw [← Nat.pow_add,Nat.sub_add_cancel budget] at bound
  exact bound

/-- The denominator 2^N is justified for a uniform population. For arbitrary
    source tickets the multiplicity of a successful string also matters. -/
theorem biased_example (n : Nat) (only : Fin (2^n)) :
    ∃ draw : Fin (2^n) → Fin (2^n), ∀ i, draw i = only :=
  ⟨fun _ => only,fun _ => rfl⟩

/-- Gemini's mechanical word is periodic. Its length-five result is
    correct but does not imply k+1 distinct substrings at every k. -/
theorem period (n : Nat) : circleBit (n+13) = circleBit n := by
  unfold circleBit
  have e : (5*(n+13))%13 = (5*n)%13 := by omega
  rw [e]

/-- Nonzero residuals must also be transmitted. Avoid truncated subtraction
    giving a misleading zero when the message is longer than the data. -/
theorem fifty (rule offset errors N : Nat) :
    (50 : Int) ≤ (N : Int) - (rule : Int) - (offset : Int) - (errors : Int) ↔
    rule + offset + errors + 50 ≤ N := by omega

#print axioms rarity
#print axioms biased_example
#print axioms period
#print axioms fifty
end CodeTest
