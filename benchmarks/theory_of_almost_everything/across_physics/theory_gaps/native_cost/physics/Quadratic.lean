import Std

namespace HeightControl

/-- Numerator of the chosen mrad statistic. Divide by 121. The four
    inputs are the excess phases at -9, -2, 5 and 9 cm, in that order. -/
def test (l m n h : Int) := -22*l + 72*m - 99*n + 49*h

/-- A shared quadratic in height cancels. Fixed-point units can be refined
    by any common denominator. No restrictions on the four inputs. -/
theorem cancels (l m n h a b c : Int) :
    test (l+a-9*b+81*c) (m+a-2*b+4*c) (n+a+5*b+25*c) (h+a+9*b+81*c) =
    test l m n h := by
  unfold test
  omega

theorem error_bound (l m n h a b c d r : Int)
    (u : -r ≤ a ∧ a ≤ r) (v : -r ≤ b ∧ b ≤ r)
    (w : -r ≤ c ∧ c ≤ r) (z : -r ≤ d ∧ d ≤ r) :
    -242*r ≤ test (l+a) (m+b) (n+c) (h+d) - test l m n h ∧
    test (l+a) (m+b) (n+c) (h+d) - test l m n h ≤ 242*r := by
  unfold test
  omega

theorem tight (r : Int) : test (-r) r (-r) r = 242*r := by
  unfold test
  omega

/-- Conditional arithmetic check in microradians. A conservative 69 mrad
    lower bound and a 15 mrad error budget leave at least 9 mrad separation. -/
theorem margin (phase null obsPhase obsNull : Int)
    (signal : 121*69000 ≤ phase) (flat : null = 0)
    (ep : phase - 242*15000 ≤ obsPhase)
    (en : obsNull ≤ null + 242*15000) : 121*9000 ≤ obsPhase - obsNull := by
  omega

#print axioms cancels
#print axioms error_bound
#print axioms tight
#print axioms margin
end HeightControl
