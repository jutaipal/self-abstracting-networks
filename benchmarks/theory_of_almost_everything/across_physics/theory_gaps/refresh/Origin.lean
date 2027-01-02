import Readout
import Crossed
import Attribution

namespace Refresh

/-- A conditional refresh law for each true triple, at a fixed visible
    state. All channels are calibrated independently of that triple. -/
abbrev Kernel := Surface Law
def inspect (f : Kernel) (stat : Law → Int) : Surface Int :=
  cross fun g o i => stat (f g o i)
def scan (f : Kernel) := (inspect f first,inspect f second,inspect f parity)

theorem scan_iff (p q : Kernel)
    (n : ∀ g o i, total (p g o i) = total (q g o i)) :
    scan p = scan q ↔ p = q := by
  constructor
  · intro e
    simp only [scan,Prod.mk.injEq,inspect,invertible] at e
    funext g o i
    exact reconstruct _ _ (n g o i)
      (congrFun (congrFun (congrFun e.1 g) o) i)
      (congrFun (congrFun (congrFun e.2.1 g) o) i)
      (congrFun (congrFun (congrFun e.2.2 g) o) i)
  · rintro rfl
    rfl

/-- Necessary AND sufficient for origin labels on arbitrary competing
    worlds, including competing implementations of a single kernel. -/
theorem origin_iff {W L : Type} (p : W → Kernel) (label : W → L)
    (n : ∀ w v g o i, total (p w g o i) = total (p v g o i)) :
    Attribution.CanTell (fun w a => scan (p w) = a) label ↔
    ∀ w v, p w = p v → label w = label v := by
  rw [Attribution.criterion]
  constructor
  · intro h w v e
    exact h w v _ (congrArg scan e) rfl
  · intro h w v _ a b
    exact h w v ((scan_iff _ _ (n w v)).mp (a.trans b.symm))

/-- For example, the field and the detector could each implement the
    very same tag-to-refresh law. Outcome data cannot locate the copy. -/
theorem untrusted_route (p : Kernel) :
    ¬ Attribution.CanTell (fun (_ : Bool) a => scan p = a) (fun b => b) := by
  intro h
  have e := (Attribution.criterion _ _).mp h false true (scan p) rfl rfl
  exact Bool.false_ne_true e

/-- A particular input matters exactly when flipping it can change
    the conditional law. Test for this directly on the observed scan.
    A flip is relabelling the two command signs along the chosen axis. -/
inductive Port where | field | memory | seam deriving DecidableEq
open Port
def flip {α : Type} (c : Port) (f : Surface α) : Surface α :=
  match c with
  | field => fun g o i => f (!g) o i
  | memory => fun g o i => f g (!o) i
  | seam => fun g o i => f g o (!i)

theorem commute (c : Port) (p : Kernel) (stat : Law → Int) :
    inspect (flip c p) stat = flip c (inspect p stat) := by
  funext g o i
  cases c <;> cases g <;> cases o <;> cases i <;> rfl

def responds (c : Port) (p : Kernel) : Prop :=
  (flip c (inspect p first),flip c (inspect p second),flip c (inspect p parity)) ≠ scan p

theorem matters_iff (c : Port) (p : Kernel) (m : Int)
    (n : ∀ g o i, total (p g o i) = m) :
    responds c p ↔ flip c p ≠ p := by
  have same : ∀ g o i, total (flip c p g o i) = total (p g o i) := by
    intro g o i
    cases c <;> simp only [flip,n]
  unfold responds
  rw [← commute,← commute,← commute]
  exact not_congr (scan_iff _ _ same)

/-- Joint dependence without any extra input at the interface.
    Each one-input description and every constant law are excluded. -/
theorem joint_iff (p : Kernel) (m : Int) (n : ∀ g o i, total (p g o i) = m) :
    (responds field p ∧ responds memory p ∧ ¬ responds seam p) ↔
    (∃ f : Bool → Bool → Law, ∀ g o i, p g o i = f g o) ∧
    (¬ ∃ f : Bool → Law, ∀ g o i, p g o i = f g) ∧
    (¬ ∃ f : Bool → Law, ∀ g o i, p g o i = f o) := by
  simp only [matters_iff _ p m n,ne_eq,Classical.not_not]
  constructor
  · rintro ⟨a,b,h⟩
    refine ⟨⟨fun g o => p g o false,?_⟩,?_,?_⟩
    · intro g o i
      cases i
      · rfl
      · exact congrFun (congrFun (congrFun h g) o) false
    · rintro ⟨f,e⟩
      exact b (by funext g o i; simp only [flip,e])
    · rintro ⟨f,e⟩
      exact a (by funext g o i; simp only [flip,e])
  · rintro ⟨⟨f,h⟩,a,b⟩
    refine ⟨?_,?_,by funext g o i; simp only [flip,h]⟩
    · intro e
      apply b
      refine ⟨fun o => f false o,?_⟩
      intro g o i
      cases g
      · exact h _ _ _
      · exact (congrFun (congrFun (congrFun e false) o) i).trans (h false o i)
    · intro e
      apply a
      refine ⟨fun g => f g false,?_⟩
      intro g o i
      cases o
      · exact h _ _ _
      · exact (congrFun (congrFun (congrFun e g) false) i).trans (h g false i)

#print axioms scan_iff
#print axioms origin_iff
#print axioms untrusted_route
#print axioms commute
#print axioms matters_iff
#print axioms joint_iff
end Refresh
