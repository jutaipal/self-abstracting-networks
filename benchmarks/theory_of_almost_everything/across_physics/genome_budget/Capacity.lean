import Std

/- A fixed four-letter input and an arbitrary binary law are different objects.
   The proof concerns finite messages, not biochemical implementation. -/
namespace Capacity

abbrev Symbol4 := Bool × Bool

def pack : List Symbol4 → List Bool
  | [] => []
  | (x,y)::xs => x :: y :: pack xs

def unpack : List Bool → List Symbol4
  | a::b::xs => (a,b)::unpack xs
  | _ => []

theorem exact_input (xs : List Symbol4) : unpack (pack xs) = xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    cases a
    simp only [pack, unpack, ih]

theorem raw_cost (xs : List Symbol4) : (pack xs).length = 2 * xs.length := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    cases a
    simp only [pack, List.length_cons, ih, Nat.mul_succ]

/-- If context and decoder are supplied, an acceptable prediction is available
    within the length of the input string. The relation may encode a tolerance. -/
theorem fixed_decoder {Y : Type} (f : List Symbol4 → Y)
    (allowed : List Symbol4 → Y → Prop) (fit : ∀ x, allowed x (f x))
    (g : List Symbol4) :
    ∃ bits, bits.length = 2 * g.length ∧ allowed g (f (unpack bits)) := by
  exact ⟨pack g, raw_cost g, by rw [exact_input]; exact fit g⟩

/-- Any indexed catalogue induces an equally indexed catalogue of predictions.
    This does not pay for the catalogue or for f. -/
theorem catalogue {G Y : Type} {n : Nat} (book : Fin n → G) (f : G → Y) :
    ∃ decode : Fin n → Y, ∀ i, decode i = f (book i) :=
  ⟨fun i => f (book i), fun _ => rfl⟩

/-- A fixed code with only one codeword per possible input cannot describe
    *every* binary response function on that input set. For each decoder
    there exists a function disagreeing with every row on its own index. -/
theorem law_counterexample {G : Type} (decode : G → G → Bool) :
    ∃ law : G → Bool, ∀ message, ∃ g, decode message g ≠ law g := by
  refine ⟨fun g => !(decode g g), fun m => ⟨m, ?_⟩⟩
  change decode m m ≠ !(decode m m)
  cases decode m m <;> decide

/-- More copies of observed inputs cannot constrain an unobserved label
    without a restriction on the allowed laws. -/
theorem unseen {G : Type} [DecidableEq G] (sample : List G) (x : G)
    (missing : x ∉ sample) (f : G → Bool) :
    ∃ h : G → Bool, (∀ z ∈ sample, h z = f z) ∧ h x ≠ f x := by
  refine ⟨fun z => if z = x then !(f z) else f z, ?_, ?_⟩
  · intro z hz
    have ne : z ≠ x := fun eq => missing (eq ▸ hz)
    exact if_neg ne
  · simp only [if_true]
    cases f x <;> decide

theorem shared_budget (parent cost old residual : Nat) :
    parent + (cost + residual) < parent + old ↔ cost + residual < old :=
  Nat.add_lt_add_iff_left

end Capacity

#print axioms Capacity.exact_input
#print axioms Capacity.raw_cost
#print axioms Capacity.fixed_decoder
#print axioms Capacity.catalogue
#print axioms Capacity.law_counterexample
#print axioms Capacity.unseen
#print axioms Capacity.shared_budget
