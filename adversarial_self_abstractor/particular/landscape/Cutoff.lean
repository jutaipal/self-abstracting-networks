/- Finite price and search accounting, in exact integer units.
   Probability assumptions and the polynomial calculation are in the report. -/
import Std

namespace Landscape

/-- Costs (6,4), (11,3), (17,0). Each coordinate is minimised.
The middle point is efficient even though a linear price always skips it. -/
theorem skipped (price risk : Nat) (pos : 0 < price + risk) :
    6*price + 4*risk < 11*price + 3*risk ∨
    17*price < 11*price + 3*risk := by
  omega

/-- Candidate-wise version, so adding other competitors cannot rescue it. -/
theorem skipped_with_overhead (price risk extra : Nat) (pos : 0 < price + risk) :
    6*price + 4*risk < (11 + extra)*price + 3*risk ∨
    17*price < (11 + extra)*price + 3*risk := by
  rw [Nat.add_mul]
  have h := skipped price risk pos
  omega

/-- Every feasible replacement without the feature costs at least delta more
iff every feasible candidate strictly below that new price uses the feature.
Also works when there is no replacement. Existence is a separate check. -/
theorem forced_iff {A : Type} (ok uses : A → Prop) (bits : A → Nat) (s delta : Nat) :
    (∀ a, ok a → ¬uses a → s + delta ≤ bits a) ↔
    (∀ a, ok a → bits a < s + delta → uses a) := by
  constructor
  · intro h a ha hb
    apply Classical.byContradiction
    intro hn
    exact Nat.not_lt_of_ge (h a ha hn) hb
  · intro h a ha hn
    exact Nat.le_of_not_gt (fun ht => hn (h a ha ht))

/-- A solver seeing only hit/miss outcomes can have adaptive behaviour.
Before its first hit it follows the same path as on a stream of misses.
The path can already depend on size, input statistics and all random coins. -/
inductive Policy (A : Type) where
  | stop
  | query (x : A) (yes no : Policy A)

variable {A : Type}

def path : Policy A → List A
  | .stop => []
  | .query x _ no => x :: path no

def hits [DecidableEq A] : Policy A → A → Bool
  | .stop, _ => false
  | .query x _ no, a => if x = a then true else hits no a

theorem hits_iff [DecidableEq A] (p : Policy A) (a : A) :
    hits p a = true ↔ a ∈ path p := by
  induction p with
  | stop => simp [hits,path]
  | query x yes no _ ih =>
    by_cases h : x = a
    · simp [hits,path,h]
    · simp [hits,path,h,ih,Ne.symm h]

theorem blind_bound [DecidableEq A] (p : Policy A) (worlds : List A)
    (unique : worlds.Nodup) (budget : Nat) (cap : (path p).length ≤ budget) :
    (worlds.filter (hits p)).length ≤ budget := by
  have sub : worlds.filter (hits p) ⊆ path p := by
    intro a ha
    exact (hits_iff p a).mp (List.mem_filter.mp ha).2
  exact Nat.le_trans (List.Nodup.length_le_of_subset (unique.filter _) sub) cap

/-- k proposals, f uniform fallback probes, q screening cost, r outside
proposals left untested. N=k+f+r and b=k+f+q. Hit fraction h/(h+m).
LHS compares the two probabilities after clearing positive denominators.
RHS separates the shortlist's enrichment from the opportunity cost. -/
theorem injection_iff (k f q r h m : Nat) :
    (k+f+q)*(h+m)*(f+r) < (k+f+r)*(h*(f+r)+m*f) ↔
    r*k*(h+m) + q*(h+m)*(f+r) < r*(k+f+r)*h := by
  have eq : (k+f+r)*(h*(f+r)+m*f) + (r*k*(h+m) + q*(h+m)*(f+r)) =
      (k+f+q)*(h+m)*(f+r) + r*(k+f+r)*h := by
    simp only [Nat.mul_add, Nat.add_mul]
    ac_rfl
  omega

/-- At N=56, b=12, k=4, q=4, strict benefit needs hit probability > 25/168. -/
theorem four_unit_threshold (h m : Nat) :
    12*(h+m)*52 < 56*(h*52 + m*4) ↔ 25*(h+m) < 168*h := by
  omega

end Landscape
