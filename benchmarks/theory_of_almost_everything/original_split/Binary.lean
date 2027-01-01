import Covers

/-!
The first test can be essential even when the exact answer count is
arbitrarily large. One extra input bit is deliberately irrelevant.
-/
namespace OriginalSplit.Binary

/-- Stop at the first matching index, with a default at the last leaf.
    This is a chain of 'fuel' successive binary questions. -/
def ask (i start : Nat) : Nat → Nat
  | 0 => start
  | t+1 => if i = start then start else ask i (start+1) t

theorem ask_recovers (i start fuel : Nat) (lo : start ≤ i) (hi : i ≤ start + fuel) :
    ask i start fuel = i := by
  induction fuel generalizing start with
  | zero => simp [ask]; omega
  | succ t ih =>
    rw [ask]
    split
    · omega
    · exact ih _ (by omega) (by omega)

variable (n : Nat)
abbrev World (n : Nat) := Fin (n+2) × Bool

def root : Cut (World n) where
  tag := fun x => decide (x.1.val = 0)
  rep := fun b => if b then (0,false) else (1,false)
  hit := by intro b; cases b <;> simp

def required (x : World n) (a : Nat) := x.1.val = a

/-- The exact optimum in number of local constant answers, implemented with
    only binary questions. Every nonempty leaf still merges two states. -/
theorem binary_optimum :
    Least (required n) (n+2) ∧
    (∀ x : World n, required n x (ask x.1.val 0 (n+1))) ∧
    (∀ i : Fin (n+2), (root n).tag (i,true) = (root n).tag (i,false)) := by
  have read : ∀ x : World n, ask x.1.val 0 (n+1) = x.1.val :=
    fun x => ask_recovers _ _ _ (Nat.zero_le _) (by omega)
  let route : World n → Fin (n+2) := fun x =>
    ⟨ask x.1.val 0 (n+1),by rw [read x]; exact x.1.isLt⟩
  refine ⟨⟨⟨Fin.val,route,fun x => (read x).symm⟩,?_⟩,fun x => (read x).symm,fun _ => rfl⟩
  intro j cover
  apply witness_bound (fun i => (i,false)) _ cover
  intro i l a hi hl
  exact Fin.ext (hi.trans hl.symm)

/-- Skipping the first test leaves the remaining chain unable to recover 0. -/
theorem root_matters :
    (root n).tag (0,false) ≠ (root n).tag (1,false) ∧
    ¬ required n (0,false) (ask 0 1 n) := by
  have h : ∀ t s, 0 < s → 0 < ask 0 s t := by
    intro t
    induction t with
    | zero => exact fun _ hs => hs
    | succ t ih =>
      intro s hs
      rw [ask,if_neg (by omega)]
      exact ih _ (by omega)
  refine ⟨by simp [root],?_⟩
  exact Nat.ne_of_lt (h n 1 (by decide))

/-- A record that contains no positive answers is consistent with one
    constant rule or a population requiring two. The unseen point matters. -/
theorem same_record {X : Type} [DecidableEq X] (seen : List X)
    (x u : X) (hx : x ∈ seen) (hu : u ∉ seen) :
    ∃ f g : X → Bool, (∀ i, i ∈ seen → f i = g i) ∧
      Least (fun i a => f i = a) 1 ∧ Least (fun i a => g i = a) 2 := by
  let g := fun i => decide (i = u)
  have neg : ∀ i, i ∈ seen → g i = false := by
    intro i hi
    have ne : i ≠ u := fun e => hu (e ▸ hi)
    simp [g,ne]
  refine ⟨fun _ => false,g,fun i h => (neg i h).symm,
      ⟨⟨fun _ => false,fun _ => 0,fun _ => rfl⟩,?_⟩,?_⟩
  · rintro j ⟨_,route,_⟩
    have := (route x).isLt
    omega
  · apply (exactly_two (q := g) x ⟨id,fun _ => rfl⟩).mpr
    rintro ⟨a,h⟩
    have pos : g u = true := by simp [g]
    exact Bool.false_ne_true (((neg x hx).symm.trans (h x)).trans ((h u).symm.trans pos))

end OriginalSplit.Binary
