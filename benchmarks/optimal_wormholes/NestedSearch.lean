import Nested

namespace Wormhole.Nested

def children (nest : Bool) (xs : List State) := xs.flatMap (next nest)

def tree (nest : Bool) : Nat → List State → List State
  | 0, xs => xs
  | h+1, xs => xs ++ tree nest h (children nest xs)

theorem tree_sound {nest : Bool} {n h : Nat} {xs : List State}
    (hr : ∀ s ∈ xs, Reach nest n s) : ∀ s ∈ tree nest h xs, Reach nest n s := by
  induction h generalizing xs with
  | zero => exact hr
  | succ h ih =>
    intro t ht
    rcases List.mem_append.mp ht with first | later
    · exact hr _ first
    · apply ih _ t later
      intro y hy
      obtain ⟨x,hx,edge⟩ := List.mem_flatMap.mp hy
      exact .step (hr _ hx) edge

theorem in_front {nest : Bool} {h : Nat} {xs : List State} {s : State}
    (hm : s ∈ xs) : s ∈ tree nest h xs := by
  cases h with
  | zero => exact hm
  | succ h => exact List.mem_append.mpr (.inl hm)

/-- At a sufficient horizon, the visited set is closed under every legal edit. -/
theorem tree_closed {nest : Bool} {h : Nat} {xs : List State} {s t : State}
    (bound : ∀ x ∈ xs, potential x ≤ h) (hs : s ∈ tree nest h xs)
    (edge : t ∈ next nest s) : t ∈ tree nest h xs := by
  induction h generalizing xs with
  | zero =>
    have he := progress edge
    have hm := bound s hs
    omega
  | succ h ih =>
    apply List.mem_append.mpr
    right
    rcases List.mem_append.mp hs with first | later
    · exact in_front (List.mem_flatMap.mpr ⟨s,first,edge⟩)
    · apply ih _ later
      intro y hy
      obtain ⟨x,hx,hxy⟩ := List.mem_flatMap.mp hy
      have hm := bound _ hx
      have he := progress hxy
      omega

def allStates (nest : Bool) (n : Nat) := tree nest (2*n) [start n]

theorem allStates_iff {nest : Bool} {n : Nat} {s : State} :
    s ∈ allStates nest n ↔ Reach nest n s := by
  constructor
  · apply tree_sound
    intro x hx
    have eq := List.mem_singleton.mp hx
    subst x
    exact .root
  · intro reach
    induction reach with
    | root => exact in_front (List.mem_singleton.mpr rfl)
    | step _ edge ih =>
      apply tree_closed _ ih edge
      intro x hx
      have eq := List.mem_singleton.mp hx
      subst x
      simp [potential,start]

/-- A probe includes the assessment and expansion of one tree node.
A whole layer must be funded before expanding it. The executable guard
does not call tree or allStates. -/
def scan (nest : Bool) (unit : Nat) : Nat → List State → Nat → Option (List State)
  | 0,xs,b => if xs.length * unit ≤ b then some xs else none
  | h+1,xs,b =>
    let charge := xs.length * unit
    if charge ≤ b then
      (scan nest unit h (children nest xs) (b-charge)).map (xs ++ ·)
    else none

theorem scan_eq (nest : Bool) (unit h : Nat) (xs : List State) (b : Nat) :
    scan nest unit h xs b =
      if (tree nest h xs).length * unit ≤ b then some (tree nest h xs) else none := by
  induction h generalizing xs b with
  | zero => rfl
  | succ h ih =>
    simp only [scan,ih,tree,List.length_append,Nat.add_mul]
    split
    · split
      · rw [if_pos (by omega)]
        rfl
      · rw [if_neg (by omega)]
        rfl
    · rw [if_neg (by omega)]

end Wormhole.Nested
