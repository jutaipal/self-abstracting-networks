import Std

/- H is a finite collection of possible histories. Each history may visit
   a different set of states. The common labels have no designated position.
   An empty collection never warrants a claim about an observed event. -/
namespace Shared
variable {S Y : Type}

def Common (H : List (List S)) (x : S) : Prop :=
  H ≠ [] ∧ ∀ h ∈ H, x ∈ h

def Unique (H : List (List S)) (x : S) : Prop :=
  Common H x ∧ ∀ y, Common H y → y = x

-- Multiplicity in the first history is immaterial to the membership theorem.
def candidates [DecidableEq S] : List (List S) → List S
  | [] => []
  | h :: hs => h.filter fun x => hs.all fun g => decide (x ∈ g)

theorem candidates_iff [DecidableEq S] (H : List (List S)) (x : S) :
    x ∈ candidates H ↔ Common H x := by
  cases H with
  | nil => simp [candidates, Common]
  | cons h hs =>
    simp only [candidates, List.mem_filter, List.all_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨a,b⟩
      refine ⟨by simp, ?_⟩
      intro g hg
      rcases List.mem_cons.mp hg with rfl | t
      · exact a
      · exact b g t
    · rintro ⟨_,all⟩
      exact ⟨all _ (List.mem_cons_self ..),fun g hg => all _ (List.mem_cons_of_mem _ hg)⟩

-- This is the obstruction in a search that only reorders a given bag.
theorem permutations_share_everything (H : List (List S)) (bag : List S)
    (live : H ≠ []) (same : ∀ h ∈ H, h.Perm bag) (x : S) :
    Common H x ↔ x ∈ bag := by
  constructor
  · rintro ⟨_,all⟩
    cases H with
    | nil => exact False.elim (live rfl)
    | cons h hs =>
      have first := List.mem_cons_self h hs
      exact (same h first).mem_iff.mp (all h first)
  · intro hit
    exact ⟨live,fun h hh => (same h hh).mem_iff.mpr hit⟩

def admitted (cost : List S → Nat) (b : Nat) (H : List (List S)) :=
  H.filter fun h => decide (cost h ≤ b)

-- Cheapest admissible explanation avoiding x, censored at cap, including
-- the case of no avoiding history. The value b+1 represents strictly over b.
def bypass [DecidableEq S] (cost : List S → Nat) (x : S) (cap : Nat) :
    List (List S) → Nat
  | [] => cap
  | h :: hs =>
    if x ∈ h then bypass cost x cap hs
    else min (cost h) (bypass cost x cap hs)

theorem bypass_iff [DecidableEq S] (cost : List S → Nat) (x : S) (b : Nat)
    (H : List (List S)) :
    b < bypass cost x (b+1) H ↔ ∀ h ∈ H, cost h ≤ b → x ∈ h := by
  induction H with
  | nil => simp [bypass]
  | cons h hs ih =>
    rw [bypass]
    by_cases hit : x ∈ h
    · rw [if_pos hit, ih]
      constructor
      · intro tail g hg cheap
        rcases List.mem_cons.mp hg with rfl | later
        · exact hit
        · exact tail g later cheap
      · exact fun all g hg => all g (List.mem_cons_of_mem _ hg)
    · rw [if_neg hit, Nat.lt_min, ih]
      constructor
      · rintro ⟨high,tail⟩ g hg cheap
        rcases List.mem_cons.mp hg with rfl | later
        · exact False.elim (Nat.not_le_of_lt high cheap)
        · exact tail g later cheap
      · intro all
        exact ⟨Nat.lt_of_not_le (fun le => hit (all _ (List.mem_cons_self ..) le)),
               fun g hg => all g (List.mem_cons_of_mem _ hg)⟩

theorem forced_iff [DecidableEq S] (cost : List S → Nat) (H : List (List S))
    (b : Nat) (live : admitted cost b H ≠ []) (x : S) :
    Common (admitted cost b H) x ↔ b < bypass cost x (b+1) H := by
  rw [bypass_iff]
  constructor
  · intro c h hh le
    exact c.2 h (List.mem_filter.mpr ⟨hh,decide_eq_true le⟩)
  · intro all
    refine ⟨live,?_⟩
    intro h hh
    obtain ⟨mem,le⟩ := List.mem_filter.mp hh
    exact all h mem (of_decide_eq_true le)

-- No supplied centre. A point is the sole common label exactly when deleting
-- it breaks the budget and every other deletion can be afforded.
theorem unique_iff [DecidableEq S] (cost : List S → Nat) (H : List (List S))
    (b : Nat) (live : admitted cost b H ≠ []) (x : S) :
    Unique (admitted cost b H) x ↔
      b < bypass cost x (b+1) H ∧ ∀ y, y ≠ x → bypass cost y (b+1) H ≤ b := by
  constructor
  · rintro ⟨cx,one⟩
    refine ⟨(forced_iff cost H b live x).mp cx,?_⟩
    intro y ne
    exact Nat.le_of_not_lt (fun high => ne (one y ((forced_iff cost H b live y).mpr high)))
  · rintro ⟨high,low⟩
    refine ⟨(forced_iff cost H b live x).mpr high,?_⟩
    intro y cy
    by_cases eq : y = x
    · exact eq
    · exact False.elim (Nat.not_le_of_lt ((forced_iff cost H b live y).mp cy) (low y eq))

theorem more_histories (small large : List (List S)) (live : small ≠ [])
    (incl : ∀ h ∈ small, h ∈ large) (x : S) (hit : Common large x) : Common small x :=
  ⟨live,fun h hh => hit.2 h (incl h hh)⟩

theorem reverse_invariant (H : List (List S)) (x : S) :
    Common (H.map List.reverse) x ↔ Common H x := by
  simp only [Common,Ne,List.map_eq_nil_iff,List.forall_mem_map,List.mem_reverse]

-- A state label and an occurrence are different objects.
def Once (h : List S) (x : S) : Prop :=
  ∃ l r, h = l ++ x::r ∧ x ∉ l ∧ x ∉ r

theorem nodup_once (h : List S) (x : S) (hit : x ∈ h) (distinct : h.Nodup) : Once h x := by
  induction h with
  | nil => cases hit
  | cons y h ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp distinct
    rcases List.mem_cons.mp hit with eq | inside
    · subst y
      exact ⟨[],h,rfl, by simp,absent⟩
    · obtain ⟨l,r,eq,left,right⟩ := ih inside tail
      refine ⟨y::l,r,congrArg (List.cons y) eq,?_,right⟩
      intro mem
      rcases List.mem_cons.mp mem with same | rest
      · exact absent (same ▸ inside)
      · exact left rest

theorem repetition : Unique ([[1,1]] : List (List Nat)) 1 ∧ ¬ Once [1,1] 1 := by
  constructor
  · simp [Unique,Common]
  · rintro ⟨l,r,eq,noL,noR⟩
    cases l with
    | nil =>
      have right := (List.cons.inj eq).2
      exact noR (right ▸ List.mem_cons_self 1 [])
    | cons a l =>
      have head := (List.cons.inj eq).1
      exact noL (List.mem_cons.mpr (Or.inl head))

-- Adding a deterministic scale tag to each state cannot alter the common
-- fine labels. Throwing the fine label away can create spurious agreement.
def tag (p : S → Y) (x : S) := (x,p x)

theorem tag_iff (p : S → Y) (H : List (List S)) (x : S) :
    Common (H.map (List.map (tag p))) (tag p x) ↔ Common H x := by
  simp only [Common,Ne,List.map_eq_nil_iff,List.forall_mem_map]
  constructor
  · rintro ⟨live,all⟩
    refine ⟨live,?_⟩
    intro h hh
    obtain ⟨y,m,e⟩ := List.mem_map.mp (all _ hh)
    have eq : y = x := congrArg Prod.fst e
    exact eq ▸ m
  · rintro ⟨live,all⟩
    exact ⟨live,fun h hh => List.mem_map.mpr ⟨x,all h hh,rfl⟩⟩

theorem false_agreement :
    Unique (([[false],[true]] : List (List Bool)).map (List.map (fun _ => ()))) () ∧
    ¬ ∃ x, Common [[false],[true]] x := by
  simp [Unique,Common]

end Shared

namespace Arrow
variable {S : Type}

-- Histories are split at an event with both segments listed nearest first.
def View (H : List (List S)) (x : S) (l r : List S) :=
  l.reverse ++ x::r ∈ H

def Closed (H : List (List S)) := ∀ h ∈ H, h.reverse ∈ H

theorem exchange (H : List (List S)) (closed : Closed H) (x : S) (l r : List S)
    (hit : View H x l r) : View H x r l := by
  have flip := closed _ hit
  simpa [View, List.reverse_append, List.reverse_cons] using flip

theorem same_sides (H : List (List S)) (closed : Closed H) (x : S) (l : List S) :
    (∃ r, View H x l r) ↔ (∃ r, View H x r l) := by
  constructor
  · rintro ⟨r,h⟩
    exact ⟨r,exchange H closed x l r h⟩
  · rintro ⟨r,h⟩
    exact ⟨r,exchange H closed x r l h⟩

theorem has_view (H : List (List S)) (x : S) (hit : Shared.Common H x) :
    ∃ l r, View H x l r := by
  cases H with
  | nil => exact False.elim (hit.1 rfl)
  | cons h hs =>
    obtain ⟨a,b,e⟩ := List.append_of_mem (hit.2 h (List.mem_cons_self ..))
    exact ⟨a.reverse,b,by unfold View; rw [List.reverse_reverse, ← e]; exact List.mem_cons_self ..⟩

-- No fixed comparison of sides can be strictly oriented on every history.
-- This includes comparisons by description length, branching or side duration.
theorem no_strict_arrow (H : List (List S)) (x : S) (one : Shared.Unique H x)
    (closed : Closed H) (score : List S → Nat) :
    ¬ ∀ l r, View H x l r → score l < score r := by
  intro oriented
  obtain ⟨l,r,h⟩ := has_view H x one.1
  exact Nat.lt_asymm (oriented l r h) (oriented r l (exchange H closed x l r h))

theorem symmetric_admission (H : List (List S)) (closed : Closed H)
    (cost : List S → Nat) (even : ∀ h, cost h.reverse = cost h) (b : Nat) :
    Closed (Shared.admitted cost b H) := by
  intro h hh
  obtain ⟨mem,cheap⟩ := List.mem_filter.mp hh
  exact List.mem_filter.mpr ⟨closed _ mem,by rw [even]; exact cheap⟩

-- A directional statistic suffices only with an asymmetric restriction.
-- First fix the side statistic externally, then charge a cost for each orientation.
def oriented (H : List (List S)) (x : S) (score : List S → Nat) :=
  ∀ l r, View H x l r → score l < score r

theorem arrow_iff_exclude (H : List (List S)) (x : S) (score : List S → Nat)
    (cost : List S → Nat) (b : Nat) :
    oriented (Shared.admitted cost b H) x score ↔
    ∀ l r, View H x l r → score r ≤ score l → b < cost (l.reverse ++ x::r) := by
  constructor
  · intro arrow l r hit le
    apply Nat.lt_of_not_le
    intro cheap
    exact Nat.not_le_of_lt (arrow l r (List.mem_filter.mpr ⟨hit,decide_eq_true cheap⟩)) le
  · intro exclude l r fit
    obtain ⟨hit,cheap⟩ := List.mem_filter.mp fit
    apply Nat.lt_of_not_le
    exact fun le => Nat.not_le_of_lt (exclude l r hit le) (of_decide_eq_true cheap)

-- Longer recorded prefixes refine distinctions in either direction, even if
-- instantaneous states later merge. This says nothing about entropy of a slice.
theorem prefix_refinement (u v : List S) (k m : Nat) (le : k ≤ m)
    (same : u.take m = v.take m) : u.take k = v.take k := by
  have result := congrArg (List.take k) same
  simpa only [List.take_take,Nat.min_eq_left le] using result

def sample : List (List Nat) :=
  [[0,9,1,2,3],[3,2,1,9,0],[4,9,5,6,7],[7,6,5,9,4]]

theorem off_centre : Shared.Unique sample 9 ∧ Closed sample ∧
    ∀ h ∈ sample, h[2]? ≠ some 9 := by
  refine ⟨?_,?_,?_⟩
  · constructor
    · simp [Shared.Common, sample]
    · intro y cy
      have a := cy.2 [0,9,1,2,3] (by simp [sample])
      have b := cy.2 [4,9,5,6,7] (by simp [sample])
      simp at a b
      rcases a with h|h|h|h|h <;> subst y <;> simp_all
  · simp [Closed, sample]
  · simp [sample]

#eval Shared.candidates sample
#eval Shared.candidates ([[0,1,2],[2,1,0]] : List (List Nat))
#eval Shared.candidates ([[0,1],[2,3]] : List (List Nat))

end Arrow

namespace Example

-- Here every reading has two representatives. All eight fine paths in
-- the supplied base graph project to the same unordered observations.
def sensor (x : Nat) := if x < 8 then x % 4 else 4

def routes : List (List Nat) :=
  [[0,9,1,2,3],[0,9,5,6,7],[3,2,1,9,0],[3,2,1,9,4],
   [4,9,1,2,3],[4,9,5,6,7],[7,6,5,9,0],[7,6,5,9,4]]

def extra : List (List Nat) := [[0,8,1,2,3],[3,2,1,8,0]]

theorem compatible (h : List Nat) (mem : h ∈ routes ++ extra) :
    (h.map sensor).Perm [0,4,1,2,3] := by
  simp only [routes,extra,List.cons_append,List.nil_append,List.mem_cons,
    List.not_mem_nil, or_false] at mem
  have normal : ([0,4,1,2,3] : List Nat).Perm [0,4,1,2,3] := List.Perm.refl _
  have backwards : ([3,2,1,4,0] : List Nat).Perm [0,4,1,2,3] :=
    List.reverse_perm [0,4,1,2,3]
  rcases mem with h|h|h|h|h|h|h|h|h|h <;> subst_vars <;>
    first | exact normal | exact backwards

theorem singleton : Shared.Unique routes 9 := by
  have result : Shared.candidates routes = [9] := by decide
  constructor
  · rw [← Shared.candidates_iff,result]; exact List.mem_cons_self ..
  · intro x hx
    rw [← Shared.candidates_iff,result] at hx
    simpa using hx

theorem no_midpoint : ∀ h ∈ routes, h[2]? ≠ some 9 := by
  simp [routes]

theorem reversed : Arrow.Closed routes := by
  simp [Arrow.Closed,routes]

theorem no_preferred_side (score : List Nat → Nat) : ¬ Arrow.oriented routes 9 score :=
  Arrow.no_strict_arrow routes 9 singleton reversed score

theorem lost : ¬∃ x, Shared.Common (routes ++ extra) x := by
  rintro ⟨x,hx⟩
  have result : Shared.candidates (routes ++ extra) = [] := by decide
  rw [← Shared.candidates_iff,result] at hx
  cases hx

#eval Shared.candidates routes
#eval Shared.candidates (routes.map (List.map sensor))
#eval Shared.candidates (routes ++ extra)
end Example

namespace Composition
variable {S Y : Type}

-- A second measurement filters histories. The same measurement convention
-- is used for both orientations.
def restrictBy (H : List (List S)) (readout : List S → Bool) :=
  H.filter readout

theorem preserves_reversal (H : List (List S)) (readout : List S → Bool)
    (closed : Arrow.Closed H) (even : ∀ h, readout h.reverse = readout h) :
    Arrow.Closed (restrictBy H readout) := by
  intro h hit
  obtain ⟨mem,ok⟩ := List.mem_filter.mp hit
  exact List.mem_filter.mpr ⟨closed h mem, by rw [even]; exact ok⟩

-- If all measurement inputs look the same up to permutation, an unordered
-- test of those inputs can only keep everything or reject everything.
theorem redundant (H : List (List S)) (p : S → Y) (bag : List Y)
    (same : ∀ h ∈ H, (h.map p).Perm bag)
    (test : List Y → Bool) (blind : ∀ a b, a.Perm b → test a = test b) :
    restrictBy H (fun h => test (h.map p)) = if test bag then H else [] := by
  unfold restrictBy
  induction H with
  | nil => simp
  | cons h hs ih =>
    have e := blind _ _ (same h (List.mem_cons_self ..))
    have tail := ih (fun g m => same g (List.mem_cons_of_mem _ m))
    cases z : test bag <;> simp [List.filter_cons,e,tail,z]

def oddCount (h : List Nat) := (h.filter (fun x => x % 2 == 1)).length
def three (h : List Nat) := oddCount h == 3

theorem unsigned (h : List Nat) : three h.reverse = three h := by
  simp [three,oddCount,List.filter_reverse]

-- The count alone cannot identify a state. These three possible histories
-- suffice to defeat every candidate, even if more are added.
def witnesses : List (List Nat) :=
  [[0,1,2,3,5],[4,5,6,7,9],[0,1,2,7,9]]

theorem count_alone (H : List (List Nat)) (incl : ∀ h ∈ witnesses, h ∈ H) :
    ¬ ∃ x, Shared.Common (restrictBy H three) x := by
  rintro ⟨x,hx⟩
  have pass : ∀ h ∈ witnesses, three h = true := by simp [witnesses]; decide
  have mem : ∀ h ∈ witnesses, h ∈ restrictBy H three :=
    fun h m => List.mem_filter.mpr ⟨incl h m,pass h m⟩
  have w := Shared.more_histories witnesses _ (by decide) mem x hx
  have none : Shared.candidates witnesses = [] := by decide
  rw [← Shared.candidates_iff,none] at w
  cases w

theorem recover :
    restrictBy (Example.routes ++ Example.extra) three = Example.routes := by decide

theorem anchor_without_arrow (score : List Nat → Nat) :
    let H := restrictBy (Example.routes ++ Example.extra) three
    Shared.Unique H 9 ∧ ¬ Arrow.oriented H 9 score := by
  dsimp only
  rw [recover]
  exact ⟨Example.singleton,Example.no_preferred_side score⟩

end Composition

#print axioms Shared.candidates_iff
#print axioms Shared.permutations_share_everything
#print axioms Shared.bypass_iff
#print axioms Shared.forced_iff
#print axioms Shared.unique_iff
#print axioms Shared.more_histories
#print axioms Shared.reverse_invariant
#print axioms Shared.nodup_once
#print axioms Shared.repetition
#print axioms Shared.tag_iff
#print axioms Shared.false_agreement
#print axioms Arrow.exchange
#print axioms Arrow.same_sides
#print axioms Arrow.has_view
#print axioms Arrow.no_strict_arrow
#print axioms Arrow.symmetric_admission
#print axioms Arrow.arrow_iff_exclude
#print axioms Arrow.prefix_refinement
#print axioms Arrow.off_centre
#print axioms Example.compatible
#print axioms Example.singleton
#print axioms Example.no_midpoint
#print axioms Example.reversed
#print axioms Example.no_preferred_side
#print axioms Example.lost
#print axioms Composition.preserves_reversal
#print axioms Composition.redundant
#print axioms Composition.unsigned
#print axioms Composition.count_alone
#print axioms Composition.recover
#print axioms Composition.anchor_without_arrow
