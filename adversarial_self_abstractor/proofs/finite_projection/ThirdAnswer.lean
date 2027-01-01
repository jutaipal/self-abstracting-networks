/-
Finite counterexample. One input is quiet. Other inputs activate one flag.
A program reads any individual flag, adaptively, at unit cost. Every terminal
answer is a constant integer. The maximum permitted absolute error is one.
No limit on repeated tests, leaf count, prior choice of constants, or depth.
-/
namespace ThirdAnswer

inductive Flag (n : Nat) where
  | left
  | right
  | spike (i : Fin n)
  deriving DecidableEq

open Flag
abbrev World (n : Nat) := Option (Flag n)
variable {n : Nat}

def target : World n → Int
  | none => -1
  | some left => -2
  | some right => 2
  | some (spike _) => 1

inductive Plan (n : Nat) where
  | emit (a : Int)
  | ask (q : Flag n) (yes no : Plan n)

open Plan

def run (x : World n) : Plan n → Int
  | .emit a => a
  | .ask q yes no => if x = some q then run x yes else run x no

def depth : Plan n → Nat
  | .emit _ => 0
  | .ask _ yes no => max (depth yes) (depth no) + 1

def Good (t : Plan n) :=
  ∀ x, target x - 1 ≤ run x t ∧ run x t ≤ target x + 1

/-- Count distinct output values, not syntactic leaves. -/
def AtMostTwo (t : Plan n) :=
  ∃ a b : Int, ∀ x, run x t = a ∨ run x t = b

def quietPath : Plan n → List (Flag n)
  | .emit _ => []
  | .ask q _ no => q :: quietPath no

theorem quiet_cost (t : Plan n) : (quietPath t).length ≤ depth t := by
  induction t with
  | emit _ => exact Nat.zero_le _
  | ask _ _ _ _ ih =>
    exact Nat.succ_le_succ (Nat.le_trans ih (Nat.le_max_right _ _))

/-- A distinguishing flag has to occur on the quiet execution. -/
theorem must_read (t : Plan n) (q : Flag n)
    (h : run none t ≠ run (some q) t) : q ∈ quietPath t := by
  induction t with
  | emit a => exact False.elim (h rfl)
  | ask p y z _ ih =>
    by_cases he : q = p
    · subst q
      exact List.mem_cons_self
    · have hn : run none z ≠ run (some q) z := by
        simpa only [run, reduceCtorEq, Option.some.injEq, he, ↓reduceIte] using h
      exact List.mem_cons_of_mem _ (ih hn)

/-- Size of a required list of distinct flags. Proof by removing one
    occurrence, avoiding a classical choice dependency. -/
private theorem size_le {α : Type} {xs ys : List α} (hd : xs.Nodup)
    (inc : xs ⊆ ys) : xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => exact Nat.zero_le _
  | cons a xs ih =>
    obtain ⟨u, v, hv⟩ := List.mem_iff_append.mp (inc List.mem_cons_self)
    subst ys
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp hd
    have sub : xs ⊆ u ++ v := by
      intro x hx
      apply List.mem_append.mpr
      rcases List.mem_append.mp (inc (List.mem_cons_of_mem a hx)) with hu | hw
      · exact Or.inl hu
      · rcases List.mem_cons.mp hw with ha | ht
        · subst x
          exact False.elim (fresh hx)
        · exact Or.inr ht
    have smaller := ih rest sub
    rw [List.length_append] at smaller
    rw [List.length_append, List.length_cons, List.length_cons, ← Nat.add_assoc]
    exact Nat.succ_le_succ smaller

def positives (n : Nat) : List (Flag n) :=
  right :: (List.finRange n).map spike

private theorem positives_length (n : Nat) : (positives n).length = n + 1 := by
  rw [positives, List.length_cons, List.length_map, List.length_finRange]

private theorem pos_distinct (n : Nat) : (positives n).Nodup := by
  apply List.nodup_cons.mpr
  constructor
  · intro h
    obtain ⟨i, _, he⟩ := List.mem_map.mp h
    cases he
  · exact List.Pairwise.map spike (fun _ _ h he => h (Flag.spike.inj he)) (List.nodup_finRange n)

private theorem need_right (t : Plan n) (h : Good t) :
    run none t ≠ run (some right) t := by
  intro he
  have hu : run none t ≤ 0 := (h none).2
  have hl : 1 ≤ run (some right) t := (h _).1
  rw [← he] at hl
  exact (by decide : ¬ (1 : Int) ≤ 0) (Int.le_trans hl hu)

private theorem anchors_differ (t : Plan n) (h : Good t) :
    run (some left) t ≠ run (some right) t := by
  intro he
  have hu : run (some left) t ≤ -1 := (h _).2
  have hl : 1 ≤ run (some right) t := (h _).1
  rw [← he] at hl
  exact (by decide : ¬ (1 : Int) ≤ -1) (Int.le_trans hl hu)

private theorem left_gap (t : Plan n) (h : Good t) (i : Fin n) :
    run (some left) t ≠ run (some (spike i)) t := by
  intro he
  have hu : run (some left) t ≤ -1 := (h _).2
  have hl : 0 ≤ run (some (spike i)) t := (h _).1
  rw [← he] at hl
  exact (by decide : ¬ (0 : Int) ≤ -1) (Int.le_trans hl hu)

/-- If the quiet world and left anchor share a value, all n positive spikes
    and the right anchor have to be queried on the quiet input. -/
theorem long_path (t : Plan n) (h : Good t)
    (hl : run none t = run (some left) t) : n+1 ≤ (quietPath t).length := by
  rw [← positives_length n]
  apply size_le (pos_distinct n)
  intro q hq
  rcases List.mem_cons.mp hq with he | hm
  · subst q
    exact must_read t _ (need_right t h)
  · obtain ⟨i, _, hi⟩ := List.mem_map.mp hm
    subst q
    apply must_read
    rw [hl]
    exact left_gap t h i

private theorem equal_if_two {x y z a b : Int}
    (hx : x = a ∨ x = b) (hy : y = a ∨ y = b) (hz : z = a ∨ z = b)
    (hxz : x ≠ z) (hyz : y ≠ z) : x = y := by
  rcases hz with hz | hz
  · exact (hx.resolve_left (fun h => hxz (h.trans hz.symm))).trans
      (hy.resolve_left (fun h => hyz (h.trans hz.symm))).symm
  · exact (hx.resolve_right (fun h => hxz (h.trans hz.symm))).trans
      (hy.resolve_right (fun h => hyz (h.trans hz.symm))).symm

theorem binary_lower (t : Plan n) (h : Good t) (two : AtMostTwo t) :
    n+1 ≤ depth t := by
  obtain ⟨a,b,hab⟩ := two
  have hl := equal_if_two (hab none) (hab (some left)) (hab (some right))
    (need_right t h) (anchors_differ t h)
  exact Nat.le_trans (long_path t h hl) (quiet_cost t)

theorem any_lower (hn : 1 ≤ n) (t : Plan n) (h : Good t) : 2 ≤ depth t := by
  apply Nat.le_trans _ (quiet_cost t)
  by_cases hl : run none t = run (some left) t
  · exact Nat.le_trans (Nat.succ_le_succ hn) (long_path t h hl)
  · have hd : [left, right].Nodup (α := Flag n) := by
      simp
    have sub : [left, right] ⊆ quietPath t := by
      intro q hq
      rcases List.mem_cons.mp hq with he | hm
      · subst q
        exact must_read _ _ hl
      · rw [List.mem_singleton] at hm
        subst q
        exact must_read _ _ (need_right t h)
    exact size_le hd sub

/-- Attainment with two constants by testing flags sequentially. -/
def scan : List (Flag n) → Plan n
  | [] => emit (-2)
  | q :: qs => ask q (emit 2) (scan qs)

theorem scan_depth (qs : List (Flag n)) : depth (scan qs) = qs.length := by
  induction qs with
  | nil => rfl
  | cons q qs ih => rw [scan, depth, depth, Nat.zero_max, ih, List.length_cons]

private theorem quiet_scan (qs : List (Flag n)) : run none (scan qs) = -2 := by
  induction qs with
  | nil => rfl
  | cons q qs ih => simpa only [scan, run, reduceCtorEq, ↓reduceIte] using ih

private theorem flag_scan (qs : List (Flag n)) (q : Flag n) :
    run (some q) (scan qs) = if q ∈ qs then 2 else -2 := by
  induction qs with
  | nil => simp [scan, run]
  | cons p qs ih =>
    by_cases h : q = p <;> simp [scan, run, h, ih]

theorem binary_attains (n : Nat) :
    Good (scan (positives n)) ∧ AtMostTwo (scan (positives n)) ∧
    depth (scan (positives n)) = n+1 := by
  refine ⟨?_, ⟨-2,2,?_⟩, (scan_depth _).trans (positives_length n)⟩
  · intro x
    cases x with
    | none =>
      rw [quiet_scan, target]
      decide
    | some q =>
      rw [flag_scan]
      cases q with
      | left => simp [positives, target]
      | right => simp [positives, target]
      | spike i =>
        have hm : spike i ∈ positives n :=
          List.mem_cons_of_mem _ (List.mem_map_of_mem (List.mem_finRange i))
        rw [ite_eq_left hm, target]
        decide
  · intro x
    cases x with
    | none => exact Or.inl (quiet_scan _)
    | some q =>
      rw [flag_scan]
      split
      · exact Or.inr rfl
      · exact Or.inl rfl

/-- A third terminal value resolves the overlap without finding a spike. -/
def short (n : Nat) : Plan n := ask left (emit (-2)) (ask right (emit 2) (emit 0))

theorem three_attains (n : Nat) :
    Good (short n) ∧ depth (short n) = 2 ∧
    ∀ x, run x (short n) = -2 ∨ run x (short n) = 0 ∨ run x (short n) = 2 := by
  refine ⟨?_, rfl, ?_⟩
  · intro x
    cases x with
    | none => exact (by decide : (-1 : Int)-1 ≤ 0 ∧ (0 : Int) ≤ -1+1)
    | some q =>
      cases q with
      | left => exact (by decide : (-2 : Int)-1 ≤ -2 ∧ (-2 : Int) ≤ -2+1)
      | right => exact (by decide : (2 : Int)-1 ≤ 2 ∧ (2 : Int) ≤ 2+1)
      | spike _ => exact (by decide : (1 : Int)-1 ≤ 0 ∧ (0 : Int) ≤ 1+1)
  · intro x
    cases x with
    | none => exact Or.inr (Or.inl rfl)
    | some q =>
      cases q with
      | left => exact Or.inl rfl
      | right => exact Or.inr (Or.inr rfl)
      | spike _ => exact Or.inr (Or.inl rfl)

/-- For every finite allowed overhead, a finite instance exceeds it. -/
theorem exceeds_any_factor (k : Nat) (t : Plan (2*k+1))
    (h : Good t) (two : AtMostTwo t) :
    depth (short (2*k+1)) * k < depth t := by
  rw [(three_attains _).2.1]
  exact Nat.lt_of_lt_of_le (Nat.lt_succ_of_lt (Nat.lt_succ_self _)) (binary_lower t h two)

#print axioms binary_lower
#print axioms binary_attains
#print axioms any_lower
#print axioms three_attains
#print axioms exceeds_any_factor
end ThirdAnswer
