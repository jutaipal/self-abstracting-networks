import Std

/- Observations are a bag. Input order never enters cost.
   'cost' is total bits for an ordered explanation, minimised over its representations.
   'raw' is the separate cost of transmitting the bag without proposing any succession. -/
namespace Succession
variable {A : Type}

def insertAtEach (x : A) : List A → List (List A)
  | [] => [[x]]
  | y::ys => (x::y::ys) :: ((insertAtEach x ys).map (List.cons y))

theorem insert_iff (x : A) (xs ys : List A) :
    ys ∈ insertAtEach x xs ↔ ∃ l r, xs = l ++ r ∧ ys = l ++ x :: r := by
  induction xs generalizing ys with
  | nil =>
    constructor
    · intro h
      have e : ys = [x] := by simpa [insertAtEach] using h
      exact ⟨[],[],rfl,e⟩
    · rintro ⟨l,r,e,h⟩
      cases l with
      | nil =>
        have er : r = [] := e.symm
        subst r
        subst ys
        exact List.mem_cons_self ..
      | cons a l => cases e
  | cons a xs ih =>
    rw [insertAtEach, List.mem_cons, List.mem_map]
    constructor
    · rintro (h | ⟨u,hu,rfl⟩)
      · exact ⟨[],a::xs,rfl,h⟩
      · obtain ⟨l,r,hx,hy⟩ := (ih u).mp hu
        exact ⟨a::l,r,congrArg (List.cons a) hx,congrArg (List.cons a) hy⟩
    · rintro ⟨l,r,hx,hy⟩
      cases l with
      | nil =>
        change a::xs = r at hx
        subst r
        exact Or.inl hy
      | cons b l =>
        obtain ⟨ab,rest⟩ := List.cons.inj hx
        subst b
        exact Or.inr ⟨l ++ x::r, (ih _).mpr ⟨l,r,rest,rfl⟩, hy.symm⟩

def orders : List A → List (List A)
  | [] => [[]]
  | x::xs => (orders xs).flatMap (insertAtEach x)

theorem orders_iff (xs ys : List A) : ys ∈ orders xs ↔ ys.Perm xs := by
  induction xs generalizing ys with
  | nil =>
    constructor
    · intro h
      have e : ys = [] := by simpa [orders] using h
      subst ys
      exact .nil
    · intro h
      rw [h.eq_nil]
      exact List.mem_cons_self ..
  | cons x xs ih =>
    rw [orders, List.mem_flatMap]
    constructor
    · rintro ⟨u,hu,h⟩
      obtain ⟨l,r,rfl,rfl⟩ := (insert_iff x u ys).mp h
      exact List.perm_middle.trans (List.Perm.cons x ((ih _).mp hu))
    · intro h
      have hx := h.mem_iff.mpr (List.mem_cons_self x xs)
      obtain ⟨l,r,rfl⟩ := List.append_of_mem hx
      have rest : (x :: (l ++ r)).Perm (x :: xs) :=
        List.perm_middle.symm.trans h
      exact ⟨l ++ r,(ih _).mpr rest.cons_inv,(insert_iff ..).mpr ⟨l,r,rfl,rfl⟩⟩

def wins (cost : List A → Nat) (raw : Nat) (bag w : List A) : Prop :=
  w.Perm bag ∧ cost w < raw ∧ ∀ v, v.Perm bag → cost w ≤ cost v

def recover (cost : List A → Nat) (raw : Nat) (bag : List A) :=
  let candidates := orders bag
  candidates.filter fun w =>
    decide (cost w < raw) && candidates.all (fun v => decide (cost w ≤ cost v))

theorem recover_iff (cost : List A → Nat) (raw : Nat) (bag w : List A) :
    w ∈ recover cost raw bag ↔ wins cost raw bag w := by
  simp only [recover, wins, List.mem_filter, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_eq, orders_iff]

theorem input_order_irrelevant (cost : List A → Nat) (raw : Nat) (u v w : List A)
    (same : u.Perm v) : w ∈ recover cost raw u ↔ w ∈ recover cost raw v := by
  have swap : ∀ a : List A, a.Perm u ↔ a.Perm v :=
    fun _ => ⟨fun h => h.trans same, fun h => h.trans same.symm⟩
  simp only [recover_iff, wins, swap]

def Unique (cost : List A → Nat) (raw : Nat) (bag w : List A) :=
  wins cost raw bag w ∧ ∀ v, wins cost raw bag v → v = w

theorem unique_iff [DecidableEq A] (cost : List A → Nat) (raw : Nat) (bag w : List A) :
    Unique cost raw bag w ↔
    w.Perm bag ∧ cost w < raw ∧ ∀ v, v.Perm bag → v ≠ w → cost w < cost v := by
  constructor
  · rintro ⟨hw,one⟩
    refine ⟨hw.1,hw.2.1,?_⟩
    intro v hv diff
    apply Nat.lt_of_le_of_ne (hw.2.2 v hv)
    intro eq
    exact diff (one v ⟨hv, eq ▸ hw.2.1, fun a ha => eq ▸ hw.2.2 a ha⟩)
  · rintro ⟨hp,cheap,gap⟩
    constructor
    · refine ⟨hp,cheap,?_⟩
      intro v hv
      by_cases h : v = w
      · rw [h]; exact Nat.le_refl _
      · exact Nat.le_of_lt (gap v hv h)
    · intro v hv
      by_cases h : v = w
      · exact h
      · exact False.elim (Nat.not_le_of_lt (gap v hv.1 h) (hv.2.2 w hp))

theorem reverse_wins (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (hw : wins cost raw bag w) (rev : cost w.reverse ≤ cost w) :
    wins cost raw bag w.reverse :=
  ⟨(List.reverse_perm w).trans hw.1,Nat.lt_of_le_of_lt rev hw.2.1,
    fun v hv => Nat.le_trans rev (hw.2.2 v hv)⟩

theorem no_arrow (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (balanced : ∀ v, cost v.reverse = cost v) (apart : w.reverse ≠ w) :
    ¬ Unique cost raw bag w := by
  rintro ⟨hw,one⟩
  exact apart (one _ (reverse_wins cost raw bag w hw (Nat.le_of_eq (balanced w))))

-- When adjacency is settled, the directional gap is necessary and sufficient.
theorem oriented_iff [DecidableEq A] (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (hw : wins cost raw bag w) (apart : w.reverse ≠ w)
    (shape : ∀ v, wins cost raw bag v → v = w ∨ v = w.reverse) :
    Unique cost raw bag w ↔ cost w < cost w.reverse := by
  constructor
  · intro h
    exact ((unique_iff ..).mp h).2.2 _ ((List.reverse_perm w).trans hw.1) apart
  · intro gap
    refine ⟨hw,?_⟩
    intro v hv
    rcases shape v hv with eq | eq
    · exact eq
    · subst v
      exact False.elim (Nat.not_le_of_lt gap (hv.2.2 w hw.1))

-- Even when each law is directional, allowing a decoder to emit either
-- traversal of an entire trace for the same flag price cancels the arrow.
def symmetric (cost : List A → Nat) (w : List A) :=
  1 + min (cost w) (cost w.reverse)

theorem wrapper (cost : List A → Nat) (w : List A) :
    symmetric cost w.reverse = symmetric cost w := by
  simp only [symmetric, List.reverse_reverse, Nat.min_comm (cost w.reverse)]

-- The two possible labelled worlds supply the identical unordered input.
theorem no_universal_estimator (choose : List A → List A)
    (invariant : ∀ a b, a.Perm b → choose a = choose b) (w : List A)
    (apart : w.reverse ≠ w) : ¬ (choose w = w ∧ choose w.reverse = w.reverse) := by
  rintro ⟨x,y⟩
  exact apart (y.symm.trans ((invariant _ _ (List.reverse_perm w)).trans x))

end Succession

namespace EdgeCost
variable {A : Type}

-- The total forward cost between distinct ends through a list of intermediate
-- snapshots. Any model tag and first-snapshot cost can be added separately.
def walk (c : A → A → Nat) (a b : A) : List A → Nat
  | [] => c a b
  | x :: xs => c a x + walk c x b xs

theorem snoc (c : A → A → Nat) (a b x : A) (xs : List A) :
    walk c a b (xs ++ [x]) = walk c a x xs + c x b := by
  induction xs generalizing a with
  | nil => rfl
  | cons y ys ih =>
    rw [List.cons_append, walk, ih, walk, Nat.add_assoc]

-- If the edge asymmetry is a potential difference, its contribution depends
-- only on endpoints, even on very long records. No logarithms or subtraction.
theorem telescope (c : A → A → Nat) (φ : A → Nat)
    (localLaw : ∀ x y, φ x + c x y = φ y + c y x) (a b : A) (xs : List A) :
    φ a + walk c a b xs = φ b + walk c b a xs.reverse := by
  induction xs generalizing a with
  | nil => exact localLaw a b
  | cons x xs ih =>
    rw [walk, ← Nat.add_assoc, localLaw a x, Nat.add_assoc,
        Nat.add_comm (c x a), ← Nat.add_assoc, ih x, List.reverse_cons,
        snoc, Nat.add_assoc]

theorem symmetric_steps (c : A → A → Nat) (symm : ∀ x y, c x y = c y x)
    (initial : A → Nat) (a b : A) (xs : List A) :
    initial a + walk c a b xs < initial b + walk c b a xs.reverse ↔
    initial a < initial b := by
  have eq := telescope c (fun _ => 0) (fun x y => congrArg (Nat.add 0) (symm x y)) a b xs
  simp only [Nat.zero_add] at eq
  rw [eq, Nat.add_lt_add_iff_right]

-- A sufficient global certificate. The base price is paid for any orientation.
-- All walks outside this undirected shape must pay the extra penalty.
theorem boundary_gap (base penalty cheap dear : Nat)
    (bias : cheap < dear) (limited : cheap < penalty) :
    cheap + base < dear + base ∧
    ∀ other start : Nat, base + penalty ≤ other → cheap + base < start + other := by
  refine ⟨Nat.add_lt_add_iff_right.mpr bias, ?_⟩
  intro other start lower
  rw [Nat.add_comm]
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left limited base)
    (Nat.le_trans lower (Nat.le_add_left _ _))

end EdgeCost

namespace Records
variable {A : Type}

-- R may be strict inclusion of retained records. Asymmetry suffices because
-- every pair of snapshots in a valid chain is comparable in its listed order.
theorem comparable_unique [DecidableEq A] (R : A → A → Prop) (asym : ∀ a b, R a b → ¬ R b a)
    (u v : List A) (hp : u.Perm v) (hu : u.Pairwise R) (hv : v.Pairwise R) : u = v := by
  induction u generalizing v with
  | nil => exact hp.nil_eq
  | cons a u ih =>
    cases v with
    | nil => cases hp.eq_nil
    | cons b v =>
      obtain ⟨left,lu⟩ := List.pairwise_cons.mp hu
      obtain ⟨right,rv⟩ := List.pairwise_cons.mp hv
      by_cases h : a = b
      · subst b
        exact congrArg (List.cons a) (ih v hp.cons_inv lu rv)
      · have av := hp.mem_iff.mp (List.mem_cons_self a _)
        have bu := hp.mem_iff.mpr (List.mem_cons_self b _)
        have ab := left b ((List.mem_cons.mp bu).resolve_left (fun eq => h eq.symm))
        have ba := right a ((List.mem_cons.mp av).resolve_left h)
        exact False.elim (asym a b ab ba)

-- One testable way in which internal observations can determine a direction.
-- A violation of the specified retention law must cost at least the given floor.
theorem chain_selects [DecidableEq A] (R : A → A → Prop) (asym : ∀ a b, R a b → ¬ R b a)
    (cost : List A → Nat) (raw floor : Nat) (bag w : List A)
    (data : w.Perm bag) (cheap : cost w < raw) (gain : cost w < floor)
    (retained : ∀ v, v.Perm bag → cost v < floor → v.Pairwise R) :
    Succession.Unique cost raw bag w := by
  apply (Succession.unique_iff ..).mpr
  refine ⟨data,cheap,?_⟩
  intro v hv different
  apply Nat.lt_of_not_le
  intro better
  exact different (comparable_unique R asym v w (hv.trans data.symm)
    (retained v hv (Nat.lt_of_le_of_lt better gain)) (retained w data gain))

end Records

namespace Middle
variable {A : Type}

theorem index_unique (xs : List A) (distinct : xs.Nodup) (i j : Nat) (x : A)
    (hi : xs[i]? = some x) (hj : xs[j]? = some x) : i = j := by
  induction xs generalizing i j with
  | nil => cases hi
  | cons y ys ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp distinct
    cases i with
    | zero =>
      cases j with
      | zero => rfl
      | succ j =>
        rw [List.getElem?_cons_zero] at hi
        rw [List.getElem?_cons_succ] at hj
        have eq : y = x := Option.some.inj hi
        have m : x ∈ ys := List.mem_of_getElem? (i := j) hj
        exact False.elim (absent (eq.symm ▸ m))
    | succ i =>
      cases j with
      | zero =>
        rw [List.getElem?_cons_zero] at hj
        rw [List.getElem?_cons_succ] at hi
        have eq : y = x := Option.some.inj hj
        have m : x ∈ ys := List.mem_of_getElem? (i := i) hi
        exact False.elim (absent (eq.symm ▸ m))
      | succ j =>
        rw [List.getElem?_cons_succ] at hi hj
        exact congrArg Nat.succ (ih tail i j hi hj)

-- The only position invariant under reversal of a non-repeated record is
-- the midpoint (if it exists). No premise singles out a physical "now".
theorem fixed_iff_middle (xs : List A) (distinct : xs.Nodup) (i : Nat)
    (inBounds : i < xs.length) :
    xs.reverse[i]? = xs[i]? ↔ xs.length = i + i + 1 := by
  rw [List.getElem?_reverse inBounds]
  constructor
  · intro e
    have hi := List.getElem?_eq_getElem inBounds
    have pos := index_unique xs distinct _ i _ (e.trans hi) hi
    have le : i ≤ xs.length - 1 :=
      Nat.le_sub_one_of_lt inBounds
    have sum := Nat.sub_add_cancel le
    rw [pos] at sum
    exact (Nat.sub_add_cancel (Nat.le_trans (Nat.succ_pos i) inBounds)).symm.trans
      (congrArg Nat.succ sum.symm)
  · intro e
    have pos : xs.length - 1 - i = i := by
      rw [e, Nat.add_sub_cancel, Nat.add_sub_cancel]
    rw [pos]

-- All optimal orders agree on this position when there are exactly two
-- orientations of one path. Repeated values are excluded.
theorem consensus_iff (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (distinct : w.Nodup) (i : Nat) (inBounds : i < w.length)
    (both : Succession.wins cost raw bag w.reverse)
    (shape : ∀ v, Succession.wins cost raw bag v → v = w ∨ v = w.reverse) :
    (∀ v, Succession.wins cost raw bag v → v[i]? = w[i]?) ↔ w.length = i+i+1 := by
  constructor
  · intro all
    exact (fixed_iff_middle w distinct i inBounds).mp (all _ both)
  · intro len v hv
    rcases shape v hv with h | h
    · rw [h]
    · rw [h]
      exact (fixed_iff_middle w distinct i inBounds).mpr len

end Middle

namespace Present
variable {S : Type}

-- List entries point away from the current state, nearest first.
def leg (R : S → S → Prop) (x : S) : List S → Prop
  | [] => True
  | y::ys => R x y ∧ leg R y ys

def rev (R : S → S → Prop) (x y : S) := R y x

def through (R : S → S → Prop) (x : S) (past future : List S) :=
  leg (rev R) x past ∧ leg R x future

def Functional (R : S → S → Prop) :=
  ∀ x y z, R x y → R x z → y = z

theorem unique_leg (R : S → S → Prop) (det : Functional R) (x : S) (a b : List S)
    (len : a.length = b.length) (u : leg R x a) (v : leg R x b) : a = b := by
  induction a generalizing x b with
  | nil =>
    cases b with
    | nil => rfl
    | cons => cases len
  | cons y a ih =>
    cases b with
    | nil => cases len
    | cons z b =>
      have yz := det x y z u.1 v.1
      subst z
      exact congrArg (List.cons y) (ih y b (Nat.succ.inj len) u.2 v.2)

-- This is an iff, including the possibility that no path of this length exists.
theorem unbranched_iff (R : S → S → Prop) :
    Functional R ↔
    ∀ x a b, a.length = b.length → leg R x a → leg R x b → a = b := by
  constructor
  · exact unique_leg R
  · intro h x y z xy xz
    exact (List.cons.inj (h x [y] [z] rfl ⟨xy,True.intro⟩ ⟨xz,True.intro⟩)).1

theorem deterministic_future (f : S → S) (x : S) (a b : List S)
    (len : a.length = b.length) (ha : leg (fun s t => f s = t) x a)
    (hb : leg (fun s t => f s = t) x b) : a = b :=
  unique_leg _ (fun _ _ _ h k => h.symm.trans k) x a b len ha hb

theorem reversible_past (f : S → S) (injective : ∀ x y, f x = f y → x = y)
    (x : S) (a b : List S) (len : a.length = b.length)
    (ha : leg (rev (fun s t => f s = t)) x a)
    (hb : leg (rev (fun s t => f s = t)) x b) : a = b :=
  unique_leg _ (fun _ y z h k => injective y z (h.trans k.symm)) x a b len ha hb

theorem splice (R : S → S → Prop) (x : S) (a b c d : List S)
    (u : through R x a b) (v : through R x c d) : through R x a d := ⟨u.1,v.2⟩

-- Count compatible pairs when there are no further path-wide constraints.
def join (past future : List (List S)) :=
  past.flatMap (fun p => future.map (fun q => (p,q)))

theorem history_count (past future : List (List S)) :
    (join past future).length = past.length * future.length := by
  induction past with
  | nil => simp [join]
  | cons p ps ih =>
    unfold join at *
    rw [List.flatMap_cons, List.length_append, List.length_map, ih,
      List.length_cons, Nat.succ_mul, Nat.add_comm]

-- A single vertex with two incoming and two outgoing choices.
def fork (s t : Nat) := (s < 2 ∧ t = 2) ∨ (s = 2 ∧ (t = 3 ∨ t = 4))

theorem two_sided :
    through fork 2 [0] [3] ∧ through fork 2 [1] [4] ∧
    through fork 2 [0] [4] ∧ through fork 2 [1] [3] := by
  simp [through, leg, rev, fork]

-- A single observation can hide multiple states. Even identity dynamics
-- permits two compatible histories, but the crossed histories are impossible.
def hidden (p q : Bool) :=
  ∃ s : Bool, (fun _ : Bool => ()) s = () ∧ through (fun x y => x = y) s [p] [q]

theorem hidden_cannot_splice :
    hidden false false ∧ hidden true true ∧ ¬hidden false true := by
  simp [hidden, through, leg, rev]

end Present

namespace Robust
variable {A : Type}

-- All code charges, including direct unordered storage, may move by r bits.
-- A gap greater than 2r protects all individual inequalities.
theorem separate (x y x' y' r : Nat) (gap : x+r+r < y)
    (up : x' ≤ x+r) (down : y ≤ y'+r) : x' < y' := by
  exact Nat.add_lt_add_iff_right.mp
    (Nat.lt_of_lt_of_le (Nat.lt_of_le_of_lt (Nat.add_le_add_right up r) gap) down)

theorem stable [DecidableEq A] (c d : List A → Nat) (raw raw' r : Nat) (bag w : List A)
    (data : w.Perm bag) (win : c w+r+r < raw)
    (gap : ∀ v, v.Perm bag → v ≠ w → c w+r+r < c v)
    (up : d w ≤ c w+r) (down : ∀ v, v.Perm bag → c v ≤ d v+r)
    (rawDown : raw ≤ raw'+r) : Succession.Unique d raw' bag w := by
  apply (Succession.unique_iff ..).mpr
  exact ⟨data,separate _ _ _ _ _ win up rawDown,fun v hv ne =>
    separate _ _ _ _ _ (gap v hv ne) up (down v hv)⟩

-- If a decoder can reverse every candidate for at most k bits, a proposed
-- preference by more than k bits over ALL rivals is impossible.
theorem cheap_reversal_caps_gap (c : List A → Nat) (k : Nat) (bag w : List A)
    (data : w.Perm bag) (apart : w.reverse ≠ w)
    (wrap : ∀ v, c v.reverse ≤ c v + k) :
    ¬ ∀ v, v.Perm bag → v ≠ w → c w + k < c v := by
  intro gap
  exact Nat.not_le_of_lt (gap _ ((List.reverse_perm w).trans data) apart) (wrap w)

end Robust

namespace Example
open Succession

-- A four-record example with the same one-bit toggle/escape code as the audit.
def payload (x : Nat) : List Nat → Nat
  | [] => 0
  | y::ys =>
    let d := x ^^^ y
    (if d != 0 && (d &&& (d-1)) == 0 then 5 else 17) + payload y ys

def literal : List Nat → Nat
  | [] => 0
  | x::xs => 18 + payload x xs

def boundary : List Nat → Nat
  | [] => 0
  | x::xs => (if x == 0 || x == 65535 then 4 else 18) + payload x xs

-- 1 + ceil(log2(binomial(65536,4))) = 61 bits for direct set storage.
def bag := [7,0,5,1]
def forward := [0,1,5,7]

#eval recover literal 61 bag
#eval recover boundary 61 bag
#eval recover (symmetric boundary) 61 bag
#eval recover boundary 61 [3,12,48,192]

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
theorem example_unique : recover boundary 61 bag = [forward] := by decide

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
theorem example_abstain : recover boundary 61 [3,12,48,192] = [] := by decide

end Example

namespace Succession
variable {A : Type}

-- If only the bag must be sent, mirroring a whole decoder requires no
-- per-message flag. Its optimal message length is unchanged on EVERY bag.
def mirrored (cost : List A → Nat) (w : List A) := cost w.reverse

theorem mirror_winner (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (hw : wins cost raw bag w) :
    wins (mirrored cost) raw bag w.reverse ∧ mirrored cost w.reverse = cost w := by
  have same : mirrored cost w.reverse = cost w := by
    simp only [mirrored, List.reverse_reverse]
  refine ⟨⟨(List.reverse_perm w).trans hw.1, ?_, ?_⟩,same⟩
  · rw [same]; exact hw.2.1
  · intro v hv
    rw [same]
    exact hw.2.2 _ ((List.reverse_perm v).trans hv)

-- The unordered objective can discard the orientation annotation entirely.
-- This is a cost on orbits, not a prefix code assigning one message to two
-- DISTINCT ordered outputs. Even a unique original winner suffers this loss.
def orbitCost (cost : List A → Nat) (w : List A) := min (cost w) (cost w.reverse)

theorem forget_direction (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (hw : wins cost raw bag w) :
    orbitCost cost w = cost w ∧ wins (orbitCost cost) raw bag w ∧
    wins (orbitCost cost) raw bag w.reverse := by
  have eq : orbitCost cost w = cost w :=
    Nat.min_eq_left (hw.2.2 _ ((List.reverse_perm w).trans hw.1))
  have hw' : wins (orbitCost cost) raw bag w := by
    refine ⟨hw.1,?_,?_⟩
    · rw [eq]; exact hw.2.1
    · intro v hv
      rw [eq]
      exact Nat.le_min.mpr ⟨hw.2.2 _ hv, hw.2.2 _ ((List.reverse_perm v).trans hv)⟩
  refine ⟨eq,hw',reverse_wins _ _ _ _ hw' ?_⟩
  simp only [orbitCost, List.reverse_reverse, Nat.min_comm (cost w.reverse), Nat.le_refl]

-- The flag-free equality holds at every coding budget, including bags for
-- which the direct unordered code wins or ties.
theorem budget_iff (cost : List A → Nat) (bag : List A) (b : Nat) :
    (∃ w : List A, w.Perm bag ∧ orbitCost cost w ≤ b) ↔
    (∃ w : List A, w.Perm bag ∧ cost w ≤ b) := by
  constructor
  · rintro ⟨w,hp,h⟩
    unfold orbitCost at h
    rw [Nat.min_def] at h
    split at h
    · exact ⟨w,hp,h⟩
    · exact ⟨w.reverse,(List.reverse_perm w).trans hp,h⟩
  · rintro ⟨w,hp,h⟩
    exact ⟨w,hp,Nat.le_trans (Nat.min_le_left _ _) h⟩

end Succession

#print axioms Succession.mirror_winner
#print axioms Succession.forget_direction
#print axioms Succession.budget_iff
#print axioms Succession.insert_iff
#print axioms Succession.orders_iff
#print axioms Succession.recover_iff
#print axioms Succession.input_order_irrelevant
#print axioms Succession.unique_iff
#print axioms Succession.reverse_wins
#print axioms Succession.no_arrow
#print axioms Succession.oriented_iff
#print axioms Succession.wrapper
#print axioms Succession.no_universal_estimator
#print axioms EdgeCost.snoc
#print axioms EdgeCost.telescope
#print axioms EdgeCost.symmetric_steps
#print axioms EdgeCost.boundary_gap
#print axioms Records.comparable_unique
#print axioms Records.chain_selects
#print axioms Middle.index_unique
#print axioms Middle.fixed_iff_middle
#print axioms Middle.consensus_iff
#print axioms Present.unique_leg
#print axioms Present.unbranched_iff
#print axioms Present.deterministic_future
#print axioms Present.reversible_past
#print axioms Present.splice
#print axioms Present.history_count
#print axioms Present.two_sided
#print axioms Present.hidden_cannot_splice
#print axioms Robust.separate
#print axioms Robust.stable
#print axioms Robust.cheap_reversal_caps_gap
#print axioms Example.example_unique
#print axioms Example.example_abstain
