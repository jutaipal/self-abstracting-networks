import Std

/- A fixed deterministic law, noisy records, and a clock origin.
   The observations are consecutive. Elapsed ticks precede the first sample.
   This is an executable finite specification, independent of the Python index. -/
namespace FiniteReplay

variable {S Y : Type}

def run (f : S → S) (s : S) : Nat → S
  | 0 => s
  | t+1 => run f (f s) t

theorem run_add (f : S → S) (s : S) (t k : Nat) :
    run f s (t+k) = run f (run f s t) k := by
  induction t generalizing s with
  | zero => simp [run]
  | succ t ih => rw [Nat.succ_add, run, run, ih]

theorem run_last (f : S → S) (s : S) (t : Nat) :
    run f s (t+1) = f (run f s t) := by
  rw [run_add]
  rfl

def trace (f : S → S) (p : S → Y) (s : S) : Nat → List Y
  | 0 => []
  | n+1 => p s :: trace f p (f s) n

-- Natural-valued additive loss. The implementation can prune an over-budget
-- suffix because no earlier term can make it less expensive.
def residual (loss : Y → Y → Nat) : List Y → List Y → Nat
  | a::as, b::bs => loss a b + residual loss as bs
  | _, _ => 0  -- used only on equal-length lists below

def backward (f : S → S) (p : S → Y) (loss : Y → Y → Nat) :
    List Y → S → Nat
  | [] => fun _ => 0
  | a::ys => fun s => loss a (p s) + backward f p loss ys (f s)

theorem suffix_pruning (e a b : Nat) (h : e < b) : e < a+b :=
  Nat.lt_of_lt_of_le h (Nat.le_add_left b a)

-- Pull the whole cost function back over unobserved ticks.
def pull (f : S → S) (score : S → Nat) : Nat → S → Nat
  | 0 => score
  | t+1 => fun s => pull f score t (f s)

theorem pull_run (f : S → S) (score : S → Nat) (s : S) (t : Nat) :
    pull f score t s = score (run f s t) := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih => exact ih (f s)

theorem backwards_correct (f : S → S) (p : S → Y) (loss : Y → Y → Nat)
    (ys : List Y) (s : S) :
    backward f p loss ys s = residual loss ys (trace f p s ys.length) := by
  induction ys generalizing s with
  | nil => rfl
  | cons a ys ih =>
    simp only [backward, List.length_cons, trace, residual, ih]

abbrev History (S : Type) := S × Nat

def replay (f : S → S) (p : S → Y) (loss : Y → Y → Nat)
    (ys : List Y) (q : History S) :=
  residual loss ys (trace f p (run f q.1 q.2) ys.length)

def solve (f : S → S) (p : S → Y) (loss : Y → Y → Nat)
    (rows : List (History S)) (e : Nat) (ys : List Y) :=
  rows.filter fun q => decide (pull f (backward f p loss ys) q.2 q.1 ≤ e)

theorem solve_iff (f : S → S) (p : S → Y) (loss : Y → Y → Nat)
    (rows : List (History S)) (e : Nat) (ys : List Y) (q : History S) :
    q ∈ solve f p loss rows e ys ↔ q ∈ rows ∧ replay f p loss ys q ≤ e := by
  simp only [solve, List.mem_filter, decide_eq_true_eq, pull_run, backwards_correct, replay]

def shortest (cost : History S → Nat) (xs : List (History S)) :=
  xs.filter fun x => xs.all fun y => decide (cost x ≤ cost y)

theorem shortest_iff (cost : History S → Nat) (xs : List (History S)) (q : History S) :
    q ∈ shortest cost xs ↔ q ∈ xs ∧ ∀ r ∈ xs, cost q ≤ cost r := by
  simp only [shortest, List.mem_filter, List.all_eq_true, decide_eq_true_eq]

-- If one wants a single reading, the first match suffices exactly when
-- no allowed elapsed times have overlapping observation supports.
def firstTime (xs : List (History S)) : Option Nat :=
  xs.head?.map Prod.snd

theorem clock_iff (feasible : List Y → List (History S)) :
    (∀ ys q, q ∈ feasible ys → firstTime (feasible ys) = some q.2) ↔
    (∀ ys a b, a ∈ feasible ys → b ∈ feasible ys → a.2 = b.2) := by
  constructor
  · intro h ys a b ha hb
    exact Option.some.inj ((h ys a ha).symm.trans (h ys b hb))
  · intro h ys q hq
    cases he : feasible ys with
    | nil => rw [he] at hq; cases hq
    | cons a xs =>
      have ha : a ∈ feasible ys := by rw [he]; exact List.mem_cons_self ..
      change some a.2 = some q.2
      exact congrArg some (h ys a q ha hq)

-- No length of later observation distinguishes these two histories.
theorem origin_shift (f : S → S) (p : S → Y) (s : S) (k t n : Nat) :
    trace f p (run f s (k+t)) n = trace f p (run f (run f s k) t) n := by
  rw [run_add]

theorem free_origin_impossible (f : S → S) (p : S → Y) (s : S) (n : Nat) :
    ¬ ∃ clock : List Y → Nat, ∀ x t, clock (trace f p (run f x t) n) = t := by
  rintro ⟨clock,h⟩
  have bad : 1 = 0 := (h s 1).symm.trans (h (f s) 0)
  cases bad

-- With one fixed reference and finite horizon, an exact unit counter
-- must increase at each reachable transition. Conversely that law is sufficient.
theorem unit_clock_iff (f : S → S) (p : S → Y) (s : S) (horizon : Nat)
    (h : Y → Nat) :
    (∀ t, t ≤ horizon → h (p (run f s t)) = t) ↔
    (h (p s) = 0 ∧ ∀ t, t < horizon →
      h (p (f (run f s t))) = h (p (run f s t)) + 1) := by
  constructor
  · intro ok
    refine ⟨ok 0 (Nat.zero_le _), ?_⟩
    intro t ht
    rw [← run_last f s t, ok (t+1) ht, ok t (Nat.le_of_lt ht)]
  · rintro ⟨init,step⟩ t ht
    induction t with
    | zero => exact init
    | succ t ih =>
      rw [run_last, step t ht, ih (Nat.le_of_lt ht)]

theorem recurrence_obstruction (f : S → S) (p : S → Y) (s : S) (i j : Nat)
    (different : i ≠ j) (same : run f s i = run f s j) (n : Nat) :
    ¬ ∃ clock : List Y → Nat, ∀ t, clock (trace f p (run f s t) n) = t := by
  rintro ⟨clock,ok⟩
  apply different
  exact (ok i).symm.trans ((congrArg (fun x => clock (trace f p x n)) same).trans (ok j))

theorem stride (f : S → S) (s : S) (k n : Nat) :
    run (fun x => run f x k) s n = run f s (k*n) := by
  induction n with
  | zero => rw [Nat.mul_zero]; rfl
  | succ n ih => rw [run_last, ih, Nat.mul_succ, run_add]

-- Reading a two-frame movie in reverse is possible exactly at a fixed point
-- or a two-cycle when both states are fully observed and both starts allowed.
theorem reverse_pair_iff (f : S → S) (s : S) :
    (∃ x, trace f id x 2 = (trace f id s 2).reverse) ↔ f (f s) = s := by
  change (∃ x, [x, f x] = [f s, s]) ↔ _
  constructor
  · rintro ⟨x,h⟩
    obtain ⟨rfl,tail⟩ := List.cons.inj h
    exact (List.cons.inj tail).1
  · intro h
    exact ⟨f s, by rw [h]⟩

theorem trace_snoc (f : S → S) (p : S → Y) (s : S) (n : Nat) :
    trace f p s (n+1) = trace f p s n ++ [p (run f s n)] := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    exact congrArg (List.cons (p s)) (ih (f s))

-- Reversal of dynamics can also reverse hidden state, e.g. a velocity.
theorem mirror_trace (f R : S → S) (p : S → Y)
    (dyn : ∀ x, f (R (f x)) = R x) (hidden : ∀ x, p (R x) = p x)
    (s : S) (n : Nat) :
    trace f p (R (run f s n)) (n+1) = (trace f p s (n+1)).reverse := by
  induction n with
  | zero => simp [trace, run, hidden]
  | succ n ih =>
    rw [trace_snoc f p s (n+1), List.reverse_append, trace, run_last, dyn, hidden, ih]
    rfl

-- Applies to a whole trace predicate, including reversal-invariant error budgets.
theorem mirror_admissible (f R : S → S) (p : S → Y)
    (dyn : ∀ x, f (R (f x)) = R x) (hidden : ∀ x, p (R x) = p x)
    (allowed : S → Prop) (n : Nat)
    (closed : ∀ s, allowed s → allowed (R (run f s n)))
    (ok : List Y → List Y → Prop)
    (symmetric : ∀ a b, ok a b → ok a.reverse b.reverse) (ys : List Y)
    (fit : ∃ s, allowed s ∧ ok ys (trace f p s (n+1))) :
    ∃ z, allowed z ∧ ok ys.reverse (trace f p z (n+1)) := by
  obtain ⟨s,hs,hit⟩ := fit
  exact ⟨R (run f s n), closed s hs, by
    rw [mirror_trace f R p dyn hidden]
    exact symmetric _ _ hit⟩

end FiniteReplay

/- A transition graph without timestamps. Origins are the allowed boundary.
   Lists may contain duplicates. Only reachable vertices and edges matter.
   The executable Python implementation uses a topological pass; here a
   layer enumeration gives an independent constructive specification. -/
namespace IntrinsicClock

variable {V : Type} [DecidableEq V]
variable (origins : List V) (edges : V → List V)

def layer : Nat → List V
  | 0 => origins
  | n+1 => (layer n).flatMap edges

def latest : Nat → V → Nat
  | 0, _ => 0
  | b+1, x => if x ∈ layer origins edges (b+1) then b+1 else latest b x

def Bounded (b : Nat) := ∀ n x, x ∈ layer origins edges n → n ≤ b

def Rises (h : V → Nat) :=
  ∀ n x, x ∈ layer origins edges n → ∀ y ∈ edges x, h x < h y

def Ticks (h : V → Nat) :=
  (∀ x ∈ origins, h x = 0) ∧
  ∀ n x, x ∈ layer origins edges n → ∀ y ∈ edges x, h y = h x + 1

def Consistent :=
  ∀ i j x, x ∈ layer origins edges i → x ∈ layer origins edges j → i = j

omit [DecidableEq V] in
theorem next_layer (n : Nat) (x y : V) (hx : x ∈ layer origins edges n)
    (hy : y ∈ edges x) : y ∈ layer origins edges (n+1) :=
  List.mem_flatMap.mpr ⟨x,hx,hy⟩

theorem latest_bound (b : Nat) (x : V) : latest origins edges b x ≤ b := by
  induction b with
  | zero => exact Nat.le_refl _
  | succ b ih =>
    rw [latest]
    split
    · exact Nat.le_refl _
    · exact Nat.le_succ_of_le ih

theorem latest_max (b n : Nat) (x : V) (le : n ≤ b)
    (hit : x ∈ layer origins edges n) : n ≤ latest origins edges b x := by
  induction b with
  | zero => exact le
  | succ b ih =>
    rw [latest]
    split
    · exact le
    · rename_i miss
      apply ih
      exact Nat.le_of_lt_succ (Nat.lt_of_le_of_ne le (fun eq => miss (by subst n; exact hit)))

theorem latest_hit (b n : Nat) (x : V) (le : n ≤ b)
    (hit : x ∈ layer origins edges n) :
    x ∈ layer origins edges (latest origins edges b x) := by
  induction b with
  | zero =>
    have e := Nat.eq_zero_of_le_zero le
    subst n
    exact hit
  | succ b ih =>
    rw [latest]
    split
    · assumption
    · rename_i miss
      apply ih
      exact Nat.le_of_lt_succ (Nat.lt_of_le_of_ne le (fun eq => miss (by subst n; exact hit)))

omit [DecidableEq V] in
theorem rising_bounds_length (h : V → Nat) (up : Rises origins edges h)
    (n : Nat) (x : V) (hit : x ∈ layer origins edges n) : n ≤ h x := by
  induction n generalizing x with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    obtain ⟨u,hu,hx⟩ := List.mem_flatMap.mp hit
    exact Nat.lt_of_le_of_lt (ih u hu) (up n u hu x hx)

-- An ordinal observable exists exactly when all rooted path lengths are bounded.
theorem order_iff (b : Nat) :
    Bounded origins edges b ↔
      ∃ h : V → Nat, (∀ x, h x ≤ b) ∧ Rises origins edges h := by
  constructor
  · intro bounded
    refine ⟨latest origins edges b, latest_bound origins edges b, ?_⟩
    intro n x hx y hy
    have last := latest_hit origins edges b n x (bounded n x hx) hx
    have hit := next_layer origins edges _ x y last hy
    exact latest_max origins edges b _ y (bounded _ y hit) hit
  · rintro ⟨h,limit,up⟩ n x hx
    exact Nat.le_trans (rising_bounds_length origins edges h up n x hx) (limit x)

omit [DecidableEq V] in
theorem clock_reads_length (h : V → Nat) (unit : Ticks origins edges h)
    (n : Nat) (x : V) (hit : x ∈ layer origins edges n) : h x = n := by
  induction n generalizing x with
  | zero => exact unit.1 x hit
  | succ n ih =>
    obtain ⟨u,hu,hx⟩ := List.mem_flatMap.mp hit
    rw [unit.2 n u hu x hx, ih u hu]

-- No timing labels are inputs. Unequal path lengths to the same observation
-- obstruct an exact unit counter even if a strictly rising rank is possible.
theorem ticks_iff (b : Nat) (bounded : Bounded origins edges b) :
    (∃ h, Ticks origins edges h) ↔ Consistent origins edges := by
  constructor
  · rintro ⟨h,unit⟩ i j x hi hj
    exact (clock_reads_length origins edges h unit i x hi).symm.trans
      (clock_reads_length origins edges h unit j x hj)
  · intro consistent
    have reads : ∀ n x, x ∈ layer origins edges n → latest origins edges b x = n := by
      intro n x hx
      exact consistent _ _ x (latest_hit origins edges b n x (bounded _ _ hx) hx) hx
    refine ⟨latest origins edges b, fun x hx => reads 0 x hx, ?_⟩
    intro n x hx y hy
    rw [reads n x hx]
    exact reads _ y (next_layer origins edges n x y hx hy)

end IntrinsicClock

namespace FiniteReplay

variable {S Y : Type}

theorem shifted_sensor (f : S → S) (p : S → Y) (s : S) (t n : Nat) :
    trace f (fun x => p (f x)) (run f s t) n =
    trace f p (run f s (t+1)) n := by
  have h : ∀ x, trace f (fun z => p (f z)) x n = trace f p (f x) n := by
    induction n with
    | zero => intro x; rfl
    | succ n ih =>
      intro x
      exact congrArg (List.cons (p (f x))) (ih (f x))
  rw [h, run_last]

theorem trace_length (f : S → S) (p : S → Y) (s : S) (n : Nat) :
    (trace f p s n).length = n := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => exact congrArg Nat.succ (ih (f s))

variable [DecidableEq Y]

def diff (a b : Y) : Nat := if a = b then 0 else 1

abbrev ham (a b : List Y) := residual diff a b

theorem ham_triangle (a b c : List Y) (ab : a.length = b.length)
    (ac : a.length = c.length) : ham a b ≤ ham c a + ham c b := by
  induction a generalizing b c with
  | nil => exact Nat.zero_le _
  | cons u a ih =>
    cases b with
    | nil => cases ab
    | cons v b =>
      cases c with
      | nil => cases ac
      | cons w c =>
        have step : diff u v ≤ diff w u + diff w v := by
          by_cases h : w = u
          · subst w; simp [diff]
          · have one : diff u v ≤ 1 := by unfold diff; split <;> decide
            rw [show diff w u = 1 from if_neg h]
            exact Nat.le_trans one (Nat.le_add_right _ _)
        simp only [ham, residual]
        rw [Nat.add_add_add_comm]
        exact Nat.add_le_add step (ih b c (Nat.succ.inj ab) (Nat.succ.inj ac))

-- Construct a word in the intersection by allocating unequal positions to
-- either side's budget. No metric-space midpoint hypothesis is needed.
theorem common_word (a b : List Y) (ab : a.length = b.length) (e g : Nat)
    (fit : ham a b ≤ e+g) :
    ∃ c, c.length = a.length ∧ ham c a ≤ e ∧ ham c b ≤ g := by
  induction a generalizing b e g with
  | nil =>
    cases b with
    | nil => exact ⟨[],rfl,Nat.zero_le _,Nat.zero_le _⟩
    | cons => cases ab
  | cons u a ih =>
    cases b with
    | nil => cases ab
    | cons v b =>
      have len := Nat.succ.inj ab
      by_cases same : u = v
      · subst v
        simp [ham, residual, diff] at fit
        obtain ⟨c,hc,ha,hb⟩ := ih b len e g fit
        exact ⟨u::c,congrArg Nat.succ hc,by simpa [ham,residual,diff] using ha,
               by simpa [ham,residual,diff] using hb⟩
      · have other : v ≠ u := fun h => same h.symm
        simp only [ham, residual, diff, if_neg same, Nat.one_add] at fit
        cases e with
        | succ e =>
          rw [Nat.succ_add] at fit
          obtain ⟨c,hc,ha,hb⟩ := ih b len e g (Nat.le_of_succ_le_succ fit)
          exact ⟨v::c,congrArg Nat.succ hc,by simpa [ham,residual,diff,other,Nat.one_add] using ha,
                 by simpa [ham,residual,diff] using hb⟩
        | zero =>
          rw [Nat.zero_add] at fit
          cases g with
          | zero => cases fit
          | succ g =>
            obtain ⟨c,hc,ha,hb⟩ := ih b len 0 g (by rw [Nat.zero_add]; exact Nat.le_of_succ_le_succ fit)
            exact ⟨u::c,congrArg Nat.succ hc,by simpa [ham,residual,diff] using ha,
                   by simpa [ham,residual,diff,same,Nat.one_add] using hb⟩

-- Identify elapsed time, not necessarily the seed. Equal-time pairs are exempt.
theorem robust_time_iff (f : S → S) (p : S → Y)
    (rows : List (History S)) (e n : Nat) :
    (∀ ys : List Y, ys.length = n →
       ∀ a b, a ∈ solve f p diff rows e ys → b ∈ solve f p diff rows e ys → a.2 = b.2) ↔
    (∀ a ∈ rows, ∀ b ∈ rows, a.2 ≠ b.2 →
       e+e < ham (trace f p (run f a.1 a.2) n) (trace f p (run f b.1 b.2) n)) := by
  constructor
  · intro identify a ha b hb apart
    apply Nat.lt_of_not_le
    intro close
    obtain ⟨ys,len,u,v⟩ := common_word _ _ (by simp only [trace_length]) e e close
    rw [trace_length] at len
    apply apart
    apply identify ys len
    · apply (solve_iff ..).mpr
      exact ⟨ha,by unfold replay; rw [len]; exact u⟩
    · apply (solve_iff ..).mpr
      exact ⟨hb,by unfold replay; rw [len]; exact v⟩
  · intro sep ys len a b ha hb
    obtain ⟨ia,u⟩ := (solve_iff ..).mp ha
    obtain ⟨ib,v⟩ := (solve_iff ..).mp hb
    unfold replay at u v
    rw [len] at u v
    by_cases h : a.2 = b.2
    · exact h
    · apply False.elim
      apply Nat.not_le_of_lt (sep a ia b ib h)
      exact Nat.le_trans (ham_triangle _ _ ys (by simp only [trace_length])
        (by simp only [trace_length,len])) (Nat.add_le_add u v)

end FiniteReplay

#print axioms FiniteReplay.run_add
#print axioms FiniteReplay.run_last
#print axioms FiniteReplay.suffix_pruning
#print axioms FiniteReplay.pull_run
#print axioms FiniteReplay.backwards_correct
#print axioms FiniteReplay.solve_iff
#print axioms FiniteReplay.shortest_iff
#print axioms FiniteReplay.clock_iff
#print axioms FiniteReplay.origin_shift
#print axioms FiniteReplay.free_origin_impossible
#print axioms FiniteReplay.unit_clock_iff
#print axioms FiniteReplay.recurrence_obstruction
#print axioms FiniteReplay.stride
#print axioms FiniteReplay.reverse_pair_iff
#print axioms FiniteReplay.trace_snoc
#print axioms FiniteReplay.mirror_trace
#print axioms FiniteReplay.mirror_admissible
#print axioms IntrinsicClock.next_layer
#print axioms IntrinsicClock.latest_bound
#print axioms IntrinsicClock.latest_max
#print axioms IntrinsicClock.latest_hit
#print axioms IntrinsicClock.rising_bounds_length
#print axioms IntrinsicClock.order_iff
#print axioms IntrinsicClock.clock_reads_length
#print axioms IntrinsicClock.ticks_iff
#print axioms FiniteReplay.shifted_sensor
#print axioms FiniteReplay.trace_length
#print axioms FiniteReplay.ham_triangle
#print axioms FiniteReplay.common_word
#print axioms FiniteReplay.robust_time_iff
