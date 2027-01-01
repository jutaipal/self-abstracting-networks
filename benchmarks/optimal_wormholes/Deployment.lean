import Synthesis

namespace Wormhole.Synthesis

/-- Rendering a literal gives its actual value. A use builds the same
prediction whether the body was inlined or kept by reference. -/
def predict (r : Row) (b : Bool) (f : Body) (j : Nat) :=
  if b then base r + f j else atCol r j

theorem selected_of_use {rs : List Row} {m : Mask} {i : Nat} {r : Row}
    (hr : rs[i]? = some r) (hb : m[i]? = some true) :
    r ∈ selected rs m := by
  induction rs generalizing m i with
  | nil => simp at hr
  | cons a rs ih =>
    cases m with
    | nil => simp at hb
    | cons b m =>
      cases i with
      | zero =>
        simp at hr hb
        simp [selected,hr,hb]
      | succ i =>
        have hmem := ih (m:=m) (i:=i) (by simpa using hr) (by simpa using hb)
        cases b <;> simp [selected,hmem]

theorem pointwise {d : Job} {z : Schedule} {f : Body}
    (h : allowed d z f) {i j : Nat} {r : Row} {b : Bool}
    (hr : d.data[i]? = some r) (hb : z.use[i]? = some b) (hj : j < d.width) :
    atCol r j ≤ predict r b f j + d.e ∧ predict r b f j ≤ atCol r j + d.e := by
  cases b with
  | false => simp [predict]
  | true => exact h.2.2.1 r (selected_of_use hr hb) j hj

/-- A fitted body actually uses the requested anchor, including at positive error. -/
theorem first_zero (d : Job) (z : Schedule) : body d z 0 = 0 := by
  apply Nat.eq_zero_of_le_zero
  unfold body
  apply derive_le_iff.mpr
  intro r _
  simp [base]

/-- Discrete time is the sequence of tasks, starting at zero. -/
def times (m : Mask) : List Nat :=
  (List.range m.length).filter fun i => m[i]? == some true

theorem time_iff {m : Mask} {i : Nat} : i ∈ times m ↔ m[i]? = some true := by
  simp only [times, List.mem_filter, List.mem_range, beq_iff_eq]
  exact ⟨fun h => h.2, fun h => ⟨(List.getElem?_eq_some_iff.mp h).choose,h⟩⟩

def first : List Nat → Nat
  | [] => 0
  | [x] => x
  | x::y::xs => min x (first (y::xs))

def stop : List Nat → Nat
  | [] => 0
  | x::xs => max (x+1) (stop xs)

theorem stop_iff {xs : List Nat} {b : Nat} :
    stop xs ≤ b ↔ ∀ i ∈ xs, i < b := by
  induction xs with
  | nil => simp [stop]
  | cons x xs ih => rw [stop,Nat.max_le,ih,List.forall_mem_cons]; rfl

theorem first_iff {xs : List Nat} {a : Nat} (h : xs ≠ []) :
    a ≤ first xs ↔ ∀ i ∈ xs, a ≤ i := by
  induction xs with
  | nil => contradiction
  | cons x xs ih =>
    cases xs with
    | nil => simp [first]
    | cons y ys => rw [first,Nat.le_min,ih (by simp)]
                    <;> simp only [List.forall_mem_cons]

def covers (m : Mask) (a b : Nat) :=
  ∀ i, m[i]? = some true → a ≤ i ∧ i < b

/-- Materialise immediately before the first use. Release temporary scratch
after the last. This is the shortest uninterrupted residency for a fixed mask. -/
theorem just_in_time (m : Mask) :
    covers m (first (times m)) (stop (times m)) ∧
    ∀ a b, covers m a b → stop (times m) - first (times m) ≤ b-a := by
  by_cases empty : times m = []
  · refine ⟨?_, fun _ _ _ => by simp [empty,first,stop]⟩
    intro i hi
    have hm := time_iff.mpr hi
    simp [empty] at hm
  · constructor
    · intro i hi
      exact ⟨(first_iff empty).mp (Nat.le_refl _) i (time_iff.mpr hi),
        stop_iff.mp (Nat.le_refl _) i (time_iff.mpr hi)⟩
    · intro a b hc
      have hl : a ≤ first (times m) :=
        (first_iff empty).mpr (fun i hi => (hc i (time_iff.mp hi)).1)
      have hu : stop (times m) ≤ b :=
        stop_iff.mpr (fun i hi => (hc i (time_iff.mp hi)).2)
      omega

/-- A direct path can bypass the entire search. No assertion that a partial
search is impossible is inferred from the price of exhaustive planning. -/
def directWork (d : Job) := d.readCost + d.data.length*d.rawCost
def directBits (d : Job) := 1 + d.data.length + d.data.length*(8*d.width)

inductive Answer where
  | chosen (z : Schedule)
  | direct
  | unknown
  | impossible
  deriving Repr, DecidableEq, BEq

/-- Reserve literal execution if a full search could prevent that fallback.
In that case stop early, making no optimality claim for a skipped search.
If even literal is unaffordable, a cheaper learned deployment may still win. -/
def reserve (d : Job) :=
  planning d + d.data.length*d.rawCost

def run (d : Job) : Answer :=
  if directWork d ≤ d.budget ∧ d.budget < reserve d then .direct
  else if d.budget < planning d then .unknown
  else match choose d with
    | none => .impossible
    | some z => .chosen z

def literal (d : Job) : Schedule := ⟨List.replicate d.data.length false,false⟩

theorem nothing_selected (rs : List Row) :
    selected rs (List.replicate rs.length false) = [] := by
  induction rs with
  | nil => rfl
  | cons a rs ih => simp [List.replicate_succ,selected,ih]

theorem literal_allowed {d : Job} (h : reserve d ≤ d.budget) :
    allowed d (literal d) (fun _ => 0) := by
  simp [allowed,literal,rows,nothing_selected,Fits,deployment,uses,List.count_replicate,
    reserve] at h ⊢
  exact h

theorem literal_code (d : Job) :
    code d (literal d) (fun _ => 0) = directBits d := by
  simp [code, literal, uses, List.count_replicate, directBits]

theorem run_chosen {d : Job} {z : Schedule} (h : run d = .chosen z) :
    allowed d z (body d z) ∧
    (∀ t f, allowed d t f → code d z (body d z) ≤ code d t f) ∧
    (directWork d ≤ d.budget → code d z (body d z) ≤ directBits d) := by
  unfold run at h
  split at h
  · contradiction
  next hreserve =>
    split at h
    · contradiction
    split at h
    · contradiction
    next t ht =>
      have eq : t = z := Answer.chosen.inj h
      subst t
      obtain ⟨ok,opt⟩ := joint_optimal ht
      refine ⟨ok, opt, ?_⟩
      intro directOK
      rw [← literal_code]
      exact opt _ _ (literal_allowed (by omega))

theorem direct_safe {d : Job} (h : run d = .direct) :
    directWork d ≤ d.budget := by
  unfold run at h
  split at h
  next h1 => exact h1.1
  split at h
  · contradiction
  split at h <;> contradiction

/-- The two negative outcomes must be distinguished. This certificate is
relative to the declared choice of direct vs full-table planner. -/
theorem impossible_safe {d : Job} (h : run d = .impossible) :
    d.budget < directWork d ∧ ¬∃ z f, allowed d z f := by
  unfold run at h
  split at h
  · contradiction
  next guard =>
    split at h
    · contradiction
    split at h
    next hn =>
      have nope := (none_iff d).mp hn
      have small : d.budget < reserve d := by
        apply Nat.lt_of_not_ge
        intro hge
        exact nope ⟨_,_,literal_allowed hge⟩
      exact ⟨by omega,nope⟩
    · contradiction

/-- If neither use mode is cheaper in work per row than a literal,
a reservation failure rules out *all* charged alternatives. -/
theorem deployment_lower (d : Job) (z : Schedule) (f : Body)
    (hlen : z.use.length = d.data.length)
    (h1 : d.rawCost ≤ d.emitInline) (h2 : d.rawCost ≤ d.emitCall) :
    d.data.length * d.rawCost ≤ deployment d z f := by
  have card : uses z ≤ d.data.length := hlen ▸ List.count_le_length true z.use
  have splitCost : (d.data.length-uses z)*d.rawCost + uses z*d.rawCost =
      d.data.length*d.rawCost := by rw [← Nat.add_mul, Nat.sub_add_cancel card]
  have hI := Nat.mul_le_mul_left (uses z) h1
  have hC := Nat.mul_le_mul_left (uses z) h2
  simp only [deployment]
  split
  next h => simp [h]
  · split <;> omega

theorem short_budget {d : Job} (low : d.budget < reserve d)
    (h1 : d.rawCost ≤ d.emitInline) (h2 : d.rawCost ≤ d.emitCall) :
    ¬∃ z f, allowed d z f := by
  rintro ⟨z,f,ok⟩
  have h := deployment_lower d z f ok.1 h1 h2
  have paid := ok.2.2.2
  unfold reserve at low
  omega

/-- For this broad work model even the no-search branches are exact. -/
theorem direct_only {d : Job} (h : run d = .direct)
    (h1 : d.rawCost ≤ d.emitInline) (h2 : d.rawCost ≤ d.emitCall) :
    directWork d ≤ d.budget ∧ ¬∃ z f, allowed d z f := by
  refine ⟨direct_safe h, short_budget ?_ h1 h2⟩
  unfold run at h
  split at h
  next hg => exact hg.2
  split at h
  · contradiction
  split at h <;> contradiction

theorem unknown_budget {d : Job} (h : run d = .unknown) :
    d.budget < planning d ∧ d.budget < directWork d := by
  unfold run at h
  split at h
  · contradiction
  next guard =>
    split at h
    next low =>
      have below : d.budget < reserve d := by unfold reserve; omega
      exact ⟨low, by omega⟩
    split at h <;> contradiction

end Wormhole.Synthesis

