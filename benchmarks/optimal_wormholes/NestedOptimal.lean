import NestedModel

namespace Wormhole.Nested

def score (d : Problem) (s : State) := charge d s (fit d s)

def passes (d : Problem) (paid : Nat) (s : State) : Bool :=
  s.room == 0 && (tape s).length == d.data.length &&
  decide (paid + deploy d s ≤ d.budget) &&
  accepts d s (fit d s) && decide (stored d s (fit d s) ≤ d.capacity)

def choices (d : Problem) :=
  (allStates d.nest d.data.length).filter (passes d (planning d))

theorem choices_iff {d : Problem} {s : State} :
    s ∈ choices d ↔ Legal d s (fit d s) := by
  simp only [choices,List.mem_filter,allStates_iff,passes,Bool.and_eq_true,
    beq_iff_eq,decide_eq_true_eq,accepts_iff,Legal,and_assoc]

def Optimal (d : Problem) (s : State) (f : Curves) :=
  Legal d s f ∧ ∀ t g, Legal d t g → charge d s f ≤ charge d t g

/-- All winning count pairs are returned. Multiplicity is immaterial. -/
inductive Result where
  | unsearched
  | infeasible
  | won (witness : State) (ties : List (Nat × Nat))

def tiesFor (d : Problem) (xs : List State) (s : State) :=
  (xs.filter (fun t => score d t == score d s)).map counts

def choose (d : Problem) (xs : List State) : Result :=
  match pick (score d) xs with
  | none => .infeasible
  | some s => .won s (tiesFor d xs s)

/-- Pay for reading, then meter the search in whole layers. Compute planning
cost from the very states visited. Never invoke the unmetered reference tree. -/
def solve (d : Problem) : Result :=
  let n := d.data.length
  let unit := 1 + d.probeExtra
  if n ≤ d.budget then
    match scan d.nest unit (2*n) [start n] (d.budget-n) with
    | none => .unsearched
    | some visited =>
      let paid := n + visited.length*unit
      choose d (visited.filter (passes d paid))
  else .unsearched

theorem solve_eq (d : Problem) :
    solve d = if planning d ≤ d.budget then choose d (choices d) else .unsearched := by
  by_cases enough : planning d ≤ d.budget
  · rw [if_pos enough]
    unfold planning allStates at enough
    have hd : d.data.length ≤ d.budget := by omega
    simp only [solve,scan_eq,if_pos hd]
    rw [if_pos (by omega)]
    rfl
  · rw [if_neg enough]
    unfold planning allStates at enough
    simp only [solve,scan_eq]
    split
    · rw [if_neg (by omega)]
    · rfl

theorem unsearched_iff (d : Problem) :
    solve d = .unsearched ↔ d.budget < planning d := by
  rw [solve_eq]
  split
  · unfold choose
    split <;> simp <;> omega
  · simp; omega

theorem infeasible_iff (d : Problem) :
    solve d = .infeasible ↔ planning d ≤ d.budget ∧ ¬∃ s f, Legal d s f := by
  rw [solve_eq]
  split
  next enough =>
    unfold choose
    split
    next no =>
      refine ⟨fun _ => ⟨enough,?_⟩, fun _ => rfl⟩
      rintro ⟨s,f,ok⟩
      have hm := choices_iff.mpr (reduce ok).1
      rw [pick_none.mp no] at hm
      contradiction
    next s yes =>
      have good := choices_iff.mp (pick_best yes).1
      exact ⟨by intro h; contradiction, fun h => False.elim (h.2 ⟨s,_,good⟩)⟩
  next short => simp [short]

theorem best {d : Problem} {s : State}
    (h : pick (score d) (choices d) = some s) :
    Optimal d s (fit d s) := by
  obtain ⟨mem,opt⟩ := pick_best h
  refine ⟨choices_iff.mp mem,?_⟩
  intro t f ok
  obtain ⟨legal,le⟩ := reduce ok
  exact Nat.le_trans (opt t (choices_iff.mpr legal)) le

theorem solution {d : Problem} {s : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) :
    Optimal d s (fit d s) ∧ ts = tiesFor d (choices d) s := by
  rw [solve_eq] at h
  split at h
  · unfold choose at h
    split at h
    · contradiction
    next t ht =>
      obtain ⟨eq,teq⟩ := Result.won.inj h
      subst t
      exact ⟨best ht,teq.symm⟩
  · contradiction

/-- Exact identification region. The right hand side quantifies over
arbitrary natural-valued leaves and all legal construction histories. -/
theorem counts_iff {d : Problem} {s : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) (b k : Nat) :
    (b,k) ∈ ts ↔ ∃ t g, Optimal d t g ∧ counts t = (b,k) := by
  obtain ⟨hs,ht⟩ := solution h
  rw [ht,tiesFor,List.mem_map]
  constructor
  · rintro ⟨t,hm,eq⟩
    obtain ⟨mem,val⟩ := List.mem_filter.mp hm
    have tie : score d t = score d s := beq_iff_eq.mp val
    refine ⟨t,fit d t,⟨choices_iff.mp mem,?_⟩,eq⟩
    intro u g ok
    exact Nat.le_trans (Nat.le_of_eq tie) (hs.2 u g ok)
  · rintro ⟨t,g,opt,eq⟩
    obtain ⟨legal,le⟩ := reduce opt.1
    have lower := hs.2 t _ legal
    have upper := opt.2 s _ hs.1
    have tie : score d t = score d s :=
      Nat.le_antisymm (Nat.le_trans le upper) lower
    exact ⟨t,List.mem_filter.mpr ⟨choices_iff.mpr legal,beq_iff_eq.mpr tie⟩,eq⟩

/-- Higher per-definition rent cannot select more retained bodies, even
when every other decision and every numerical parameter is allowed to change.
The hard capacity, budget, and error tolerance must remain fixed. -/
theorem rent_monotone {d : Problem} {a b : State} {f g : Curves} {extra : Nat}
    (pos : 0 < extra) (lo : Optimal d a f)
    (hi : Optimal {d with rent := d.rent + extra} b g) :
    b.saved.length ≤ a.saved.length := by
  have first := lo.2 b g hi.1
  have second := hi.2 a f lo.1
  change size d b g + (d.rent + extra)*b.saved.length ≤
         size d a f + (d.rent + extra)*a.saved.length at second
  unfold charge at first
  rw [Nat.add_mul,Nat.add_mul] at second
  by_cases more : a.saved.length < b.saved.length
  · have strict := Nat.mul_lt_mul_of_pos_left more pos
    omega
  · omega

end Wormhole.Nested
