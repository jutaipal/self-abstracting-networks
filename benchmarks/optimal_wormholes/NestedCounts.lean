import NestedOptimal

namespace Wormhole.Nested

/-- A legal representation with the execution budget restriction removed. -/
def Represents (d : Problem) (s : State) (f : Curves) : Prop :=
  Reach d.nest d.data.length s ∧ s.room = 0 ∧ (tape s).length = d.data.length ∧
  Faithful d s f ∧ stored d s f ≤ d.capacity

def pairWork (d : Problem) (p : Nat × Nat) :=
  d.data.length + (1+d.buildExtra)*p.1 + (1+d.keepExtra)*p.2

def sufficient (d : Problem) :=
  planning d + pairWork d (2*d.data.length,2*d.data.length)

theorem all_fit {d : Problem} (h : sufficient d ≤ d.budget) (s : State) (f : Curves) :
    Legal d s f ↔ Represents d s f := by
  constructor
  · rintro ⟨hr,he,hl,_,hf,hc⟩
    exact ⟨hr,he,hl,hf,hc⟩
  · rintro ⟨hr,he,hl,hf,hc⟩
    obtain ⟨less,total⟩ := count_bound hr
    have b : s.pool.length ≤ 2*d.data.length := by omega
    have k := Nat.le_trans less b
    have cover : deploy d s ≤ pairWork d (2*d.data.length,2*d.data.length) :=
      Nat.add_le_add (Nat.add_le_add_left (Nat.mul_le_mul_left _ b) _)
        (Nat.mul_le_mul_left _ k)
    exact ⟨hr,he,hl,Nat.le_trans (Nat.add_le_add_left cover _) h,hf,hc⟩

/-- Once this sufficient budget fits, even a zero-cost search across the
same representations could not improve the returned objective. -/
theorem unrestricted {d : Problem} {s : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) (budget : sufficient d ≤ d.budget) :
    ∀ t g, Represents d t g → score d s ≤ charge d t g :=
  fun t g ht => (solution h).1.2 t g ((all_fit budget t g).mpr ht)

theorem flat_included {n : Nat} {s : State} (h : Reach false n s) :
    Reach true n s := by
  induction h with
  | root => exact .root
  | step _ edge ih =>
    apply Reach.step ih
    unfold next at *
    split at edge
    next hz => simp [hz] at edge
    next hz =>
      rw [if_neg hz]
      simp only [Bool.false_eq_true,↓reduceIte,List.append_nil] at edge
      exact List.mem_append.mpr (.inl edge)

/-- The same comparison holds against any competing flat search in the
sufficient regime, despite different amounts of planning work. -/
theorem vs_flat {d : Problem} {s : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) (nested : d.nest = true)
    (budget : sufficient d ≤ d.budget) (t : State) (g : Curves)
    (legal : Legal {d with nest := false} t g) :
    score d s ≤ charge d t g := by
  obtain ⟨hr,zero,len,_,hf,hc⟩ := legal
  apply unrestricted h budget
  refine ⟨?_,zero,len,hf,hc⟩
  rw [nested]
  exact flat_included hr

/-- Choose an actual witness from the cheapest models, breaking ties by
deployment work. This does not change the primary set of optimal counts. -/
def economical (d : Problem) (xs : List State) (s : State) :=
  pick (deploy d) (xs.filter (fun t => score d t == score d s))

theorem economical_optimal {d : Problem} {s t : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) (picked : economical d (choices d) s = some t) :
    Optimal d t (fit d t) ∧ ∀ u g, Optimal d u g → deploy d t ≤ deploy d u := by
  have hs := (solution h).1
  obtain ⟨membership,minim⟩ := pick_best picked
  obtain ⟨mem,eq⟩ := List.mem_filter.mp membership
  have tie : score d t = score d s := beq_iff_eq.mp eq
  refine ⟨⟨choices_iff.mp mem,?_⟩,?_⟩
  · intro u g ok
    exact Nat.le_trans (Nat.le_of_eq tie) (hs.2 u g ok)
  · intro u g opt
    obtain ⟨ok,le⟩ := reduce opt.1
    have costEq : score d u = score d s :=
      Nat.le_antisymm (Nat.le_trans le (opt.2 _ _ hs.1)) (hs.2 _ _ ok)
    exact minim u (List.mem_filter.mpr ⟨choices_iff.mpr ok,beq_iff_eq.mpr costEq⟩)

/-- Cheaper still, choose a deployment-minimal count directly from the reported
pairs without running a second search. -/
theorem count_pick {d : Problem} {s : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) {p : Nat × Nat} (hp : pick (pairWork d) ts = some p) :
    (∃ t g, Optimal d t g ∧ counts t = p) ∧
    ∀ u g, Optimal d u g → pairWork d p ≤ deploy d u := by
  obtain ⟨hm,hle⟩ := pick_best hp
  refine ⟨(counts_iff h p.1 p.2).mp hm,?_⟩
  intro u g opt
  exact hle (counts u) ((counts_iff h _ _).mpr ⟨u,g,opt,rfl⟩)

theorem pick_exists {d : Problem} {s : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) : ∃ p, pick (pairWork d) ts = some p := by
  cases hp : pick (pairWork d) ts with
  | some p => exact ⟨p,rfl⟩
  | none =>
    have member : counts s ∈ ts := (counts_iff h _ _).mpr ⟨s,_,(solution h).1,rfl⟩
    rw [pick_none.mp hp] at member
    contradiction

/-- The change in optimal cost is bracketed by the two optimal retained
counts times the price increment. Valid even at a switch or a tie. -/
theorem rent_bounds {d : Problem} {a b : State} {f g : Curves} {extra : Nat}
    (lo : Optimal d a f) (hi : Optimal {d with rent := d.rent + extra} b g) :
    let newPrice := charge {d with rent := d.rent + extra} b g
    charge d a f + extra*b.saved.length ≤ newPrice ∧
    newPrice ≤ charge d a f + extra*a.saved.length := by
  have lower := lo.2 b g hi.1
  have upper := hi.2 a f lo.1
  have bump : ∀ t z, charge {d with rent := d.rent + extra} t z =
      charge d t z + extra*t.saved.length := by
    intro t z
    change size d t z + (d.rent+extra)*t.saved.length = _
    rw [Nat.add_mul,← Nat.add_assoc]
    rfl
  constructor
  · rw [bump]
    exact Nat.add_le_add_right lower _
  · exact Nat.le_trans upper (Nat.le_of_eq (bump a f))

end Wormhole.Nested
