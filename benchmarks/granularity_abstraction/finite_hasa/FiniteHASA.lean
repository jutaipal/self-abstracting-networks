import Std

/-!
# Finite abstractions for difference predictors
Standalone Lean 4.37.1, no Mathlib. Integer scores represent a common tick.
All rational finite edge tables admit such a scale. The pricing identities
and the director comparison at the end use exact rational arithmetic.
The companion note states all assumptions and gives the real-valued arguments.
-/

namespace FiniteHASA
variable {V : Type}

/-- An edge of weight w asks for at least w units of potential increase.
    Parallel edges and self-loops are allowed. -/
abbrev Edges (V : Type) := V → V → Int → Prop

inductive Walk (E : Edges V) : V → V → Int → Prop where
  | nil (x : V) : Walk E x x 0
  | step {a b c : V} {p w : Int} :
      Walk E a b p → E b c w → Walk E a c (p+w)

variable {E : Edges V}
def Safe (E : Edges V) := ∀ a w, Walk E a a w → w ≤ 0
def Reversible (E : Edges V) := ∀ a b w, E a b w → ∃ z, E b a z
def Supports (E : Edges V) (u : V → Int) :=
  ∀ a b w, E a b w → u a + w ≤ u b

theorem append_walk {a b c : V} {p q : Int}
    (h : Walk E a b p) (g : Walk E b c q) : Walk E a c (p+q) := by
  induction g with
  | nil => simpa using h
  | @step j k r w _ edge ih =>
    rw [← Int.add_assoc]
    exact Walk.step ih edge

theorem return_walk (rev : Reversible E) {a b : V} {p : Int}
    (h : Walk E a b p) : ∃ q, Walk E b a q := by
  induction h with
  | nil => exact ⟨0, .nil _⟩
  | @step j k r w _ edge ih =>
    obtain ⟨z,hz⟩ := rev j k w edge
    obtain ⟨q,hq⟩ := ih
    exact ⟨_, append_walk (Walk.step (.nil k) hz) hq⟩

theorem telescope {a b : V} {p : Int} {u : V → Int}
    (ok : Supports E u) (h : Walk E a b p) : u a + p ≤ u b := by
  induction h with
  | nil => omega
  | @step j k r w _ edge ih =>
    have := ok j k w edge
    omega

/-- A single return path bounds every walk from the same start.
    Finiteness of the list then bounds all incoming scores together. -/
theorem incoming_bound (rev : Reversible E) (good : Safe E)
    (v : V) (xs : List V) :
    ∃ B : Int, ∀ a ∈ xs, ∀ p, Walk E a v p → p ≤ B := by
  induction xs with
  | nil => exact ⟨0, by simp⟩
  | cons u us ih =>
    obtain ⟨b,hb⟩ := ih
    by_cases h : ∃ q, Walk E v u q
    · obtain ⟨q,hq⟩ := h
      refine ⟨max b (-q), ?_⟩
      intro a ha p hp
      rcases List.mem_cons.mp ha with eq | mem
      · subst a
        have := good u _ (append_walk hp hq)
        omega
      · have := hb a mem p hp
        omega
    · refine ⟨b, ?_⟩
      intro a ha p hp
      rcases List.mem_cons.mp ha with eq | mem
      · subst a
        exact (h (return_walk rev hp)).elim
      · exact hb a mem p hp

private theorem greatest (P : Int → Prop) (B : Int) (ub : ∀ v, P v → v ≤ B)
    (n : Nat) (x : Int) (hx : P x) (dist : B-x ≤ (n : Int)) :
    ∃ y, P y ∧ ∀ z, P z → z ≤ y := by
  induction n generalizing x with
  | zero =>
    refine ⟨x,hx,?_⟩
    intro z hz
    have := ub z hz
    omega
  | succ n ih =>
    by_cases h : ∃ z, P z ∧ x < z
    · obtain ⟨z,hz,lt⟩ := h
      exact ih z hz (by omega)
    · refine ⟨x,hx,?_⟩
      intro z hz
      exact Int.le_of_not_gt (fun gt => h ⟨z,hz,gt⟩)

theorem peak (rev : Reversible E) (good : Safe E)
    (xs : List V) (all : ∀ a, a ∈ xs) (v : V) :
    ∃ y : Int, (∃ a, Walk E a v y) ∧ ∀ z, (∃ a, Walk E a v z) → z ≤ y := by
  obtain ⟨b,hb⟩ := incoming_bound rev good v xs
  apply greatest (fun y => ∃ a, Walk E a v y) b _ b.toNat 0 ⟨v,.nil v⟩
  · omega
  · rintro z ⟨a,ha⟩
    exact hb a (all a) z ha

/-- No assumed solver. The maximum incoming walk scores form a decoder. -/
theorem potential_iff_no_positive_cycle (xs : List V) (all : ∀ a, a ∈ xs)
    (rev : Reversible E) : (∃ u, Supports E u) ↔ Safe E := by
  constructor
  · rintro ⟨u,h⟩ a w p
    have := telescope h p
    omega
  · intro good
    have mx := peak rev good xs all
    let u := fun x => Classical.choose (mx x)
    have opt (x : V) : (∃ a, Walk E a x (u x)) ∧
        ∀ z, (∃ a, Walk E a x z) → z ≤ u x :=
      Classical.choose_spec (mx x)
    refine ⟨u,?_⟩
    intro a b w e
    obtain ⟨i,p⟩ := (opt a).1
    exact (opt b).2 _ ⟨i, Walk.step p e⟩

/-- A demand i -> j of size d represents one possible true difference.
    Insert both directions for each audited pair in each possible world. -/
def Compressed {S : Type} (D : Edges S) (z : S → V) (eps : Int) : Edges V :=
  fun a b w => ∃ i j d, D i j d ∧ a = z i ∧ b = z j ∧ w = d - eps

def Signed {S : Type} (D : Edges S) := ∀ i j d, D i j d → D j i (-d)

def Accurate {S : Type} (D : Edges S) (z : S → V) (u : V → Int) (eps : Int) :=
  ∀ i j d, D i j d →
    d - eps ≤ u (z j) - u (z i) ∧ u (z j) - u (z i) ≤ d + eps

/-- Exact robust compression threshold for a fixed code on any finite label set. -/
theorem compression_iff {S : Type} {k : Nat} (D : Edges S) (sym : Signed D)
    (z : S → Fin k) (eps : Int) :
    (∃ u, Accurate D z u eps) ↔ Safe (Compressed D z eps) := by
  have rev : Reversible (Compressed D z eps) := by
    rintro a b w ⟨i,j,d,h,rfl,rfl,rfl⟩
    exact ⟨_, j,i,-d,sym i j d h,rfl,rfl,rfl⟩
  rw [← potential_iff_no_positive_cycle (List.finRange k) List.mem_finRange rev]
  constructor
  · rintro ⟨u,fit⟩
    refine ⟨u,?_⟩
    rintro a b w ⟨i,j,d,h,rfl,rfl,rfl⟩
    have := fit i j d h
    omega
  · rintro ⟨u,fit⟩
    refine ⟨u,?_⟩
    intro i j d h
    have pos := fit _ _ (d-eps) ⟨i,j,d,h,rfl,rfl,rfl⟩
    have neg := fit _ _ (-d-eps) ⟨j,i,-d,sym i j d h,rfl,rfl,rfl⟩
    omega

/-- If no evidence path leads back from b to a, the difference b-a
    has no finite upper bound. This needs no graph symmetry. -/
theorem unbounded_without_return {a b : V} {u : V → Int} (ok : Supports E u)
    (none : ¬ ∃ q, Walk E b a q) (bound : Int) :
    ∃ v, Supports E v ∧ bound < v b - v a := by
  classical
  let m := max 0 (bound - u b + u a + 1)
  let r := fun x => ∃ q, Walk E b x q
  let v := fun x => u x + if r x then m else 0
  have mn : 0 ≤ m := Int.le_max_left _ _
  refine ⟨v,?_,?_⟩
  · intro i j w e
    have le := ok i j w e
    by_cases ri : r i
    · obtain ⟨p,hp⟩ := ri
      have rj : r j := ⟨_, .step hp e⟩
      have ri' : r i := ⟨p,hp⟩
      simp only [v,ite_eq_left ri',ite_eq_left rj]
      omega
    · simp only [v,ite_eq_right ri]
      split <;> omega
  · have rb : r b := ⟨0, .nil _⟩
    have ra : ¬ r a := none
    have mb : bound - u b + u a + 1 ≤ m := Int.le_max_right _ _
    simp only [v,ite_eq_left rb,ite_eq_right ra]
    omega

/-- Sharp upper bound on an unobserved transition. The known constraints
    use lower bounds. A directed walk from b back to a bounds u b - u a.
    We use connected evidence here, or restrict to one connected component. -/
theorem sharp_endpoint (xs : List V) (all : ∀ a, a ∈ xs) (rev : Reversible E)
    (good : Safe E) (b : V) (connected : ∀ i, ∃ p, Walk E b i p) (a : V) :
    ∃ u w, Supports E u ∧ Walk E b a w ∧ u b - u a = -w ∧
      ∀ v, Supports E v → v b - v a ≤ -w := by
  have mx (i : V) : ∃ y, Walk E b i y ∧ ∀ z, Walk E b i z → z ≤ y := by
    obtain ⟨m,hm⟩ := incoming_bound rev good i xs
    obtain ⟨q,hq⟩ := connected i
    exact greatest (Walk E b i) m (hm b (all b)) (m-q).toNat q hq (by omega)
  let u := fun i => Classical.choose (mx i)
  have opt (i : V) : Walk E b i (u i) ∧ ∀ z, Walk E b i z → z ≤ u i :=
    Classical.choose_spec (mx i)
  have ok : Supports E u := by
    intro i j w e
    exact (opt j).2 _ (Walk.step (opt i).1 e)
  have bot := (opt b).2 _ (Walk.nil b)
  have top := good b _ (opt b).1
  refine ⟨u,u a,ok,(opt a).1,by omega,?_⟩
  intro v hv
  have := telescope hv (opt a).1
  omega

/-- For complete, noiseless predictions, keep one scalar per code label.
    This is the diameter criterion for a given encoder z. -/
theorem diameter_iff {S : Type} (xs : List S) (all : ∀ i, i ∈ xs)
    (f : S → Int) (z : S → V) (e : Int) :
    (∃ u : V → Int, ∀ i j,
     f j - f i - e ≤ u (z j) - u (z i) ∧
     u (z j) - u (z i) ≤ f j - f i + e) ↔
    (∀ i j, z i = z j → f j - f i ≤ e) := by
  classical
  constructor
  · rintro ⟨u,h⟩ i j eq
    have le := (h i j).1
    rw [eq] at le
    omega
  · intro small
    have bound (ys : List S) : ∃ B, ∀ y ∈ ys, f y ≤ B := by
      induction ys with
      | nil => exact ⟨0,by simp⟩
      | cons i is ih =>
        obtain ⟨b,hb⟩ := ih
        refine ⟨max (f i) b,?_⟩
        intro j hj
        rcases List.mem_cons.mp hj with eq | mem
        · subst j
          omega
        · have := hb _ mem
          omega
    obtain ⟨b,hb⟩ := bound xs
    have chooseLevel (v : V) : ∃ t : Int, ∀ i, z i = v → f i ≤ t ∧ t ≤ f i + e := by
      by_cases used : ∃ i, z i = v
      · obtain ⟨j,hj⟩ := used
        let P := fun t => ∃ i, z i = v ∧ f i = t
        have upper : ∀ t, P t → t ≤ b := by
          rintro _ ⟨i,_,rfl⟩
          exact hb i (all i)
        obtain ⟨t,⟨k,hk,fk⟩,ht⟩ :=
          greatest P b upper (b - f j).toNat (f j) ⟨j,hj,rfl⟩ (by omega)
        refine ⟨t,?_⟩
        intro i hi
        have diff := small i k (hi.trans hk.symm)
        exact ⟨ht _ ⟨i,hi,rfl⟩,by omega⟩
      · exact ⟨0, fun i hi => (used ⟨i,hi⟩).elim⟩
    refine ⟨fun v => Classical.choose (chooseLevel v),?_⟩
    intro i j
    have hi := Classical.choose_spec (chooseLevel (z i)) i rfl
    have hj := Classical.choose_spec (chooseLevel (z j)) j rfl
    dsimp only
    omega

/-- Continuous overlap, rational inputs. The marginal charge on rule a
    includes interaction with rule b when both affect the same case. -/
theorem overlap_identity (r a b s t : Rat) :
    (r+s*a+t*b)*(r+s*a+t*b) - r*r =
    (2*r*a*s+a*a*s*s) + (2*r*b*t+b*b*t*t) + 2*s*t*a*b := by
  grind

/-- Exact finite step around the current residual, including the curvature term. -/
theorem feedback_step (r a h : Rat) :
    (r+h*a)*(r+h*a)-r*r = h*(2*r*a)+h*h*(a*a) := by
  grind

/-- Two increments on the same observation can each improve and jointly harm. -/
theorem independent_prices_fail :
    let r : Rat := -1
    let a : Rat := 3/2
    (r+a)*(r+a) < r*r ∧ r*r < (r+a+a)*(r+a+a) := by
  grind

/-- A finite menu of target values, corrected scores, and an approximate
    maximizer. The simultaneous deviation event is an explicit hypothesis. -/
theorem director_regret {A : Type} (v score : A → Rat) (best : A)
    (err slack : Rat)
    (lo : ∀ a, v a - score a ≤ err)
    (hi : ∀ a, score a - v a ≤ err)
    (opt : ∀ a, score a ≤ score best + slack) :
    ∀ a, v a - v best ≤ 2 * err + slack := by
  intro a
  have h1 := lo a
  have h2 := hi best
  have h3 := opt a
  grind

/-- A source-only guarantee is impossible for two indistinguishable worlds.
    p is the probability of choosing action 1. The best action flips. -/
theorem zero_shot_lower (p : Rat) :
    (1:Rat)/2 ≤ 1-p ∨ (1:Rat)/2 ≤ p := by
  grind

/-- Lower-confidence selection with nonuniform paired residual widths.
    No small error bound for an unselected policy is needed to protect
    the selected policy's value relative to a given comparator. -/
theorem lower_bound_selection {A : Type} (v score radius : A → Rat)
    (chosen : A) (slack : Rat)
    (lo : ∀ a, v a - score a ≤ radius a)
    (hi : ∀ a, score a - v a ≤ radius a)
    (opt : ∀ a, score a - radius a ≤ score chosen - radius chosen + slack) :
    ∀ a, v a - v chosen ≤ 2 * radius a + slack := by
  intro a
  have h1 := lo a
  have h2 := hi chosen
  have h3 := opt a
  grind

end FiniteHASA
