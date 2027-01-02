import Information
namespace Transfer

/- q is the integer forecast after translating its origin. Actual y may
   exceed the centre domain. A receiver sees only the transmitted symbol. -/
def Covers (size radius tolerance count : Nat) : Prop :=
  ∃ enc : Fin size → Fin count, ∃ read : Fin count → Int,
    ∀ q : Fin size, ∀ y : Int, (q.val : Int) - radius ≤ y →
      y ≤ (q.val : Int) + radius →
      y - tolerance ≤ read (enc q) ∧ read (enc q) ≤ y + tolerance

theorem noResolution {s r e n : Nat} (positive : 0 < s) (tooLarge : e < r) :
    ¬ Covers s r e n := by
  rintro ⟨enc,read,ok⟩
  let q : Fin s := ⟨0,positive⟩
  have a := ok q ((q.val : Int) - r) (by omega) (by omega)
  have b := ok q ((q.val : Int) + r) (by omega) (by omega)
  omega

theorem midpoint {s r e n w : Nat}
    (pos : 0 < w) (span : s ≤ w*n) (margin : r + w/2 ≤ e) :
    Covers s r e n := by
  let enc : Fin s → Fin n := fun q => ⟨q.val / w, Nat.div_lt_of_lt_mul
    (Nat.lt_of_lt_of_le q.isLt span)⟩
  refine ⟨enc, fun j => ((w*j.val + w/2 : Nat) : Int), ?_⟩
  intro q y a b
  change y - e ≤ ((w*(q.val/w) + w/2 : Nat) : Int) ∧
         ((w*(q.val/w) + w/2 : Nat) : Int) ≤ y + e
  have split := Nat.div_add_mod q.val w
  have small := Nat.mod_lt q.val pos
  omega

-- Every lower-resolution symbol comes from its child without new data.
theorem merge (q width factor : Nat) :
    (q / width) / factor = q / (width * factor) :=
  Nat.div_div_eq_div_mul _ _ _

-- The packing argument allows arbitrary deterministic quantizers.
theorem packing {s r e n gap : Nat} (away : 2*e < gap + 2*r)
    (room : n*gap < s) : ¬ Covers s r e n := by
  rintro ⟨enc,read,ok⟩
  let key : Fin (n+1) → Fin s := fun i =>
    ⟨i.val*gap, Nat.lt_of_le_of_lt (Nat.mul_le_mul_right gap
      (Nat.le_of_lt_succ i.isLt)) room⟩
  have sep : ∀ i j : Fin (n+1), i.val < j.val → enc (key i) ≠ enc (key j) := by
    intro i j lt eq
    have a := ok (key i) (((key i).val : Int) - r) (by omega) (by omega)
    have b := ok (key j) (((key j).val : Int) + r) (by omega) (by omega)
    have h := Nat.mul_le_mul_right gap (show i.val + 1 ≤ j.val from lt)
    rw [Nat.add_mul, Nat.one_mul] at h
    rw [eq] at a
    have diff : (key i).val + gap ≤ (key j).val := h
    omega
  have bad : n+1 ≤ n := by
    apply CarrierInfo.inject_bound (enc ∘ key)
    intro i j eq
    have a := sep i j
    have b := sep j i
    change enc (key i) = enc (key j) at eq
    exact Fin.ext (by
      have h1 : ¬ i.val < j.val := fun h => a h eq
      have h2 : ¬ j.val < i.val := fun h => b h eq.symm
      omega)
  omega

-- One certificate for the smallest number of bits, including b = 0.
theorem minimum {s r e b w gap : Nat} (pos : 0 < w) (span : s ≤ w * 2^b)
    (margin : r + w/2 ≤ e) (away : 2*e < gap + 2*r)
    (room : ∀ a : Nat, a < b → 2^a * gap < s) :
    Covers s r e (2^b) ∧ ∀ a : Nat, Covers s r e (2^a) → b ≤ a := by
  refine ⟨midpoint pos span margin, ?_⟩
  intro a ha
  exact Nat.le_of_not_gt (fun h => packing away (room a h) ha)

-- Same observed pairs (q,y) = (0,0), (3,3). The two admissible
-- continuations allow respectively radius zero and one at each centre.
def Consistent (xs : List (Nat × Int)) (r : Nat) :=
  ∀ p ∈ xs, (p.1 : Int) - r ≤ p.2 ∧ p.2 ≤ (p.1 : Int) + r

def CostOpt (s r e model repeats cost : Nat) :=
  ∃ b : Nat, Covers s r e (2^b) ∧ cost = model + repeats*b ∧
    ∀ a : Nat, Covers s r e (2^a) → cost ≤ model + repeats*a

theorem indistinguishable (model repeats : Nat) (used : 0 < repeats) :
    ∃ xs : List (Nat × Int), xs ≠ [] ∧ Consistent xs 0 ∧ Consistent xs 1 ∧
      CostOpt 4 0 1 model repeats (model + repeats*1) ∧
      CostOpt 4 1 1 model repeats (model + repeats*2) ∧
      model + repeats*1 < model + repeats*2 := by
  have a := minimum (s:=4) (r:=0) (e:=1) (b:=1) (w:=2) (gap:=3)
    (by decide) (by decide) (by decide) (by decide) (by
      intro i h
      have : i = 0 := by omega
      subst i
      decide)
  have b := minimum (s:=4) (r:=1) (e:=1) (b:=2) (w:=1) (gap:=1)
    (by decide) (by decide) (by decide) (by decide) (by
      intro i h
      have : i = 0 ∨ i = 1 := by omega
      rcases this with h | h <;> subst i <;> decide)
  refine ⟨[(0,0),(3,3)],by decide,?_,?_,⟨1,a.1,rfl,?_⟩,⟨2,b.1,rfl,?_⟩,by omega⟩
  · simp [Consistent]
  · simp [Consistent]
  · exact fun i ok => Nat.add_le_add_left (Nat.mul_le_mul_left repeats (a.2 i ok)) model
  · exact fun i ok => Nat.add_le_add_left (Nat.mul_le_mul_left repeats (b.2 i ok)) model

-- Training alone supplies exactly the same input to an estimator in each world.
theorem noUniversalPrice (est : List (Nat × Int) → Nat)
    (model repeats : Nat) (used : 0 < repeats) :
    ∃ xs : List (Nat × Int), xs ≠ [] ∧ ∃ radius : Nat, Consistent xs radius ∧
      ¬ CostOpt 4 radius 1 model repeats (est xs) := by
  obtain ⟨xs,hx,h0,h1,a,b,lt⟩ := indistinguishable model repeats used
  refine ⟨xs,hx,?_⟩
  by_cases h : CostOpt 4 0 1 model repeats (est xs)
  · refine ⟨1,h1,?_⟩
    rintro ⟨j,hj,eqj,_⟩
    obtain ⟨i,hi,eqi,_⟩ := a
    obtain ⟨_,_,_,low⟩ := b
    obtain ⟨_,_,_,high⟩ := h
    have up := high i hi
    have down := low j hj
    omega
  · exact ⟨0,h0,h⟩

-- Explicit program cost once, plus one chosen level per transmission.
def total (model uses fine medium coarse : Nat) :=
  model + uses * (fine + medium + coarse)

theorem pricedMinimum {M : Type} (model : M → Nat) (uses : Nat)
    (valid : M → Nat → Nat → Nat → Prop)
    (f m c : M → Nat) (pick : M)
    (lower : ∀ k i j l, valid k i j l → f k ≤ i ∧ m k ≤ j ∧ c k ≤ l)
    (feasible : valid pick (f pick) (m pick) (c pick))
    (rank : ∀ k i j l, valid k i j l →
      total (model pick) uses (f pick) (m pick) (c pick) ≤
      total (model k) uses (f k) (m k) (c k)) :
    valid pick (f pick) (m pick) (c pick) ∧
    ∀ k i j l, valid k i j l →
      total (model pick) uses (f pick) (m pick) (c pick) ≤ total (model k) uses i j l := by
  refine ⟨feasible, ?_⟩
  intro k i j l ok
  obtain ⟨a,b,d⟩ := lower k i j l ok
  exact Nat.le_trans (rank k i j l ok)
    (Nat.add_le_add_left (Nat.mul_le_mul_left uses (by omega)) (model k))

#print axioms noResolution
#print axioms midpoint
#print axioms merge
#print axioms packing
#print axioms minimum
#print axioms indistinguishable
#print axioms noUniversalPrice
#print axioms pricedMinimum
end Transfer
