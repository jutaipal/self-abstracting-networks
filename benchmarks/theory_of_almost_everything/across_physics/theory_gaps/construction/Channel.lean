import Information

namespace Channel

/- For each value of the old transcript take an integer contingency
   table with two rows. a,b are their masses, u,v the cell masses for
   one candidate new symbol. All posterior comparisons use products. -/
def NoUpdate (a b u v : Nat) := u * (a+b) = a * (u+v)
def EqualLaw (a b u v : Nat) := u*b = a*v

theorem posterior (a b u v : Nat) : NoUpdate a b u v ↔ EqualLaw a b u v := by
  unfold NoUpdate EqualLaw
  rw [Nat.mul_add,Nat.mul_add,Nat.mul_comm u a]
  omega

/-- No information conditional on any transcript iff the conditional
    output laws agree in each stratum. Empty strata impose no test. -/
theorem conditional {T Z : Type} (a b : T → Nat) (u v : T → Z → Nat) :
    (∀ t z, NoUpdate (a t) (b t) (u t z) (v t z)) ↔
    ∀ t z, EqualLaw (a t) (b t) (u t z) (v t z) :=
  ⟨fun h t z => (posterior _ _ _ _).mp (h t z),
   fun h t z => (posterior _ _ _ _).mpr (h t z)⟩

theorem exclusive (a b u : Nat) (hb : 0 < b) (hu : 0 < u) :
    ¬ NoUpdate a b u 0 := by
  rw [posterior]
  unfold EqualLaw
  rw [Nat.mul_zero]
  exact Nat.ne_of_gt (Nat.mul_pos hu hb)

theorem information_without_certainty :
    ¬ NoUpdate 3 3 2 1 ∧ 0 < (2 : Nat) ∧ 0 < (1 : Nat) := by
  unfold NoUpdate
  decide

/-- Sender choice X, fixed background U, delivered record M, output Y.
    Any process whose only route across the cut is M has this form.
    No bound is asserted for a cut with uncounted parallel routes. -/
def Effect {X U Y : Type} (f : X → U → Y) :=
  ∃ u x x', f x u ≠ f x' u

theorem must_cross {X U M Y : Type} (send : X → U → M) (use : U → M → Y)
    (h : Effect (fun x u => use u (send x u))) : Effect send := by
  obtain ⟨u,x,z,ne⟩ := h
  exact ⟨u,x,z,fun eq => ne (congrArg (use u) eq)⟩

theorem faithful {X U M Y : Type} (send : X → U → M) (use : U → M → Y)
    (inj : ∀ u a b, use u a = use u b → a = b) (h : Effect send) :
    Effect (fun x u => use u (send x u)) := by
  obtain ⟨u,x,z,ne⟩ := h
  exact ⟨u,x,z,fun eq => ne (inj u _ _ eq)⟩

/-- Passive A=U in both models. Replacing A while holding U fixed
    separates copying A from consulting the shared past. -/
def direct (x _ : Bool) := x
def common (_ u : Bool) := u

theorem passive_tie : (∀ u, direct u u = common u u) ∧ Effect direct ∧ ¬ Effect common := by
  refine ⟨fun _ => rfl,⟨true,true,false,by decide⟩,?_⟩
  rintro ⟨u,x,z,h⟩
  exact h rfl

theorem crossed (u : Bool) : direct (!u) u ≠ common (!u) u := by
  cases u <;> decide

/-- Equal marginals can hide a dependence requiring a shared reference. -/
theorem masked (x u : Bool) :
    (x ^^ u) = ((!x) ^^ (!u)) ∧ ((x ^^ u) ^^ u) = x := by
  cases x <;> cases u <;> decide

/-- The same result for arbitrary finite output records. At fixed
    receiver context, n pairwise separated targets require n messages.
    State that already differs by target must be charged too. -/
theorem cut_bound {Q : Type} {n s t : Nat} (e : Int) (want : Fin n → Q → Int)
    (held : Fin n → Fin (2^s)) (sent : Fin n → Fin (2^t))
    (use : Fin (2^s) → Fin (2^t) → Q → Int)
    (apart : ∀ i j, i ≠ j → ∃ q, want i q + 2*e < want j q ∨ want j q + 2*e < want i q)
    (fit : ∀ i q, want i q - e ≤ use (held i) (sent i) q ∧
        use (held i) (sent i) q ≤ want i q + e) :
    n ≤ 2^(s+t) := by
  apply CarrierInfo.inject_bound (fun i => CarrierInfo.pack (held i) (sent i))
  intro i j same
  obtain ⟨a,b⟩ := CarrierInfo.unique_pack _ _ _ _ same
  apply Classical.byContradiction
  intro ne
  obtain ⟨q,h⟩ := apart i j ne
  have u := fit i q
  have v := fit j q
  rw [a,b] at u
  omega

#print axioms posterior
#print axioms conditional
#print axioms exclusive
#print axioms information_without_certainty
#print axioms must_cross
#print axioms faithful
#print axioms passive_tie
#print axioms crossed
#print axioms masked
#print axioms cut_bound
end Channel
