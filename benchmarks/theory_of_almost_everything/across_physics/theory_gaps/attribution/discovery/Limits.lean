import Std

namespace Limits
variable {W A B : Type}

/-- Necessary and sufficient condition for any decoder, up to the chosen
notion of boundary. The set of worlds includes all allowed replay errors,
unmodelled stages and relabellings. No finite catalogue is required. -/
def fits (f : W → A → Int) (e : Int) (x : W) (r : A → Int) :=
  ∀ a, f x a - e ≤ r a ∧ r a ≤ f x a + e

theorem robust_iff (f : W → A → Int) (b : W → B) (e : Int) (he : 0 ≤ e) :
    (∃ d : (A → Int) → Option B, ∀ x r, fits f e x r → d r = some (b x)) ↔
    ∀ x y, b x ≠ b y → ∃ a, f x a + 2*e < f y a ∨ f y a + 2*e < f x a := by
  constructor
  · rintro ⟨d,hd⟩ x y different
    apply Classical.byContradiction
    intro none
    let r := fun a => max (f x a - e) (f y a - e)
    have both (a : A) : (f x a - e ≤ r a ∧ r a ≤ f x a + e) ∧
        (f y a - e ≤ r a ∧ r a ≤ f y a + e) := by
      have h : ¬ (f x a + 2*e < f y a ∨ f y a + 2*e < f x a) :=
        fun p => none ⟨a,p⟩
      unfold r
      omega
    exact different (Option.some.inj ((hd x r (fun a => (both a).1)).symm.trans
      (hd y r (fun a => (both a).2))))
  · intro h
    classical
    let d : (A → Int) → Option B := fun r =>
      if p : ∃ w, fits f e w r then some (b (Classical.choose p)) else none
    refine ⟨d, fun x r hx => ?_⟩
    have p : ∃ w, fits f e w r := ⟨x,hx⟩
    simp only [d, dif_pos p]
    apply congrArg some
    apply Classical.byContradiction
    intro ne
    obtain ⟨a,hgap⟩ := h _ x ne
    have l := Classical.choose_spec p a
    have u := hx a
    omega

/-- One observed record may determine the boundary even when no uniform
guarantee exists. Existence matters to exclude vacuous agreement. -/
theorem this_record (ok : W → Prop) (b : W → B) (real : ∃ x, ok x) :
    (∃ label, ∀ x, ok x → b x = label) ↔
    ∀ x y, ok x → ok y → b x = b y := by
  constructor
  · rintro ⟨label,h⟩ x y hx hy
    exact (h x hx).trans (h y hy).symm
  · intro h
    obtain ⟨x,hx⟩ := real
    exact ⟨b x,fun y hy => h y x hy hx⟩

/-- Certifying a zero from a bounded interval requires a separation premise.
All quantities can be lifted to integer ticks on a common rational grid. -/
theorem resolve (lo hi value gap : Int) (hlo : lo ≤ value) (hhi : value ≤ hi)
    (floor : value = 0 ∨ gap ≤ value) (positive : 0 < gap) :
    (hi < gap → value = 0) ∧ (0 < lo → value ≠ 0) ∧
    (lo ≤ 0 → gap ≤ hi →
      (lo ≤ 0 ∧ 0 ≤ hi) ∧ (lo ≤ gap ∧ gap ≤ hi)) := by
  omega

/-- A hidden split can be inserted without changing any response. This
holds for every action sequence, including arbitrary retry counts. -/
def missWeight (rates : List Nat) (weight : Nat) :=
  weight * rates.foldl (fun x y => x*y) 1

theorem invisible_split (rates : List Nat) (a b : Nat) :
    missWeight rates (a+b) = missWeight rates a + missWeight rates b := by
  unfold missWeight
  rw [Nat.add_mul]

#print axioms robust_iff
#print axioms this_record
#print axioms resolve
#print axioms invisible_split
end Limits
