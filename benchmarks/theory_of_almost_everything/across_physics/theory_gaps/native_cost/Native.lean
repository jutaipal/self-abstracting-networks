import Attribution

/- Cost on the same measured scale in every world. The unknown intercept can
   differ across worlds. It is shared across a batch within each world. -/
namespace NativeCost
open Attribution

variable {W E L : Type}

def Fits (f : W → E → Int) (xs : List E) (r : Int) (w : W) (y : E → Int) :=
  ∃ b : Int, ∀ p ∈ xs, f w p + b - r ≤ y p ∧ y p ≤ f w p + b + r

private theorem peak (g : E → Int) (x : E) (xs : List E) :
    ∃ p ∈ x::xs, ∀ q ∈ x::xs, g q ≤ g p := by
  induction xs generalizing x with
  | nil => exact ⟨x, by simp, by simp⟩
  | cons a xs ih =>
    obtain ⟨p, hp, best⟩ := ih a
    by_cases h : g x ≤ g p
    · refine ⟨p, List.mem_cons.mpr (.inr hp), ?_⟩
      intro q hq
      rcases List.mem_cons.mp hq with eq | mem
      · exact eq.symm ▸ h
      · exact best q mem
    · refine ⟨x, by simp, ?_⟩
      intro q hq
      rcases List.mem_cons.mp hq with eq | mem
      · rw [eq]
        exact Int.le_refl _
      · have := best q mem
        omega

/-- Oscillation of the between-world difference, equivalently a difference of
    within-world contrasts. The two settings may depend on the rival pair. -/
def Separates (f : W → E → Int) (xs : List E) (r : Int) (label : W → L) :=
  ∀ u v, label u ≠ label v → ∃ p ∈ xs, ∃ q ∈ xs,
    4*r < (f u p - f v p) - (f u q - f v q)

/-- Necessity constructs intercepts and a single transcript matching both
    worlds, including when the oscillation is exactly four radii. -/
theorem oscillation (f : W → E → Int) (xs : List E) (r : Int) (hr : 0 ≤ r)
    (label : W → L) : CanTell (Fits f xs r) label ↔ Separates f xs r label := by
  rw [criterion]
  constructor
  · intro h u v ne
    apply Classical.byContradiction
    intro no
    cases xs with
    | nil =>
      exact ne (h u v (fun _ => 0) ⟨0, by simp⟩ ⟨0, by simp⟩)
    | cons x xs =>
      obtain ⟨p, hp, best⟩ := peak (fun a => f u a - f v a) x xs
      let b := f u p - f v p - 2*r
      let y := fun q => max (f u q - r) (f v q + b - r)
      have both (q) (hq : q ∈ x::xs) :
          (f u q + 0 - r ≤ y q ∧ y q ≤ f u q + 0 + r) ∧
          (f v q + b - r ≤ y q ∧ y q ≤ f v q + b + r) := by
        have top : f u q - f v q ≤ f u p - f v p := best q hq
        have bound : ¬ 4*r < (f u p - f v p) - (f u q - f v q) :=
          fun t => no ⟨p, hp, q, hq, t⟩
        dsimp only [y, b]
        omega
      exact ne (h u v y ⟨0, fun q hq => (both q hq).1⟩ ⟨b, fun q hq => (both q hq).2⟩)
  · rintro h u v y ⟨a,hu⟩ ⟨b,hv⟩
    apply Classical.byContradiction
    intro ne
    obtain ⟨p,hp,q,hq,far⟩ := h u v ne
    have up := hu p hp
    have uq := hu q hq
    have vp := hv p hp
    have vq := hv q hq
    omega

theorem one_impossible (f : W → E → Int) (p : E) (r : Int) (hr : 0 ≤ r)
    (label : W → L) (u v : W) (d : label u ≠ label v) :
    ¬ CanTell (Fits f [p] r) label := by
  intro h
  obtain ⟨a,ha,b,hb,far⟩ := (oscillation f [p] r hr label).mp h u v d
  simp only [List.mem_singleton] at ha hb
  rw [ha, hb] at far
  omega

/-- A known reference cost can depend arbitrarily on the task. Replacing it
    cannot create information about the native machine. Keep the noise budget fixed. -/
theorem reference (run : W → E → Int) (write : E → Int) (xs : List E)
    (r : Int) (hr : 0 ≤ r) (label : W → L) :
    CanTell (Fits (fun w p => write p - run w p) xs r) label ↔
    CanTell (Fits run xs r) label := by
  rw [oscillation _ _ _ hr, oscillation _ _ _ hr]
  constructor
  · intro h u v ne
    obtain ⟨p,hp,q,hq,far⟩ := h u v ne
    exact ⟨q,hq,p,hp,by dsimp only at far; omega⟩
  · intro h u v ne
    obtain ⟨p,hp,q,hq,far⟩ := h u v ne
    exact ⟨q,hq,p,hp,by dsimp only; omega⟩

/-- Any constant implementation difference is lost in the intercept. -/
theorem alias (f : W → E → Int) (label : W → L) (u v : W) (d : label u ≠ label v)
    (c : Int) (same : ∀ p, f u p - f v p = c) (xs : List E) (r : Int) (hr : 0 ≤ r) :
    ¬ CanTell (Fits f xs r) label := by
  intro h
  obtain ⟨p,_,q,_,far⟩ := (oscillation f xs r hr label).mp h u v d
  rw [same p, same q] at far
  omega

/-- Without implementation restrictions a common cost can be manufactured
    on every input simply by waiting. The same argument applies to words. -/
theorem padding (a b : E → Nat) :
    ∃ delayA delayB : E → Nat, ∀ p, a p + delayA p = b p + delayB p := by
  exact ⟨fun p => max (a p) (b p) - a p, fun p => max (a p) (b p) - b p,
    fun p => by dsimp only; omega⟩

inductive Machine where | forward | backward | both deriving DecidableEq

/-- n independent unit turns in the chosen direction, shortest execution on
    a four-cycle. Shared costs fixed at this n are absorbed by the intercept. -/
def ticks (n : Int) : Machine → Bool → Int
  | .forward, false | .backward, true => 3*n
  | _, _ => n

theorem pair_iff (n r : Int) (hn : 0 ≤ n) (hr : 0 ≤ r) (write : Bool → Int) :
    CanTell (Fits (fun w p => write p - ticks n w p) [true,false] r) id ↔
    2*r < n := by
  rw [reference _ _ _ _ hr, oscillation _ _ _ hr]
  constructor
  · intro h
    obtain ⟨p,_,q,_,far⟩ := h .forward .both (by decide)
    cases p <;> cases q <;> simp only [ticks] at far <;> omega
  · intro large u v ne
    cases u <;> cases v <;> simp only [id] at ne <;> try contradiction
    all_goals
      first
      | exact ⟨true, by simp, false, by simp, by simp only [ticks]; omega⟩
      | exact ⟨false, by simp, true, by simp, by simp only [ticks]; omega⟩

/-- A forward-only machine and a two-way machine that waits two ticks per
    backward cell have identical costs even as n varies. -/
def mimic (p : Int × Bool) := ticks p.1 .both p.2 + (if p.2 then 0 else 2*p.1)

theorem mimic_exact (p : Int × Bool) : mimic p = ticks p.1 .forward p.2 := by
  rcases p with ⟨n,d⟩
  cases d <;> simp [mimic, ticks] <;> omega

#print axioms oscillation
#print axioms one_impossible
#print axioms reference
#print axioms alias
#print axioms padding
#print axioms pair_iff
#print axioms mimic_exact
end NativeCost
