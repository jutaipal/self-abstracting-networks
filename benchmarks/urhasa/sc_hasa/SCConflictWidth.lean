/- Lean 4.16, no imports. A key is exactly a Boolean commitment or a wildcard.
   This is a lower bound on keys within a frame, not on the number of theories. -/
namespace SAN.SCConflictWidth
set_option autoImplicit false

def Opp (a b : Option Bool) : Prop :=
  (a = some true ∧ b = some false) ∨ (a = some false ∧ b = some true)

theorem exclusive {a b c d : Option Bool} (h : Opp a b) (j : Opp c d) :
    Opp a c ∨ Opp c b := by
  rcases h with ⟨ha,hb⟩ | ⟨ha,hb⟩ <;>
    rcases j with ⟨hc,_⟩ | ⟨hc,_⟩ <;>
    simp [ha,hb,hc,Opp]

/-- Exact semantics on integer levels 0,...,last, with width k.
    Both endpoints of a reported conflict must be fully specified. -/
def Represents (gap last k : Nat) (label : Nat → Nat → Option Bool) : Prop :=
  ∀ x y, x ≤ y → y ≤ last →
    (x + gap ≤ y ↔ ∃ bit, bit < k ∧ Opp (label x bit) (label y bit))

/-- A single bit cannot cover two of the staggered pairs (i,i+gap).
    The two left endpoints are close, and the later left endpoint is also
    close to the earlier right endpoint. -/
theorem different_bits {gap last k : Nat} {label : Nat → Nat → Option Bool}
    (h : Represents gap last k label) {i j a b : Nat}
    (ij : i < j) (jg : j < gap) (endpt : j + gap ≤ last)
    (ak : a < k) (pa : Opp (label i a) (label (i+gap) a))
    (pb : Opp (label j b) (label (j+gap) b)) : a ≠ b := by
  intro eq
  subst b
  rcases exclusive pa pb with e | e
  · have far := (h i j (by omega) (by omega)).mpr ⟨a,ak,e⟩
    omega
  · have far := (h j (i+gap) (by omega) (by omega)).mpr ⟨a,ak,e⟩
    omega

private theorem count (xs allowed : List Nat)
    (uniq : xs.Nodup) (sub : ∀ i ∈ xs, i ∈ allowed) :
    xs.length ≤ allowed.length := by
  induction xs generalizing allowed with
  | nil => exact Nat.zero_le _
  | cons a xs ih =>
    have mem := sub a (List.mem_cons_self ..)
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp uniq
    have smaller : xs.length ≤ (allowed.erase a).length := by
      apply ih _ rest
      intro i hi
      have ne : i ≠ a := fun e => absent (e ▸ hi)
      exact (List.mem_erase_of_ne ne).mpr (sub i (List.mem_cons_of_mem a hi))
    rw [List.length_erase_of_mem mem] at smaller
    cases allowed with
    | nil => contradiction
    | cons a ys => exact Nat.succ_le_succ smaller

/-- For every n with n ≤ gap and n + gap ≤ last + 1, at least n keys
    are required. No monotonicity of the encoding itself is assumed. -/
theorem width_bound {gap last k n : Nat} {label : Nat → Nat → Option Bool}
    (h : Represents gap last k label) (ng : n ≤ gap)
    (enough : n + gap ≤ last + 1) : n ≤ k := by
  have witness : ∀ i, ∃ b, i < n → b < k ∧ Opp (label i b) (label (i+gap) b) := by
    intro i
    by_cases small : i < n
    · obtain ⟨b,hb⟩ := (h i (i+gap) (by omega) (by omega)).mp (by omega)
      exact ⟨b, fun _ => hb⟩
    · exact ⟨0, fun u => (small u).elim⟩
  let pick := fun i => Classical.choose (witness i)
  have good : ∀ i, i < n → pick i < k ∧ Opp (label i (pick i)) (label (i+gap) (pick i)) :=
    fun i => Classical.choose_spec (witness i)
  have uniq : ((List.range n).map pick).Nodup := by
    apply List.pairwise_map.mpr
    apply List.Pairwise.imp_of_mem _ (List.nodup_range n)
    intro i j hi hj neq
    have il := List.mem_range.mp hi
    have jl := List.mem_range.mp hj
    obtain ⟨ai,pa⟩ := good i il
    obtain ⟨aj,pb⟩ := good j jl
    rcases Nat.lt_or_gt_of_ne neq with lt | gt
    · exact different_bits h lt (by omega) (by omega) ai pa pb
    · exact Ne.symm (different_bits h gt (by omega) (by omega) aj pb pa)
  have sub : ∀ b ∈ (List.range n).map pick, b ∈ List.range k := by
    intro b hb
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hb
    exact List.mem_range.mpr (good i (List.mem_range.mp hi)).1
  simpa using count _ _ uniq sub

theorem five_required {k : Nat} {label : Nat → Nat → Option Bool}
    (h : Represents 5 10 k label) : 5 ≤ k :=
  width_bound h (by decide) (by decide)

/-- A refinement of the grid by any multiple of 20 gives gap 9m for
    the inferred cutoff 9/20. No constant width works on every grid. -/
theorem no_fixed_width (k : Nat) :
    ¬ ∀ m : Nat, 0 < m → ∃ label, Represents (9*m) (20*m) k label := by
  intro all
  obtain ⟨label, h⟩ := all (k+1) (by omega)
  have bad : k+1 ≤ k := width_bound h (by omega) (by omega)
  omega

/-- The five-column code found by finite search, compressed here as cut rules. -/
def found (x bit : Nat) : Option Bool :=
  if bit = 0 then
    if x = 0 ∨ x = 10 then some true else if x = 5 then some false else none
  else if x ≤ bit then some false else if x ≥ bit+5 then some true else none

instance (a b : Option Bool) : Decidable (Opp a b) := by unfold Opp; infer_instance

set_option maxRecDepth 8000 in
set_option maxHeartbeats 1000000 in
theorem five_suffice : Represents 5 10 5 found := by
  have finite : (List.range 11).all (fun x => (List.range 11).all (fun y =>
    decide (x ≤ y → (x + 5 ≤ y ↔
      (List.range 5).any (fun b => decide (Opp (found x b) (found y b))) = true)))) = true := by
    decide
  simp only [List.all_eq_true, List.any_eq_true, List.mem_range, decide_eq_true_eq] at finite
  intro x y le last
  exact finite x (by omega) y (by omega) le

end SAN.SCConflictWidth
