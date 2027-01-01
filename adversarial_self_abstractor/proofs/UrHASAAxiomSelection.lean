import Std

/-!
# Selecting a language and axiom set from a finite audit

The decoder and question weights are fixed outside the candidates.
A candidate can change the proof language and share lemmas across questions.
The objective is certified mass, then shortest total code. Time is charged
separately, including a declared cost per bit and common search work.
No candidate gets to certify the truth of its own axioms.
-/
namespace UrHASAAxiomSelection

/-! ## Part I. Joint description lengths -/

variable {α β : Type}

def sumBy (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + sumBy f xs

theorem sum_bound (f g : α → Nat) (xs : List α) (h : ∀ x ∈ xs, f x ≤ g x) :
    sumBy f xs ≤ sumBy g xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rw [sumBy, sumBy]
    exact Nat.add_le_add (h x (by simp)) (ih fun y hy => h y (by simp [hy]))

theorem sum_scale (f : α → Nat) (xs : List α) (k : Nat) :
    sumBy (fun x => f x * k) xs = sumBy f xs * k := by
  induction xs with
  | nil => simp [sumBy]
  | cons x xs ih => rw [sumBy, sumBy, ih, Nat.add_mul]

/-- With finite lists of distinct codewords, a Kraft bound for the
language headers and a conditional Kraft bound for each payload imply
one Kraft bound for all pairs. N and M are resolutions in bits. -/
theorem joint_kraft (langs : List α) (payload : α → List β)
    (header : α → Nat) (body : α → β → Nat) (N M : Nat)
    (fitsH : ∀ l ∈ langs, header l ≤ N)
    (fitsB : ∀ l ∈ langs, ∀ a ∈ payload l, body l a ≤ M)
    (headers : sumBy (fun l => 2^(N-header l)) langs ≤ 2^N)
    (bodies : ∀ l ∈ langs, sumBy (fun a => 2^(M-body l a)) (payload l) ≤ 2^M) :
    sumBy (fun l => sumBy (fun a => 2^((N+M)-(header l + body l a))) (payload l))
      langs ≤ 2^(N+M) := by
  have point (l : α) (hl : l ∈ langs) :
      sumBy (fun a => 2^((N+M)-(header l + body l a))) (payload l) ≤
        2^(N-header l) * 2^M := by
    let w := fun a => 2^(M-body l a)
    apply Nat.le_trans (m := sumBy (fun a => w a * 2^(N-header l)) (payload l))
    · apply sum_bound
      intro a ha
      have := fitsH l hl
      have := fitsB l hl a
      change 2^((N+M)-(header l + body l a)) ≤ 2^(M-body l a) * 2^(N-header l)
      rw [← Nat.pow_add]
      exact Nat.pow_le_pow_right (by decide) (by omega)
    · rw [sum_scale w, Nat.mul_comm (2^(N-header l))]
      exact Nat.mul_le_mul_right _ (bodies l hl)
  apply Nat.le_trans (sum_bound _ _ langs point)
  rw [sum_scale (fun l => 2^(N-header l)), Nat.pow_add]
  exact Nat.mul_le_mul_right _ headers

/-- Replacing a description language is worthwhile at equal coverage
and feasible cost exactly when the conditional savings beat the header. -/
theorem amortize (oldH oldP newH newP : Nat) :
    newH + newP < oldH + oldP ↔
    (newH : Int) - oldH < (oldP : Int) - newP := by omega

/-! ## Part II. A constructive budget optimizer -/

structure Bill where
  language : Nat
  axioms : Nat
  auxiliary : Nat
  work : Nat
  covered : Nat
  checked : Bool
  deriving Repr, DecidableEq

def Bill.bits (r : Bill) := r.language + r.axioms + r.auxiliary

structure Budget where
  limit : Nat
  common : Nat
  perBit : Nat
  deriving Repr

def charge (b : Budget) (r : Bill) := b.common + r.work + b.perBit * r.bits
def fits (b : Budget) (r : Bill) := r.checked && decide (charge b r ≤ b.limit)

def Prefer (x y : Bill) : Prop :=
  y.covered ≤ x.covered ∧ (x.covered = y.covered → x.bits ≤ y.bits)

instance (x y : Bill) : Decidable (Prefer x y) := by unfold Prefer; infer_instance

theorem Prefer.refl (r : Bill) : Prefer r r := ⟨Nat.le_refl _, fun _ => Nat.le_refl _⟩

theorem Prefer.trans {a b c : Bill} (h : Prefer a b) (k : Prefer b c) : Prefer a c := by
  unfold Prefer at *
  omega

theorem Prefer.reverse {a b : Bill} (h : ¬ Prefer a b) : Prefer b a := by
  unfold Prefer at *
  omega

/-- Generate every subset in the candidate pool's canonical order. -/
def subsets : List α → List (List α)
  | [] => [[]]
  | a :: xs => let r := subsets xs; r ++ r.map (a :: ·)

theorem subsets_spec (xs ys : List α) : ys ∈ subsets xs ↔ ys.Sublist xs := by
  constructor
  · induction xs generalizing ys with
    | nil =>
      intro h
      simp [subsets] at h
      subst ys
      exact .slnil
    | cons x xs ih =>
      intro h
      rw [subsets, List.mem_append] at h
      rcases h with h | h
      · exact .cons x (ih _ h)
      · obtain ⟨zs, hz, rfl⟩ := List.mem_map.mp h
        exact .cons₂ x (ih _ hz)
  · intro h
    induction h with
    | slnil => simp [subsets]
    | cons x h ih => rw [subsets, List.mem_append]; exact .inl ih
    | cons₂ x h ih =>
      rw [subsets, List.mem_append]
      exact .inr (List.mem_map.mpr ⟨_, ih, rfl⟩)

def proposals (langs : List α) (pool : List β) : List (α × List β) :=
  langs.flatMap fun l => (subsets pool).map fun a => (l,a)

theorem proposals_spec (langs : List α) (pool : List β) (l : α) (a : List β) :
    (l,a) ∈ proposals langs pool ↔ l ∈ langs ∧ a.Sublist pool := by
  simp [proposals, List.mem_flatMap, subsets_spec]

/-- Select from a list that has already passed the budget and validity gates.
The first entry wins an exact tie. -/
def select (bill : α → Bill) : List α → Option α
  | [] => none
  | x :: xs =>
    match select bill xs with
    | none => some x
    | some y => if Prefer (bill x) (bill y) then some x else some y

def Optimal (bill : α → Bill) (xs : List α) (x : α) :=
  x ∈ xs ∧ ∀ y ∈ xs, Prefer (bill x) (bill y)

theorem select_spec (bill : α → Bill) (xs : List α) :
    match select bill xs with
    | none => xs = []
    | some x => Optimal bill xs x := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [select]
    cases h : select bill xs with
    | none =>
      rw [h] at ih
      change xs = [] at ih
      subst xs
      simp [Optimal, Prefer.refl]
    | some y =>
      rw [h] at ih
      change Optimal bill xs y at ih
      by_cases hxy : Prefer (bill x) (bill y)
      · simp only [if_pos hxy]
        refine ⟨by simp, ?_⟩
        intro z hz
        rcases List.mem_cons.mp hz with rfl | hz
        · exact Prefer.refl _
        · exact hxy.trans (ih.2 z hz)
      · simp only [if_neg hxy]
        refine ⟨List.mem_cons_of_mem _ ih.1, ?_⟩
        intro z hz
        rcases List.mem_cons.mp hz with rfl | hz
        · exact Prefer.reverse hxy
        · exact ih.2 z hz

def choose (langs : List α) (pool : List β) (bill : α × List β → Bill) (b : Budget) :=
  select bill ((proposals langs pool).filter (fun t => fits b (bill t)))

/-- Sound and complete optimization relative to the declared finite search
space. The mass denominator must be fixed across candidates. -/
theorem choose_spec (langs : List α) (pool : List β) (bill : α × List β → Bill)
    (b : Budget) :
    let eligible := fun t : α × List β =>
      t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true
    match choose langs pool bill b with
    | none => ∀ t, ¬ eligible t
    | some t => eligible t ∧ ∀ u, eligible u → Prefer (bill t) (bill u) := by
  let xs := (proposals langs pool).filter (fun t => fits b (bill t))
  have mem (t : α × List β) :
      t ∈ xs ↔ t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true := by
    rcases t with ⟨l,a⟩
    simp only [xs, List.mem_filter, proposals_spec, and_assoc]
  have h := select_spec bill xs
  change (match select bill xs with
    | none => ∀ t, ¬ (t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true)
    | some t => (t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true) ∧
        ∀ u, (u.1 ∈ langs ∧ u.2.Sublist pool ∧ fits b (bill u) = true) →
          Prefer (bill t) (bill u))
  cases e : select bill xs with
  | none =>
    rw [e] at h
    change xs = [] at h
    intro t ok
    have ht := (mem t).2 ok
    simp [h] at ht
  | some t =>
    rw [e] at h
    change Optimal bill xs t at h
    exact ⟨(mem t).1 h.1, fun u hu => h.2 u ((mem u).2 hu)⟩

end UrHASAAxiomSelection
