/-
Finite code budgets. Language programs and accepted tasks are arbitrary.
The packing result assumes a decoder list capacity. Prefix-code capacity
and the meaning of a code are separate obligations of a codec.
-/
namespace ProjectionPrices
variable {P Q X Y : Type}

structure Language (P X : Type) where
  bits : P → Nat
  accepts : P → X → Prop

def fits (L : Language P X) (x : X) (s : Nat) :=
  ∃ p, L.accepts p x ∧ L.bits p ≤ s

/-- The simulation may depend on the source code, but its correctness
    and the bit overhead must be witnessed for all relevant inputs. -/
theorem compile_bound (L : Language P X) (M : Language Q X)
    (compile : P → Q) (c : Nat)
    (valid : ∀ p x, L.accepts p x → M.accepts (compile p) x)
    (cost : ∀ p, M.bits (compile p) ≤ L.bits p + c)
    (x : X) (s : Nat) (h : fits L x s) : fits M x (s+c) := by
  obtain ⟨p, ha, hb⟩ := h
  exact ⟨compile p, valid p x ha, Nat.le_trans (cost p) (Nat.add_le_add_right hb c)⟩

def tagged (L : Language P X) (M : Language Q X) : Language (Sum P Q) X where
  bits := fun p => Sum.elim L.bits M.bits p + 1
  accepts := Sum.elim L.accepts M.accepts

theorem tagged_iff (L : Language P X) (M : Language Q X) (x : X) (s : Nat) :
    fits (tagged L M) x (s+1) ↔ fits L x s ∨ fits M x s := by
  constructor
  · rintro ⟨p, ha, hb⟩
    cases p with
    | inl p => exact Or.inl ⟨p, ha, Nat.le_of_succ_le_succ hb⟩
    | inr q => exact Or.inr ⟨q, ha, Nat.le_of_succ_le_succ hb⟩
  · rintro (⟨p, ha, hb⟩ | ⟨q, ha, hb⟩)
    · exact ⟨.inl p, ha, Nat.succ_le_succ hb⟩
    · exact ⟨.inr q, ha, Nat.succ_le_succ hb⟩

/-- Each incompatible target needs its own decoder slot, even if there
    are multiple valid ways to represent it. -/
theorem packing (ok : X → Y → Prop) (tasks : List X) (slots : List Y)
    (sep : tasks.Pairwise (fun a b => ∀ y, ok a y → ¬ ok b y))
    (cover : ∀ a ∈ tasks, ∃ y ∈ slots, ok a y) :
    tasks.length ≤ slots.length := by
  induction tasks generalizing slots with
  | nil => exact Nat.zero_le _
  | cons a xs ih =>
    obtain ⟨y, hy, ha⟩ := cover a List.mem_cons_self
    obtain ⟨l, r, hr⟩ := List.mem_iff_append.mp hy
    subst slots
    obtain ⟨hsep, hrest⟩ := List.pairwise_cons.mp sep
    have next : ∀ x ∈ xs, ∃ z ∈ l ++ r, ok x z := by
      intro x hx
      obtain ⟨z, hz, ho⟩ := cover x (List.mem_cons_of_mem _ hx)
      refine ⟨z, List.mem_append.mpr ?_, ho⟩
      rcases List.mem_append.mp hz with hl | h
      · exact Or.inl hl
      · rcases List.mem_cons.mp h with he | hm
        · subst z
          exact False.elim (hsep x hx y ha ho)
        · exact Or.inr hm
    have small := ih _ hrest next
    rw [List.length_append] at small
    rw [List.length_append, List.length_cons, List.length_cons, ← Nat.add_assoc]
    exact Nat.succ_le_succ small

theorem cannot_squeeze (ok : X → Y → Prop) (tasks : List X) (slots : List Y)
    (s v : Nat) (many : 2^s ≤ tasks.length) (capacity : slots.length ≤ 2^v)
    (sep : tasks.Pairwise (fun a b => ∀ y, ok a y → ¬ ok b y))
    (cover : ∀ a ∈ tasks, ∃ y ∈ slots, ok a y) : s ≤ v := by
  have h := Nat.le_trans many (Nat.le_trans (packing ok tasks slots sep cover) capacity)
  apply Nat.le_of_not_gt
  intro hlt
  have hp : 2^v < 2^(v+1) := by
    rw [Nat.pow_succ, Nat.mul_two]
    exact Nat.lt_add_of_pos_right (Nat.pow_pos (by decide))
  exact Nat.not_lt.mpr h (Nat.lt_of_lt_of_le hp (Nat.pow_le_pow_right (by decide) hlt))

/-- Cost of n raw pieces. Each would save d bits after a rewrite. -/
def old (n b d : Nat) := n * (b+d)

/-- Cost after paying H once and migrating k out of n pieces.
    The original plan without the primitive remains separately available. -/
def migrated (n k b d H : Nat) := (k*b + (n-k)*(b+d)) + H

theorem balance (n k b d : Nat) (hk : k ≤ n) :
    old n b d = migrated n k b d (k*d) := by
  unfold old migrated
  calc
    n * (b+d) = (k+(n-k))*(b+d) := by rw [Nat.add_sub_of_le hk]
    _ = (k*b + (n-k)*(b+d)) + k*d := by
      rw [Nat.add_mul, Nat.mul_add k, Nat.add_right_comm]

theorem reuse_iff (n k b d H : Nat) (hk : k ≤ n) :
    migrated n k b d H < old n b d ↔ H < k*d := by
  rw [balance n k b d hk]
  exact Nat.add_lt_add_iff_left

theorem barrier (n b d H : Nat) (hn : 1 ≤ n) (early : d < H) (late : H < n*d) :
    old n b d < migrated n 1 b d H ∧ migrated n n b d H < old n b d := by
  constructor
  · rw [balance n 1 b d hn, Nat.one_mul]
    exact Nat.add_lt_add_left early _
  · exact (reuse_iff n n b d H (Nat.le_refl n)).mpr late

theorem example_cost :
    old 2 5 5 = 20 ∧ migrated 2 1 5 5 9 = 24 ∧ migrated 2 2 5 5 9 = 19 := by decide

/-- Best achievable loss under a ceiling is weakly decreasing when
    feasible sets are nested and their minima attained. -/
theorem frontier (cost loss : P → Nat) (s t : Nat) (hst : s ≤ t)
    (a b : P) (ha : cost a ≤ s)
    (best : ∀ p, cost p ≤ t → loss b ≤ loss p) : loss b ≤ loss a :=
  best a (Nat.le_trans ha hst)

#print axioms compile_bound
#print axioms tagged_iff
#print axioms packing
#print axioms cannot_squeeze
#print axioms balance
#print axioms reuse_iff
#print axioms barrier
#print axioms example_cost
#print axioms frontier
end ProjectionPrices
