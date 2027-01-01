import Std

/-!
Finite first cuts. A split distinguishes its two cells. Compression happens when
only the tag is transmitted. Count each state once unless specified otherwise.
-/
namespace OriginalSplit

variable {X Y : Type}

/-- A binary question with a concrete witness on each side. -/
structure Cut (X : Type) where
  tag : X → Bool
  rep : Bool → X
  hit : ∀ b, tag (rep b) = b

/-- A question can be answered from the tag iff it is constant within each cell. -/
theorem exact_iff (s : Cut X) (question : X → Y) :
    (∃ d : Bool → Y, ∀ x, d (s.tag x) = question x) ↔
    ∀ x y, s.tag x = s.tag y → question x = question y := by
  constructor
  · rintro ⟨d,h⟩ x y he
    exact (h x).symm.trans ((congrArg d he).trans (h y))
  · intro h
    exact ⟨fun b => question (s.rep b), fun x => h _ _ (s.hit (s.tag x))⟩

/-- Withholding detail can lose a distinction that even the best decoder needs. -/
theorem unavoidable [DecidableEq Y] (q : X → Bool) (question : X → Y) {x y : X}
    (same : q x = q y) (different : question x ≠ question y) (d : Bool → Y) :
    d (q x) ≠ question x ∨ d (q y) ≠ question y := by
  -- Constructive for any decidable target comparison.
  by_cases h : d (q x) = question x
  · exact .inr fun g => different (h.symm.trans ((congrArg d same).trans g))
  · exact .inl h

/-- Refinement can only add exactly answerable questions. -/
theorem refine {A B : Type} (fine : X → A) (coarse : X → B)
    (forget : A → B) (fac : ∀ x, forget (fine x) = coarse x)
    (question : X → Y) (h : ∃ d : B → Y, ∀ x, d (coarse x) = question x) :
    ∃ d : A → Y, ∀ x, d (fine x) = question x := by
  obtain ⟨d,hd⟩ := h
  exact ⟨fun a => d (forget a), fun x => (congrArg d (fac x)).trans (hd x)⟩

theorem subset_bound {xs ys : List X}
    (nd : xs.Nodup) (sub : ∀ x, x ∈ xs → x ∈ ys) : xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => simp
  | cons a as ih =>
    obtain ⟨fresh,tail⟩ := List.nodup_cons.mp nd
    obtain ⟨u,v,rfl⟩ := List.append_of_mem (sub a (by simp))
    have kept : ∀ x, x ∈ as → x ∈ u ++ v := by
      intro x hx
      have ne : x ≠ a := by
        intro h
        subst x
        exact fresh hx
      have before := sub x (by simp [hx])
      simpa only [List.mem_append,List.mem_cons,ne,false_or] using before
    have smaller := ih tail kept
    simp only [List.length_append,List.length_cons] at *
    omega

theorem enumerate (n : Nat) :
    (List.finRange n).Nodup ∧ ∀ i : Fin n, i ∈ List.finRange n := by
  constructor
  · induction n with
    | zero => exact List.nodup_nil
    | succ n ih =>
      rw [List.finRange_succ, List.nodup_cons]
      refine ⟨?_, List.Pairwise.map Fin.succ (fun a b h he => h (Fin.succ_inj.mp he)) ih⟩
      simp
      intro x _ hx
      have := congrArg Fin.val hx
      simp at this
  · intro i
    apply List.mem_iff_getElem.mpr
    refine ⟨i.val, by simp, ?_⟩
    rw [List.getElem_finRange]
    exact Fin.ext rfl

theorem split_count (xs : List X) (ok : X → Bool) :
    (xs.filter ok).length + (xs.filter (fun x => !(ok x))).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases h : ok x <;> simp [List.filter_cons,h] <;> omega

section Codes
variable [DecidableEq X]

def misses (xs : List X) (predict : X → X) :=
  (xs.filter fun x => !(decide (predict x = x))).length

/-- Even a decoder using all k distinct answers gets at most k distinct inputs right. -/
theorem capacity {xs : List X} (nd : xs.Nodup) (predict : X → X)
    (answers : List X) (h : ∀ x, predict x ∈ answers) :
    xs.length ≤ misses xs predict + answers.length := by
  let ok := fun x => decide (predict x = x)
  have bound : (xs.filter ok).length ≤ answers.length := by
    apply subset_bound (nd.sublist (List.filter_sublist xs))
    intro x hx
    have eq := of_decide_eq_true (List.mem_filter.mp hx).2
    exact eq ▸ h x
  have eq := split_count xs ok
  unfold misses
  unfold ok at *
  omega

/-- For n distinct states, any one-bit decoder misses at least n - 2. -/
theorem binary_bound {n : Nat} (q : Fin n → Bool) (d : Bool → Fin n) :
    n ≤ misses (List.finRange n) (fun x => d (q x)) + 2 := by
  have h := capacity (enumerate n).1 (fun x => d (q x)) [d false,d true]
    (by intro x; cases h : q x <;> simp [h])
  simpa using h

/-- The bound is attained whenever both sides of the split are occupied. -/
theorem sharp {n : Nat} (s : Cut (Fin n)) :
    misses (List.finRange n) (fun x => s.rep (s.tag x)) + 2 = n := by
  let ok := fun x => decide (s.rep (s.tag x) = x)
  have ne : s.rep false ≠ s.rep true := by
    intro he
    have hb := congrArg s.tag he
    simp [s.hit] at hb
  have good : ∀ b, s.rep b ∈ (List.finRange n).filter ok := by
    intro b
    exact List.mem_filter.mpr ⟨(enumerate n).2 _, by simp [ok,s.hit]⟩
  have lower := subset_bound (xs := [s.rep false,s.rep true])
    (ys := (List.finRange n).filter ok) (by simp [ne]) (by
      intro x hx
      simp at hx
      rcases hx with rfl | rfl
      · exact good false
      · exact good true)
  change 2 ≤ _ at lower
  have eq := split_count (List.finRange n) ok
  rw [List.length_finRange] at eq
  apply Nat.le_antisymm _ (binary_bound s.tag s.rep)
  change ((List.finRange n).filter fun x => !(ok x)).length + 2 ≤ n
  omega

/-- A w-bit record gives at most 2^w possible reconstructions. -/
theorem width_bound {n w : Nat} (emit : Fin n → Fin (2^w)) (read : Fin (2^w) → Fin n)
    (exactly : ∀ x, read (emit x) = x) : n ≤ 2^w := by
  have H := subset_bound (enumerate n).1
    (ys := (List.finRange (2^w)).map read) (by
      intro x _
      exact List.mem_map.mpr ⟨emit x,(enumerate _).2 _,exactly x⟩)
  simpa using H

/-- A saving in fixed-width payload and an unavoidable exact-state error,
    with zero error on the tag question. The same header is known at both ends. -/
theorem saving_and_error {n : Nat} (h : 2 < n) (s : Cut (Fin n))
    {w : Nat} (emit : Fin n → Fin (2^w)) (read : Fin (2^w) → Fin n)
    (exactly : ∀ x, read (emit x) = x)
    (header records : Nat) (amortised : header < records) :
    header + records < w * records ∧
    (∀ d : Bool → Fin n, 0 < misses (List.finRange n) (fun x => d (s.tag x))) ∧
    (∃ d : Bool → Bool, ∀ x, d (s.tag x) = s.tag x) := by
  have hw := width_bound emit read exactly
  have ge : 2 ≤ w := by
    cases w with
    | zero => simp at hw; omega
    | succ w => cases w with
      | zero => simp at hw; omega
      | succ w => omega
  have := Nat.mul_le_mul_right records ge
  refine ⟨by omega, ?_, id, fun _ => rfl⟩
  intro d
  have := binary_bound s.tag d
  omega

end Codes

/-- Two states show why a binary question alone need not discard anything. -/
theorem reversible_binary : ∃ s : Cut Bool, ∀ x, s.rep (s.tag x) = x :=
  ⟨⟨id,id,fun _ => rfl⟩,fun _ => rfl⟩

/-- Complementary binary observations. Neither one determines the other.
    Retaining both reconstructs the entire input. -/
theorem two_bits :
    (∀ d : Bool → Bool, ∃ x : Bool × Bool, d x.1 ≠ x.2) ∧
    (∀ d : Bool → Bool, ∃ x : Bool × Bool, d x.2 ≠ x.1) ∧
    (∀ x : Bool × Bool, (x.1,x.2) = x) := by
  exact ⟨fun d => ⟨(false,!(d false)), by simp⟩,
         fun d => ⟨(!(d false),false), by simp⟩, fun _ => rfl⟩

end OriginalSplit
