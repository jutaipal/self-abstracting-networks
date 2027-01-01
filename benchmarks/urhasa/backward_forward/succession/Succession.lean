import Std

/- Observations are a bag. Input order never enters cost.
   'cost' is total bits for an ordered explanation, minimised over its representations.
   'raw' is the separate cost of transmitting the bag without proposing any succession. -/
namespace Succession
variable {A : Type}

def insertAtEach (x : A) : List A → List (List A)
  | [] => [[x]]
  | y::ys => (x::y::ys) :: ((insertAtEach x ys).map (List.cons y))

theorem insert_iff (x : A) (xs ys : List A) :
    ys ∈ insertAtEach x xs ↔ ∃ l r, xs = l ++ r ∧ ys = l ++ x :: r := by
  induction xs generalizing ys with
  | nil =>
    constructor
    · intro h
      have e : ys = [x] := by simpa [insertAtEach] using h
      exact ⟨[],[],rfl,e⟩
    · rintro ⟨l,r,e,h⟩
      cases l with
      | nil =>
        have er : r = [] := e.symm
        subst r
        subst ys
        exact List.mem_cons_self ..
      | cons a l => cases e
  | cons a xs ih =>
    rw [insertAtEach, List.mem_cons, List.mem_map]
    constructor
    · rintro (h | ⟨u,hu,rfl⟩)
      · exact ⟨[],a::xs,rfl,h⟩
      · obtain ⟨l,r,hx,hy⟩ := (ih u).mp hu
        exact ⟨a::l,r,congrArg (List.cons a) hx,congrArg (List.cons a) hy⟩
    · rintro ⟨l,r,hx,hy⟩
      cases l with
      | nil =>
        change a::xs = r at hx
        subst r
        exact Or.inl hy
      | cons b l =>
        obtain ⟨ab,rest⟩ := List.cons.inj hx
        subst b
        exact Or.inr ⟨l ++ x::r, (ih _).mpr ⟨l,r,rest,rfl⟩, hy.symm⟩

def orders : List A → List (List A)
  | [] => [[]]
  | x::xs => (orders xs).flatMap (insertAtEach x)

theorem orders_iff (xs ys : List A) : ys ∈ orders xs ↔ ys.Perm xs := by
  induction xs generalizing ys with
  | nil =>
    constructor
    · intro h
      have e : ys = [] := by simpa [orders] using h
      subst ys
      exact .nil
    · intro h
      rw [h.eq_nil]
      exact List.mem_cons_self ..
  | cons x xs ih =>
    rw [orders, List.mem_flatMap]
    constructor
    · rintro ⟨u,hu,h⟩
      obtain ⟨l,r,rfl,rfl⟩ := (insert_iff x u ys).mp h
      exact List.perm_middle.trans (List.Perm.cons x ((ih _).mp hu))
    · intro h
      have hx := h.mem_iff.mpr (List.mem_cons_self x xs)
      obtain ⟨l,r,rfl⟩ := List.append_of_mem hx
      have rest : (x :: (l ++ r)).Perm (x :: xs) :=
        List.perm_middle.symm.trans h
      exact ⟨l ++ r,(ih _).mpr rest.cons_inv,(insert_iff ..).mpr ⟨l,r,rfl,rfl⟩⟩

def wins (cost : List A → Nat) (raw : Nat) (bag w : List A) : Prop :=
  w.Perm bag ∧ cost w < raw ∧ ∀ v, v.Perm bag → cost w ≤ cost v

def recover (cost : List A → Nat) (raw : Nat) (bag : List A) :=
  let candidates := orders bag
  candidates.filter fun w =>
    decide (cost w < raw) && candidates.all (fun v => decide (cost w ≤ cost v))

theorem recover_iff (cost : List A → Nat) (raw : Nat) (bag w : List A) :
    w ∈ recover cost raw bag ↔ wins cost raw bag w := by
  simp only [recover, wins, List.mem_filter, Bool.and_eq_true, List.all_eq_true,
    decide_eq_true_eq, orders_iff]

theorem input_order_irrelevant (cost : List A → Nat) (raw : Nat) (u v w : List A)
    (same : u.Perm v) : w ∈ recover cost raw u ↔ w ∈ recover cost raw v := by
  have swap : ∀ a : List A, a.Perm u ↔ a.Perm v :=
    fun _ => ⟨fun h => h.trans same, fun h => h.trans same.symm⟩
  simp only [recover_iff, wins, swap]

def Unique (cost : List A → Nat) (raw : Nat) (bag w : List A) :=
  wins cost raw bag w ∧ ∀ v, wins cost raw bag v → v = w

theorem unique_iff (cost : List A → Nat) (raw : Nat) (bag w : List A) :
    Unique cost raw bag w ↔
    w.Perm bag ∧ cost w < raw ∧ ∀ v, v.Perm bag → v ≠ w → cost w < cost v := by
  constructor
  · rintro ⟨hw,one⟩
    refine ⟨hw.1,hw.2.1,?_⟩
    intro v hv diff
    apply Nat.lt_of_le_of_ne (hw.2.2 v hv)
    intro eq
    exact diff (one v ⟨hv, eq ▸ hw.2.1, fun a ha => eq ▸ hw.2.2 a ha⟩)
  · rintro ⟨hp,cheap,gap⟩
    constructor
    · refine ⟨hp,cheap,?_⟩
      intro v hv
      by_cases h : v = w
      · rw [h]; exact Nat.le_refl _
      · exact Nat.le_of_lt (gap v hv h)
    · intro v hv
      by_cases h : v = w
      · exact h
      · exact False.elim (Nat.not_le_of_lt (gap v hv.1 h) (hv.2.2 w hp))

theorem reverse_wins (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (hw : wins cost raw bag w) (rev : cost w.reverse ≤ cost w) :
    wins cost raw bag w.reverse :=
  ⟨(List.reverse_perm w).trans hw.1,Nat.lt_of_le_of_lt rev hw.2.1,
    fun v hv => Nat.le_trans rev (hw.2.2 v hv)⟩

theorem no_arrow (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (balanced : ∀ v, cost v.reverse = cost v) (apart : w.reverse ≠ w) :
    ¬ Unique cost raw bag w := by
  rintro ⟨hw,one⟩
  exact apart (one _ (reverse_wins cost raw bag w hw (Nat.le_of_eq (balanced w))))

-- When adjacency is settled, the directional gap is necessary and sufficient.
theorem oriented_iff (cost : List A → Nat) (raw : Nat) (bag w : List A)
    (hw : wins cost raw bag w) (apart : w.reverse ≠ w)
    (shape : ∀ v, wins cost raw bag v → v = w ∨ v = w.reverse) :
    Unique cost raw bag w ↔ cost w < cost w.reverse := by
  constructor
  · intro h
    exact ((unique_iff ..).mp h).2.2 _ ((List.reverse_perm w).trans hw.1) apart
  · intro gap
    refine ⟨hw,?_⟩
    intro v hv
    rcases shape v hv with eq | eq
    · exact eq
    · subst v
      exact False.elim (Nat.not_le_of_lt gap (hv.2.2 w hw.1))

-- Even when each law is directional, allowing a decoder to emit either
-- traversal of an entire trace for the same flag price cancels the arrow.
def symmetric (cost : List A → Nat) (w : List A) :=
  1 + min (cost w) (cost w.reverse)

theorem wrapper (cost : List A → Nat) (w : List A) :
    symmetric cost w.reverse = symmetric cost w := by
  simp only [symmetric, List.reverse_reverse, Nat.min_comm (cost w.reverse)]

-- The two possible labelled worlds supply the identical unordered input.
theorem no_universal_estimator (choose : List A → List A)
    (invariant : ∀ a b, a.Perm b → choose a = choose b) (w : List A)
    (apart : w.reverse ≠ w) : ¬ (choose w = w ∧ choose w.reverse = w.reverse) := by
  rintro ⟨x,y⟩
  exact apart (y.symm.trans ((invariant _ _ (List.reverse_perm w)).trans x))

end Succession
