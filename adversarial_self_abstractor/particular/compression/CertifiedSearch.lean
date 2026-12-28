/- Build sound caps from independent coding blocks and use them to skip
evaluations. "Block" means concatenated code, not statistical independence.
Run verify.sh to build the local import. -/
import CompressionSearch

namespace CompressionSearch

variable {α : Type}

/-- Sharing a tag guarantees identical residual length on this block. Different
tags may have different known ranges. The tags and caps must be cheap for
there to be a computational gain. -/
structure Block (α : Type) where
  tag : α → Nat
  lo : Nat → Nat
  hi : Nat → Nat
  ordered : ∀ t, lo t ≤ hi t

def Block.cap (u : Block α) : Cap α where
  d a b := if u.tag a = u.tag b then 0 else u.hi (u.tag a) - u.lo (u.tag b)
  self := by simp
  tri a b c := by
    have h := u.ordered (u.tag b)
    split
    · omega
    · split
      · rename_i hEq
        rw [hEq]
        split <;> omega
      · split
        · rename_i hEq
          rw [hEq]
          omega
        · omega

/-- Any per-tag residual code satisfying the stated intervals is covered. -/
theorem Block.sound (u : Block α) (f : Nat → Nat)
    (valid : ∀ t, u.lo t ≤ f t ∧ f t ≤ u.hi t) (x y : α) :
    f (u.tag x) ≤ f (u.tag y) + u.cap.d x y := by
  have h := (valid (u.tag x)).2
  have g := (valid (u.tag y)).1
  simp only [Block.cap]
  split
  · rename_i heq
    simpa only [heq, Nat.add_zero] using Nat.le_refl (f (u.tag y))
  · omega

def Cap.plus (p q : Cap α) : Cap α where
  d x y := p.d x y + q.d x y
  self x := by rw [p.self,q.self]
  tri x y z := by
    have a := p.tri x y z
    have b := q.tri x y z
    omega

def Respects (D : Cap α) (r : α → Nat) := ∀ x y, r x ≤ r y + D.d x y

theorem add_sound {p q : Cap α} {f g : α → Nat}
    (hf : Respects p f) (hg : Respects q g) :
    Respects (p.plus q) (fun x => f x + g x) := by
  intro x y
  have a := hf x y
  have b := hg x y
  simp only [Cap.plus]
  omega

/-- A starting candidate is already scored. Readings are a reverse trace
of exact residual evaluations, not a list of all the models visited. -/
structure State (α : Type) where
  best : α
  bits : Nat
  seen : List (Reading α)
  deriving Repr

def initial (m r : α → Nat) (a : α) : State α :=
  let ra := r a
  ⟨a, m a + ra, [⟨a,ra,ra⟩]⟩

def State.Valid (s : State α) (D : Cap α) (m r : α → Nat) : Prop :=
  s.bits = total m r s.best ∧ Fits D s.seen r

/-- Only the second branch calls r on the new model. -/
def step (D : Cap α) (m r : α → Nat) (tol : Nat) (s : State α) (x : α) : State α :=
  if s.bits ≤ total m (envelope D s.seen) x + tol then s
  else
    let rx := r x
    let b := m x + rx
    let obs := Reading.mk x rx rx :: s.seen
    if b < s.bits then ⟨x,b,obs⟩ else ⟨s.best,s.bits,obs⟩

theorem step_sound {s : State α} {D : Cap α} {m r : α → Nat}
    (v : s.Valid D m r) (tol : Nat) (x : α) :
    let t := step D m r tol s x
    t.Valid D m r ∧ t.bits ≤ s.bits ∧ t.bits ≤ total m r x + tol ∧
    (t.best = s.best ∨ t.best = x) := by
  have lo : total m (envelope D s.seen) x ≤ total m r x := by
    unfold total
    exact Nat.add_le_add_left (lower v.2 x) _
  have fit : Fits D (⟨x,r x,r x⟩ :: s.seen) r := by
    refine ⟨v.2.1, ?_⟩
    intro u hu
    rcases List.mem_cons.mp hu with h | h
    · subst u
      simp
    · exact v.2.2 u h
  simp only [step]
  split
  · exact ⟨v, Nat.le_refl _, by omega, Or.inl rfl⟩
  · split
    · exact ⟨⟨rfl,fit⟩, Nat.le_of_lt (by assumption), Nat.le_add_right _ _, Or.inr rfl⟩
    · exact ⟨⟨v.1,fit⟩, Nat.le_refl _, by change s.bits ≤ m x + r x + tol; omega, Or.inl rfl⟩

def scan (D : Cap α) (m r : α → Nat) (tol : Nat) (s : State α) :
    List α → State α
  | [] => s
  | x :: xs => scan D m r tol (step D m r tol s x) xs

theorem scan_sound {s : State α} {D : Cap α} {m r : α → Nat}
    (v : s.Valid D m r) (tol : Nat) (xs : List α) :
    let t := scan D m r tol s xs
    t.Valid D m r ∧ t.bits ≤ s.bits ∧
    (∀ y ∈ xs, t.bits ≤ total m r y + tol) ∧
    (t.best = s.best ∨ t.best ∈ xs) := by
  induction xs generalizing s with
  | nil => exact ⟨v, Nat.le_refl _, by simp, Or.inl rfl⟩
  | cons x xs ih =>
    obtain ⟨v',before,here,pick⟩ := step_sound v tol x
    obtain ⟨ok,after,rest,which⟩ := ih v'
    simp only [scan]
    refine ⟨ok, Nat.le_trans after before, ?_, ?_⟩
    · intro y hy
      rcases List.mem_cons.mp hy with h | h
      · subst y
        exact Nat.le_trans after here
      · exact rest y h
    · rcases which with h | h
      · rw [h]
        exact pick.imp_right (fun e => List.mem_cons.mpr (Or.inl e))
      · exact Or.inr (List.mem_cons.mpr (Or.inr h))

/-- End-to-end guarantee. The additive tolerance is paid once for the
entire search, however many models were pruned. -/
theorem search_correct {D : Cap α} {r : α → Nat} (hr : Respects D r)
    (m : α → Nat) (tol : Nat) (a : α) (xs : List α) :
    let t := scan D m r tol (initial m r a) xs
    t.best ∈ a :: xs ∧ t.bits = total m r t.best ∧
    ∀ y ∈ a :: xs, t.bits ≤ total m r y + tol := by
  have h0 : (initial m r a).Valid D m r := by
    refine ⟨rfl,hr,?_⟩
    intro u hu
    simp only [initial, List.mem_singleton] at hu
    subst u
    simp
  obtain ⟨ok,better,rest,pick⟩ := scan_sound h0 tol xs
  refine ⟨List.mem_cons.mpr pick, ok.1, ?_⟩
  intro y hy
  rcases List.mem_cons.mp hy with h | h
  · subst y
    exact Nat.le_trans better (Nat.le_add_right _ _)
  · exact rest y h

end CompressionSearch
