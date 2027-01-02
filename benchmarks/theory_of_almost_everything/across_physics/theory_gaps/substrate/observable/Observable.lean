import Information
namespace Observable
variable {X Y : Type}

def run (f : X → X) : Nat → X → X
  | 0, x => x
  | k+1, x => f (run f k x)

def Perm (g : X → X) :=
  (∀ a b, g a = g b → a = b) ∧ (∀ b, ∃ a, g a = b)
def Auto (f g : X → X) := Perm g ∧ ∀ x, g (f x) = f (g x)
def Intrinsic (f : X → X) (a : X → Y) :=
  ∀ g, Auto f g → ∀ x, a (g x) = a x

-- No input other than the time update. This signature consists of all
-- return times. A proposition is used as the label to avoid any coding choice.
def returns (f : X → X) (x : X) (n : Nat) := run f n x = x

variable {f : X → X}
theorem plus (f : X → X) (m n : Nat) (x : X) :
    run f (m+n) x = run f m (run f n x) := by
  induction m with
  | zero => simp [run]
  | succ m ih => rw [Nat.succ_add,run,ih,run]

theorem cancel (p : Perm f) (k : Nat) (x y : X) (e : run f k x = run f k y) :
    x = y := by
  induction k with
  | zero => exact e
  | succ k ih => exact ih (p.1 _ _ e)

theorem periodic {n : Nat} {u : Fin n → Fin n} (p : Perm u) (x : Fin n) :
    ∃ k, run u (k+1) x = x := by
  classical
  apply Classical.byContradiction
  intro never
  have distinct : ∀ a b, a < b → run u a x ≠ run u b x := by
    intro a b lt eq
    let k := b-a-1
    have h : b = a+(k+1) := by unfold k; omega
    rw [h,plus] at eq
    exact never ⟨k,cancel p a _ _ eq.symm⟩
  have bound : n+1 ≤ n := by
    apply CarrierInfo.inject_bound (fun i => run u i.val x)
    intro i j e
    rcases Nat.lt_trichotomy i.val j.val with h | h | h
    · exact (distinct _ _ h e).elim
    · exact Fin.ext h
    · exact (distinct _ _ h e.symm).elim
  omega

theorem commute {g : X → X} (a : Auto f g) (n : Nat) (x : X) :
    g (run f n x) = run f n (g x) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [run,a.2,ih,run]

theorem signatureInvariant (f : X → X) : Intrinsic f (returns f) := by
  intro g a x
  funext n
  apply propext
  unfold returns
  rw [← commute a]
  exact ⟨a.1.1 _ _,congrArg g⟩

-- The time update itself is one allowed relabelling.
theorem constantAlongTime {a : X → Y} (p : Perm f) (h : Intrinsic f a)
    (k : Nat) (x : X) : a (run f k x) = a x := by
  induction k with
  | zero => rfl
  | succ k ih => rw [run,h f ⟨p,fun _ => rfl⟩,ih]

def aligned (f : X → X) (x y z w : X) :=
  ∃ i, run f i x = z ∧ run f i y = w

theorem alignment {x y z w t : X} (p : Perm f) (e : returns f x = returns f y)
    (a : aligned f x y z w) (b : aligned f x y z t) : w = t := by
  have one : ∀ i j, i ≤ j → run f i x = run f j x → run f i y = run f j y := by
    intro i j le eq
    have add : j = i+(j-i) := by omega
    rw [add,plus] at eq
    have r : returns f x (j-i) := cancel p i _ _ eq.symm
    rw [e] at r
    have ry : run f (j-i) y = y := r
    rw [add,plus,ry]
  obtain ⟨i,hi,rfl⟩ := a
  obtain ⟨j,hj,rfl⟩ := b
  rcases Nat.le_total i j with h | h
  · exact one i j h (hi.trans hj.symm)
  · exact (one j i h (hj.trans hi.symm)).symm

-- Exchange two disjoint cycles pointwise and fix their complement.
def outside (f : X → X) (x z : X) := ∀ i, run f i x ≠ z
def exchange (f : X → X) (x y z w : X) :=
  aligned f x y z w ∨ aligned f y x z w ∨ (outside f x z ∧ outside f y z ∧ w = z)

theorem exchangeAuto {x y : X} (p : Perm f) (period : ∀ z, ∃ k, run f (k+1) z = z)
    (e : returns f x = returns f y) (disj : ∀ i j, run f i x ≠ run f j y) :
    ∃ g, Auto f g ∧ g x = y := by
  classical
  have total : ∀ z, ∃ w, exchange f x y z w := by
    intro z
    by_cases a : ∃ i, run f i x = z
    · obtain ⟨i,h⟩ := a
      exact ⟨_,.inl ⟨i,h,rfl⟩⟩
    by_cases b : ∃ i, run f i y = z
    · obtain ⟨i,h⟩ := b
      exact ⟨_,.inr (.inl ⟨i,h,rfl⟩)⟩
    exact ⟨z,.inr (.inr ⟨fun i h => a ⟨i,h⟩,fun i h => b ⟨i,h⟩,rfl⟩)⟩
  have unique : ∀ z w t, exchange f x y z w → exchange f x y z t → w = t := by
    intro z w t h k
    rcases h with a|a|a <;> rcases k with b|b|b
    · exact alignment p e a b
    · obtain ⟨i,hi,_⟩ := a; obtain ⟨j,hj,_⟩ := b
      exact (disj i j (hi.trans hj.symm)).elim
    · obtain ⟨i,hi,_⟩ := a; exact (b.1 i hi).elim
    · obtain ⟨i,hi,_⟩ := a; obtain ⟨j,hj,_⟩ := b
      exact (disj j i (hj.trans hi.symm)).elim
    · exact alignment p e.symm a b
    · obtain ⟨i,hi,_⟩ := a; exact (b.2.1 i hi).elim
    · obtain ⟨i,hi,_⟩ := b; exact (a.1 i hi).elim
    · obtain ⟨i,hi,_⟩ := b; exact (a.2.1 i hi).elim
    · exact a.2.2.trans b.2.2.symm
  let g := fun z => Classical.choose (total z)
  have ok : ∀ z, exchange f x y z (g z) := fun z => Classical.choose_spec (total z)
  have inv : ∀ z, g (g z) = z := by
    intro z
    apply unique _ _ _ (ok _)
    rcases ok z with ⟨i,a,b⟩|⟨i,a,b⟩|⟨a,b,c⟩
    · exact .inr (.inl ⟨i,b,a⟩)
    · exact .inl ⟨i,b,a⟩
    · rw [c]; exact .inr (.inr ⟨a,b,rfl⟩)
  have stay : ∀ v z, outside f v z → outside f v (f z) := by
    intro v z h i eq
    cases i with
    | succ i => exact h i (p.1 _ _ eq)
    | zero =>
      obtain ⟨k,hk⟩ := period z
      change v = f z at eq
      apply h k
      rw [eq]
      rw [← commute (g:=f) (f:=f) ⟨p,fun _ => rfl⟩]
      exact hk
  refine ⟨g,⟨⟨?_,fun z => ⟨g z,inv z⟩⟩,?_⟩,unique _ _ _ (ok x) (.inl ⟨0,rfl,rfl⟩)⟩
  · intro a b eq
    exact (inv a).symm.trans ((congrArg g eq).trans (inv b))
  · intro z
    apply unique _ _ _ (ok _)
    rcases ok z with ⟨i,a,b⟩|⟨i,a,b⟩|⟨a,b,c⟩
    · exact .inl ⟨i+1,congrArg f a,congrArg f b⟩
    · exact .inr (.inl ⟨i+1,congrArg f a,congrArg f b⟩)
    · exact .inr (.inr ⟨stay _ _ a,stay _ _ b,congrArg f c⟩)

-- The signature is maximal. Every fixed-label intrinsic quantity is
-- constant on each signature class, and the signature itself is intrinsic.
theorem maximal {n : Nat} {u : Fin n → Fin n} (p : Perm u) (x y : Fin n) :
    returns u x = returns u y → ∀ a : Fin n → Y, Intrinsic u a → a x = a y := by
    intro e a ha
    by_cases meet : ∃ i j, run u i x = run u j y
    · obtain ⟨i,j,h⟩ := meet
      rw [← constantAlongTime p ha i x,← constantAlongTime p ha j y,h]
    · obtain ⟨g,ag,hg⟩ := exchangeAuto p (periodic p) e
        (fun i j eq => meet ⟨i,j,eq⟩)
      exact ((congrArg a hg).symm.trans (ha g ag x)).symm


-- With two configurations available, their relative offset is intrinsic
-- even when neither has an intrinsic phase label.
def lag (u : X → X) (x y : X) (k : Nat) := run u k x = y

theorem lagInvariant {g : X → X} (a : Auto f g) (x y : X) :
    lag f (g x) (g y) = lag f x y := by
  funext k
  apply propext
  unfold lag
  rw [← commute a]
  exact ⟨a.1.1 _ _,congrArg g⟩

theorem noFixedPhase {a : X → Y} (p : Perm f) (h : Intrinsic f a)
    (trans : ∀ x y, ∃ k, run f k x = y) : ∀ x y, a x = a y := by
  intro x y
  obtain ⟨k,rfl⟩ := trans x y
  exact (constantAlongTime p h k x).symm

-- For pairs on one orbit the time separation is complete. Changing the
-- starting state changes neither the signature nor any intrinsic comparison.
theorem lagMaximal (p : Perm f) (trans : ∀ x y, ∃ k, run f k x = y)
    (a : X → X → Y) (h : ∀ g, Auto f g → ∀ x y, a (g x) (g y) = a x y)
    (x y z w : X) (e : lag f x y = lag f z w) : a x y = a z w := by
  obtain ⟨k,hk⟩ := trans x y
  have hw : lag f z w k := by rw [← e]; exact hk
  have inv : Intrinsic f (fun u => a u (run f k u)) := by
    intro g hg u
    exact (congrArg (a (g u)) (commute hg k u).symm).trans (h g hg u _)
  have eq : a x (run f k x) = a z (run f k z) := noFixedPhase p inv trans x z
  unfold lag at hw
  rwa [hk,hw] at eq

theorem lagSeparates (trans : ∀ x y, ∃ k, run f k x = y) (x y z : X)
    (e : lag f x y = lag f x z) : y = z := by
  obtain ⟨k,hk⟩ := trans x y
  have hz : lag f x z k := by rw [← e]; exact hk
  exact hk.symm.trans hz

#print axioms lagMaximal
#print axioms lagSeparates
#print axioms plus
#print axioms cancel
#print axioms periodic
#print axioms commute
#print axioms signatureInvariant
#print axioms constantAlongTime
#print axioms alignment
#print axioms exchangeAuto
#print axioms maximal
#print axioms lagInvariant
#print axioms noFixedPhase
end Observable
