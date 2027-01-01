import Checkpoint

namespace Wormhole.Nested.Checkpoint

theorem cap_slots (r : Nat) {a b : Nat} (le : a ≤ b) : capacity a r ≤ capacity b r := by
  have h := Nat.mul_le_mul (show r-b+1 ≤ r-a+1 by omega) (show r-b+1 ≤ r-a+1 by omega)
  unfold capacity triangle
  omega

def countSearch (r h : Nat) : Nat → Nat → Nat → Nat
  | 0,lo,_ => lo
  | fuel+1,lo,hi =>
    let mid := (lo+hi)/2
    if h ≤ capacity mid r then countSearch r h fuel lo mid
    else countSearch r h fuel (mid+1) hi

theorem count_least {r h fuel lo hi : Nat} (range : lo ≤ hi)
    (small : hi-lo < 2^fuel) (fits : h ≤ capacity hi r)
    (below : ∀ m, h ≤ capacity m r → lo ≤ m) :
    h ≤ capacity (countSearch r h fuel lo hi) r ∧
    ∀ m, h ≤ capacity m r → countSearch r h fuel lo hi ≤ m := by
  induction fuel generalizing lo hi with
  | zero =>
    have eq : lo = hi := by simp at small; omega
    subst hi
    exact ⟨fits,below⟩
  | succ n ih =>
    rw [Nat.pow_succ] at small
    rw [countSearch]
    split
    next yes => exact ih (by omega) (by omega) yes below
    next no =>
      have lt : (lo+hi)/2 < hi := by
        apply Nat.lt_of_not_ge
        intro le
        exact no (Nat.le_trans fits (cap_slots r le))
      refine ih (by omega) (by omega) fits ?_
      intro m ok
      exact Nat.succ_le_of_lt (Nat.lt_of_not_ge (fun ge =>
        no (Nat.le_trans ok (cap_slots r ge))))

/-- r is the remaining delay allowance, n the number of checks,
h the remaining number of probes. No list of future blocks is needed. -/
structure Cursor where
  r : Nat
  n : Nat
  h : Nat
  deriving Repr

def choose (fuel m h : Nat) : Cursor :=
  let r := locate m h fuel 0 (2*h)
  ⟨r,countSearch r h fuel 0 m,h⟩

def blocks (z : Cursor) := pack z.n z.r z.h

def headSize (z : Cursor) := min z.h (width z.r)

def tail (z : Cursor) : Cursor := ⟨z.r-1,z.n-1,z.h-headSize z⟩

def Exact (z : Cursor) :=
  (blocks z).length = z.n ∧ (blocks z).sum = z.h ∧ ∀ k ∈ blocks z, 0 < k

theorem chosen {fuel m h : Nat} (enough : 2*h < 2^fuel) (slot : 0 < m) (lim : m ≤ h) :
    let z := choose fuel m h
    Exact z ∧ Schedule h m (blocks z) ∧ ∀ ks, Schedule h m ks →
      tax (blocks z) ≤ tax ks ∧ (tax ks = tax (blocks z) → z.n ≤ ks.length) := by
  have fits : h ≤ capacity m (2*h) := by
    cases m with
    | zero => omega
    | succ m => rw [cap_step]; unfold width; omega
  obtain ⟨ok,best⟩ := located (lo:=0) (Nat.zero_le _) (by simpa using enough) fits
    (fun _ _ => Nat.zero_le _)
  obtain ⟨cover,fewest⟩ := count_least (fuel:=fuel) (lo:=0) (Nat.zero_le _) (by omega) ok
    (fun _ _ => Nat.zero_le _)
  obtain ⟨⟨len,cnt,pos⟩,bound⟩ := packed cover
  have reverse := fewest _ (len ▸ necessary (Nat.le_refl _) bound)
  have eq := Nat.le_antisymm cnt reverse
  refine ⟨⟨eq,len,pos⟩,⟨len,Nat.le_trans cnt (fewest _ ok),pos⟩,?_⟩
  rintro ks ⟨sum,count,_⟩
  refine ⟨Nat.le_trans bound (best _ (sum ▸ necessary count (Nat.le_refl _))),?_⟩
  intro tie
  have h0 := necessary (Nat.le_refl _) (Nat.le_trans (Nat.le_of_eq tie) bound)
  exact fewest _ (Nat.le_trans (Nat.le_of_eq sum.symm) h0)

theorem unfold_blocks {z : Cursor} (h : Exact z) (nz : z.h ≠ 0) :
    blocks z = headSize z :: blocks (tail z) := by
  obtain ⟨len,sum,_⟩ := h
  rcases z with ⟨r,n,x⟩
  cases n with
  | zero =>
    change [].sum = x at sum
    exact False.elim (nz sum.symm)
  | succ n =>
    change x ≠ 0 at nz
    simp [blocks,pack,nz,headSize,tail]

theorem shrink {z : Cursor} (h : Exact z) (nz : z.h ≠ 0) :
    Exact (tail z) ∧ 0 < headSize z ∧ z.n = (tail z).n+1 ∧ z.h = (tail z).h+headSize z := by
  have eq := unfold_blocks h nz
  obtain ⟨len,sum,pos⟩ := h
  rw [eq,List.length_cons] at len
  rw [eq,List.sum_cons] at sum
  rw [eq] at pos
  have n : z.n = (tail z).n+1 := by simp only [tail]; omega
  have k := pos _ (List.mem_cons_self ..)
  have size : z.h = (tail z).h + headSize z := by simp only [tail]; omega
  exact ⟨⟨by omega,by omega,fun j hj => pos j (List.mem_cons_of_mem _ hj)⟩,k,n,size⟩

theorem done {z : Cursor} (hz : z.h = 0) : blocks z = [] := by
  unfold blocks
  rw [hz]
  cases z.n <;> simp [pack]

end Wormhole.Nested.Checkpoint
