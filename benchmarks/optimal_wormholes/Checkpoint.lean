import SingleGuarantee

/-! Exact integer schedules. One checkpoint costs one work unit. Each
probe uses two. A signal immediately after the first probe in a block
maximises its paid delay. -/
namespace Wormhole.Nested.Checkpoint

abbrev Plan := List Nat

def tax : Plan → Nat
  | [] => 0
  | k::ks => 1 + max (2*(k-1)) (tax ks)

def Schedule (h m : Nat) (ks : Plan) :=
  ks.sum = h ∧ ks.length ≤ m ∧ ∀ k ∈ ks, 0 < k

/-- Signal at a block's first probe, or at any later probe. Offset zero
denotes a signal after the first probe. -/
inductive Delay : Plan → Nat → Prop where
  | here {k ks i} : i < k → Delay (k::ks) (1+2*(k-1-i))
  | later {k ks t} : Delay ks t → Delay (k::ks) (1+t)

theorem upper {ks t} (h : Delay ks t) : t ≤ tax ks := by
  induction h with
  | here => rw [tax]; omega
  | later _ ih => rw [tax]; omega

theorem attained {k ks} (pos : ∀ x ∈ k::ks, 0 < x) :
    Delay (k::ks) (tax (k::ks)) := by
  induction ks generalizing k with
  | nil =>
    have hk := pos k (by simp)
    simpa [tax] using (Delay.here (ks:=[]) (i:=0) hk)
  | cons u us ih =>
    rw [tax]
    by_cases le : tax (u::us) ≤ 2*(k-1)
    · rw [Nat.max_eq_left le]
      exact .here (i:=0) (pos k (by simp))
    · rw [Nat.max_eq_right (by omega)]
      exact .later (ih (by intro x hx; exact pos x (List.mem_cons_of_mem _ hx)))

def width (r : Nat) := (r+1)/2

/-- Sum of widths for delay allowances r,r-1,...,1. -/
def triangle (r : Nat) := ((r+1)*(r+1))/4

theorem triangle_step (r : Nat) : triangle (r+1) = width (r+1) + triangle r := by
  generalize hn : r/2 = n
  have split : r = 2*n ∨ r = 2*n+1 := by omega
  rcases split with rfl|rfl <;> unfold triangle width <;>
    simp only [Nat.add_mul,Nat.mul_add,Nat.mul_assoc] <;> omega

def capacity (m r : Nat) := triangle r - triangle (r-m)

theorem cap_step (m r : Nat) :
    capacity (m+1) r = width r + capacity m (r-1) := by
  cases r with
  | zero => simp [capacity,width]
  | succ r =>
    have h : triangle (r-m) ≤ triangle r := by
      have hu := Nat.mul_le_mul (show r-m+1 ≤ r+1 by omega) (show r-m+1 ≤ r+1 by omega)
      unfold triangle
      omega
    unfold capacity
    rw [triangle_step,show r+1-(m+1)=r-m by omega,show r+1-1=r by omega]
    omega

theorem cap_zero (m : Nat) : capacity m 0 = 0 := by simp [capacity]

theorem cap_mono (m : Nat) {a b : Nat} (le : a ≤ b) : capacity m a ≤ capacity m b := by
  induction m generalizing a b with
  | zero => simp [capacity]
  | succ m ih =>
    rw [cap_step,cap_step]
    exact Nat.add_le_add (by unfold width; omega) (ih (by omega))

theorem necessary {ks : Plan} {m r : Nat} (hm : ks.length ≤ m)
    (hr : tax ks ≤ r) : ks.sum ≤ capacity m r := by
  induction ks generalizing m r with
  | nil => exact Nat.zero_le _
  | cons k ks ih =>
    cases m with
    | zero => simp at hm
    | succ m =>
      rw [tax] at hr
      rw [List.sum_cons,cap_step]
      exact Nat.add_le_add (by unfold width; omega)
        (ih (by simpa using hm) (by omega))

def pack : Nat → Nat → Nat → Plan
  | 0,_,_ => []
  | m+1,r,h =>
    if h = 0 then [] else
    let k := min h (width r)
    k :: pack m (r-1) (h-k)

theorem packed {m r h : Nat} (fits : h ≤ capacity m r) :
    Schedule h m (pack m r h) ∧ tax (pack m r h) ≤ r := by
  induction m generalizing h r with
  | zero =>
    simp [capacity] at fits
    simp [pack,Schedule,tax,fits]
  | succ m ih =>
    rw [pack]
    split
    next hz => simp [Schedule,hz,tax]
    next hn =>
      have rp : 0 < r := by
        by_cases hr : r = 0
        · rw [hr,cap_zero] at fits; omega
        · omega
      rw [cap_step] at fits
      let k := min h (width r)
      have kp : 0 < k := by unfold k width; omega
      have rem : h-k ≤ capacity m (r-1) := by unfold k; omega
      obtain ⟨⟨len,slots,pos⟩,delay⟩ := ih rem
      change Schedule h (m+1) (k :: pack m (r-1) (h-k)) ∧ tax (k :: pack m (r-1) (h-k)) ≤ r
      refine ⟨⟨?_,by simpa using slots,?_⟩,?_⟩
      · rw [List.sum_cons,len]; unfold k; omega
      · intro x hx
        rcases List.mem_cons.mp hx with rfl|tail
        · exact kp
        · exact pos x tail
      · rw [tax]
        have w : k ≤ (r+1)/2 := Nat.min_le_right ..
        omega

/-- Number of paid capacity comparisons is bounded by the fuel. -/
def locate (m h : Nat) : Nat → Nat → Nat → Nat
  | 0,lo,_ => lo
  | fuel+1,lo,hi =>
    let mid := (lo+hi)/2
    if h ≤ capacity m mid then locate m h fuel lo mid
    else locate m h fuel (mid+1) hi

theorem located {m h fuel lo hi : Nat} (range : lo ≤ hi)
    (small : hi-lo < 2^fuel) (fits : h ≤ capacity m hi)
    (below : ∀ r, h ≤ capacity m r → lo ≤ r) :
    h ≤ capacity m (locate m h fuel lo hi) ∧
    ∀ r, h ≤ capacity m r → locate m h fuel lo hi ≤ r := by
  induction fuel generalizing lo hi with
  | zero =>
    have eq : lo = hi := by simp at small; omega
    subst hi
    exact ⟨fits,below⟩
  | succ n ih =>
    rw [Nat.pow_succ] at small
    rw [locate]
    split
    next yes => exact ih (by omega) (by omega) yes below
    next no =>
      have lt : (lo+hi)/2 < hi := by
        apply Nat.lt_of_not_ge
        intro le
        exact no (Nat.le_trans fits (cap_mono m le))
      refine ih (by omega) (by omega) fits ?_
      intro r ok
      exact Nat.succ_le_of_lt (Nat.lt_of_not_ge (fun ge =>
        no (Nat.le_trans ok (cap_mono m ge))))

def plan (fuel m h : Nat) := pack m (locate m h fuel 0 (2*h)) h

theorem optimum {fuel m h : Nat} (enough : 2*h < 2^fuel) (slot : 0 < m) :
    Schedule h m (plan fuel m h) ∧
    ∀ ks, Schedule h m ks → tax (plan fuel m h) ≤ tax ks := by
  have fits : h ≤ capacity m (2*h) := by
    cases m with
    | zero => omega
    | succ m => rw [cap_step]; unfold width; omega
  obtain ⟨ok,best⟩ := located (lo:=0) (by omega) (by simpa using enough) fits
    (fun _ _ => Nat.zero_le _)
  obtain ⟨valid,bound⟩ := packed ok
  refine ⟨valid,?_⟩
  rintro ks ⟨len,count,_⟩
  exact Nat.le_trans bound (best _ (len ▸ necessary count (Nat.le_refl _)))

end Wormhole.Nested.Checkpoint
