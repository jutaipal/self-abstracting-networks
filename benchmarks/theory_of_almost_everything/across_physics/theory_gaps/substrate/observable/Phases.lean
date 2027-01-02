import Std
namespace Phases

-- Number an orbit temporarily by elapsed time from any starting point.
-- Only sameness of labels is observable. A valid partition is an
-- equivalence respecting one-step evolution and the N-step return.
structure Closed (N : Nat) (R : Nat → Nat → Prop) : Prop where
  refl : ∀ i, R i i
  symm : ∀ {i j}, R i j → R j i
  trans : ∀ {i j k}, R i j → R j k → R i k
  next : ∀ {i j}, R i j → R (i+1) (j+1)
  loop : R 0 N

variable {N : Nat} {R : Nat → Nat → Prop}
theorem shift (c : Closed N R) {i j : Nat} (eq : R i j) (k : Nat) :
    R (i+k) (j+k) := by
  induction k with
  | zero => exact eq
  | succ k ih => exact c.next ih

theorem repeatFrom (c : Closed N R) {d : Nat} (h : R 0 d) (i a : Nat) :
    R i (i+d*a) := by
  induction a with
  | zero => simpa using c.refl i
  | succ a ih =>
    have b := shift c h (i+d*a)
    rw [Nat.zero_add,Nat.add_comm d] at b
    rw [Nat.mul_succ,← Nat.add_assoc]
    exact c.trans ih b

theorem reduce (c : Closed N R) {d : Nat} (h : R 0 d) (i : Nat) :
    R (i%d) i := by
  have eq := repeatFrom c h (i%d) (i/d)
  rwa [Nat.mod_add_div] at eq

theorem difference (c : Closed N R) {i j : Nat} (eq : R i j) (le : i ≤ j)
    (bound : j ≤ N) : R 0 (j-i) := by
  have h := shift c eq (N-i)
  rw [show i+(N-i) = N by omega,show j+(N-i) = N+(j-i) by omega] at h
  have b := shift c c.loop (j-i)
  rw [Nat.zero_add] at b
  exact c.trans c.loop (c.trans h (c.symm b))

theorem least (R : Nat → Nat → Prop) (n : Nat) (pos : 0 < n) (loop : R 0 n) :
    ∃ d, 0 < d ∧ d ≤ n ∧ R 0 d ∧ ∀ k, 0 < k → k < d → ¬ R 0 k := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases h : ∃ k, 0 < k ∧ k < n ∧ R 0 k
    · obtain ⟨k,a,b,e⟩ := h
      obtain ⟨d,p,l,r,m⟩ := ih k b a e
      exact ⟨d,p,by omega,r,m⟩
    · exact ⟨n,pos,Nat.le_refl _,loop,fun k a b e => h ⟨k,a,b,e⟩⟩

-- Every autonomous partition is exactly congruence modulo a divisor.
theorem classify (positive : 0 < N) (c : Closed N R) :
    ∃ d, 0 < d ∧ d ∣ N ∧ ∀ i j, R i j ↔ i%d = j%d := by
  obtain ⟨d,pos,dn,h,m⟩ := least R N positive c.loop
  have different : ∀ i j, i < j → j < d → ¬ R i j := by
    intro i j lt jd e
    exact m (j-i) (by omega) (by omega) (difference c e (by omega) (by omega))
  have eq : ∀ i j, R i j ↔ i%d = j%d := by
    intro i j
    have a := reduce c h i
    have b := reduce c h j
    constructor
    · intro e
      have k := c.trans a (c.trans e (c.symm b))
      rcases Nat.lt_trichotomy (i%d) (j%d) with l|l|l
      · exact (different _ _ l (Nat.mod_lt j pos) k).elim
      · exact l
      · exact (different _ _ l (Nat.mod_lt i pos) (c.symm k)).elim
    · intro e
      rw [e] at a
      exact c.trans (c.symm a) b
  have r := (eq 0 N).mp c.loop
  rw [Nat.zero_mod] at r
  exact ⟨d,pos,Nat.dvd_of_mod_eq_zero r.symm,eq⟩

theorem realize {d : Nat} (div : d ∣ N) :
    Closed N (fun i j => i%d = j%d) := by
  refine ⟨fun _ => rfl,fun h => h.symm,fun h k => h.trans k,?_,?_⟩
  · intro i j h
    change i%d = j%d at h
    change (i+1)%d = (j+1)%d
    rw [Nat.add_mod i 1 d,Nat.add_mod j 1 d,h]
  · exact (Nat.zero_mod d).trans (Nat.mod_eq_zero_of_dvd div).symm

-- The same 256-cycle has admissible lossless-with-detail groupings
-- into 64, 32 and 16 classes (4, 8 and 16 positions per class).
theorem sameWorld :
    Closed 256 (fun i j => i%64 = j%64) ∧
    Closed 256 (fun i j => i%32 = j%32) ∧
    Closed 256 (fun i j => i%16 = j%16) :=
  ⟨realize (by decide),realize (by decide),realize (by decide)⟩

theorem recover (i d : Nat) : i%d + d*(i/d) = i := Nat.mod_add_div i d

-- Exactly k fine phases above each coarse phase. The second coordinate
-- remembers the extra information, in any choice of origin.
theorem fibre {d k : Nat} (hd : 0 < d) (a : Fin d) (b : Fin k) :
    a.val + d*b.val < d*k ∧
    (a.val + d*b.val)%d = a.val ∧ (a.val + d*b.val)/d = b.val := by
  have h := Nat.mul_le_mul_left d b.isLt
  rw [Nat.mul_succ] at h
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt a.isLt,
      Nat.add_mul_div_left _ _ hd, Nat.div_eq_of_lt a.isLt, Nat.zero_add]
  exact ⟨by omega, rfl, rfl⟩

theorem indexBound {i d k : Nat} (hd : 0 < d) (h : i < d*k) : i/d < k :=
  (Nat.div_lt_iff_lt_mul hd).mpr (by rw [Nat.mul_comm]; exact h)

-- Under classify, the order of refinement is precisely divisibility.
theorem refines (d e : Nat) :
    (∀ i j, i%e = j%e → i%d = j%d) ↔ d ∣ e := by
  constructor
  · intro h
    exact Nat.dvd_of_mod_eq_zero ((h e 0 (by simp)).trans (Nat.zero_mod d))
  · intro div i j h
    rw [← Nat.mod_mod_of_dvd i div, ← Nat.mod_mod_of_dvd j div, h]

-- If d*k divides the period then every intermediate e below does too.
def Intermediate (d k : Nat) :=
  ∃ e, d < e ∧ e < d*k ∧ d ∣ e ∧ e ∣ d*k

theorem factor {d k : Nat} (hd : 0 < d) :
    Intermediate d k ↔ ∃ r, 1 < r ∧ r < k ∧ r ∣ k := by
  constructor
  · rintro ⟨e,lo,hi,⟨r,rfl⟩,⟨b,h⟩⟩
    rw [Nat.mul_assoc] at h
    exact ⟨r, Nat.lt_of_mul_lt_mul_left (by simpa using lo : d*1 < d*r),
      Nat.lt_of_mul_lt_mul_left hi, b, Nat.eq_of_mul_eq_mul_left hd h⟩
  · rintro ⟨r,lo,hi,div⟩
    have h := Nat.mul_lt_mul_of_pos_left lo hd
    rw [Nat.mul_one] at h
    exact ⟨d*r, h, Nat.mul_lt_mul_of_pos_left hi hd,
      Nat.dvd_mul_right d r, Nat.mul_dvd_mul_left d div⟩

theorem eightSplits {d : Nat} (hd : 0 < d) : Intermediate d 8 :=
  (factor hd).mpr ⟨2, by decide, by decide, by decide⟩

#print axioms fibre
#print axioms indexBound
#print axioms refines
#print axioms factor
#print axioms eightSplits
#print axioms shift
#print axioms repeatFrom
#print axioms reduce
#print axioms difference
#print axioms least
#print axioms classify
#print axioms realize
#print axioms sameWorld
#print axioms recover
end Phases
