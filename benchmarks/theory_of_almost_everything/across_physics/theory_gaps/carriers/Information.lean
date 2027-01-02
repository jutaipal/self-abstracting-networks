import Std

/- A local receiver starts with some information and receives a finite transcript.
   All distinguishable history (timing, length, control flow) counts. -/
namespace CarrierInfo

theorem inject_bound {n m : Nat} (f : Fin n → Fin m)
    (inj : ∀ i j, f i = f j → i = j) : n ≤ m := by
  induction n generalizing m with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    let last : Fin (n+1) := ⟨n,by omega⟩
    let cut := (f last).val
    let atI := fun i : Fin n => f ⟨i.val,by omega⟩
    have away (i : Fin n) : (atI i).val ≠ cut := by
      intro eq
      have h : (⟨i.val,by omega⟩ : Fin (n+1)) = last := inj _ _ (Fin.ext eq)
      have bad := congrArg Fin.val h
      simp only [last] at bad
      omega
    let g : Fin n → Fin (m-1) := fun i =>
      ⟨if (atI i).val < cut then (atI i).val else (atI i).val - 1, by
        have := away i
        have h : cut < m := (f last).isLt
        split <;> omega⟩
    have h : n ≤ m-1 := by
      apply ih g
      intro i j eq
      have e := congrArg Fin.val eq
      simp only [g] at e
      have a := away i
      have b := away j
      have same : atI i = atI j := by
        apply Fin.ext
        split at e <;> split at e <;> omega
      have eqval := congrArg (fun z : Fin (n+1) => z.val) (inj _ _ same)
      exact Fin.ext eqval
    have pos := (f last).isLt
    omega

def pack {s t : Nat} (x : Fin (2^s)) (y : Fin (2^t)) : Fin (2^(s+t)) :=
  ⟨2^t * x.val + y.val, by
    rw [Nat.pow_add, Nat.mul_comm (2^s)]
    have h := Nat.mul_le_mul_left (2^t) x.isLt
    rw [Nat.mul_succ] at h
    omega⟩

theorem unique_pack {s t : Nat} (a c : Fin (2^s)) (b d : Fin (2^t))
    (h : pack a b = pack c d) : a = c ∧ b = d := by
  have eq := congrArg Fin.val h
  simp only [pack] at eq
  have strange (x z : Fin (2^s)) (i j : Fin (2^t))
      (v : 2^t*x.val+i.val = 2^t*z.val+j.val) : z.val ≤ x.val := by
    apply Nat.le_of_not_lt
    intro lt
    have gap := Nat.mul_le_mul_left (2^t) lt
    rw [Nat.mul_succ] at gap
    omega
  have h1 := strange a c b d eq
  have h2 := strange c a d b eq.symm
  have ac : a = c := Fin.ext (by omega)
  rw [ac] at eq
  exact ⟨ac, Fin.ext (by omega)⟩

/-- Independent of the carrier material. If n desired responses are separated
    by more than twice the tolerance, there must be at least n local views. -/
theorem separated {n s t : Nat} (e : Int) (want : Fin n → Int)
    (held : Fin n → Fin (2^s)) (sent : Fin n → Fin (2^t))
    (use : Fin (2^s) → Fin (2^t) → Int)
    (apart : ∀ i j, i ≠ j → want i + 2*e < want j ∨ want j + 2*e < want i)
    (fit : ∀ i, want i - e ≤ use (held i) (sent i) ∧ use (held i) (sent i) ≤ want i + e) :
    n ≤ 2^(s+t) := by
  apply inject_bound (fun i => pack (held i) (sent i))
  intro i j same
  obtain ⟨a,b⟩ := unique_pack _ _ _ _ same
  have ok := fit i
  rw [a,b] at ok
  have ok' := fit j
  exact Classical.byContradiction (fun ne => by have := apart i j ne; omega)

/-- Reading the shift at input zero recovers the entire w-bit constant.
    Exact recovery is possible iff retained plus incoming capacity suffices.
    Repeated computation on an unchanged view cannot supply an absent bit. -/
theorem exact_cut (w s t : Nat) :
    (∃ (held : Fin (2^w) → Fin (2^s)) (sent : Fin (2^w) → Fin (2^t))
      (use : Fin (2^s) → Fin (2^t) → Nat), ∀ i, use (held i) (sent i) = i.val) ↔
    w ≤ s+t := by
  constructor
  · rintro ⟨x,y,use,h⟩
    have bound : 2^w ≤ 2^(s+t) := by
      apply inject_bound (fun i => pack (x i) (y i))
      intro i j eq
      obtain ⟨hx,hy⟩ := unique_pack _ _ _ _ eq
      apply Fin.ext
      rw [← h i,← h j,hx,hy]
    apply Nat.le_of_not_lt
    intro lt
    have p := Nat.pow_le_pow_right (n:=2) (by decide) lt
    rw [Nat.pow_succ] at p
    have z : 0 < 2^(s+t) := Nat.pow_pos (by decide)
    omega
  · intro enough
    have pos : 0 < 2^t := Nat.pow_pos (by decide)
    have high (i : Fin (2^w)) : i.val / 2^t < 2^s := by
      apply (Nat.div_lt_iff_lt_mul pos).mpr
      rw [← Nat.pow_add]
      exact Nat.lt_of_lt_of_le i.isLt (Nat.pow_le_pow_right (by decide) enough)
    exact ⟨fun i => ⟨_,high i⟩,fun i => ⟨_,Nat.mod_lt i.val pos⟩,
      fun a b => 2^t*a.val+b.val,fun i => Nat.div_add_mod i.val (2^t)⟩

#print axioms inject_bound
#print axioms unique_pack
#print axioms separated
#print axioms exact_cut
end CarrierInfo
