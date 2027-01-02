import Std

namespace Minimum

/-- Ready (false) or fresh (true), with an integer probe length. -/
abbrev Q := Bool × Int
def bit (b : Int) (costly : Bool) (q : Q) :=
  decide (q.2 ≤ b - if q.1 && costly then 2 else 0)

/-- Alternating witnesses, ordered in BOTH coordinates.
    (ready,fresh) = (8,6),(8,8),(10,8),(10,10),...,(14,14). -/
def baseline (i : Nat) : Int := 8+2*((i/2 : Nat) : Int)
def label (i : Nat) := decide (i%2=0)
def answer (i : Nat) (q : Q) := bit (baseline i) (label i) q

theorem order (i : Nat) (q : Q) (h : answer i q = true) :
    answer (i+1) q = true := by
  obtain ⟨b,k⟩ := q
  by_cases u : i%2=0
  · have v : (i+1)%2≠0 := by omega
    cases b <;> simp [answer,bit,baseline,label,u,v] at h ⊢ <;> omega
  · have v : (i+1)%2=0 := by omega
    cases b <;> simp [answer,bit,baseline,label,u,v] at h ⊢ <;> omega

theorem flips (i : Nat) : label i ≠ label (i+1) := by
  unfold label
  by_cases h : i%2=0
  · have a : (i+1)%2 ≠ 0 := by omega
    simp [h,a]
  · have a : (i+1)%2 = 0 := by omega
    simp [h,a]

theorem inside (i : Nat) (h : i < 8) : 8 ≤ baseline i ∧ baseline i ≤ 15 := by
  unfold baseline
  omega

def weight (qs : List Q) (i : Nat) :=
  ((qs.map (answer i)).filter id).length

theorem increasing (qs : List Q) (i : Nat) :
    weight qs i ≤ weight qs (i+1) ∧
    (weight qs i = weight qs (i+1) → qs.map (answer i) = qs.map (answer (i+1))) := by
  induction qs with
  | nil => simp [weight]
  | cons q qs ih =>
    obtain ⟨le,eq⟩ := ih
    have h := order i q
    unfold weight at *
    cases a : answer i q <;> cases b : answer (i+1) q <;>
      simp [a,b] at h eq ⊢ <;> first | exact ⟨le,eq⟩ | omega | contradiction

/-- A fixed list has at most length+1 outcomes along a monotone chain. -/
theorem fixed_lower (qs : List Q) (decode : List Bool → Bool)
    (ok : ∀ i, i < 8 → decode (qs.map (answer i)) = label i) : 7 ≤ qs.length := by
  have grow (i : Nat) (h : i ≤ 7) : i ≤ weight qs i := by
    induction i with
    | zero => omega
    | succ i ih =>
      have a := ih (by omega)
      obtain ⟨b,c⟩ := increasing qs i
      have d : weight qs i ≠ weight qs (i+1) := by
        intro e
        apply flips i
        exact (ok i (by omega)).symm.trans ((congrArg decode (c e)).trans (ok (i+1) (by omega)))
      omega
  have h := grow 7 (by decide)
  have le : weight qs 7 ≤ (qs.map (answer 7)).length :=
    List.length_filter_le _ _
  rw [List.length_map] at le
  omega

/-- Each query can depend on every preceding answer. -/
inductive Tree where
  | done : Bool → Tree
  | ask : Q → Tree → Tree → Tree

open Tree

def run (b : Int) (c : Bool) : Tree → Bool
  | done v => v
  | ask q l r => if bit b c q then run b c r else run b c l

def depth : Tree → Nat
  | done _ => 0
  | ask _ l r => 1 + max (depth l) (depth r)

/-- A leaf cannot contain separated members of the ordered chain
    while skipping the intervening witnesses. -/
theorem capacity (t : Tree) (lo n : Nat)
    (ok : ∀ i, lo ≤ i → i < lo+n → run (baseline i) (label i) t = label i) :
    n ≤ 2 ^ depth t := by
  induction t generalizing lo n with
  | done v =>
    have : n ≤ 1 := by
      by_cases h : 1 < n
      · have a := ok lo (by omega) (by omega)
        have b := ok (lo+1) (by omega) (by omega)
        exact False.elim (flips lo (a.symm.trans b))
      · omega
    simpa [depth] using this
  | ask q l r left right =>
    have cut (m : Nat) : ∃ k, k ≤ m ∧
        (∀ i, lo ≤ i → i < lo+k → answer i q = false) ∧
        (∀ i, lo+k ≤ i → i < lo+m → answer i q = true) := by
      induction m with
      | zero => exact ⟨0,by omega,by intros; omega,by intros; omega⟩
      | succ m ih =>
        obtain ⟨k,hk,a,b⟩ := ih
        by_cases h : answer (lo+m) q = true
        · refine ⟨k,by omega,a,?_⟩
          intro i il iu
          by_cases hm : i=lo+m
          · exact hm.symm ▸ h
          · exact b i il (by omega)
        · have e : k=m := by
            by_cases u : k<m
            · exact False.elim (h (order (lo+m-1) q (b _ (by omega) (by omega)) |>
                fun v => by rwa [show lo+m-1+1=lo+m by omega] at v))
            · omega
          refine ⟨m+1,by omega,?_,by intros; omega⟩
          intro i il iu
          by_cases hm : i=lo+m
          · subst i; simpa using h
          · exact a _ il (by omega)
    obtain ⟨k,hk,a,b⟩ := cut n
    have x := left lo k (by
      intro i il iu
      have z := ok i il (by omega)
      have f := a i il iu
      unfold answer at f
      simpa [run,f] using z)
    have y := right (lo+k) (n-k) (by
      intro i il iu
      have z := ok i (by omega) (by omega)
      have f := b i il (by omega)
      unfold answer at f
      simpa [run,f] using z)
    have p : 2^depth l ≤ (2:Nat)^max (depth l) (depth r) :=
      Nat.pow_le_pow_right (by decide) (Nat.le_max_left _ _)
    have v : 2^depth r ≤ (2:Nat)^max (depth l) (depth r) :=
      Nat.pow_le_pow_right (by decide) (Nat.le_max_right _ _)
    simp only [depth,Nat.pow_add,Nat.pow_one]
    omega

theorem adaptive_lower (t : Tree)
    (ok : ∀ i, i < 8 → run (baseline i) (label i) t = label i) : 3 ≤ depth t := by
  have h := capacity t 0 8 (fun i _ h => ok i (by omega))
  by_cases a : depth t ≤ 2
  · have b : 2^depth t ≤ (2:Nat)^2 := Nat.pow_le_pow_right (by decide) a
    omega
  · omega

def verify (k : Int) := ask (true,k) (done true) (done false)
def three := ask (false,12)
  (ask (false,10) (verify 8) (verify 10))
  (ask (false,14) (verify 12) (verify 14))
def seven : List Q :=
  [(true,8),(false,10),(true,10),(false,12),(true,12),(false,14),(true,14)]
def oddRule (x : List Bool) := decide ((x.filter id).length % 2 = 0)

theorem upper : depth three = 3 ∧ seven.length = 7 ∧
    ∀ i : Fin 8, ∀ v : Bool,
      run (8+i.val : Int) v three = v ∧
      oddRule (seven.map (bit (8+i.val : Int) v)) = v := by decide

#print axioms order
#print axioms flips
#print axioms inside
#print axioms increasing
#print axioms fixed_lower
#print axioms capacity
#print axioms adaptive_lower
#print axioms upper
end Minimum
