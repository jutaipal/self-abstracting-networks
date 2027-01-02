import Information

namespace Capacity

-- Complete recovery given a recursively coarsened state and separately kept detail.
def Recovers {X : Type} (Q : X → X) (bits : Nat) :=
  ∃ send : X → Fin (2^bits), ∃ read : X → Fin (2^bits) → X,
    ∀ x, read (Q x) (send x) = x

def level {X : Type} (Q : X → X) : Nat → X → X
  | 0, x => x
  | k+1, x => level Q k (Q x)

theorem compose {X : Type} {Q : X → X} {b : Nat} (ok : Recovers Q b) (k : Nat) :
    Recovers (level Q k) (b*k) := by
  induction k with
  | zero => exact ⟨fun _ => ⟨0, by simp⟩, fun x _ => x, fun _ => rfl⟩
  | succ k ih =>
    rw [Nat.mul_succ]
    obtain ⟨send,read,hr⟩ := ok
    obtain ⟨sendK,readK,hk⟩ := ih
    let code (x : X) := CarrierInfo.pack (sendK (Q x)) (send x)
    have inj : ∀ x z, level Q (k+1) x = level Q (k+1) z → code x = code z → x = z := by
      intro x z hm hc
      obtain ⟨h₁,h₂⟩ := CarrierInfo.unique_pack _ _ _ _ hc
      have eq : Q x = Q z := by
        change level Q k (Q x) = level Q k (Q z) at hm
        calc
          Q x = readK (level Q k (Q x)) (sendK (Q x)) := (hk _).symm
          _ = Q z := by rw [hm,h₁,hk]
      calc
        x = read (Q x) (send x) := (hr x).symm
        _ = z := by rw [eq,h₂,hr]
    classical
    let possible (y : X) (w : Fin (2^(b*k+b))) :=
      ∃ x, level Q (k+1) x = y ∧ code x = w
    refine ⟨code, fun y w => if h : possible y w then Classical.choose h else y, ?_⟩
    intro x
    have h : possible (level Q (k+1) x) (code x) := ⟨x,rfl,rfl⟩
    simp only [dif_pos h]
    exact inj _ x (Classical.choose_spec h).1 (Classical.choose_spec h).2

-- M possible coarse outputs for N distinct states. No spatial structure.
theorem capacity {X : Type} {Q : X → X} {b N M : Nat}
    (ok : Recovers Q b) (points : Fin N → X)
    (distinct : ∀ i j, points i = points j → i = j)
    (index : Fin N → Fin M)
    (coarse : ∀ i j, index i = index j → Q (points i) = Q (points j)) :
    N ≤ M * 2^b := by
  obtain ⟨send,read,restore⟩ := ok
  let f : Fin N → Fin (M * 2^b) := fun i =>
    ⟨(index i).val * 2^b + (send (points i)).val, by
      have step := Nat.mul_le_mul_right (2^b) (show (index i).val + 1 ≤ M from (index i).isLt)
      rw [Nat.succ_mul] at step
      omega⟩
  apply CarrierInfo.inject_bound f
  intro i j e
  have same := congrArg Fin.val e
  simp only [f] at same
  have bound (x z : Fin M) (a c : Fin (2^b))
      (eq : x.val * 2^b + a.val = z.val * 2^b + c.val) : z.val ≤ x.val := by
    apply Nat.le_of_not_gt
    intro lt
    have p := Nat.mul_le_mul_right (2^b) lt
    rw [Nat.succ_mul] at p
    omega
  have v := bound _ _ _ _ same
  have w := bound _ _ _ _ same.symm
  have hi : index i = index j := Fin.ext (by omega)
  rw [hi] at same
  have hs : send (points i) = send (points j) := Fin.ext (by omega)
  apply distinct
  calc
    points i = read (Q (points i)) (send (points i)) := (restore _).symm
    _ = points j := by rw [coarse _ _ hi,hs,restore]

theorem growth {X : Type} {Q : X → X} {b N M : Nat} (ok : Recovers Q b) (k : Nat)
    (points : Fin N → X) (distinct : ∀ i j, points i = points j → i = j)
    (index : Fin N → Fin M)
    (coarse : ∀ i j, index i = index j → level Q k (points i) = level Q k (points j)) :
    N ≤ M * 2^(b*k) :=
  capacity (compose ok k) points distinct index coarse

-- Pricing the solver itself, separately from any history or residual payload.
theorem reuse (shared binding patch m : Nat) (le : binding ≤ patch) :
    shared + m * binding < m * patch ↔ shared < m * (patch - binding) := by
  have eq : m * (patch - binding) + m * binding = m * patch := by
    rw [← Nat.mul_add, Nat.sub_add_cancel le]
  omega

#print axioms compose
#print axioms capacity
#print axioms growth
#print axioms reuse
end Capacity
