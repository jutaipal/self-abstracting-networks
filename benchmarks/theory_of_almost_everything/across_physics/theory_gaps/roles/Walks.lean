import Std

/- Difference constraints with signed integer weights. Finite vertices,
   no infinity sentinel. A walk may use an edge in either direction,
   with a potentially different cost on the reverse arc. -/
namespace Roles
variable {V : Type}
abbrev Network (V : Type) := V → V → Int → Prop

inductive Walk (A : Network V) : V → V → Int → Prop where
  | stop (x : V) : Walk A x x 0
  | extend {x y z m n} : Walk A x y m → A y z n → Walk A x z (m+n)

def Reversible (A : Network V) := ∀ x y k, A x y k → ∃ b, A y x b
def Feasible (A : Network V) := ∃ h : V → Int, ∀ x y k, A x y k → h y ≤ h x + k
def Negative (A : Network V) := ∃ x k, Walk A x x k ∧ k < 0

theorem join {A : Network V} {x y z m n} (p : Walk A x y m) (q : Walk A y z n) :
    Walk A x z (m+n) := by
  induction q with
  | stop => simpa using p
  | extend _ e ih =>
    rw [← Int.add_assoc]
    exact Walk.extend ih e

theorem back {A : Network V} (rev : Reversible A) {x y k} (p : Walk A x y k) :
    ∃ b, Walk A y x b := by
  induction p with
  | stop => exact ⟨0,.stop _⟩
  | extend _ e ih =>
    obtain ⟨v,hv⟩ := ih
    obtain ⟨w,hw⟩ := rev _ _ _ e
    exact ⟨_,join (Walk.extend (.stop _) hw) hv⟩

theorem path_bound {A : Network V} {h : V → Int}
    (valid : ∀ x y k, A x y k → h y ≤ h x + k) {x y k}
    (p : Walk A x y k) : h y ≤ h x + k := by
  induction p with
  | stop => omega
  | extend _ e ih =>
    have := valid _ _ _ e
    omega

theorem least (P : Int → Prop) (l : Int) (lower : ∀ x, P x → l ≤ x)
    (nonempty : ∃ x, P x) : ∃ x, P x ∧ ∀ y, P y → x ≤ y := by
  classical
  suffices solve : ∀ n : Nat, ∀ x, P x → x-l = (n : Int) →
      ∃ a, P a ∧ ∀ y, P y → a ≤ y by
    obtain ⟨x,h⟩ := nonempty
    have := lower x h
    exact solve (x-l).toNat x h (by omega)
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro x hx eq
    by_cases sm : ∃ y, P y ∧ y < x
    · obtain ⟨y,hy,e⟩ := sm
      have := lower y hy
      exact ih (y-l).toNat (by omega) y hy (by omega)
    · exact ⟨x,hx,fun y hy => by
        have : ¬ y < x := fun h => sm ⟨y,hy,h⟩
        omega⟩

/-- From each possible starting vertex, any one return walk
    bounds the costs of all walks to this destination. -/
theorem bounded {A : Network V} (rev : Reversible A) (safe : ¬ Negative A)
    (vs : List V) (v : V) :
    ∃ b : Int, ∀ x ∈ vs, ∀ k, Walk A x v k → b ≤ k := by
  classical
  induction vs with
  | nil => exact ⟨0,by simp⟩
  | cons x xs ih =>
    obtain ⟨b,h⟩ := ih
    by_cases conn : ∃ w, Walk A x v w
    · obtain ⟨w,hw⟩ := conn
      obtain ⟨j,hj⟩ := back rev hw
      refine ⟨min b (-j), ?_⟩
      intro z hz k p
      rcases List.mem_cons.mp hz with rfl | hz
      · have ne : ¬ k+j < 0 := fun lt => safe ⟨_,_,join p hj,lt⟩
        omega
      · have := h z hz k p
        omega
    · refine ⟨b, ?_⟩
      intro z hz k p
      rcases List.mem_cons.mp hz with rfl | hz
      · exact False.elim (conn ⟨k,p⟩)
      · exact h z hz k p

/-- A constructive witness of incompatibility is a closed walk with
    negative total cost. Disconnected components are allowed. -/
theorem difference_criterion (A : Network V) (vs : List V) (cover : ∀ x, x ∈ vs)
    (rev : Reversible A) : Feasible A ↔ ¬ Negative A := by
  constructor
  · rintro ⟨h,H⟩ ⟨x,k,p,hk⟩
    have := path_bound H p
    omega
  · intro safe
    let P (v : V) (n : Int) := ∃ x, Walk A x v n
    have dist (v : V) : ∃ n, P v n ∧ ∀ m, P v m → n ≤ m := by
      obtain ⟨b,h⟩ := bounded rev safe vs v
      apply least (P v) b
      · rintro n ⟨x,hx⟩
        exact h x (cover x) n hx
      · exact ⟨0,v,.stop v⟩
    refine ⟨fun v => Classical.choose (dist v), ?_⟩
    intro x y k a
    obtain ⟨s,p⟩ := (Classical.choose_spec (dist x)).1
    exact (Classical.choose_spec (dist y)).2 _ ⟨s,.extend p a⟩

#print axioms join
#print axioms back
#print axioms path_bound
#print axioms least
#print axioms bounded
#print axioms difference_criterion
end Roles
