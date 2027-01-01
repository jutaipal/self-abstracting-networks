import Std

/- Two theories specify an integer prediction and a nonnegative error
   radius for each measurement. Repeated settings are separate readings.
   No independence or prior distribution is required. -/
namespace Discrimination

structure Reading where
  left : Int
  right : Int
  e : Nat

def Reading.goodL (x : Reading) (r : Int) : Prop :=
  x.left - x.e ≤ r ∧ r ≤ x.left + x.e
def Reading.goodR (x : Reading) (r : Int) : Prop :=
  x.right - x.e ≤ r ∧ r ≤ x.right + x.e

def far (x : Reading) : Prop :=
  x.left + x.e < x.right - x.e ∨ x.right + x.e < x.left - x.e

instance (x : Reading) : Decidable (far x) := by unfold far; infer_instance

def count : List Reading → Nat
  | [] => 0
  | x :: xs => (if far x then 1 else 0) + count xs

/-- A transcript is allowed under both hypotheses if on each side only
    the readings charged to that side's budget may escape its interval. -/
def Allowed : List Reading → List Int → Nat → Nat → Prop
  | [], [], _, _ => True
  | x::xs, r::rs, a, b =>
      ∃ l h : Nat, (x.goodL r ∨ 1 ≤ l) ∧ (x.goodR r ∨ 1 ≤ h) ∧
        l ≤ a ∧ h ≤ b ∧ Allowed xs rs (a-l) (b-h)
  | _, _, _, _ => False

theorem separated (x : Reading) (r : Int) (hf : far x)
    (hl : x.goodL r) (hr : x.goodR r) : False := by
  unfold far at hf
  unfold Reading.goodL at hl
  unfold Reading.goodR at hr
  omega

theorem meet (x : Reading) (h : ¬far x) :
    ∃ r, x.goodL r ∧ x.goodR r := by
  refine ⟨max (x.left-x.e) (x.right-x.e), ?_⟩
  unfold far at h
  unfold Reading.goodL Reading.goodR
  constructor <;> constructor <;> omega

theorem necessary {xs : List Reading} {rs : List Int} {a b : Nat}
    (ok : Allowed xs rs a b) : count xs ≤ a+b := by
  induction xs generalizing rs a b with
  | nil => simp [count]
  | cons x xs ih =>
    cases rs with
    | nil => simp [Allowed] at ok
    | cons r rs =>
      obtain ⟨l,h,hl,hr,bl,bh,rest⟩ := ok
      have t := ih rest
      simp only [count]
      split
      · rename_i bad
        rcases hl with left | left
        · rcases hr with right | right
          · exact False.elim (separated x r bad left right)
          · omega
        · omega
      · omega

/-- Construct a common transcript by assigning separated channels to
    the first budget until it runs out, then to the second. -/
theorem sufficient {xs : List Reading} {a b : Nat}
    (small : count xs ≤ a+b) : ∃ rs, Allowed xs rs a b := by
  induction xs generalizing a b with
  | nil => exact ⟨[],True.intro⟩
  | cons x xs ih =>
    simp only [count] at small
    split at small
    · by_cases avail : 1 ≤ a
      · obtain ⟨rs,rest⟩ := ih (a:=a-1) (b:=b) (by omega)
        have ok : x.goodR x.right := by unfold Reading.goodR; constructor <;> omega
        exact ⟨x.right::rs,1,0,.inr (by decide),.inl ok,avail,Nat.zero_le _,rest⟩
      · obtain ⟨rs,rest⟩ := ih (a:=a) (b:=b-1) (by omega)
        have ok : x.goodL x.left := by unfold Reading.goodL; constructor <;> omega
        exact ⟨x.left::rs,0,1,.inl ok,.inr (by decide),Nat.zero_le _,by omega,rest⟩
    · rename_i h
      obtain ⟨r,l,r'⟩ := meet x h
      obtain ⟨rs,rest⟩ := ih (a:=a) (b:=b) (by omega)
      exact ⟨r::rs,0,0,.inl l,.inl r',Nat.zero_le _,Nat.zero_le _,rest⟩

theorem robust_iff (xs : List Reading) (a b : Nat) :
    (¬∃ rs, Allowed xs rs a b) ↔ a+b < count xs := by
  constructor
  · intro h
    by_cases k : count xs ≤ a+b
    · exact False.elim (h (sufficient k))
    · omega
  · rintro h ⟨rs,ok⟩
    have := necessary ok
    omega

/-- Vary the nuisance parameters independently on the two sides. -/
theorem family_iff {A B : Type} (test : A → B → List Reading) (k : Nat) :
    (∀ a b, ¬∃ rs, Allowed (test a b) rs k k) ↔
    (∀ a b, 2*k < count (test a b)) := by
  simp only [robust_iff, Nat.two_mul]

/-- If every two readings can be aligned by nuisance choices, four
    readings never guarantee detection in the presence of one bad datum. -/
theorem four_insufficient (x y z w : Reading) (hx : ¬far x) (hy : ¬far y) :
    ∃ rs, Allowed [x,y,z,w] rs 1 1 := by
  apply sufficient
  simp only [count, if_neg hx, if_neg hy]
  split <;> split <;> omega

/-- This contrast cancels a common offset and a term proportional to the
    reference. Integers may be rescaled by a common denominator. -/
def contrast (x y z u v w : Int) : Int :=
  x*(v-w) - y*(u-w) + z*(u-v)

theorem affine_cancel (x y z u v w a b : Int) :
    contrast x y z (u+a+b*x) (v+a+b*y) (w+a+b*z) = contrast x y z u v w := by
  have swap (p q : Int) : p*(b*q) = q*(b*p) := by ac_rfl
  unfold contrast
  simp only [Int.mul_add,Int.mul_sub]
  rw [swap x y,swap x z,swap y z]
  omega

#print axioms separated
#print axioms meet
#print axioms necessary
#print axioms sufficient
#print axioms robust_iff
#print axioms family_iff
#print axioms four_insufficient
#print axioms affine_cancel
end Discrimination
