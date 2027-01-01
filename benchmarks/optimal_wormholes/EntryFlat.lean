import SingleController

/-! During the paid decision pass, compare a literal and a newly fitted
unretained leaf at each row. The fallback is a term in the previous grammar. -/
namespace Wormhole.Nested.Entry
open Wormhole.Synthesis Wormhole.Nested.Stop

def rawPrice (d : Problem) (p : Price) :=
  p.bits * (2 + 8*(d.width-1))

def leafPrice (d : Problem) (p : Price) (x : Body) :=
  p.bits * (2 + bodyBits d.width x) + p.work * (1+d.buildExtra)

def takeLeaf (d : Problem) (p : Price) (r : Row) :=
  let x := derive d.e [r]
  check d.width d.e [r] x && decide (leafPrice d p x < rawPrice d p)

def bestRow (d : Problem) (p : Price) (r : Row) :=
  if takeLeaf d p r then leafPrice d p (derive d.e [r]) else rawPrice d p

def flags (d : Problem) (p : Price) := d.data.map (takeLeaf d p)

theorem row_literal (d : Problem) (p : Price) (r : Row) :
    bestRow d p r ≤ rawPrice d p := by
  unfold bestRow
  split
  next h =>
    have lt : leafPrice d p (derive d.e [r]) < rawPrice d p :=
      of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
    exact Nat.le_of_lt lt
  · exact Nat.le_refl _

theorem row_leaf {d : Problem} (p : Price) {r x} (ok : Fits d.width d.e [r] x) :
    bestRow d p r ≤ leafPrice d p x := by
  have lo : leafPrice d p (derive d.e [r]) ≤ leafPrice d p x :=
    Nat.add_le_add_right (Nat.mul_le_mul_left _ (Nat.add_le_add_left (body_min ok) _)) _
  have yes := check_iff.mpr (synthesis_iff.mpr ⟨_,ok⟩)
  unfold bestRow
  split
  · exact lo
  next h =>
    simp [takeLeaf,yes] at h
    exact Nat.le_trans h lo

def labels : Nat → Mask → Tape
  | _,[] => []
  | i,false::xs => none :: labels i xs
  | i,true::xs => some i :: labels (i+1) xs

def price (d : Problem) (p : Price) (f : Curves) : Nat → Mask → Nat
  | _,[] => 0
  | i,false::xs => rawPrice d p + price d p f i xs
  | i,true::xs => leafPrice d p (f i) + price d p f (i+1) xs

def Sound (d : Problem) (i : Nat) (xs : Mask) (rows : List Row) (f : Curves) :=
  ∀ j r, (some j,r) ∈ (labels i xs).zip rows → Fits d.width d.e [r] (f j)

theorem label_length (i : Nat) (xs : Mask) : (labels i xs).length = xs.length := by
  induction xs generalizing i with
  | nil => rfl
  | cons b xs ih => cases b <;> simp [labels,ih]

theorem label_index {i j : Nat} {xs : Mask} (mem : some j ∈ labels i xs) : i ≤ j := by
  induction xs generalizing i with
  | nil => contradiction
  | cons b xs ih =>
    cases b with
    | false =>
      simp [labels] at mem
      exact ih mem
    | true =>
      simp [labels] at mem
      rcases mem with eq|tail
      · omega
      · have := ih tail; omega

theorem attainable (d : Problem) (p : Price) (i : Nat) (rows : List Row) :
    ∃ f, Sound d i (rows.map (takeLeaf d p)) rows f ∧
      price d p f i (rows.map (takeLeaf d p)) = (rows.map (bestRow d p)).sum := by
  induction rows generalizing i with
  | nil => exact ⟨fun _ _ => 0,by simp [Sound],rfl⟩
  | cons r rs ih =>
    rw [List.map_cons,List.map_cons,List.sum_cons]
    cases yes : takeLeaf d p r with
    | false =>
      obtain ⟨f,h,b⟩ := ih i
      refine ⟨f,?_,by simp [price,b,bestRow,yes]⟩
      intro j row mem
      simp [labels] at mem
      exact h j row mem
    | true =>
      obtain ⟨f,h,b⟩ := ih (i+1)
      let g : Curves := fun k => if k = i then derive d.e [r] else f k
      have agree : ∀ k, i < k → g k = f k := by
        intro k lt
        simp [g,show k ≠ i by omega]
      have tail : ∀ (ys : Mask) (k : Nat), i < k → price d p g k ys = price d p f k ys := by
        intro ys
        induction ys with
        | nil => intros; rfl
        | cons bit ys ht =>
          intro k lt
          cases bit with
          | false => simp only [price,ht k lt]
          | true => simp only [price,agree k lt,ht (k+1) (by omega)]
      refine ⟨g,?_,?_⟩
      · intro j row mem
        simp only [labels,List.zip_cons_cons,List.mem_cons] at mem
        rcases mem with eq|later
        · cases eq
          have ok := check_iff.mp (Bool.and_eq_true_iff.mp yes).1
          simpa [g] using ok
        · have index := label_index (List.of_mem_zip later).1
          rw [agree j (by omega)]
          exact h j row later
      · rw [price,tail _ _ (by omega),b]
        simp [bestRow,yes,g]

theorem least {d : Problem} (p : Price) {i xs rows f}
    (len : (xs : Mask).length = (rows : List Row).length) (ok : Sound d i xs rows f) :
    (rows.map (bestRow d p)).sum ≤ price d p f i xs := by
  induction xs generalizing i rows with
  | nil => cases rows <;> simp_all [price]
  | cons b xs ih =>
    cases rows with
    | nil => simp at len
    | cons r rs =>
      simp only [List.map_cons,List.sum_cons]
      simp at len
      cases b with
      | false =>
        apply Nat.add_le_add (row_literal d p r)
        exact ih len (fun j x hx => ok j x (by simp only [labels,List.zip_cons_cons]; exact List.mem_cons_of_mem _ hx))
      | true =>
        apply Nat.add_le_add (row_leaf p (ok i r (by simp [labels])))
        exact ih len (fun j x hx => ok j x (by simp only [labels,List.zip_cons_cons]; exact List.mem_cons_of_mem _ hx))

end Wormhole.Nested.Entry
