import Flat

/-!
Stress-test the lower bound in a larger class. The left word may produce
any k-bit signature. Even an unrestricted reader that also sees the entire
right word cannot recognise equality unless those signatures are distinct.
No such free reader is admitted in the prefix-code tournament.
-/
namespace NonNested

def push (b : Bool) {n : Nat} (x : Word n) : Word (n+1) :=
  Fin.cases (motive := fun _ => Bool) b x

def words : (n : Nat) → List (Word n)
  | 0 => [fun i => Fin.elim0 i]
  | n+1 => (words n).map (push false) ++ (words n).map (push true)

theorem push_injective {n : Nat} (b : Bool) {x y : Word n}
    (h : push b x = push b y) : x = y := by
  funext i
  have hi := congrFun h i.succ
  simpa [push] using hi

theorem words_count (n : Nat) : (words n).length = 2^n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [words,ih,Nat.pow_succ,Nat.mul_two]

theorem words_nodup (n : Nat) : (words n).Nodup := by
  induction n with
  | zero => simp [words]
  | succ n ih =>
    rw [words]
    apply List.pairwise_append.mpr
    refine ⟨List.Pairwise.map (push false) (fun x y ne eq => ne (push_injective _ eq)) ih,
            List.Pairwise.map (push true) (fun x y ne eq => ne (push_injective _ eq)) ih,?_⟩
    intro x hx y hy h
    obtain ⟨u,_,rfl⟩ := List.mem_map.mp hx
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hy
    exact Bool.false_ne_true (congrFun h 0)

theorem words_all (n : Nat) (x : Word n) : x ∈ words n := by
  induction n with
  | zero =>
    apply List.mem_singleton.mpr
    funext i
    exact Fin.elim0 i
  | succ n ih =>
    let tail := fun i : Fin n => x i.succ
    have eq : push (x 0) tail = x := by
      funext i
      refine Fin.cases ?_ (fun j => ?_) i
      · rfl
      · simp [push,tail]
    have h : x ∈ (words n).map (push (x 0)) := List.mem_map.mpr ⟨tail,ih tail,eq⟩
    rw [words,List.mem_append]
    cases e : x 0
    · exact Or.inl (by simpa only [e] using h)
    · exact Or.inr (by simpa only [e] using h)

/-- Even with arbitrary pooling into k bits and any subsequent computation,
    at least 2^n - 2^k left-hand words must have a wrong answer somewhere.
    'ok' can mark any set of rows certified correct on all right-hand words. -/
theorem row_bound {n k : Nat} (encode : Word n → Word k)
    (read : Word k → Word n → Bool) (ok : Word n → Bool)
    (sound : ∀ x, ok x = true → ∀ y, read (encode x) y = true ↔ x = y) :
    2^n ≤ 2^k + ((words n).filter fun x => !(ok x)).length := by
  have unique : (((words n).filter ok).map encode).Nodup := by
    apply List.pairwise_map.mpr
    have nd := (words_nodup n).sublist (List.filter_sublist (p := ok) (words n))
    apply List.Pairwise.imp_of_mem _ nd
    intro x y hx hy ne eq
    have h := (sound x (List.mem_filter.mp hx).2 x).mpr rfl
    rw [eq] at h
    exact ne ((sound y (List.mem_filter.mp hy).2 x).mp h).symm
  have bound := OriginalSplit.subset_bound unique (ys := words k) (fun i _ => words_all k i)
  rw [List.length_map,words_count] at bound
  have count := OriginalSplit.split_count (words n) ok
  rw [words_count] at count
  omega

theorem channel_lower {n k : Nat} (encode : Word n → Word k)
    (read : Word k → Word n → Bool)
    (exactly : ∀ x y, read (encode x) y = true ↔ x = y) : n ≤ k := by
  have h := row_bound encode read (fun _ => true) (fun x _ => exactly x)
  have no : (words n).filter (fun _ => false) = [] := by
    generalize words n = l
    induction l with
    | nil => rfl
    | cons a l ih => simp [ih]
  have le : 2^n ≤ 2^k := by simpa [no] using h
  by_cases p : n ≤ k
  · exact p
  · exact False.elim (Nat.not_lt_of_le le (Nat.pow_lt_pow_of_lt (by decide) (by omega)))

end NonNested
