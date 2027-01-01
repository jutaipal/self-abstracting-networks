import Split

/-!
Strict flat semantics and a larger syntax for the charged comparison.
All laws apply to the same inputs. No selector or table of per-row labels.
-/
namespace NonNested

abbrev Word (n : Nat) := Fin n → Bool

inductive Op where
  | both | either | different

def Op.run : Op → Bool → Bool → Bool
  | .both => Bool.and
  | .either => Bool.or
  | .different => Bool.xor

/-- Only an atom can inspect data. It compares two raw coordinates. -/
inductive Term (n : Nat) where
  | atom (i j : Fin n)
  | gate (op : Op) (l r : Term n)

/-- Every entry is evaluated on every pair. All must accept. -/
inductive Book (n : Nat) where
  | last (a : Term n)
  | more (a : Term n) (tail : Book n)

variable {n : Nat}

def Term.primitive : Term n → Prop
  | .atom .. => True
  | .gate .. => False

def Book.flat : Book n → Prop
  | .last a => a.primitive
  | .more a b => a.primitive ∧ b.flat

def Term.eval (x y : Word n) : Term n → Bool
  | .atom i j => x i == y j
  | .gate op a b => op.run (a.eval x y) (b.eval x y)

def Book.eval (x y : Word n) : Book n → Bool
  | .last a => a.eval x y
  | .more a b => a.eval x y && b.eval x y

def Term.reads : Term n → List (Fin n)
  | .atom i _ => [i]
  | .gate _ a b => a.reads ++ b.reads

def Book.reads : Book n → List (Fin n)
  | .last a => a.reads
  | .more a b => a.reads ++ b.reads

def Book.systems : Book n → Nat
  | .last _ => 1
  | .more _ b => 1 + b.systems

def Book.size (b : Book n) := b.reads.length

/-- The observations are the complete finite relation of matching words.
    Every off-diagonal pair is a known negative as well. -/
def Exact (b : Book n) := ∀ x y : Word n, b.eval x y = true ↔ ∀ i, x i = y i

theorem term_local (t : Term n) (x z y : Word n)
    (eq : ∀ i, i ∈ t.reads → x i = z i) : t.eval x y = t.eval z y := by
  induction t with
  | atom i j => simp [Term.eval,eq i (by simp [Term.reads])]
  | gate op a b ia ib =>
    have l := ia (fun i h => eq i (by simp [Term.reads,h]))
    have r := ib (fun i h => eq i (by simp [Term.reads,h]))
    simp only [Term.eval,l,r]

theorem book_local (b : Book n) (x z y : Word n)
    (eq : ∀ i, i ∈ b.reads → x i = z i) : b.eval x y = b.eval z y := by
  induction b with
  | last a => exact term_local a x z y eq
  | more a b ih =>
    have l := term_local a x z y (fun i h => eq i (by simp [Book.reads,h]))
    have r := ih (fun i h => eq i (by simp [Book.reads,h]))
    simp only [Book.eval,l,r]

/-- If an input bit were absent, a one-bit flip would be invisible. -/
theorem essential (b : Book n) (h : Exact b) (i : Fin n) : i ∈ b.reads := by
  by_cases seen : i ∈ b.reads
  · exact seen
  let zero : Word n := fun _ => false
  let flipped : Word n := fun j => decide (j = i)
  have eq : ∀ j, j ∈ b.reads → zero j = flipped j := by
    intro j hj
    have ne : j ≠ i := fun e => seen (e ▸ hj)
    simp [zero,flipped,ne]
  have ok := (h zero zero).mpr (fun _ => rfl)
  rw [book_local b zero flipped zero eq] at ok
  have bad := (h flipped zero).mp ok i
  simp [zero,flipped] at bad

theorem atom_lower (b : Book n) (h : Exact b) : n ≤ b.size := by
  have bound := OriginalSplit.subset_bound (OriginalSplit.enumerate n).1
    (ys := b.reads) (fun i _ => essential b h i)
  simpa [Book.size] using bound

theorem flat_count (b : Book n) (f : b.flat) : b.size = b.systems := by
  induction b with
  | last t =>
    cases t with
    | atom => rfl
    | gate => exact False.elim f
  | more t b ih =>
    obtain ⟨ht,hb⟩ := f
    cases t with
    | atom => simp [Book.size,Book.reads,Term.reads,Book.systems,← ih hb,Nat.add_comm]
    | gate => exact False.elim ht

/-- Build separate rules and, for comparison only, one paid conjunction. -/
def separate (i : Fin n) : List (Fin n) → Book n
  | [] => .last (.atom i i)
  | j :: js => .more (.atom j j) (separate i js)

def combined (i : Fin n) : List (Fin n) → Term n
  | [] => .atom i i
  | j :: js => .gate .both (.atom j j) (combined i js)

theorem separate_spec (i : Fin n) (js : List (Fin n)) :
    (separate i js).flat ∧ (separate i js).systems = js.length + 1 ∧
    ∀ x y : Word n, (separate i js).eval x y = true ↔
      (x i = y i ∧ ∀ j, j ∈ js → x j = y j) := by
  induction js with
  | nil => simp [separate, Book.flat,Term.primitive,Book.systems,Book.eval,Term.eval]
  | cons j js ih =>
    obtain ⟨f,s,e⟩ := ih
    refine ⟨⟨trivial,f⟩,by simp [separate,Book.systems,s,Nat.add_comm],?_⟩
    intro x y
    simp only [separate,Book.eval,Term.eval,Bool.and_eq_true,beq_iff_eq,e,List.mem_cons]
    constructor
    · rintro ⟨hj,hi,rest⟩
      exact ⟨hi,fun l h => h.elim (fun eq => eq.symm ▸ hj) (rest l)⟩
    · rintro ⟨hi,rest⟩
      exact ⟨rest j (.inl rfl),hi,fun l h => rest l (.inr h)⟩

theorem combined_spec (i : Fin n) (js : List (Fin n)) :
    (combined i js).reads.length = js.length + 1 ∧
    ∀ x y, (combined i js).eval x y = (separate i js).eval x y := by
  induction js with
  | nil => exact ⟨rfl,fun _ _ => rfl⟩
  | cons j js ih =>
    constructor
    · simp [combined,Term.reads,ih.1]
    · intro x y
      simp only [combined,separate,Term.eval,Book.eval,Op.run,ih.2]

def tailIdx (m : Nat) := (List.finRange m).map Fin.succ

def flatWitness (m : Nat) : Book (m+1) := separate 0 (tailIdx m)
def jointWitness (m : Nat) : Book (m+1) := .last (combined 0 (tailIdx m))

theorem flat_optimum (m : Nat) :
    (flatWitness m).flat ∧ Exact (flatWitness m) ∧ (flatWitness m).systems = m+1 ∧
    ∀ b : Book (m+1), b.flat → Exact b → m+1 ≤ b.systems := by
  obtain ⟨f,s,e⟩ := separate_spec (0 : Fin (m+1)) (tailIdx m)
  refine ⟨f,?_,by simpa [flatWitness,tailIdx] using s,?_⟩
  · intro x y
    unfold flatWitness
    rw [e]
    constructor
    · rintro ⟨zero,others⟩ i
      have h := (OriginalSplit.enumerate (m+1)).2 i
      rw [List.finRange_succ,List.mem_cons] at h
      exact h.elim (fun eq => eq.symm ▸ zero) (others i)
    · exact fun all => ⟨all _,fun i _ => all i⟩
  · intro b hb he
    rw [← flat_count b hb]
    exact atom_lower b he

theorem joint_spec (m : Nat) :
    Exact (jointWitness m) ∧ (jointWitness m).size = m+1 ∧
    (jointWitness m).systems = 1 := by
  obtain ⟨s,e⟩ := combined_spec (0 : Fin (m+1)) (tailIdx m)
  refine ⟨?_,?_,rfl⟩
  · intro x y
    change (combined _ _).eval x y = true ↔ _
    rw [e]
    exact (flat_optimum m).2.1 x y
  · simpa [jointWitness,Book.size,Book.reads,tailIdx] using s

end NonNested
