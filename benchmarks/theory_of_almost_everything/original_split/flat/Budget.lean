import Flat

/-! Hard total and individual length bounds for the three predeclared codes. -/
namespace NonNested

inductive Price where
  | even | shortAnd | shortSep

def Price.sep : Price → Nat
  | .shortSep => 2
  | _ => 3

def Price.link : Price → Nat
  | .shortAnd => 2
  | _ => 3

def Price.gate (p : Price) (op : Op) : Nat :=
  match p,op with
  | .even,_ => 3
  | _,.both => p.link
  | _,_ => 4

def atomBits (w : Nat) := 1 + 2*w

variable {n : Nat}

def Term.bits (p : Price) (w : Nat) : Term n → Nat
  | .atom .. => atomBits w
  | .gate op l r => p.gate op + l.bits p w + r.bits p w

def Book.bits (p : Price) (w : Nat) : Book n → Nat
  | .last t => t.bits p w
  | .more t b => p.sep + t.bits p w + b.bits p w

def Book.fits (p : Price) (w cap : Nat) : Book n → Prop
  | .last a => a.bits p w ≤ cap
  | .more a b => a.bits p w ≤ cap ∧ b.fits p w cap

def Admitted (p : Price) (w cap total : Nat) (b : Book n) : Prop :=
  n ≤ 2^w ∧ Exact b ∧ b.fits p w cap ∧ b.bits p w ≤ total

/-- A system cannot hide comparisons or receive a free connective. -/
theorem term_min (p : Price) (w : Nat) (t : Term n) :
    (atomBits w + p.link) * t.reads.length ≤ t.bits p w + p.link := by
  induction t with
  | atom => simp [Term.bits, Term.reads]
  | gate op l r il ir =>
    have g : p.link ≤ p.gate op := by cases p <;> cases op <;> decide
    simp only [Term.reads,List.length_append,Nat.mul_add,Term.bits]
    omega

/-- Count both the internal connectives and the separators. -/
theorem book_min (p : Price) (w : Nat) (b : Book n) :
    (atomBits w + p.link) * b.size + p.sep * b.systems ≤
    b.bits p w + p.sep + p.link * b.systems := by
  unfold Book.size
  induction b with
  | last t =>
    have h := term_min p w t
    simp only [Book.reads,Book.systems,Book.bits,Nat.mul_one]
    omega
  | more t b ih =>
    have h := term_min p w t
    simp only [Book.reads,Book.systems,Book.bits,List.length_append,Nat.mul_add,Nat.mul_one]
    omega

theorem systems_range (b : Book n) : 1 ≤ b.systems ∧ b.systems ≤ b.size := by
  have len (a : Term n) : 1 ≤ a.reads.length := by
    induction a with
    | atom => exact Nat.le_refl _
    | gate op l r il ir => simp only [Term.reads,List.length_append]; omega
  unfold Book.size
  induction b with
  | last t => exact ⟨Nat.le_refl _,len t⟩
  | more t b ih =>
    simp only [Book.systems,Book.reads,List.length_append]
    have := len t
    constructor <;> omega

/-- The number of compulsory observations that can be tested depends on
    both the individual cap and the number of separately printed systems. -/
theorem cap_lower (p : Price) (w cap : Nat) (b : Book n) (h : b.fits p w cap) :
    (atomBits w + p.link) * b.size ≤ (cap + p.link) * b.systems := by
  unfold Book.size
  induction b with
  | last t =>
    have ht := term_min p w t
    change t.bits p w ≤ cap at h
    simp only [Book.systems,Book.reads,Nat.mul_one]
    omega
  | more t b ih =>
    obtain ⟨hi,hb⟩ := h
    have h1 := term_min p w t
    have h2 := ih hb
    simp only [Book.reads,Book.systems,List.length_append,Nat.mul_add,Nat.mul_one]
    omega

/-- At equal prices nesting can never save one bit on this family. -/
theorem neutral_lower (w : Nat) (b : Book n) (h : Exact b) :
    (atomBits w + 3) * n ≤ b.bits .even w + 3 := by
  have a := book_min .even w b
  have c := Nat.mul_le_mul_left (atomBits w + 3) (atom_lower b h)
  simp only [Price.link,Price.sep] at a
  omega

theorem witnesses_cost (w m : Nat) (p : Price) :
    (flatWitness m).bits p w = atomBits w * (m+1) + p.sep * m ∧
    (jointWitness m).bits p w = atomBits w * (m+1) + p.link * m := by
  have cost (i : Fin (m+1)) (js : List (Fin (m+1))) :
      (separate i js).bits p w = atomBits w * (js.length+1) + p.sep * js.length ∧
      (combined i js).bits p w = atomBits w * (js.length+1) + p.link * js.length := by
    induction js with
    | nil => simp [separate,combined,Book.bits,Term.bits]
    | cons j js ih =>
      have eq : p.gate .both = p.link := by cases p <;> rfl
      simp only [separate,combined,Book.bits,Term.bits,List.length_cons,eq,
        ih.1,ih.2,Nat.mul_add,Nat.mul_one]
      constructor <;> omega
  simpa [flatWitness,jointWitness,tailIdx,Book.bits] using cost 0 (tailIdx m)

theorem fits_whole (p : Price) (w limit : Nat) (b : Book n) (h : b.bits p w ≤ limit) :
    b.fits p w limit := by
  induction b with
  | last a => exact h
  | more a b ih =>
    simp only [Book.bits] at h
    exact ⟨by omega,ih (by omega)⟩

/-- Both endpoints attain the same global minimum under the neutral code. -/
theorem equal_optima (m w : Nat) (hw : m+1 ≤ 2^w) :
    let f := flatWitness m
    let j := jointWitness m
    let L := f.bits .even w
    f.flat ∧ f.systems = m+1 ∧ j.systems = 1 ∧
    Admitted .even w L L f ∧ Admitted .even w L L j ∧
    L = j.bits .even w ∧ ∀ b : Book (m+1), Exact b → L ≤ b.bits .even w := by
  obtain ⟨hf,he,hs,_⟩ := flat_optimum m
  obtain ⟨hj,_,ho⟩ := joint_spec m
  obtain ⟨cf,cj⟩ := witnesses_cost w m .even
  simp only [Price.sep,Price.link] at cf cj
  have same := cf.trans cj.symm
  have le := Nat.le_of_eq same.symm
  refine ⟨hf,hs,ho,⟨hw,he,fits_whole _ _ _ _ (Nat.le_refl _),Nat.le_refl _⟩,
    ⟨hw,hj,fits_whole _ _ _ _ le,le⟩,same,?_⟩
  intro b h
  have a := neutral_lower w b h
  rw [Nat.add_mul, Nat.mul_succ 3] at a
  omega

/-- A one-bit discount on AND makes any minimum a single printed system. -/
theorem prefer_joint (m w : Nat) (b : Book (m+1)) (h : Exact b) :
    (jointWitness m).bits .shortAnd w ≤ b.bits .shortAnd w ∧
    (b.bits .shortAnd w ≤ (jointWitness m).bits .shortAnd w → b.systems = 1) := by
  have lo := book_min .shortAnd w b
  have hi := Nat.mul_le_mul_left (atomBits w+2) (atom_lower b h)
  have eq := (witnesses_cost w m .shortAnd).2
  have := systems_range b
  simp only [Price.sep,Price.link] at lo eq
  rw [Nat.add_mul, Nat.mul_succ 2] at hi
  constructor <;> omega

/-- Giving the discount to the separator instead forces exactly n systems. -/
theorem prefer_flat (m w : Nat) (b : Book (m+1)) (h : Exact b) :
    (flatWitness m).bits .shortSep w ≤ b.bits .shortSep w ∧
    (b.bits .shortSep w ≤ (flatWitness m).bits .shortSep w → b.systems = m+1) := by
  have lo := book_min .shortSep w b
  have hi := Nat.mul_le_mul_left (atomBits w) (atom_lower b h)
  have eq := (witnesses_cost w m .shortSep).1
  have := systems_range b
  have hn := atom_lower b h
  simp only [Price.sep,Price.link] at lo eq
  rw [Nat.add_mul] at lo
  constructor <;> omega

end NonNested
