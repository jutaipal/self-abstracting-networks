import EntryFlat

namespace Wormhole.Nested.Entry
open Wormhole.Synthesis Wormhole.Nested.Stop

def emitRow (s : State) : Bool → State
  | false => push s ⟨.raw,[none]⟩ (s.room-1)
  | true => install {s with room := s.room-1} (fresh s) false

def compile : State → Mask → State
  | s,[] => s
  | s,x::xs => compile (emitRow s x) xs

def program (d : Problem) (xs : Mask) := compile (start d.data.length) xs
def direct (d : Problem) (p : Price) := program d (flags d p)

theorem edge (s : State) (b nest : Bool) (nz : s.room ≠ 0) :
    emitRow s b ∈ next nest s := by
  cases b <;> simp [next,nz,emitRow,both]

theorem shape {s : State} {nest n} (xs : Mask)
    (r : Reach nest n s) (len : s.room = xs.length) :
    Reach nest n (compile s xs) ∧ (compile s xs).room = 0 ∧
    (compile s xs).saved = s.saved ∧ (compile s xs).pool.length ≤ s.pool.length+xs.length ∧
    tape (compile s xs) = tape s ++ labels s.pool.length xs := by
  induction xs generalizing s with
  | nil => simp [compile,r,len,labels]
  | cons b xs ih =>
    simp only [List.length_cons] at len
    have new := Reach.step r (edge s b nest (by omega))
    obtain ⟨valid,room,saved,pool,tags⟩ :=
      ih new (by cases b <;> simp [emitRow,install,push,len])
    refine ⟨valid,room,?_,?_,?_⟩
    · rw [compile,saved]; cases b <;> rfl
    · rw [compile]
      cases b <;> simp only [emitRow,install,push,List.length_cons] at pool ⊢ <;> omega
    · rw [compile,tags]
      cases b <;> simp [emitRow,push,install,tape,fresh,labels]

theorem step_value (d : Problem) (p : Price) (s : State) (b : Bool) (f : Curves) :
    value d p (emitRow s b) f = value d p s f +
      (if b then leafPrice d p (f s.pool.length) else rawPrice d p) := by
  cases b <;>
    simp [value,charge,size,deploy,rawPrice,leafPrice,emitRow,push,install,tape,
      groupBits,fresh,bits,stored,List.count_append,Nat.mul_add] <;> omega

theorem compiled_value (d : Problem) (p : Price) (s : State) (xs : Mask) (f : Curves) :
    value d p (compile s xs) f = value d p s f + price d p f s.pool.length xs := by
  induction xs generalizing s with
  | nil => simp [price,compile]
  | cons b xs ih =>
    rw [compile,ih,step_value,Nat.add_assoc]
    cases b <;> rfl

theorem program_shape {d : Problem} {xs : Mask} (len : xs.length = d.data.length) :
    let s := program d xs
    Reach d.nest d.data.length s ∧ s.room = 0 ∧ s.saved = [] ∧
    s.pool.length ≤ d.data.length ∧ tape s = labels 0 xs := by
  simpa [program,start,tape,len] using
    (shape xs (Reach.root (nest:=d.nest) (n:=d.data.length)) len.symm)

theorem sound_iff {d : Problem} {xs : Mask} {f : Curves} (len : xs.length = d.data.length) :
    Sound d 0 xs d.data f ↔ Faithful d (program d xs) f := by
  have eq := (program_shape len).2.2.2.2
  constructor
  · intro good i row h
    have mem := assigned_iff.mp h
    unfold pairs at mem
    rw [eq] at mem
    exact good i row mem row (by simp)
  · intro good i row h r hr
    have same := List.mem_singleton.mp hr
    subst r
    apply good i row
    apply assigned_iff.mpr
    rw [pairs,eq]
    exact h

theorem valid_program (d : Problem) (p : Price) :
    Represents d (direct d p) (fit d (direct d p)) ∧
      (direct d p).pool.length ≤ d.data.length ∧ (direct d p).saved = [] := by
  have len : (flags d p).length = d.data.length := List.length_map _ _
  obtain ⟨hr,room,saved,built,t⟩ := program_shape len
  obtain ⟨f,hf,_⟩ := attainable d p 0 d.data
  have ok := (fit_min ((sound_iff len).mp hf)).1
  refine ⟨⟨hr,room,?_,ok,?_⟩,built,saved⟩
  · rw [direct,t,label_length,len]
  · simp [direct,stored,saved,groupBits]

def estimate (d : Problem) (p : Price) :=
  p.bits * (1+8*d.data.length) + p.work*d.data.length + (d.data.map (bestRow d p)).sum

theorem exact_price (d : Problem) (p : Price) :
    val d p (direct d p) = estimate d p := by
  have len : (flags d p).length = d.data.length := List.length_map _ _
  obtain ⟨f,hf,eq⟩ := attainable d p 0 d.data
  have faith := (sound_iff len).mp hf
  have lowerBound := (lower (Path.here _) faith).2.2.2
  have le : val d p (direct d p) ≤ value d p (program d (flags d p)) f :=
    Nat.add_le_add_right (Nat.mul_le_mul_left p.bits lowerBound) _
  have other := least p len ((sound_iff len).mpr (fit_min faith).1)
  have startEq : ∀ g, value d p (start d.data.length) g =
      p.bits * (1+8*d.data.length) + p.work*d.data.length := by
    intro g
    simp [value,charge,size,stored,groupBits,tape,start,deploy]
  apply Nat.le_antisymm
  · apply Nat.le_trans le
    unfold program
    rw [compiled_value,startEq]
    change _ + price d p f 0 (d.data.map (takeLeaf d p)) ≤ _
    rw [eq]
    exact Nat.le_refl _
  · unfold val direct program estimate
    rw [compiled_value,startEq]
    exact Nat.add_le_add_left other _

/-- Over arbitrary values of independent, unretained leaves, subject to
affordability of the resulting winner. -/
theorem flat_optimum {d : Problem} (p : Price) {xs : Mask} {f : Curves}
    (len : xs.length = d.data.length) (ok : Faithful d (program d xs) f) :
    val d p (direct d p) ≤ value d p (program d xs) f := by
  have lo := least p len ((sound_iff len).mpr ok)
  rw [exact_price,estimate,program,compiled_value]
  have initBill : value d p (start d.data.length) f =
      p.bits * (1+8*d.data.length) + p.work*d.data.length := by
    simp [value,charge,size,stored,groupBits,tape,start,deploy]
  rw [initBill]
  exact Nat.add_le_add_left lo _

end Wormhole.Nested.Entry
