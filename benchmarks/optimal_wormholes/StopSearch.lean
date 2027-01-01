import StopBounds

namespace Wormhole.Nested.Stop

structure Price where
  bits : Nat
  work : Nat

/-- One ordinary state probe and one extra for the bound and controller. -/
def tick (d : Problem) := 2 + d.probeExtra

def value (d : Problem) (p : Price) (s : State) (f : Curves) :=
  p.bits * charge d s f + p.work * deploy d s

def val (d : Problem) (p : Price) (s : State) := value d p s (fit d s)

structure Run where
  paid : Nat
  best : State
  todo : List State

def total (d : Problem) (p : Price) (r : Run) := val d p r.best + p.work*r.paid

def lit (n k : Nat) : State :=
  {room := n-k, stack := List.replicate k ⟨.raw,[none]⟩}

theorem lit_reach {n k : Nat} (nest : Bool) (h : k ≤ n) : Reach nest n (lit n k) := by
  induction k with
  | zero => exact .root
  | succ k ih =>
    apply Reach.step (ih (by omega))
    have pos : (lit n k).room ≠ 0 := by simp [lit]; omega
    rw [next,if_neg pos]
    apply List.mem_append.mpr
    left
    apply List.mem_append.mpr
    left
    apply List.mem_append.mpr
    left
    simp [lit,push,List.replicate_succ,Nat.sub_sub]

theorem lit_tape (n k) : tape (lit n k) = List.replicate k none := by
  induction k with
  | zero => rfl
  | succ k ih =>
    unfold tape lit at *
    simp only [List.replicate_succ,List.reverse_cons,List.flatMap_append,
      List.flatMap_cons,List.flatMap_nil,ih]
    rw [List.append_nil,← List.replicate_succ',List.replicate_succ]

theorem lit_ok (d : Problem) :
    Represents d (lit d.data.length d.data.length) (fit d (lit d.data.length d.data.length)) := by
  refine ⟨lit_reach _ (Nat.le_refl _),Nat.sub_self _,by simp [lit_tape],?_,by simp [stored,lit,groupBits]⟩
  intro i r hr
  have mem := assigned_iff.mp hr
  have hm := List.of_mem_zip mem
  simp [lit_tape,List.mem_replicate] at hm

def init (d : Problem) : Run :=
  ⟨d.data.length,lit d.data.length d.data.length,[start d.data.length]⟩

abbrev fund (d : Problem) (r : Run) := r.paid + tick d + deploy d r.best ≤ d.budget

def improve (d : Problem) (p : Price) (paid : Nat) (b s : State) :=
  if passes d paid s && decide (val d p s < val d p b) then s else b

/-- This check is applied only after paying for s. Children cost at least
one more tick. Unseen states are never scored by the controller. -/
def expandIf (d : Problem) (p : Price) (paid : Nat) (b s : State) :=
  if s.room != 0 && decide (paid + tick d + deploy d s ≤ d.budget) &&
      accepts d s (fit d s) && decide (stored d s (fit d s) ≤ d.capacity) &&
      decide (val d p s + p.work * tick d < val d p b)
  then (next d.nest s).reverse else []

def visit (d : Problem) (p : Price) (paid : Nat) (b s : State) (xs : List State) : Run :=
  let k := paid + tick d
  let win := improve d p k b s
  ⟨k, win, expandIf d p k win s ++ xs⟩

def step (d : Problem) (p : Price) (r : Run) : Run :=
  match r.todo with
  | [] => r
  | s::xs => if decide (fund d r) then visit d p r.paid r.best s xs else r

def run (d : Problem) (p : Price) : Nat → Run → Run
  | 0, r => r
  | n+1, r => run d p n (step d p r)

/-- Any newly discovered solution needs at least one paid probe.
Sunk costs cancel. Equal values are settled in favour of stopping. -/
def Threat (d : Problem) (p : Price) (r : Run) (t : State) (f : Curves) :=
  Represents d t f ∧ r.paid + tick d + deploy d t ≤ d.budget ∧
  value d p t f + p.work*tick d < val d p r.best

structure Safe (d : Problem) (p : Price) (r : Run) : Prop where
  valid : Represents d r.best (fit d r.best)
  fits : r.paid + deploy d r.best ≤ d.budget
  frontier : ∀ s ∈ r.todo, Reach d.nest d.data.length s
  covers : ∀ t f, Threat d p r t f → ∃ s ∈ r.todo, Path d.nest s t

theorem initial {d : Problem} (p : Price) (h : d.data.length + d.data.length ≤ d.budget) :
    Safe d p (init d) := by
  refine ⟨lit_ok d,by simpa [init,deploy,lit] using h,?_,?_⟩
  · intro s hs
    have eq := List.mem_singleton.mp hs
    subst s
    exact .root
  · exact fun _ _ ht => ⟨_,List.mem_singleton.mpr rfl,root_path ht.1.1⟩

theorem bound {d : Problem} (p : Price) {s t : State} {f : Curves}
    (path : Path d.nest s t) (ok : Faithful d t f) :
    val d p s ≤ value d p t f := by
  obtain ⟨_,_,hd,hs⟩ := lower path ok
  exact Nat.add_le_add (Nat.mul_le_mul_left p.bits hs) (Nat.mul_le_mul_left p.work hd)

theorem passes_spec {d : Problem} {k : Nat} {s : State} (hr : Reach d.nest d.data.length s) :
    passes d k s = true ↔ Represents d s (fit d s) ∧ k + deploy d s ≤ d.budget := by
  simp only [passes, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, accepts_iff, Represents]
  exact ⟨fun ⟨⟨⟨⟨a,b⟩,c⟩,e⟩,g⟩ => ⟨⟨hr,a,b,e,g⟩,c⟩,
    fun ⟨⟨_,a,b,e,g⟩,c⟩ => ⟨⟨⟨⟨a,b⟩,c⟩,e⟩,g⟩⟩

theorem improvement {d : Problem} (p : Price) {k : Nat} {b s : State}
    (old : Represents d b (fit d b)) (funded : k + deploy d b ≤ d.budget)
    (hr : Reach d.nest d.data.length s) :
    let w := improve d p k b s
    Represents d w (fit d w) ∧ k + deploy d w ≤ d.budget ∧
    val d p w ≤ val d p b ∧ (passes d k s = true → val d p w ≤ val d p s) := by
  simp only [improve,Bool.and_eq_true,decide_eq_true_eq]
  split
  next h =>
    obtain ⟨a,c⟩ := (passes_spec hr).mp h.1
    exact ⟨a,c,Nat.le_of_lt h.2,fun _ => Nat.le_refl _⟩
  next h =>
    exact ⟨old,funded,Nat.le_refl _,fun hs => Nat.le_of_not_gt (fun lt => h ⟨hs,lt⟩)⟩

end Wormhole.Nested.Stop
