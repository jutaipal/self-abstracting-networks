import Synthesis

/-! Prefix construction of an ordered dictionary. A label is a fitted
leaf index or a literal escape. The cache is erased before deployment. -/
namespace Wormhole.Nested

abbrev Tag := Option Nat
abbrev Tape := List Tag
abbrev Env := List Tape

inductive Expr where
  | raw
  | leaf (i : Nat)
  | cat (a b : Expr)
  | ref (slot : Nat)
  deriving Repr

/-- A leaf index identifies which curve to substitute in the final code. -/
def expand (env : Env) : Expr → Option Tape
  | .raw => some [none]
  | .leaf i => some [some i]
  | .cat a b => do
      let u ← expand env a
      let v ← expand env b
      return u ++ v
  | .ref i => env[i]?

/-- Definitions are stacked newest first and decoded oldest first. -/
def readDefs : List Expr → Option Env
  | [] => some []
  | e::es => do
      let env ← readDefs es
      let labels ← expand env e
      return env ++ [labels]

structure Block where
  wire : Expr
  labels : Tape
  deriving Repr

def merge (a b : Block) : Block :=
  ⟨.cat a.wire b.wire, a.labels ++ b.labels⟩

structure State where
  room : Nat
  stack : List Block := []
  pool : List Block := []
  saved : List Expr := []
  deriving Repr

def start (n : Nat) : State := {room := n}

def tape (s : State) := s.stack.reverse.flatMap Block.labels
def counts (s : State) := (s.pool.length, s.saved.length)

def push (s : State) (b : Block) (space : Nat) :=
  {s with room := space, stack := b :: s.stack}

/-- A new node is available for later use even when the final program will
inline every occurrence. Only retained bodies acquire decoder slots. -/
def install (s : State) (b : Block) (keep : Bool) : State :=
  let view := if keep then {b with wire := .ref s.saved.length} else b
  {s with stack := view :: s.stack, pool := view :: s.pool,
          saved := if keep then b.wire :: s.saved else s.saved}

def both (s : State) (b : Block) := [install s b false, install s b true]

def useOld (s : State) (b : Block) : List State :=
  if 0 < b.labels.length ∧ b.labels.length ≤ s.room then
    [push s b (s.room - b.labels.length)]
  else []

/-- The new adjacent block has to fit at least once more in the suffix.
The two children and the rest of the library remain available. -/
def combine (s : State) : List State :=
  match s.stack with
  | b::a::rest =>
    if (merge a b).labels.length ≤ s.room then
      both {s with stack := rest} (merge a b)
    else []
  | _ => []

def fresh (s : State) : Block := ⟨.leaf s.pool.length,[some s.pool.length]⟩

def next (nest : Bool) (s : State) : List State :=
  if s.room = 0 then [] else
  [push s ⟨.raw,[none]⟩ (s.room-1)] ++
  both {s with room := s.room-1} (fresh s) ++
  s.pool.flatMap (useOld s) ++
  (if nest then combine s else [])

inductive Reach (nest : Bool) (n : Nat) : State → Prop where
  | root : Reach nest n (start n)
  | step {s t : State} : Reach nest n s → t ∈ next nest s → Reach nest n t

/-- Every push consumes at least one row. A merge consumes a stack slot. -/
def potential (s : State) := 2*s.room + s.stack.length

theorem progress {nest : Bool} {s t : State} (h : t ∈ next nest s) :
    potential t < potential s := by
  simp only [next] at h
  split at h
  · simp at h
  next room =>
    simp only [List.mem_append, List.mem_singleton, List.mem_flatMap] at h
    rcases h with ((hr|hf)|⟨b,_,hb⟩)|hc
    · subst t
      simp only [potential,push,List.length_cons]
      omega
    · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hf
      rcases hf with rfl|rfl <;> simp only [potential,install,List.length_cons] <;> omega
    · unfold useOld at hb
      split at hb
      · simp only [List.mem_singleton] at hb
        subst t
        simp only [potential,push,List.length_cons]
        omega
      · simp at hb
    · split at hc
      · unfold combine at hc
        split at hc
        next b a rest he =>
          split at hc
          · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hc
            rcases hc with rfl|rfl <;> simp [potential,install,he]
          · simp at hc
        · simp at hc
      · simp at hc

/-- The bound is derived. Neither depth nor dictionary size is a job input. -/
theorem count_bound {nest : Bool} {n : Nat} {s : State} (h : Reach nest n s) :
    s.saved.length ≤ s.pool.length ∧ s.pool.length + potential s ≤ 2*n := by
  induction h with
  | root => simp [start,potential]
  | @step s t _ edge ih =>
    have hp := progress edge
    suffices t.saved.length ≤ t.pool.length ∧ t.pool.length ≤ s.pool.length+1 by omega
    simp only [next] at edge
    split at edge
    · simp at edge
    · simp only [List.mem_append, List.mem_singleton, List.mem_flatMap] at edge
      rcases edge with ((hr|hf)|⟨b,_,hb⟩)|hc
      · subst t; simp [push,ih.1]
      · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hf
        rcases hf with rfl|rfl <;> simp [install] <;> omega
      · unfold useOld at hb
        split at hb
        · simp only [List.mem_singleton] at hb
          subst t; simp [push,ih.1]
        · simp at hb
      · split at hc
        · unfold combine at hc
          split at hc
          · split at hc
            · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hc
              rcases hc with rfl|rfl <;> simp [install] <;> omega
            · simp at hc
          · simp at hc
        · simp at hc

end Wormhole.Nested
