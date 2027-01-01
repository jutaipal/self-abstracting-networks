import NestedOptimal

/-! Erase all symbolic leaf identifiers. A deployed expression contains
only structural tags, numerical curves and backward dictionary references. -/
namespace Wormhole.Nested
open Wormhole.Synthesis

inductive Wire where
  | raw
  | curve (vs : List Nat)
  | cat (a b : Wire)
  | ref (slot : Nat)
  deriving Repr

abbrev Value := Option (List Nat)
abbrev Sequence := List Value

def values (w : Nat) (f : Curves) (i : Nat) := (List.range w).map (f i)
def paint (w : Nat) (f : Curves) (q : Tag) := q.map (values w f)
def painted (w : Nat) (f : Curves) (ts : Tape) := ts.map (paint w f)

def write (w : Nat) (f : Curves) : Expr → Wire
  | .raw => .raw
  | .leaf i => .curve (values w f i)
  | .cat a b => .cat (write w f a) (write w f b)
  | .ref i => .ref i

def wireBits : Wire → Nat
  | .raw => 2
  | .curve vs => 2 + (vs.map (fun x => x+1)).sum
  | .cat a b => 2 + wireBits a + wireBits b
  | .ref i => 3+i

theorem wire_price (w : Nat) (f : Curves) (e : Expr) :
    wireBits (write w f e) = bits w f e := by
  induction e with
  | cat a b ia ib => simp [write,wireBits,bits,ia,ib]
  | leaf i => simp [write,values,wireBits,bits,bodyBits,List.map_map,Function.comp_def]
  | _ => rfl

theorem group_price (w : Nat) (f : Curves) (es : List Expr) :
    ((es.map (write w f)).map wireBits).sum = groupBits w f es := by
  simp [groupBits,List.map_map,Function.comp_def,wire_price]

def readWire (env : List Sequence) : Wire → Option Sequence
  | .raw => some [none]
  | .curve v => some [some v]
  | .cat a b => do
      let u ← readWire env a
      let v ← readWire env b
      return u ++ v
  | .ref i => env[i]?

def readTable : List Wire → Option (List Sequence)
  | [] => some []
  | b::bs => do
      let env ← readTable bs
      let values' ← readWire env b
      return env ++ [values']

def readProgram (table roots : List Wire) : Option Sequence := do
  let env ← readTable table
  let xs ← roots.mapM (readWire env)
  return xs.flatten

theorem wire_read (w : Nat) (f : Curves) (env : Env) (e : Expr) :
    readWire (env.map (painted w f)) (write w f e) =
      (expand env e).map (painted w f) := by
  induction e with
  | ref i => exact List.getElem?_map _ _ _
  | cat a b ia ib =>
    cases ha : expand env a <;> cases hb : expand env b <;>
      simp [readWire,write,ia,ib,expand,ha,hb,painted]
  | _ => rfl

theorem table_read (w : Nat) (f : Curves) (es : List Expr) :
    readTable (es.map (write w f)) = (readDefs es).map (List.map (painted w f)) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    cases he : readDefs es with
    | none => simp [readTable,ih,he,readDefs]
    | some env =>
      cases hx : expand env e <;> simp [readTable,ih,he,readDefs,wire_read,hx]

def payload (w : Nat) (f : Curves) (s : State) :=
  (s.saved.map (write w f),s.stack.reverse.map (fun b => write w f b.wire))

theorem payload_read {nest : Bool} {n : Nat} {s : State} (h : Reach nest n s)
    (w : Nat) (f : Curves) :
    readProgram (payload w f s).1 (payload w f s).2 = some (painted w f (tape s)) := by
  obtain ⟨env,he,_,hs,_⟩ := sound h
  have aux : ∀ bs : List Block, (∀ b ∈ bs, agrees env b) →
      (bs.map (fun b => write w f b.wire)).mapM (readWire (env.map (painted w f))) =
      some ((bs.map Block.labels).map (painted w f)) := by
    intro bs
    induction bs with
    | nil => intro _; simp
    | cons a bs ih =>
      intro ok
      simp only [List.forall_mem_cons,agrees] at ok
      simp [List.mapM_cons,wire_read,ok.1,ih ok.2]
  have ok := aux s.stack.reverse (fun b hb => hs b (List.mem_reverse.mp hb))
  unfold payload readProgram
  simp only [table_read,he,Option.map_some]
  change ((s.stack.reverse.map (fun b => write w f b.wire)).mapM
    (readWire (env.map (painted w f)))).bind (fun ts => some ts.flatten) = _
  rw [ok]
  simp [tape,painted,List.flatMap_def,List.map_flatten,Function.comp_def]

/-- A curve receives only the anchor. A literal escape receives the raw row. -/
def output (v : Value) (r : Row) (j : Nat) :=
  match v with
  | none => atCol r j
  | some xs => base r + atCol xs j

theorem output_eq {w : Nat} (f : Curves) (q : Tag) (r : Row) {j : Nat}
    (hj : j < w) : output (paint w f q) r j = emit f q r j := by
  cases q with
  | none => rfl
  | some i =>
    simp [paint,output,atCol,values,emit,List.getD_eq_getElem?_getD,List.getElem?_range hj]

/-- End-to-end error certificate for every attained winner. -/
theorem payload_certificate {d : Problem} {s : State} {ts : List (Nat × Nat)}
    (h : solve d = .won s ts) :
    let p := payload d.width (fit d s) s
    ∃ vs, readProgram p.1 p.2 = some vs ∧ vs.length = d.data.length ∧
      ∀ v r, (v,r) ∈ vs.zip d.data → ∀ j, j < d.width →
        atCol r j ≤ output v r j + d.e ∧ output v r j ≤ atCol r j + d.e := by
  have ok := (solution h).1.1
  refine ⟨_,payload_read ok.1 _ _,?_,?_⟩
  · simpa only [painted,List.length_map] using ok.2.2.1
  · intro v r hm j hj
    rw [painted,List.zip_map_left] at hm
    obtain ⟨⟨q,x⟩,hq,he⟩ := List.mem_map.mp hm
    change (paint d.width (fit d s) q,x) = (v,r) at he
    cases he
    rw [output_eq _ _ _ hj]
    exact error_bound ok.2.2.2.2.1 hq hj

end Wormhole.Nested
