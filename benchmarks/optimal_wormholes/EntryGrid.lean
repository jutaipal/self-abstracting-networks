import EntryDecision

open Wormhole.Nested Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry

-- Same examples and paid checkpoint format as SingleGrid.
def prices : List Price := [⟨1,0⟩,⟨16,1⟩,⟨2,1⟩,⟨1,4⟩]

def base : Problem :=
  {data := [[10,13,10,15],[20,20,25,22],[30,33,30,35],[40,40,45,42],[50,53,50,55]],
   width:=4, e:=0, budget:=20000, rent:=0, capacity:=999}

def cases5 : List (String × Problem) :=
  [("base",base),("shuffled",{base with
    data:=[[10,13,10,15],[30,33,30,35],[50,53,50,55],[20,20,25,22],[40,40,45,42]]}),
   ("flat",{base with nest:=false}),("rent",{base with rent:=40}),
   ("noSpace",{base with capacity:=0}),("lossy",{base with e:=5}),
   ("none",{base with data:=[[80,1,90,2],[100,0,0,2]]}),("empty",{base with data:=[]}),
   ("short",{base with budget:=9}),("tight",{base with budget:=10}),
   ("limited",{base with budget:=100}),("oldBoundary",{base with budget:=7796})]

def validate (d : Problem) (p : Price) (m : Meter) : IO Unit := do
  let r := m.r
  let s := r.best
  let z := payload d.width (fit d s) s
  let some vs := readProgram z.1 z.2 | throw (IO.userError "dangling reference")
  if vs.length != d.data.length || !(passes d r.paid s) || m.base > val d p s then
    throw (IO.userError "deployment or floor")
  if r.paid != d.data.length + m.setup + m.blocks + tick d * m.slots || m.unused > m.slots then
    throw (IO.userError "ledger")
  for (v,row) in vs.zip d.data do
    for j in List.range d.width do
      let y := output v row j
      if y > row.getD j 0 + d.e || row.getD j 0 > y + d.e then
        throw (IO.userError "error bound")

def checkPoints (d : Problem) (p : Price) : Nat → Nat → Meter → IO (List String)
  | 0,_,_ => throw (IO.userError "traversal limit")
  | n+1,k,m => do
    if !active d k m then return []
    let t := advance d p k m
    validate d p t
    let s := t.r.best
    let entry := s!"{score d s}/{deploy d s}/{t.unused}/{if t.r.todo.isEmpty then 1 else 0}"
    return entry :: (← checkPoints d p n (k+k) t)

def additional (id e : Nat) : Problem :=
  let rows := (List.range 3).map fun i =>
    let x := 60+7*i
    match (id/(4^i))%4 with
    | 0 => [x,x,x]
    | 1 => [x,x+4,x+1]
    | 2 => [x,x+1,x+5]
    | _ => [x,x-2,x+3]
  {data:=rows, width:=3, e:=e, budget:=2048, rent:=0, capacity:=99}

def recordAnswer (d : Problem) (p : Price) (m : Meter) : IO String := do
  validate d p m
  let r := m.r
  let s := r.best
  let a := s!"{score d s}/{deploy d s}/{stored d s (fit d s)}/{s.pool.length}/{s.saved.length}"
  return a ++ s!"/{r.paid}/{m.setup}/{m.blocks}/{m.slots}/{m.unused}/{total d p r}"

def trial (label : String) (d : Problem) (p : Price) : IO Unit := do
  let line := s!"{label}\t{d.e}\t{d.budget}\t{p.bits}\t{p.work}"
  if d.data.length + d.data.length > d.budget then
    IO.println (line ++ "\t-\t-\t-\t-\t-")
    return
  let a ← recordAnswer d p (runJob d p .directOnly)
  let b ← recordAnswer d p (runJob d p .guarded)
  let c ← recordAnswer d p (runJob d p .unguarded)
  let choice ← recordAnswer d p (choose d p)
  -- Only the offline evaluator continues beyond the controller's stop.
  let xs ← if admitted d p then
      checkPoints d p (d.budget+1) (first d) (seed d p)
    else pure []
  IO.println (line ++ "\t" ++ a ++ "\t" ++ b ++ "\t" ++ c ++ "\t" ++ choice ++ "\t" ++ String.intercalate "," xs)

def main (args : List String) : IO Unit := do
  IO.println "case\te\tB\tq\tp\tdirect\tguarded\tunguarded\tchoice\tpath"
  if args == ["grid"] then
    for B in [8,40,200,2048] do
      for e in [0,1] do
        for p in prices do
          for id in List.range 81 do
            trial (toString id) (job id e B) p
  else if args == ["fresh"] then
    for e in [0,1,2] do
      for id in List.range 64 do
        trial s!"f{id}" (additional id e) half
  else if args == ["examples"] then
    for (label,d) in cases5 do
      for p in prices do trial label d p
  else
    throw (IO.userError "expected grid, fresh or examples")
