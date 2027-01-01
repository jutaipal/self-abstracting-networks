import SingleGuarantee
import NestedPayload

open Wormhole.Nested Wormhole.Nested.Stop Wormhole.Nested.Single

-- Reproduce only the fixtures of StopGrid, with no training imports.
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

def job (id e budget : Nat) : Problem :=
  let rows := (List.range 4).map fun i =>
    let x := 10*(i+1)
    match (id/(3^i))%3 with
    | 0 => [x,x+1,x+2]
    | 1 => [x,x+2,x+1]
    | _ => [x,x-1,x]
  {data := rows, width := 3, e:=e, budget:=budget, rent:=0, capacity:=99}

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

def header := "case\te\tB\tq\tp\tscan\tstatus\tblocks\tpaid\tdeploy\tbits\tbuilt\tkept\tstored\tsetup\tslots\tunused\tfloor\tloss\tfull\thindsight\tpath"

def trial (label : String) (d : Problem) (p : Price) (s : Bool) : IO Unit := do
  let line := s!"{label}\t{d.e}\t{d.budget}\t{p.bits}\t{p.work}\t{if s then 1 else 0}"
  if d.data.length + d.data.length > d.budget then
    IO.println (line ++ "\tshort" ++ String.join (List.replicate 15 "\t-"))
    return
  let m := solveOne d p s true
  validate d p m
  let b := m.r.best
  let status := if !decide (room d s) then "budget"
    else if !enter d p s then "gate"
    else if m.r.todo.isEmpty then "complete"
    else if !decide (funded d (first d * 2^m.blocks) m) then "reserve"
    else "stop"
  -- Offline evaluation starts only after the live answer.
  let full := solveOne d p s false
  validate d p full
  let xs ← if decide (room d s) then
      checkPoints d p (d.budget+1) (first d) (bootstrap d p s)
    else pure []
  if xs.length != full.blocks then throw (IO.userError "length mismatch")
  let a := s!"{status}\t{m.blocks}\t{m.r.paid}\t{deploy d b}\t{score d b}\t{b.pool.length}"
  let z := s!"{b.saved.length}\t{stored d b (fit d b)}\t{m.setup}\t{m.slots}\t{m.unused}\t{m.base}"
  let y := s!"{total d p m.r}\t{total d p full.r}\t{full.low}"
  IO.println (line ++ "\t" ++ a ++ "\t" ++ z ++ "\t" ++ y ++ "\t" ++ String.intercalate "," xs)

def games : IO Unit := do
  IO.println "a\tg\tc1\tc2\tc3\tbuy\tworst"
  for a in List.range 6 do
    for g in List.range 11 do
      for i in List.range 4 do
        for j in [i:5] do
          for k in [j:6] do
            IO.println s!"{a}\t{g}\t{i}\t{j}\t{k}\t{if buy a g i then 1 else 0}\t{worst a g [i,j,k]}"

def main (args : List String) : IO Unit := do
  if args == ["game"] then
    games
    return
  IO.println header
  if args == ["grid"] then
    for B in [8,40,200,2048] do
      for e in [0,1] do
        for p in prices do
          for id in List.range 81 do
            for s in [false,true] do
              trial (toString id) (job id e B) p s
  else
    for (label,d) in cases5 do
      for p in prices do
        for s in [false,true] do trial label d p s
