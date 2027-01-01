import ScheduleLive
import NestedPayload

open Wormhole.Nested Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Checkpoint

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

/-- Offline trace of improvements. Charge two units per probe and no
checkpoints. The common deployment reserve makes the traversal independent
of the position of every checkpoint. -/
def oracle (d : Problem) (p : Price) : IO (Nat × Bool × String) := do
  let mut r := init d
  let mut changes : Array String := #[]
  let mut visited := 0
  for i in [:free d / 2] do
    if r.todo.isEmpty then break
    let t := (execute d p 1 (prepay r 2)).1
    if val d p t.best < val d p r.best then
      validate d p {r:=t, base:=0, low:=0, slots:=i+1}
      changes := changes.push s!"{i+1}/{score d t.best}/{deploy d t.best}"
    r := t
    visited := i+1
  return (visited,r.todo.isEmpty,String.intercalate "," changes.toList)

def showSizes (xs : List Nat) := String.intercalate "," (xs.map toString)

def header := "case\te\tB\tq\tp\tscan\tstatus\tsetup\tpaid\tslots\tunused\tchecks\tbits\tdeploy\tstored\tbuilt\tkept\tloss\th\tmaxchecks\ttax\tplan\tfull\tbestcheck\tvisited\tclosed\tchanges"

def trial (label : String) (d : Problem) (p : Price) : IO Unit := do
  let lead := s!"{label}\t{d.e}\t{d.budget}\t{p.bits}\t{p.work}"
  if d.data.length + d.data.length > d.budget then
    for s in [0,1] do IO.println (lead ++ s!"\t{s}\tshort" ++ String.join (List.replicate 20 "\t-"))
    return
  -- Compute both live answers before undertaking any oracle work.
  let a := Checkpoint.solve d p false true
  let b := Checkpoint.solve d p true true
  validate d p a
  validate d p b
  let (seen,closed,log) ← oracle d p
  for (scan,m) in [(false,a),(true,b)] do
    let full := Checkpoint.solve d p scan false
    validate d p full
    let h := target d p scan (gap d p (bootstrap d p scan))
    let maxChecks := limit d p scan h
    let z := cursor d p scan h
    let ks := if h == 0 then [] else blocks z
    if ks.sum != h || ks.length > maxChecks || ks.any (· == 0) then
      throw (IO.userError "schedule")
    let reason := if target d p scan (coarseGap d p) == 0 then "gate"
      else if h == 0 then "scan"
      else if m.r.todo.isEmpty then "complete"
      else if m.blocks == ks.length then "horizon"
      else "stop"
    let s := m.r.best
    let step := s!"{if scan then 1 else 0}\t{reason}\t{m.setup}\t{m.r.paid}\t{m.slots}\t{m.unused}\t{m.blocks}"
    let price := s!"{score d s}\t{deploy d s}\t{stored d s (fit d s)}\t{s.pool.length}\t{s.saved.length}\t{total d p m.r}"
    let planLine := s!"{h}\t{maxChecks}\t{tax ks}\t{showSizes ks}\t{total d p full.r}\t{full.low}"
    IO.println (lead ++ "\t" ++ step ++ "\t" ++ price ++ "\t" ++ planLine ++ s!"\t{seen}\t{if closed then 1 else 0}\t{log}")

def main (args : List String) : IO Unit := do
  if args == ["partitions"] then
    IO.println "h\tm\ttax\tplan"
    for h in [1:17] do
      for m in [1:h+1] do
        let z := choose ((2*h).log2+1) m h
        IO.println s!"{h}\t{m}\t{tax (blocks z)}\t{showSizes (blocks z)}"
    return
  IO.println header
  if args == ["grid"] then
    for B in [8,40,200,2048] do
      for e in [0,1] do
        for p in prices do
          for i in List.range 81 do trial (toString i) (job i e B) p
  else
    for (label,d) in cases5 do
      for p in prices do trial label d p
