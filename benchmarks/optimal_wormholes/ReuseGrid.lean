import ReuseProof

open Wormhole.Nested Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry
open Wormhole.Nested.Deep Wormhole.Nested.Reuse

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

def recordAnswer (d : Problem) (p : Price) (m : Meter) : IO String := do
  validate d p m
  let r := m.r
  let s := r.best
  let a := s!"{score d s}/{deploy d s}/{stored d s (fit d s)}/{s.pool.length}/{s.saved.length}"
  return a ++ s!"/{r.paid}/{m.setup}/{m.blocks}/{m.slots}/{m.unused}/{total d p r}"

def trial (label : String) (d : Problem) (p : Price) : IO Unit := do
  let a := s!"{label}\t{d.e}\t{d.budget}\t{p.bits}\t{p.work}"
  let head := a ++ s!"\t{d.capacity}\t{if d.nest then 1 else 0}"
  if d.data.length + d.data.length > d.budget then
    IO.println (head ++ String.join (List.replicate 4 "\t-"))
    return
  let answer := Reuse.solve d p
  let result ← recordAnswer d p answer
  let (m,buy) := decideOnce d p
  let before ← recordAnswer d p m
  let activePass := usePass d p
  if activePass then
    if m.setup != setup d then throw (IO.userError "work mismatch")
    -- Offline partition and projection checks after fixing the live answer.
    let s := ingest d p d.data
    if quoteBands s.cells != assess d then throw (IO.userError "joint fit")
    for i in List.range (d.data.length+1) do
      let t := Reuse.combine (ingest d p (d.data.take i)) (ingest d p (d.data.drop i))
      if t.cells != s.cells || t.flags != s.flags || t.literalCount != s.literalCount ||
          t.tailCost != s.tailCost || decideFrom d p t m != buy then
        throw (IO.userError "partition")
  IO.println (String.intercalate "\t" [head,before,result,toString activePass,toString buy])

def wave (path : String) : IO Unit := do
  -- One record per complete observed block. The price unit remains a row.
  for line in (← IO.FS.lines path) do
    let name::err::rows := line.splitOn "\t" | throw (IO.userError "block fields")
    let some e := err.toNat? | throw (IO.userError "error tolerance")
    let some data := rows.mapM (fun row => (row.splitOn ",").mapM String.toNat?)
      | throw (IO.userError "invalid measurement")
    let w := (data.headD []).length
    if w == 0 || data.any (fun row => row.length != w || row.any (· > 255)) then
      throw (IO.userError "block shape or range")
    let d : Problem := {data:=data,width:=w,e:=e,budget:=2048,rent:=0,capacity:=8*w}
    trial name d half

def challenge (id n e budget cap : Nat) (nest : Bool) : Problem :=
  let rows := (List.range n).map fun i =>
    let x := 101+17*i
    let radix := if n == 3 then 4 else 2
    match (id/(radix^i))%radix with
    | 0 => [x,x+5,x+3]
    | 1 => [x,x+6,x+3]
    | 2 => [x,x+8,x+1]
    | _ => [x,x-2,x+4]
  {data:=rows, width:=3, e:=e, budget:=budget, rent:=0, capacity:=cap, nest:=nest}

def main (args : List String) : IO Unit := do
  IO.println "case\te\tB\tq\tp\tcap\tnest\tprevious\tresult\tpass\tbuy"
  if let ["wave",file] := args then
    wave file
  else if args == ["challenge"] then
    for id in List.range 64 do
      for e in [0,1,2] do
        for (B,cap) in [(2048,99),(27,99),(28,99),(2048,0),(2048,12)] do
          trial s!"x{id}" (challenge id 3 e B cap true) half
        trial s!"x{id}" (challenge id 3 e 2048 99 true) ⟨16,1⟩
    for id in List.range 16 do
      for e in [0,1] do
        for nest in [false,true] do
          trial s!"y{id}" (challenge id 4 e 2048 99 nest) half
  else if args == ["grid"] then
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
    throw (IO.userError "expected grid, fresh, examples or challenge")
