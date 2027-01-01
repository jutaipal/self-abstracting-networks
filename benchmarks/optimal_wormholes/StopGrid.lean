import StopReplay
import NestedPayload

open Wormhole.Nested Wormhole.Nested.Stop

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

/-- All permutations of one multiset of centred rows form one fold. -/
def foldId (id : Nat) :=
  let xs := (List.range 4).map (fun i => (id/(3^i))%3)
  10 * xs.count 0 + xs.count 1

def header := "case\te\tB\tq\tp\tmode\tstatus\tpaid\tdeploy\tscore\tstored\tbuilt\tkept\tloss\ttrace"

def describe (label : String) (d : Problem) (p : Price) (mode : String) (r : Run)
    (details : String := "-") : IO Unit := do
  let line := s!"{label}\t{d.e}\t{d.budget}\t{p.bits}\t{p.work}\t{mode}"
  let s := r.best
  let f := fit d s
  let u := payload d.width f s
  let some vs := readProgram u.1 u.2 | throw (IO.userError "dangling reference")
  if vs.length != d.data.length || !(passes d r.paid s) then
    throw (IO.userError "invalid deployment")
  for (v,row) in vs.zip d.data do
    for j in List.range d.width do
      let y := output v row j
      if y > row.getD j 0 + d.e || row.getD j 0 > y + d.e then
        throw (IO.userError "reconstruction exceeds e")
  let status := if r.todo.isEmpty then "proved" else if decide (fund d r) then "policy" else "reserve"
  if mode == "full" && status == "policy" then throw (IO.userError "fuel")
  IO.println (line ++ s!"\t{status}\t{r.paid}\t{deploy d s}\t{score d s}\t{stored d s f}" ++
    s!"\t{s.pool.length}\t{s.saved.length}\t{total d p r}\t{details}")

def showTrace (x : Trace) : String :=
  String.intercalate "," (toString x.now :: x.later.map fun (b,v) =>
    (if b then "+" else "-") ++ toString v)

def showPlan : Policy → String
  | .stop => "s"
  | .go a b => "g" ++ showPlan a ++ showPlan b

def samples := List.range 81

def horizon := 11

def grid (e budget : Nat) (p : Price) : IO Unit := do
  let traces := samples.map fun i =>
    let d := job i e budget
    (foldId i,record d p horizon 0 (init d))
  for fold in (samples.map foldId).eraseDups do
    let history := (traces.filter (fun x => x.1 != fold)).map Prod.snd
    let (opt,plan) := train horizon history
    let small := (train 7 history).1
    if loss horizon history plan != opt then throw (IO.userError "training mismatch")
    for i in samples.filter (fun j => foldId j == fold) do
      let d := job i e budget
      let live := play d p plan 0 (init d)
      let full := search d p budget (init d)
      let some (_,t) := traces[i]? | throw (IO.userError "missing trace")
      if total d p live != replay horizon t plan then throw (IO.userError "live mismatch")
      describe (toString i) d p "full" full (showTrace t)
      describe (toString i) d p "learn" live s!"{fold},{opt},{small},{showPlan plan}"

def main (args : List String) : IO Unit := do
  IO.println header
  if args == ["grid"] then
    for budget in [8,40,200,2048] do
      for e in [0,1] do
        for p in prices do grid e budget p
  else
    for (label,d) in cases5 do
      for p in prices do
        if d.data.length + d.data.length > d.budget then
          IO.println s!"{label}\t{d.e}\t{d.budget}\t{p.bits}\t{p.work}\tfull\tshort\t-\t-\t-\t-\t-\t-\t-\t-"
        else
          let r := init d
          describe label d p "full" (search d p d.budget r) (showTrace (record d p 14 0 r))
