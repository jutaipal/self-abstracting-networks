import NestedPayload
import NestedCounts

open Wormhole.Nested

def trial : Problem :=
  {data := [[10,13,10,15],[20,20,25,22],[30,33,30,35],[40,40,45,42],[50,53,50,55]],
   width:=4, e:=0, budget:=10000, rent:=0, capacity:=999}

def permuted : Problem :=
  {trial with data := [[10,13,10,15],[30,33,30,35],[50,53,50,55],[20,20,25,22],[40,40,45,42]]}

def examples : List (String × Problem) :=
  [("base", trial), ("flat",{trial with nest:=false}),
   ("shuffled",permuted), ("shuffledFlat",{permuted with nest:=false}),
   ("short",{trial with budget:=7790}), ("searched",{trial with budget:=7795}),
   ("literal",{trial with budget:=7796}), ("one",{trial with budget:=7797}),
   ("two",{trial with budget:=7798}), ("three",{trial with budget:=7799}),
   ("four",{trial with budget:=7800}), ("five",{trial with budget:=7801}),
   ("flatAt7796",{trial with budget:=7796,nest:=false}),
   ("lowRent",{trial with rent:=4}), ("tie",{trial with rent:=5}),
   ("mediumRent",{trial with rent:=6}), ("highRent",{trial with rent:=40}),
   ("noSpace",{trial with capacity:=0}), ("limit",{trial with capacity:=30}),
   ("error1",{trial with e:=1}), ("error5",{trial with e:=5}),
   ("novel",{trial with data:=[[80,1,90,2],[10,13,10,15],[40,41,42,43],[60,63,60,63]],e:=1}),
   ("none",{trial with data:=[[80,1,90,2],[100,0,0,2]]}),
   ("empty",{trial with data:=[]}),
   ("fourRows",{trial with data:=trial.data.take 4})]

def gridJob (id err regime : Nat) : Problem :=
  let data := (List.range 4).map fun i =>
    let x := 10*(i+1)
    match (id/(3^i))%3 with
    | 0 => [x,x+1,x+2]
    | 1 => [x,x+2,x+1]
    | _ => [x,x-1,x]
  {data := data, width := 3, e:=err, nest:=regime != 3,
   budget := if regime == 2 then 892 else 1000,
   rent := if regime == 1 then 8 else 0,
   capacity := if regime == 2 then 11 else 99}

def printRow (label : String) (d : Problem) (detail : Bool) : IO Unit := do
  let line := s!"{label}\t{d.budget}\t{d.e}\t{d.rent}\t{d.capacity}\t{d.nest}"
  match solve d with
  | .unsearched => IO.println (line ++ "\tshort\t\t\t\t\t\t\t\t")
  | .infeasible => IO.println (line ++ "\tinfeasible\t\t\t\t\t\t\t\t")
  | .won s ts =>
    let f := fit d s
    let p := payload d.width f s
    let some vs := readProgram p.1 p.2 | throw (IO.userError "dangling reference")
    if vs.length != d.data.length then throw (IO.userError "wrong output length")
    for (v,r) in vs.zip d.data do
      for j in List.range d.width do
        let y := output v r j
        if y > r.getD j 0 + d.e || r.getD j 0 > y + d.e then
          throw (IO.userError "reconstruction failure")
    let names := ts.eraseDups.map fun (a,b) => s!"{a}/{b}"
    let some (b,k) := Wormhole.pick (pairWork d) ts | throw (IO.userError "no optimal counts")
    let prices := s!"{score d s}\t{size d s f}\t{stored d s f}\t{deploy d s}"
    let options := String.intercalate "," names
    let out := line ++ "\tok\t" ++ prices ++ "\t" ++ options ++ s!"\t{b}/{k}"
    if detail then
      IO.println (out ++ s!"\t{planning d}\t" ++ (reprStr p).replace "\n" " ")
    else IO.println (out ++ "\t\t")

def main (args : List String) : IO Unit := do
  IO.println "case\tbudget\te\trent\tcapacity\tnested\tstatus\tobjective\tbits\tstored\tdeploy\tall_counts\tmin_work_pair\tplanning\tprogram"
  if args == ["grid"] then
    for i in List.range 81 do
      for e in [0,1] do
        for mode in List.range 4 do
          printRow s!"{i}-{e}-{mode}" (gridJob i e mode) false
  else
    for (label,d) in examples do printRow label d true
