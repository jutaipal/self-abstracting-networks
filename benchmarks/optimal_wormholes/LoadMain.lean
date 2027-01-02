import DiscoveryExecution

open Discovery

def numbers (s : String) : Array Nat :=
  ((s.splitOn ",").map String.toNat!).toArray

def readBatch (m : Nat) (s : String) : Batch :=
  let chunks := s.splitOn ";"
  let fs := chunks.tail.map fun line =>
    let row := numbers line
    Form.mk m row[0]! row[1]! row[2]! row[3]!
  ⟨chunks.head!.toNat!, fs⟩

def readJob (s : String) : Job :=
  let chunks := s.splitOn " "
  let params := numbers chunks.head!
  let batches := chunks.tail.toArray.mapIdx fun i v => readBatch i v
  ⟨params[0]!, params[1]!, batches⟩

def main (args : List String) : IO Unit := do
  let data ← IO.FS.readFile args.head!
  for line in data.splitOn "\n" do
    if !line.isEmpty then
      let fields := line.splitOn "|"
      let tag := fields.head!
      let table := fields.tail
      let header := table.head!
      let jobs := table.tail.map readJob
      let actions := (List.range 64).tail
      let c := costs jobs
      if header == "fit" then
        let r := deriveRule actions c
        IO.println s!"{tag} {r.first} {r.miss} {r.gain} {risk c r}"
      else
        let row := numbers header
        let r := Rule.mk row[0]! row[1]! row[2]!
        for job in jobs do
          let st := deploy job r
          match answer job st with
          | none => IO.println s!"{tag} {st.paid} -1 -1 0 0 0"
          | some t =>
            IO.println s!"{tag} {st.paid} {t.source} {t.keep} {t.bits} {t.sse} {t.run}"
