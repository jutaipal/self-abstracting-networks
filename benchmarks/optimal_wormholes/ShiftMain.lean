import SafeRemoval
import DiscoveryExecution

/- Input is a frozen table of calibration quotes. No test losses. -/
namespace Shift

structure Quote where
  id : Nat
  bits : Nat
  work : Nat
  loss : List Nat
  delta : List Nat
  deriving Inhabited

def parseQuote (s : String) : Quote :=
  let xs := (s.splitOn ",").map String.toNat!
  ⟨xs[0]!, xs[1]!, xs[2]!, (xs.drop 3).take 8, xs.drop 11⟩

/-- Check the split required by safe_iff on the actual data. -/
def worst (xs : List Nat) (k : Nat) : Nat :=
  let order := xs.mergeSort (fun a b => decide (b ≤ a))
  let hi := order.take k
  let lo := order.drop k
  let t := hi.getLast!
  if xs.length == 8 && hi.length == k && k > 0 &&
     hi.all (fun x => decide (t ≤ x)) && lo.all (fun x => decide (x ≤ t))
  then hi.sum
  else panic! "bad loss partition"

def choose (qs : List Quote) (budget paid cap offset k : Nat) (paired : Bool) : Nat :=
  let ok := qs.filter fun q =>
    decide (paid + q.work ≤ budget) &&
    decide (worst q.loss k ≤ k*cap) &&
    (!paired || decide (worst q.delta k ≤ k*offset))
  match ok with
  | [] => 0
  | head :: tail =>
    let answer := Discovery.best (fun q => q.bits * 4096 + q.work) head tail
    answer.id + 1

def process (line : String) : String :=
  let blocks := line.splitOn "|"
  let spec := blocks.head!.splitOn ","
  let budget := spec[1]!.toNat!
  let paid := spec[2]!.toNat!
  let cap := spec[3]!.toNat!
  let offset := spec[4]!.toNat!
  let qs := blocks.tail.map parseQuote
  let pick := choose qs budget paid cap offset
  let choices := [pick 8 false, pick 4 false, pick 4 true, pick 1 false]
  let frontier := qs.map fun q =>
    let good := (List.range 8).filter fun i => worst q.loss (i+1) ≤ (i+1)*cap
    good.head?.map (fun i => i+1) |>.getD 0
  String.intercalate "," (spec.head! :: (choices ++ frontier).map toString)

end Shift

def main (args : List String) : IO Unit := do
  let data ← IO.FS.readFile args.head!
  for line in data.splitOn "\n" do
    if !line.isEmpty then IO.println (Shift.process line)
