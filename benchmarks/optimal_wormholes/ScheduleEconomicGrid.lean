import ScheduleEconomic
open Wormhole.Nested.Checkpoint.Economic

-- Entries are sufficient statistics of the instance, fixed before
-- consulting any paid traces. The final column is a worst-case bound.
def emit (v f n u a : Nat) (room : Bool) : IO Unit :=
  IO.println s!"{v}\t{f}\t{n}\t{u}\t{a}\t{if room then 1 else 0}\t{if finishAll v f n u a room then 1 else 0}\t{guarantee v f n u a room}"

def main : IO Unit := do
  IO.println "v\tf\tn\tunit\tfee\troom\tbuy\tregret"
  for v in List.range 9 do
    for n in List.range 6 do
      for u in [0,1,2,3] do
        for a in [0,1,2] do
          for room in [true,false] do emit v 0 n u a room
  -- Four-row jobs have the same dimensions and coarse bound.
  for b in [8,40,200,2048] do
    for (q,p) in [(1,0),(16,1),(2,1),(1,4)] do
      let w := b-24
      let v := 105*q+4*p
      let f := 33*q+4*p
      emit v f (w/2) (2*p) p (decide (2*(w/2)+1 ≤ w))
      emit v f ((w-1)/2) (2*p) p (decide (2*((w-1)/2)+1 ≤ w))
