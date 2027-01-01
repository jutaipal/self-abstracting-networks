import ReuseBands

namespace Wormhole.Nested.Reuse
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry
open Wormhole.Nested.Deep

/-- Alignment data plus the unchanged direct answer. Labels and prices
cannot recover the bands. No source observations are stored here. -/
structure Summary where
  cells : Bands
  flags : Mask
  tailCost : Nat
  literalCount : Nat

def one (d : Problem) (p : Price) (r : Row) : Summary :=
  let cs := bounds d.width d.e r
  let a := quoteBands cs
  let cost := p.bits*(2+a.2)+p.work*(1+d.buildExtra)
  let yes := a.1 && decide (cost < rawPrice d p)
  ⟨cs,[yes],if yes then cost else rawPrice d p,if a.1 then 0 else 1⟩

def combine (a b : Summary) : Summary :=
  ⟨join a.cells b.cells,a.flags++b.flags,a.tailCost+b.tailCost,
    a.literalCount+b.literalCount⟩

def expected (d : Problem) (p : Price) (xs : List Row) : Summary :=
  ⟨spec d.width d.e xs,xs.map (takeLeaf d p),(xs.map (bestRow d p)).sum,
    escapes d.width d.e xs⟩

theorem one_exact (d : Problem) (p : Price) (r : Row) :
    one d p r = expected d p [r] := by
  have h := forced_iff d.width d.e r
  rw [bounds_spec,quote_spec] at h
  simp only [one,expected,bounds_spec,quote_spec,List.map_cons,List.map_nil,
    List.sum_cons,List.sum_nil,Nat.add_zero,escapes,List.filter_cons,← h,
    bestRow,takeLeaf,leafPrice]
  cases hf : forced d.width d.e r <;> simp_all

theorem sum_concat (xs ys : List Nat) : (xs++ys).sum = xs.sum+ys.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih,Nat.add_assoc]

theorem combine_exact (d : Problem) (p : Price) (xs ys : List Row) :
    combine (expected d p xs) (expected d p ys) = expected d p (xs++ys) := by
  simp [combine,expected,join_spec,List.map_append,sum_concat,escapes]

/-- There are n-1 binary combines on a nonempty batch. The singleton
does not join an artificial identity block. -/
def ingest (d : Problem) (p : Price) : List Row → Summary
  | [] => ⟨(List.range d.width).map (fun _ => (0,none)),[],0,0⟩
  | [r] => one d p r
  | r::s::xs => combine (one d p r) (ingest d p (s::xs))

theorem exact_pass (d : Problem) (p : Price) (xs : List Row) :
    ingest d p xs = expected d p xs := by
  induction xs with
  | nil => rfl
  | cons r xs ih =>
    cases xs with
    | nil => exact one_exact d p r
    | cons s xs =>
      rw [ingest,ih,one_exact,combine_exact]
      rfl

/-- Any adjacent partition, including empty pieces. Rebalancing a tree
of chunks does not alter the model or the deeper decision. -/
theorem composable (d : Problem) (p : Price) (xs ys : List Row) :
    combine (ingest d p xs) (ingest d p ys) = ingest d p (xs++ys) := by
  rw [exact_pass,exact_pass,combine_exact,exact_pass]

def price (d : Problem) (p : Price) (s : Summary) :=
  p.bits * (1+8*d.data.length) + p.work*d.data.length + s.tailCost

/-- Cache the complete incumbent and its forced-literal lower bound.
No refitting is needed during the decision. -/
def resident (d : Problem) (p : Price) (s : Summary) : Meter :=
  let paid := d.data.length + feeFor d
  {r := ⟨paid,program d s.flags,[start d.data.length]⟩,
   base := floorCost d p s.literalCount,
   low := min (literalValue d p + p.work*d.data.length) (price d p s + p.work*paid),
   setup := feeFor d}

theorem cached (d : Problem) (p : Price) :
    resident d p (ingest d p d.data) = seed d p := by
  rw [exact_pass]
  simp only [resident,expected,seed,price,baseline,total,initial_price,exact_price]
  rfl

theorem joint (d : Problem) (p : Price) :
    quoteBands (ingest d p d.data).cells = assess d := by
  rw [exact_pass]
  rfl

theorem cached_price (d : Problem) (p : Price) :
    price d p (ingest d p d.data) = val d p (seed d p).r.best := by
  rw [exact_pass]
  simp only [seed,exact_price]
  rfl

/-- Operation accounting. The first decision remains charged. Each
fused row fit computes its interval, feasibility and price. The n row
validation slots are used for n-1 joins and a final decision. -/
def joins : List Row → Nat
  | [] => 0
  | [_] => 0
  | _::s::xs => 1 + joins (s::xs)

theorem count_joins (xs : List Row) : joins xs = xs.length-1 := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    cases xs with
    | nil => rfl
    | cons b xs => rw [joins,ih]; simp; omega

def setup (d : Problem) :=
  1 + d.data.length * (1+d.probeExtra) + joins d.data + (if d.data.isEmpty then 0 else 1)

theorem paid (d : Problem) : setup d = feeFor d := by
  rw [setup,count_joins,feeFor,tick]
  cases eq : d.data <;> simp [Nat.mul_add,Nat.add_mul] <;> omega

/-- If the time saved by removing validation is credited to a
standalone comparator instead, the gate has to repay this amount. -/
theorem incremental (d : Problem) :
    setup d = (1 + d.data.length * (1+d.probeExtra)) + d.data.length := by
  rw [paid,feeFor,tick]
  simp only [Nat.mul_add,Nat.mul_one,Nat.mul_two]
  omega

end Wormhole.Nested.Reuse
