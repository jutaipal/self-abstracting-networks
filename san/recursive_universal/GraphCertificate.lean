import Std

/- Fitted seam plans index the growing raw + seam pool. GraphLan instead
   numbers explicit instructions and uses an ordered output list. Reconstruct
   both independently. Exact binary64 words enter the kernel as naturals. -/
namespace RecursiveCertificate

structure Scale where
  mean : Nat
  sd : Nat
  lo : Nat
  hi : Nat

inductive Seam where
  | linear (i : Nat)
  | quad (i : Nat)
  | product (i j : Nat)
  | signGate (i j threshold : Nat)
  | dualCos (i frequency : Nat)
  | dualSin (i frequency : Nat)

inductive Op where
  | input (col : Nat)
  | square (i : Nat)
  | mul (i j : Nat)
  | gate (i threshold : Nat)
  | cosine (i frequency : Nat)
  | sine (i frequency : Nat)

-- The optional residual has fixed, ordered polynomial features and a
-- separate intercept. An absent residual has width zero and no coefficients.
structure Tail where
  width : Nat
  beta : List Nat

def Tail.valid (t : Tail) (n : Nat) : Bool :=
  let k := t.width
  if k == 0 then t.beta.isEmpty else
    k <= n && t.beta.length == 1 + 2*k + k*(k-1)/2

structure Fit where
  scales : List Scale
  tail : Tail
  seams : List Seam
  beta : List Nat

structure Graph where
  scales : List Scale
  tail : Tail
  code : List Op
  outputs : List Nat
  intercept : Nat
  weights : List Nat

inductive Term where
  | raw (i : Nat)
  | centeredSquare (x : Term)
  | times (x y : Term)
  | sign (x : Term) (threshold : Nat)
  | cos (x : Term) (frequency : Nat)
  | sin (x : Term) (frequency : Nat)

structure Model where
  scales : List Scale
  tail : Tail
  columns : List Term
  beta : List Nat

def seamStep (pool : List Term) (s : Seam) : Option Term := do
  match s with
  | .linear i => pool[i]?
  | .quad i => return .centeredSquare (← pool[i]?)
  | .product i j => return .times (← pool[i]?) (← pool[j]?)
  | .signGate i j t => return .times (← pool[i]?) (.sign (← pool[j]?) t)
  | .dualCos i k => return .cos (← pool[i]?) k
  | .dualSin i k => return .sin (← pool[i]?) k

def fitted (s : Fit) : Option Model := do
  guard (s.tail.valid s.scales.length)
  guard (s.beta.length == s.seams.length + 1)
  let raw := (List.range s.scales.length).map Term.raw
  let pool ← s.seams.foldlM (fun xs op => do
    let t ← seamStep xs op
    return xs ++ [t]) raw
  return ⟨s.scales, s.tail, pool.drop raw.length, s.beta⟩

def nodeStep (n : Nat) (regs : List Term) (op : Op) : Option Term := do
  match op with
  | .input col => guard (col < n); return .raw col
  | .square i => return .centeredSquare (← regs[i]?)
  | .mul i j => return .times (← regs[i]?) (← regs[j]?)
  | .gate i t => return .sign (← regs[i]?) t
  | .cosine i f => return .cos (← regs[i]?) f
  | .sine i f => return .sin (← regs[i]?) f

def projected (g : Graph) : Option Model := do
  guard (g.tail.valid g.scales.length)
  guard (g.outputs.length == g.weights.length)
  let regs ← g.code.foldlM (fun xs op => do
    let t ← nodeStep g.scales.length xs op
    return xs ++ [t]) []
  let cols ← g.outputs.mapM (fun i => regs[i]?)
  return ⟨g.scales, g.tail, cols, g.intercept :: g.weights⟩

-- Existence excludes two failed translations agreeing by accident.
def Certified (s : Fit) (g : Graph) : Prop :=
  ∃ m, fitted s = some m ∧ projected g = some m

def fl (word : Nat) := Float.ofBits (UInt64.ofNat word)
abbrev Batch := List (List Float)

def standardize (p : Scale) (x : Float) : Float :=
  (min (fl p.hi) (max (fl p.lo) x) - fl p.mean) / fl p.sd

-- The square is centered over the prediction batch, just as in _build_design.
def column (xs : Batch) : Term → List Float
  | .raw i => xs.map (fun row => row.getD i 0)
  | .centeredSquare a =>
      let v := (column xs a).map (fun x => x*x)
      let avg := v.foldl (· + ·) 0 / Float.ofNat v.length
      v.map (· - avg)
  | .times a b => List.zipWith (· * ·) (column xs a) (column xs b)
  | .sign a t => (column xs a).map (fun x => if x >= fl t then 1 else -1)
  | .cos a k => (column xs a).map (fun x => Float.cos (6.283185307179586 * fl k * x))
  | .sin a k => (column xs a).map (fun x => Float.sin (6.283185307179586 * fl k * x))

def tailTerms (k : Nat) : List Term :=
  let ids := List.range k
  let pairs := ids.flatMap fun i =>
    (ids.drop (i+1)).map fun j => Term.times (.raw i) (.raw j)
  ids.map Term.raw ++ (ids.map fun i => Term.times (.raw i) (.raw i)) ++ pairs

def readout (z : Batch) (cols : List Term) (beta : List Nat) : Option (List Float) := do
  let b ← beta.head?
  guard (cols.length == beta.tail.length)
  return (cols.zip beta.tail).foldl (fun acc pair =>
    List.zipWith (fun y x => y + fl pair.2 * x) acc (column z pair.1))
    (List.replicate z.length (fl b))

def predict (m : Model) (xs : Batch) : Option (List Float) := do
  guard (!xs.isEmpty && xs.all (fun row => row.length == m.scales.length))
  let z := xs.map (List.zipWith standardize m.scales)
  let base ← readout z m.columns m.beta
  if m.tail.width == 0 then return base
  let residual ← readout z (tailTerms m.tail.width) m.tail.beta
  return List.zipWith (· + ·) base residual

theorem allBatches {s : Fit} {g : Graph} (h : Certified s g) (xs : Batch) :
    (fitted s).bind (fun m => predict m xs) =
    (projected g).bind (fun m => predict m xs) := by
  obtain ⟨_, hs, hg⟩ := h
  rw [hs, hg]

def probe (g : Graph) (words : List (List Nat)) : List Nat :=
  let ys := (projected g).bind (fun m => predict m (words.map (List.map fl)))
  (ys.getD []).map (fun y => y.toBits.toNat)

end RecursiveCertificate
