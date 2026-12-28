import CertifiedSearch
import SearchBarrier

open CompressionSearch
namespace CompressionSearch.Demo

/-
A finite code. Each of six fixed blocks contains 8 raw bits. A model has a
six-bit presence mask and four parameter bits per enabled component. The
toy uses one fixed parameter setting per component. Blocks 0 and 1 require
BOTH components 0 and 1. An enabled prediction sends one flag bit if exact,
else the flag followed by eight literal bits. A disabled block costs 8.
The six bits of "world" mark successes, unknown to the pruning bound.
-/
def blocks := List.range 6
def models := List.range 64
def on (a i : Nat) : Bool :=
  if i < 2 then a.testBit 0 && a.testBit 1 else a.testBit i

def model (a : Nat) := 6 + 4 * blocks.countP (fun i => a.testBit i)

def block (i : Nat) : Block Nat where
  tag a := if on a i then 1 else 0
  lo t := if t = 0 then 8 else 1
  hi t := if t = 0 then 8 else 9
  ordered t := by split <;> omega

def lengthAt (world i t : Nat) : Nat :=
  if t = 0 then 8 else if world.testBit i then 1 else 9

def caps : List Nat → Cap Nat
  | [] => ⟨fun _ _ => 0, by simp, by simp⟩
  | i :: is => (block i).cap.plus (caps is)

def residual (world : Nat) : List Nat → Nat → Nat
  | [], _ => 0
  | i :: is, a => lengthAt world i ((block i).tag a) + residual world is a

theorem caps_valid (world : Nat) (is : List Nat) :
    Respects (caps is) (residual world is) := by
  induction is with
  | nil => intro a b; simp [residual]
  | cons i is ih =>
    have h : Respects (block i).cap (fun a => lengthAt world i ((block i).tag a)) := by
      apply (block i).sound
      intro t
      simp only [block,lengthAt]
      split
      · omega
      · split <;> omega
    exact add_sound h ih

def solve (w tol : Nat) (order : List Nat) : State Nat :=
  let r := residual w blocks
  scan (caps blocks) model r tol (initial model r 0) order

theorem demo_correct (w tol : Nat) (order : List Nat) :
    ∀ a ∈ 0 :: order, (solve w tol order).bits ≤ total model (residual w blocks) a + tol :=
  (search_correct (caps_valid w blocks) model tol 0 order).2.2

def score (w a : Nat) := total model (residual w blocks) a

-- Greedy control enumerates every single addition, taking the cheapest
-- strictly improving one at each step and permanently keeping accepted edits.
def greedy (w : Nat) (a : Nat) : Nat → Nat
  | 0 => a
  | k+1 =>
    let next := blocks.foldl (fun best i =>
      let trial := a ||| (1 <<< i)
      if score w trial < score w best then trial else best) a
    if a == next then a else greedy w next k

def checkRow (w tol : Nat) (reverse : Bool) : IO Unit := do
  let r := residual w blocks
  let xs := if reverse then models.reverse else models
  let s := solve w tol xs
  let brute := (models.map (score w)).min?.getD 0
  let g := greedy w 0 6
  let cert := gap (caps blocks) s.seen model s.bits models
  let some h := cert | throw (IO.userError "inconsistent readings")
  if s.bits != score w s.best || s.bits > brute + tol || h > tol ||
      brute > score w g || s.seen.length > 64 || s.seen.any (fun u => u.lo != r u.atModel) then
    throw (IO.userError s!"audit failure in world {w}")
  IO.println s!"{w},{tol},{reverse},{g},{score w g},{s.best},{s.bits},{brute},{s.seen.length},{h}"

def tests : IO Unit := do
  -- Intervals, ties, a deliberately impossible reading, and a broken prior.
  let d := caps blocks
  let good : List (Reading Nat) := [⟨0,48,48⟩,⟨1,47,49⟩]
  let bad : List (Reading Nat) := [⟨0,48,48⟩,⟨1,30,47⟩]
  if !consistent d good || (gap d bad model 54 models).isSome then
    throw (IO.userError "interval audit failed")
  -- Unsound zero caps hide every possible saving. Fits on the few readings
  -- cannot validate the unseen assumption. The failed search is intentional.
  let naive := scan (caps []) model (residual 7 blocks) 0
    (initial model (residual 7 blocks) 0) models
  if naive.bits != 54 || score 7 7 != 45 || naive.seen.length != 1 then
    throw (IO.userError "expected counterexample was absent")
  IO.println "world,tol,reverse,greedy_mask,greedy_bits,selected_mask,selected_bits,brute_bits,scored,possible_gain"
  for w in models do
    for tol in [0,3] do
      for rev in [false,true] do checkRow w tol rev

end CompressionSearch.Demo

def main : IO Unit := CompressionSearch.Demo.tests
