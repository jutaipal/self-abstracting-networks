/-
Finite projection reference. Pure Lean, no data or external solver.
Signed integer output units and exhaustive binary input addresses.
The library is fixed for a projection and its replay.
-/
namespace SAN.FiniteProjection

def radius : Nat → Int
  | 0 => 0
  | k+1 => 3 * radius k + 1

def stride : Nat → Int
  | 0 => 1
  | k+1 => 3 * stride k

/-- Read k balanced ternary digits as zero. The division is Euclidean,
    including at negative arguments. -/
def snap : Nat → Int → Int
  | 0, z => z
  | k+1, z => 3 * snap k ((z + 1) / 3)

theorem snap_bound (k : Nat) (z : Int) :
    -radius k ≤ snap k z - z ∧ snap k z - z ≤ radius k := by
  induction k generalizing z with
  | zero => simp [radius, snap]
  | succ k ih =>
    have := ih ((z+1)/3)
    simp only [radius, snap]
    omega

theorem snap_stable (k : Nat) (z : Int) : snap k (snap k z) = snap k z := by
  induction k generalizing z with
  | zero => rfl
  | succ k ih =>
    simp only [snap]
    rw [show (3 * snap k ((z+1)/3) + 1) / 3 = snap k ((z+1)/3) by omega, ih]

/-- Refinement needs the residual with respect to the previous approximation. -/
theorem refine_residual (k : Nat) (z : Int) :
    snap (k+1) z + snap k (z - snap (k+1) z) = snap k z := by
  induction k generalizing z with
  | zero => simp only [snap]; omega
  | succ k ih =>
    let t := (z+1)/3
    have h := ih t
    have hd : (z - 3 * snap (k+1) t + 1) / 3 = t - snap (k+1) t := by
      unfold t
      omega
    change 3 * snap (k+1) t + 3 * snap k ((z - 3 * snap (k+1) t + 1) / 3) =
      3 * snap k t
    rw [hd]
    omega

theorem one_digit (k : Nat) (z : Int) :
    let d := snap k z - snap (k+1) z
    d = -stride k ∨ d = 0 ∨ d = stride k := by
  induction k generalizing z with
  | zero =>
    simp only [snap, stride]
    omega
  | succ k ih =>
    have h := ih ((z+1)/3)
    simp only [snap, stride] at h ⊢
    omega

inductive Word : Nat → Type where
  | empty : Word 0
  | next {n : Nat} : Bool → Word n → Word (n+1)

/-- A binary decision tree with the option to add and multiply subprograms.
    A split reads the next address bit. This is a branch model, not a
    physical assertion about the fan-out of shared input wires. -/
inductive Graph : Nat → Type where
  | lit {n} : Int → Graph n
  | split {n} : Graph n → Graph n → Graph (n+1)
  | add {n} : Graph n → Graph n → Graph n
  | mul {n} : Graph n → Graph n → Graph n

def run : {n : Nat} → Graph n → Word n → Int
  | _, .lit a, _ => a
  | _, .split l h, .next b w => if b then run h w else run l w
  | _, .add a b, w => run a w + run b w
  | _, .mul a b, w => run a w * run b w

/-- Independent arithmetic syntax. No lookup, branch, or calls to run.
    The shift reindexes the variables by skipping the first input bit. -/
inductive Formula : Nat → Type where
  | num {n} : Int → Formula n
  | bit {n} : Formula (n+1)
  | shift {n} : Formula n → Formula (n+1)
  | add {n} : Formula n → Formula n → Formula n
  | mul {n} : Formula n → Formula n → Formula n

def denote : {n : Nat} → Formula n → Word n → Int
  | _, .num a, _ => a
  | _, .bit, .next b _ => if b then 1 else 0
  | _, .shift a, .next _ w => denote a w
  | _, .add a b, w => denote a w + denote b w
  | _, .mul a b, w => denote a w * denote b w

def readback : {n : Nat} → Graph n → Formula n
  | _, .lit a => .num a
  | _, .split l h =>
    .add (.mul (.add (.num 1) (.mul (.num (-1)) .bit)) (.shift (readback l)))
         (.mul .bit (.shift (readback h)))
  | _, .add a b => .add (readback a) (readback b)
  | _, .mul a b => .mul (readback a) (readback b)

variable {n : Nat}

theorem readback_ok (g : Graph n) (w : Word n) :
    denote (readback g) w = run g w := by
  induction g with
  | lit => rfl
  | split l h il ih =>
    cases w with
    | next b t => cases b <;> simp [readback, denote, run, il, ih]
  | add a b ia ib => simp [readback, denote, run, ia, ib]
  | mul a b ia ib => simp [readback, denote, run, ia, ib]

def table : (m : Nat) → (Word m → Int) → Graph m
  | 0, f => .lit (f .empty)
  | m+1, f => .split (table m fun w => f (.next false w))
                     (table m fun w => f (.next true w))

theorem table_ok (f : Word n → Int) (w : Word n) : run (table n f) w = f w := by
  induction w with
  | empty => rfl
  | next b t ih => cases b <;> simp [table, run, ih]

def agree : (m : Nat) → (Word m → Int) → (Word m → Int) → Bool
  | 0, f, g => decide (f .empty = g .empty)
  | m+1, f, g =>
    agree m (fun w => f (.next false w)) (fun w => g (.next false w)) &&
    agree m (fun w => f (.next true w)) (fun w => g (.next true w))

theorem agree_ok (f g : Word n → Int) (w : Word n) (h : agree n f g = true) :
    f w = g w := by
  induction w with
  | empty => simpa [agree] using h
  | next b t ih =>
    simp only [agree, Bool.and_eq_true] at h
    cases b
    · exact ih (fun w => f (.next false w)) (fun w => g (.next false w)) h.1
    · exact ih (fun w => f (.next true w)) (fun w => g (.next true w)) h.2

/-- Try graphs in a fixed order, e.g. sorted by their encoded length.
    An empty or inadequate dictionary never invalidates the guarantee. -/
def choose (f : Word n → Int) : List (Graph n) → Graph n
  | [] => table n f
  | g :: gs => if agree n (run g) f then g else choose f gs

theorem choose_ok (f : Word n → Int) (lib : List (Graph n)) (w : Word n) :
    run (choose f lib) w = f w := by
  induction lib with
  | nil => exact table_ok f w
  | cons g gs ih =>
    rw [choose]
    split
    · rename_i h
      exact agree_ok (run g) f w h
    · exact ih

def write (k : Nat) (lib : List (Graph n)) (f : Word n → Int) : Graph n :=
  choose (fun w => snap k (f w)) lib

theorem projected (k : Nat) (lib : List (Graph n)) (f : Word n → Int) (w : Word n) :
    denote (readback (write k lib f)) w = snap k (f w) := by
  rw [readback_ok, write, choose_ok]

theorem certified (k : Nat) (lib : List (Graph n)) (f : Word n → Int) (w : Word n) :
    let d := denote (readback (write k lib f)) w - f w;
    -radius k ≤ d ∧ d ≤ radius k := by
  rw [projected]
  exact snap_bound k (f w)

/-- Rewriting the independently read formula recovers the very same graph.
    No assumption of idempotence or unique representations. -/
theorem canonical_replay (k : Nat) (lib : List (Graph n)) (f : Word n → Int) :
    write k lib (denote (readback (write k lib f))) = write k lib f := by
  have h : (fun w => snap k (denote (readback (write k lib f)) w)) =
      (fun w => snap k (f w)) := by
    funext w
    rw [projected, snap_stable]
  exact congrArg (fun t => choose t lib) h

/-- Reuse the old graph. The patch can use a different operator library. -/
def refine (k : Nat) (lib : List (Graph n)) (f : Word n → Int) (old : Graph n) : Graph n :=
  .add old (write k lib fun w => f w - run old w)

theorem refine_correct (k : Nat) (coarse fine : List (Graph n)) (f : Word n → Int)
    (w : Word n) :
    run (refine k fine f (write (k+1) coarse f)) w = run (write k fine f) w := by
  simp only [refine, run, write, choose_ok]
  exact refine_residual k (f w)

end SAN.FiniteProjection

#print axioms SAN.FiniteProjection.snap_bound
#print axioms SAN.FiniteProjection.snap_stable
#print axioms SAN.FiniteProjection.refine_residual
#print axioms SAN.FiniteProjection.one_digit
#print axioms SAN.FiniteProjection.readback_ok
#print axioms SAN.FiniteProjection.table_ok
#print axioms SAN.FiniteProjection.agree_ok
#print axioms SAN.FiniteProjection.choose_ok
#print axioms SAN.FiniteProjection.projected
#print axioms SAN.FiniteProjection.certified
#print axioms SAN.FiniteProjection.canonical_replay
#print axioms SAN.FiniteProjection.refine_correct
