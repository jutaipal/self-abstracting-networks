import Attribution

/- A worst-case bound on experiment size, even if the observer has access to
   all workloads of that size, unlimited repeat trials and arbitrary policies.
   Everything here is relative to the three specified shortest-path machines.
   A common cost schedule is public. Both intercept and slope are unrestricted. -/
namespace NativeCapacity
open Attribution

inductive ISA where | forward | backward | both deriving DecidableEq

structure Setting where
  plus : Nat
  minus : Nat
  half : Nat

def size (x : Setting) := x.plus + x.minus + x.half
abbrev Test (n : Nat) := { x : Setting // size x ≤ n }

def right (n : Nat) : Test n := ⟨⟨n, 0, 0⟩, by simp [size]⟩
def left (n : Nat) : Test n := ⟨⟨0, n, 0⟩, by simp [size]⟩

/-- A unit turn costs one tick, or three if only its opposite is present.
    A half turn costs two on all three machines. -/
def run (m : ISA) (x : Setting) : Int :=
  match m with
  | .forward => x.plus + 3*(x.minus : Int) + 2*(x.half : Int)
  | .backward => 3*(x.plus : Int) + x.minus + 2*(x.half : Int)
  | .both => (x.plus : Int) + x.minus + 2*(x.half : Int)

structure World where
  code : ISA
  setup : Int
  drift : Int

variable {n : Nat}

def meter (write : Test n → Int) (w : World) (p : Test n) : Int :=
  write p - run w.code p.val + w.setup + w.drift * (size p.val : Int)

def Near (r value y : Int) := value - r ≤ y ∧ y ≤ value + r

def AllReadings (write : Test n → Int) (r : Int) (w : World) (y : Test n → Int) :=
  ∀ p, Near r (meter write w p) (y p)

def TwoReadings (write : Test n → Int) (r : Int) (w : World) (y : Int × Int) :=
  Near r (meter write w (right n)) y.1 ∧ Near r (meter write w (left n)) y.2

/-- Write costs and equal-size setup costs cancel before classification.
    Positive contrast means backward execution costs more. -/
def contrast (write : Test n → Int) (y : Int × Int) :=
  (y.1 - write (right n)) - (y.2 - write (left n))

def decideISA (n : Nat) (z : Int) : ISA :=
  if (n : Int) < z then .forward else if z < -(n : Int) then .backward else .both

theorem recover (write : Test n → Int) (r : Int) (large : 2*r < (n : Int))
    (w : World) (y : Int × Int) (fit : TwoReadings write r w y) :
    decideISA n (contrast write y) = w.code := by
  rcases w with ⟨m,b,d⟩
  cases m <;>
    simp only [TwoReadings, meter, right, left, size, run, Near,
      Nat.add_zero, Nat.zero_add, Int.ofNat_zero] at fit <;>
    simp only [decideISA, contrast, right, left] <;>
    split <;> first | rfl | omega | (split <;> first | rfl | omega)

theorem two_suffice (write : Test n → Int) (r : Int) (large : 2*r < (n : Int)) :
    CanTell (TwoReadings write r) World.code := by
  exact ⟨fun y => some (decideISA n (contrast write y)),
    fun w y fit => congrArg some (recover write r large w y fit)⟩

/-- An adversary can give the very same response function for *all* permitted
    tests. This strategy can simply repeat its answer on every visit. -/
theorem universal_collision (write : Test n → Int) (r : Int) (small : (n : Int) ≤ 2*r) :
    ∃ y, AllReadings write r ⟨.forward, 2*r, 0⟩ y ∧
      AllReadings write r ⟨.both, 0, 0⟩ y := by
  let y := fun p : Test n => write p - run .both p.val + r - p.val.minus
  refine ⟨y, ?_, ?_⟩
  all_goals
    intro p
    have lim : p.val.plus + p.val.minus + p.val.half ≤ n := p.property
    simp only [meter, Near, y, run, Int.zero_mul]
    omega

theorem capacity (write : Test n → Int) (r : Int) :
    CanTell (AllReadings write r) World.code ↔ 2*r < (n : Int) := by
  constructor
  · intro can
    apply Classical.byContradiction
    intro small
    obtain ⟨y,hy,gy⟩ := universal_collision write r (by omega)
    have impossible : ISA.forward = ISA.both := (criterion _ _).mp can _ _ y hy gy
    contradiction
  · intro large
    obtain ⟨d, hd⟩ := two_suffice write r large
    exact ⟨fun y => d (y (right n), y (left n)),
      fun w _ fit => hd w _ ⟨fit _, fit _⟩⟩

/-- The unrestricted setup alone makes every single test ambiguous. -/
theorem single (write : Test n → Int) (r : Int) (hr : 0 ≤ r) (p : Test n) :
    ¬ CanTell (fun w y => Near r (meter write w p) y) World.code := by
  intro can
  let a : World := ⟨.forward, run .forward p.val, 0⟩
  let b : World := ⟨.both, run .both p.val, 0⟩
  have impossible : ISA.forward = ISA.both := (criterion _ _).mp can a b (write p)
    (by simp only [Near, meter, a, Int.zero_mul]; omega)
    (by simp only [Near, meter, b, Int.zero_mul]; omega)
  contradiction

/-- A richer machine can spend the time of the slower instruction sequence.
    This equality also covers mixtures, half turns and the empty test. -/
theorem same_with_wait (x : Setting) :
    run .both x + 2*(x.minus : Int) = run .forward x := by
  simp only [run]
  omega

#print axioms recover
#print axioms two_suffice
#print axioms universal_collision
#print axioms capacity
#print axioms single
#print axioms same_with_wait
end NativeCapacity
