import Interface

namespace Scale
open Interface
open Interface.Cell

/-- A fixed fractional change for every workload, with an optional
    constant startup change. No interaction in the scheduling law. -/
def timed (x y z w gain start : Int) : Cube
  | zzz => x
  | zzo => y
  | ozz => z
  | ozo => w
  | zoz => start + gain*x
  | zoo => start + gain*y
  | ooz => start + gain*z
  | ooo => start + gain*w

theorem additive_contrast (x y z w gain start : Int) :
    D (timed x y z w gain start) = (gain-1)*(w-z-y+x) := by
  simp only [D,timed,Int.sub_mul,Int.one_mul,Int.mul_add,Int.mul_sub]
  omega

/-- A genuine two-fold speedup, represented by integer work in both modes. -/
def twice (x y z w : Int) : Cube
  | zzz => 2*x
  | zzo => 2*y
  | ozz => 2*z
  | ozo => 2*w
  | zoz => x
  | zoo => y
  | ooz => z
  | ooo => w

def balanced (f : Cube) :=
  f ooo * f ozz * f zoz * f zzo = f ooz * f ozo * f zoo * f zzz

theorem scale_cancels (x y z w : Int) : balanced (twice x y z w) := by
  simp only [balanced,twice]
  ac_rfl

theorem false_interaction :
    D (twice 2 2 2 8) = -6 ∧ balanced (twice 2 2 2 8) := by
  exact ⟨by decide,scale_cancels _ _ _ _⟩

theorem multiplicative_rectangle (a b c d : Int) : (a*c)*(b*d) = (b*c)*(a*d) := by
  ac_rfl

/-- Anchor two reference loads. This relation cancels an unknown slope
    and offset with no division, even for rational slopes in common units. -/
theorem calibration (x y z u v w k m b : Int)
    (h0 : k*u = m*x+b) (h1 : k*v = m*y+b) (h2 : k*w = m*z+b) :
    (k*w-k*u)*(y-x) = (k*v-k*u)*(z-x) := by
  have cancel (i j : Int) : i+b-(j+b) = i-j := by omega
  rw [h0,h1,h2,cancel,cancel,
      ← Int.mul_sub,← Int.mul_sub]
  ac_rfl

#print axioms additive_contrast
#print axioms scale_cancels
#print axioms false_interaction
#print axioms multiplicative_rectangle
#print axioms calibration
end Scale
