import Std

/- A single construction works for a finite ordered alphabet and for real
   levels if desired. E is any type of tolerances. No infinitary premise
   enters. The continuous part for a fixed control is a coordinate permutation. -/
namespace Lift

variable {C X A E : Type}

/-- The tie code is preserved. No exact inequality, zero level or tie-breaking
    randomness is required of the two coordinates. -/
def readout (lt : C → C → Bool) (z : C × C) : Bool × Bool :=
  (lt z.1 z.2,lt z.2 z.1)

def wire (swap : Bool) (z : C × C) : C × C := if swap then z.swap else z

def close (near : E → C → C → Prop) (e : E) (x y : C × C) :=
  near e x.1 y.1 ∧ near e x.2 y.2

/-- With the usual product metric this is the isometry property, stronger
    than continuity. It holds at every tolerance, however coarse or fine. -/
theorem isometry (near : E → C → C → Prop) (e : E) (b : Bool) (x y : C × C) :
    close near e (wire b x) (wire b y) ↔ close near e x y := by
  cases b
  · rfl
  · exact and_comm

theorem exact_read (lt : C → C → Bool) (b : Bool) (z : C × C) :
    readout lt (wire b z) = wire b (readout lt z) := by
  cases b <;> rfl

/-- Every finite deterministic update table can be embedded with a faithful
    two-way interface. The controller writes one bit on graded wires and reads
    it back before committing the next state. A bad read vetoes the update. -/
def compose (lt : C → C → Bool) (x y : C) (flag : X → A → Bool)
    (step : X → A → X) (s : X) (a : A) :=
  let b := flag s a
  let z := wire b (x,y)
  if (readout lt z).1 == b then step s a else s

theorem faithful (lt : C → C → Bool) (x y : C) (p : lt x y = false)
    (q : lt y x = true) (flag : X → A → Bool) (step : X → A → X) :
    compose lt x y flag step = step := by
  funext s a
  unfold compose
  cases h : flag s a <;> simp [readout,wire,p,q]

/-- Complete trace equality survives any finite experiment. -/
theorem same_run (lt : C → C → Bool) (x y : C) (p : lt x y = false)
    (q : lt y x = true) (flag : X → A → Bool) (step : X → A → X)
    (s : X) (commands : List A) :
    commands.foldl (compose lt x y flag step) s = commands.foldl step s := by
  rw [faithful lt x y p q flag step]

/-- A different read would actually change the update whenever the intended
    state changes. The wire has operational effect. -/
theorem reversed (lt : C → C → Bool) (x y : C) (p : lt x y = false)
    (q : lt y x = true) (flag : X → A → Bool) (step : X → A → X)
    (s : X) (a : A) : compose lt y x flag step s a = s := by
  unfold compose
  cases h : flag s a <;> simp [readout,wire,p,q]

#print axioms isometry
#print axioms exact_read
#print axioms faithful
#print axioms same_run
#print axioms reversed
end Lift
