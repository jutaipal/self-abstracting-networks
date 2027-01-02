import StepwiseTimeEvolutionTheory

/- All amplitudes are pairs of Gaussian integers. Only their ratios
   matter. The square law and reset are specified experimental rules. -/
namespace HalfStep
open StepwiseTimeEvolution

inductive Ray where | xp | xm | yp | ym | zp | zm deriving DecidableEq
open Ray
inductive Gate where | U | V deriving DecidableEq
open Gate

abbrev Amp := GInt × GInt
def amp : Ray → Amp
  | xp => (⟨1,0⟩,⟨1,0⟩)
  | xm => (⟨1,0⟩,⟨-1,0⟩)
  | yp => (⟨1,0⟩,⟨0,1⟩)
  | ym => (⟨1,0⟩,⟨0,-1⟩)
  | zp => (⟨1,0⟩,⟨0,0⟩)
  | zm => (⟨0,0⟩,⟨1,0⟩)

def raw : Gate → Amp → Amp
  | U,(a,b) => (sqrtNotC.a00*a + sqrtNotC.a01*b, sqrtNotC.a10*a + sqrtNotC.a11*b)
  | V,(a,b) => (a, GInt.mul ⟨0,1⟩ b)

def step : Gate → Ray → Ray
  | U,zp => ym
  | U,zm => yp
  | U,yp => zp
  | U,ym => zm
  | U,r => r
  | V,xp => yp
  | V,xm => ym
  | V,yp => xm
  | V,ym => xp
  | V,r => r

def sq (v : GInt) := v.re*v.re + v.im*v.im
def mass (p : Amp) := sq p.1 + sq p.2

/-- Finite projective closure of the actual source matrix and phase gate.
    Both columns being compared are nonzero. -/
theorem closure (g : Gate) (r : Ray) :
    let a := raw g (amp r)
    let b := amp (step g r)
    0 < mass a ∧ 0 < mass b ∧ a.1*b.2 = a.2*b.1 := by
  cases g <;> cases r <;> decide

/-- Hidden system uses three binary signs. No amplitude in its update. -/
abbrev Spin := Bool × Bool × Bool
def roll : Gate → Spin → Spin
  | U,(x,y,z) => (x,!z,y)
  | V,(x,y,z) => (!y,x,z)

def undo : Gate → Spin → Spin
  | U,(x,y,z) => (x,z,!y)
  | V,(x,y,z) => (y,!x,z)

def holds : Ray → Spin → Bool
  | xp,(x,_,_) => x
  | xm,(x,_,_) => !x
  | yp,(_,y,_) => y
  | ym,(_,y,_) => !y
  | zp,(_,_,z) => z
  | zm,(_,_,z) => !z

theorem bijective (g : Gate) (s : Spin) :
    undo g (roll g s) = s ∧ roll g (undo g s) = s := by
  rcases s with ⟨x,y,z⟩
  cases g <;> simp [undo,roll]

theorem carry (g : Gate) (r : Ray) (s : Spin) :
    holds (step g r) (roll g s) = holds r s := by
  rcases s with ⟨x,y,z⟩
  cases g <;> cases r <;> simp [roll,step,holds]

def after (r : Ray) (w : List Gate) := w.foldl (fun a g => step g a) r
def move (s : Spin) (w : List Gate) := w.foldl (fun a g => roll g a) s
def back (s : Spin) (w : List Gate) := w.foldr undo s

theorem transport (r : Ray) (w : List Gate) (s : Spin) :
    holds (after r w) (move s w) = holds r s ∧ back (move s w) w = s ∧
      move (back s w) w = s := by
  induction w generalizing s r with
  | nil => exact ⟨rfl,rfl,rfl⟩
  | cons g w ih =>
    have f := ih (step g r) (roll g s)
    have t := ih r s
    simp only [after,move,back,List.foldl_cons,List.foldr_cons] at *
    rw [f.1,carry,f.2.1,(bijective g s).1,(bijective g _).2,t.2.2]
    exact ⟨rfl,rfl,rfl⟩

def count (r : Ray) (b : Bool) : Nat :=
  (if holds r (false,false,b) then 1 else 0) +
  (if holds r (false,true,b) then 1 else 0) +
  (if holds r (true,false,b) then 1 else 0) +
  (if holds r (true,true,b) then 1 else 0)

def weight (r : Ray) (b : Bool) : Nat :=
  match r with
  | zp => if b then 4 else 0
  | zm => if b then 0 else 4
  | _ => 2

theorem square_rule (r : Ray) (b : Bool) :
    count r b = weight r b ∧ count r false + count r true = 4 ∧
    (weight r b : Int) * mass (amp r) = 4 * sq (if b then (amp r).1 else (amp r).2) := by
  cases r <;> cases b <;> decide

def prepare (b : Bool) := if b then zp else zm

/-- Reset the two unobserved signs using two uniform auxiliary bits.
    The read bit is retained. Swapping also returns the displaced pair. -/
def refresh (z : Spin × (Bool × Bool)) : Spin × (Bool × Bool) :=
  ((z.2.1,z.2.2,z.1.2.2),(z.1.1,z.1.2.1))

theorem reset_rule (s : Spin) (aux : Bool × Bool) :
    refresh (refresh (s,aux)) = (s,aux) ∧
    (refresh (s,aux)).1 = (aux.1,aux.2,s.2.2) ∧
    holds (prepare s.2.2) (refresh (s,aux)).1 = true := by
  rcases s with ⟨x,y,z⟩
  cases z <;> exact ⟨rfl,rfl,rfl⟩

/-- Each symbol ends a chosen block of gates. The policy sees earlier
    outcomes. Divide by four per symbol for the exact history law. -/
def records (ticket : Ray → Bool → Nat) (policy : List Bool → List Gate)
    (r : Ray) (past : List Bool) : List Bool → Nat
  | [] => 1
  | b::bs => ticket (after r (policy past)) b * records ticket policy (prepare b) (b::past) bs

theorem adaptive (policy : List Bool → List Gate) (r : Ray) (past ys : List Bool) :
    records count policy r past ys = records weight policy r past ys := by
  have eq : count = weight := funext fun a => funext fun b => (square_rule a b).1
  rw [eq]

/-- Without V the first sign is irrelevant. The remaining action is
    exactly the four-cycle in the pinned source. -/
def yz (i : Fin 4) : Bool × Bool := (decide (i.val = 1 ∨ i.val = 2),read4 i)
theorem original_cycle : ∀ i : Fin 4, ∀ x : Bool,
    (roll U (x,yz i)).2 = yz (cycle4 i) ∧ (yz i).2 = read4 i := by decide

theorem passive_and_refreshed :
    weight (after zp [U,U]) true = 0 ∧
    (∀ i : Fin 4, read4 (cycle4 (cycle4 i)) = !read4 i) ∧
    count (after zp [U]) true * count (after zp [U]) true +
    count (after zp [U]) false * count (after zm [U]) true = 8 := by decide

theorem echo :
    weight (after zp [U,V,V,U]) true = 4 ∧
    weight (after zp [U,V,V,V,V,V,V,U]) true = 4 := by decide

#print axioms closure
#print axioms bijective
#print axioms carry
#print axioms transport
#print axioms square_rule
#print axioms reset_rule
#print axioms adaptive
#print axioms original_cycle
#print axioms passive_and_refreshed
#print axioms echo
end HalfStep
