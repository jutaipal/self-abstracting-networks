import Simulation

/- All laws are integer ticket tables. Physical tables are nonnegative
   with a common total. The linear equalities hold even for differences. -/
namespace Refresh
open HalfStep HalfStep.Gate HalfStep.Ray

abbrev Law := Bool → Bool → Int
def total (p : Law) := p false false + p false true + p true false + p true true
def first (p : Law) := p true false + p true true
def second (p : Law) := p false true + p true true
def parity (p : Law) := p false true + p true false

def draw (z : Bool) (p : Law) (f : Spin → Bool) : Int :=
  (if f (refresh ((false,false,z),(false,false))).1 then p false false else 0) +
  (if f (refresh ((false,false,z),(false,true))).1 then p false true else 0) +
  (if f (refresh ((false,false,z),(true,false))).1 then p true false else 0) +
  (if f (refresh ((false,false,z),(true,true))).1 then p true true else 0)

def see (w : List Gate) (s : Spin) := (move s w).2.2

theorem coordinate (w : List Gate) (r : Ray) :
    ∃ q, ∀ s, holds r (move s w) = holds q s := by
  induction w generalizing r with
  | nil => exact ⟨r, fun _ => rfl⟩
  | cons g w ih =>
    obtain ⟨a,ha⟩ := ih r
    have cycle : step g (step g (step g (step g a))) = a := by
      cases g <;> cases a <;> rfl
    refine ⟨step g (step g (step g a)), ?_⟩
    intro s
    change holds r (move (roll g s) w) = _
    rw [ha]
    have h := carry g (step g (step g (step g a))) s
    rw [cycle] at h
    exact h

theorem original_iff (z : Bool) (p q : Law) (n : total p = total q) :
    (∀ w, draw z p (see w) = draw z q (see w)) ↔
    first p = first q ∧ second p = second q := by
  constructor
  · intro h
    constructor
    · simpa [first,draw,refresh,see,move,roll] using h [V,U]
    · simpa [second,draw,refresh,see,move,roll] using h [U]
  · rintro ⟨a,b⟩ w
    obtain ⟨r,hr⟩ := coordinate w zp
    have e : see w = holds r := funext hr
    rw [e]
    unfold total at n
    unfold first at a
    unfold second at b
    cases r <;> cases z <;> simp [draw,refresh,holds] <;> omega

/-- The extra operation is an involution on the existing eight states. -/
def mix (s : Spin) : Spin := (s.1, xor s.1 s.2.1, s.2.2)

theorem reversible (s : Spin) : mix (mix s) = s := by
  rcases s with ⟨x,y,z⟩
  cases x <;> cases y <;> rfl

theorem read_parity (z : Bool) (p : Law) :
    draw z p (fun s => see [U] (mix s)) = parity p := by
  simp [draw,refresh,see,move,mix,roll,parity]

theorem reconstruct (p q : Law) (n : total p = total q) (a : first p = first q)
    (b : second p = second q) (c : parity p = parity q) : p = q := by
  unfold total at n
  unfold first at a
  unfold second at b
  unfold parity at c
  funext x y
  cases x <;> cases y <;> omega

theorem full_iff (z : Bool) (p q : Law) (n : total p = total q) :
    ((∀ w, draw z p (see w) = draw z q (see w)) ∧
     draw z p (fun s => see [U] (mix s)) = draw z q (fun s => see [U] (mix s))) ↔
      p = q := by
  rw [original_iff z p q n, read_parity, read_parity]
  exact ⟨fun h => reconstruct p q n h.1.1 h.1.2 h.2, by rintro rfl; exact ⟨⟨rfl,rfl⟩,rfl⟩⟩

/-- No shared randomness or tape reuse across steps. Commands and
    gate words may depend on the entire observed past (newest first).
    The old z bit and the command can affect the refresh law. -/
def history {A : Type} (p : Bool → A → Law)
    (ctl : List Bool → A × List Gate) (z : Bool) (past : List Bool) : List Bool → Int
  | [] => 1
  | b::bs =>
      let t := p z (ctl past).1
      let k := draw z t (see (ctl past).2)
      (if b then k else total t - k) * history p ctl b (b::past) bs

theorem adaptive_iff {A : Type} (p q : Bool → A → Law)
    (n : ∀ z a, total (p z a) = total (q z a)) :
    (∀ ctl z past ys, history p ctl z past ys = history q ctl z past ys) ↔
    ∀ z a, first (p z a) = first (q z a) ∧ second (p z a) = second (q z a) := by
  constructor
  · intro h z a
    apply (original_iff z _ _ (n z a)).mp
    intro w
    simpa [history] using h (fun _ => (a,w)) z [] [true]
  · intro h ctl z past ys
    induction ys generalizing z past with
    | nil => rfl
    | cons b bs ih =>
      have e := (original_iff z _ _ (n z (ctl past).1)).mpr (h z (ctl past).1) (ctl past).2
      simp only [history, e, n, ih]

def hidden (k : Int) : Law := fun x y => if x = y then 4 + k else 4 - k

/-- Every entry of these two counterexamples is positive. -/
theorem invisible :
    total (hidden 1) = total (hidden (-1)) ∧
    first (hidden 1) = first (hidden (-1)) ∧
    second (hidden 1) = second (hidden (-1)) ∧
    parity (hidden 1) ≠ parity (hidden (-1)) := by decide

#print axioms coordinate
#print axioms original_iff
#print axioms reversible
#print axioms read_parity
#print axioms reconstruct
#print axioms full_iff
#print axioms adaptive_iff
#print axioms invisible
end Refresh
