import Interface
namespace Minimum
open Interface (Band splitBand)

inductive Arm where
  | readyDirect | readyMap | freshDirect | freshMap
  deriving DecidableEq
open Arm
abbrev Data := Arm → Int
def effect (y : Data) :=
  y freshMap - y freshDirect - y readyMap + y readyDirect
def fit (k f r h : Int) : Data
  | readyDirect => k
  | readyMap => k+r
  | freshDirect => k+f
  | freshMap => k+f+r+h

theorem identify (y : Data) (h : Int) :
    effect y = h ↔ ∃ k f r, y = fit k f r h := by
  constructor
  · intro e
    refine ⟨y readyDirect, y freshDirect-y readyDirect, y readyMap-y readyDirect, ?_⟩
    funext i
    unfold effect at e
    cases i <;> simp only [fit] <;> omega
  · rintro ⟨k,f,r,rfl⟩
    simp only [effect,fit]
    omega

theorem incomplete (seen : Arm → Prop) (i : Arm) (absent : ¬ seen i)
    (y : Data) (h : Int) :
    ∃ z : Data, (∀ j, seen j → z j = y j) ∧ effect z = h := by
  let delta : Arm → Int := fun j => match j with
    | readyDirect | freshMap => h - effect y
    | _ => effect y - h
  refine ⟨fun j => if j = i then y j + delta i else y j, ?_, ?_⟩
  · intro j ok
    have ne : j ≠ i := by
      intro hji
      exact absent (hji ▸ ok)
    exact if_neg ne
  · cases i <;> simp [effect,delta] <;> omega

/- All simultaneous error corners are possible, including exact ties.
   No stochastic independence is needed for the sufficient direction. -/
def accepts (y : Data) (h e d : Int) :=
  ∃ a, Band d a ∧ ∃ w : Data, (∀ i, Band e (w i)) ∧
    effect (fun i => y i - w i) = h+a

theorem envelope (y : Data) (h e d : Int) (he : 0 ≤ e) (hd : 0 ≤ d) :
    accepts y h e d ↔ Band (d+4*e) (effect y-h) := by
  constructor
  · rintro ⟨a,b,w,s,t⟩
    have e1 := s readyDirect
    have e2 := s readyMap
    have e3 := s freshDirect
    have e4 := s freshMap
    simp only [effect] at t ⊢
    unfold Band at b e1 e2 e3 e4 ⊢
    omega
  · intro v
    obtain ⟨a,b,p⟩ := (splitBand d (4*e) _ hd (by omega)).mp v
    rw [show 4*e=e+e+(e+e) by omega] at p
    obtain ⟨u,m,n⟩ := (splitBand (e+e) (e+e) _ (by omega) (by omega)).mp p
    obtain ⟨s,i,j⟩ := (splitBand e e _ he he).mp m
    obtain ⟨t,k,l⟩ := (splitBand e e _ he he).mp n
    let w : Data := fun x => match x with
      | freshMap => s
      | freshDirect => -(u-s)
      | readyMap => -t
      | readyDirect => effect y-h-a-u-t
    refine ⟨a,b,w,?_,?_⟩
    · intro x
      unfold Band at i j k l ⊢
      cases x <;> simp only [w] <;> omega
    · simp only [effect,w]
      omega

theorem overlap (h e d : Int) (he : 0 ≤ e) (hd : 0 ≤ d) :
    (∃ y, accepts y 0 e d ∧ accepts y h e d) ↔ Band (2*d+8*e) h := by
  simp only [envelope _ _ _ _ he hd,Band]
  constructor
  · rintro ⟨y,m,n⟩
    omega
  · intro near
    refine ⟨fit 0 0 0 (max (-(d+4*e)) (h-(d+4*e))),?_⟩
    simp only [effect,fit]
    omega

/- No flag-specific baseline. A single observation leaves the common
   intercept completely unconstrained, even with zero noise. -/
theorem single (y h : Int) (active : Bool) :
    ∃ k : Int, y = k + (if active then h else 0) := by
  exact ⟨y - (if active then h else 0),by omega⟩

def pair (x y h e d : Int) :=
  ∃ k a : Int, Band d a ∧ Band e (x-k) ∧ Band e (y-k-h-a)

theorem pairBand (x y h e d : Int) (he : 0 ≤ e) (hd : 0 ≤ d) :
    pair x y h e d ↔ Band (d+(e+e)) (y-x-h) := by
  rw [splitBand d (e+e) _ hd (by omega)]
  simp only [splitBand e e _ he he]
  unfold pair Band
  constructor
  · rintro ⟨k,a,b,c,f⟩
    exact ⟨a,by omega,k-x,by omega⟩
  · rintro ⟨a,b,u,c,f⟩
    exact ⟨x+u,a,by omega⟩

theorem pairOverlap (h e d : Int) (he : 0 ≤ e) (hd : 0 ≤ d) :
    (∃ x y, pair x y 0 e d ∧ pair x y h e d) ↔ Band (2*d+4*e) h := by
  simp only [pairBand _ _ _ _ _ he hd,Band]
  constructor
  · rintro ⟨x,y,m,n⟩
    omega
  · intro near
    exact ⟨0,max (-(d+2*e)) (h-(d+2*e)),by omega⟩

#print axioms identify
#print axioms incomplete
#print axioms envelope
#print axioms overlap
#print axioms single
#print axioms pairBand
#print axioms pairOverlap
end Minimum
