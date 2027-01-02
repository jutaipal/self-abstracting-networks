import Std
namespace Substrate

/- A site can read one edge toward the source per step. The remaining
   inputs are deliberately unrestricted on its own side of the cut.
   Couple any private random tapes with the same initial history. -/
variable {n : Nat} {S Q O : Type}
abbrev Line (n : Nat) (S : Type) := Fin (n+1) → S
def evolves (u : Line n S → Line n S) (x : Line n S) : Nat → Line n S
  | 0 => x
  | t+1 => u (evolves u x t)

def Local (u : Line n S → Line n S) :=
  ∀ x y i, (∀ j : Fin (n+1), i.val ≤ j.val+1 → x j = y j) → u x i = u y i

theorem beforeArrival (u : Line n S → Line n S) (hu : Local u)
    (x y : Line n S) (same : ∀ i : Fin (n+1), 0 < i.val → x i = y i)
    (t : Nat) (i : Fin (n+1)) (early : t < i.val) :
    evolves u x t i = evolves u y t i := by
  induction t generalizing i with
  | zero => exact same i early
  | succ t ih =>
    apply hu
    intro j near
    exact ih j (by omega)

/-- An arbitrary local function of the entire early record, including a
    stopping rule and clock. Multiplicities encode finite history weights.
    Pairing is over possible histories, not a replay by the observer. -/
theorem marginal {H : Type} (u : Line n S → Line n S) (hu : Local u)
    (x y : H → Line n S)
    (pair : ∀ h (i : Fin (n+1)), 0 < i.val → x h i = y h i)
    (i : Fin (n+1)) (read : (Fin i.val → S) → O) (histories : List H) :
    histories.map (fun h => read (fun t => evolves u (x h) t.val i)) =
    histories.map (fun h => read (fun t => evolves u (y h) t.val i)) := by
  apply List.map_congr_left
  intro h _
  apply congrArg read
  funext t
  exact beforeArrival u hu _ _ (pair h) _ i t.isLt

/- The same local bit in both arms on each of two histories. Keeping only
   trials matching the remote flag produces perfect apparent signalling. -/
theorem selection :
    [false,true].filter (fun y => y == false) = [false] ∧
    [false,true].filter (fun y => y == true) = [true] := by decide

/-- Two schedules, identical relative throughput under common dilation. -/
theorem commonClock (work ticks factor : Nat) :
    (factor*work)*ticks = work*(factor*ticks) := by ac_rfl

/-- A finite competing pool changes the count when demand exhausts slack.
    K tokens, A claimed elsewhere, W requested by the witness. -/
def served (K A W : Nat) := min W (K-A)
theorem visible (K A W h : Nat) :
    served K (A+h) W < served K A W ↔
      0 < h ∧ A < K ∧ 0 < W ∧ K < W+A+h := by
  unfold served
  omega

/- No local restriction in this section. Allow randomized protocols by
   conditioning on all random tapes. Each question can specify a whole
   physical procedure including apparatus changes, swaps and readouts. -/
inductive Policy (Q O : Type) where
  | stop
  | ask (q : Q) (next : O → Policy Q O)

abbrev Step (S Q O : Type) := S → Q → S × O
def transcript (step : Step S Q O) (s : S) : Policy Q O → List (Q × O)
  | .stop => []
  | .ask q k => (q,(step s q).2) :: transcript step (step s q).1 (k (step s q).2)

theorem sameAdaptive {T : Type} (left : Step S Q O) (right : Step T Q O)
    (R : S → T → Prop)
    (link : ∀ a b q, R a b → (left a q).2 = (right b q).2 ∧
      R (left a q).1 (right b q).1)
    (p : Policy Q O) (a : S) (b : T) (h : R a b) :
    transcript left a p = transcript right b p := by
  induction p generalizing a b with
  | stop => rfl
  | ask q k ih =>
    obtain ⟨e,r⟩ := link a b q h
    simp only [transcript,e]
    rw [ih _ _ _ r]

/-- Public dynamics see only the total debit. The apparatus can have a
    hidden common link with the same state dependence and latency. -/
def charged (drive : S → Q → Nat → S × O) (law box : S → Q → Nat) : Step S Q O :=
  fun s q => drive s q (law s q + box s q)

theorem relocate (drive : S → Q → Nat → S × O) (law box : S → Q → Nat)
    (s : S) (p : Policy Q O) :
    transcript (charged drive law box) s p =
    transcript (charged drive (fun _ _ => 0) (fun a q => law a q + box a q)) s p := by
  have he : charged drive law box =
      charged drive (fun _ _ => 0) (fun a q => law a q + box a q) := by
    funext a q
    unfold charged
    rw [Nat.zero_add]
  rw [he]

#print axioms beforeArrival
#print axioms marginal
#print axioms selection
#print axioms commonClock
#print axioms visible
#print axioms sameAdaptive
#print axioms relocate
end Substrate
