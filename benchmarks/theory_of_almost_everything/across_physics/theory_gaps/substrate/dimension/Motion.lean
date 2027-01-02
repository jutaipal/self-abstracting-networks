import Lattice
open Capacity Lattice
namespace Motion

variable {d s : Nat} {Q : Site d → Site d}

-- Predict the coarse endpoint of an arbitrary displacement chosen AFTER
-- encoding. The displacement is a query, never a hint about the start.
def Predicts (Q : Site d → Site d) (b : Nat) :=
  ∃ send : Site d → Fin (2^b), ∃ read : Site d → Fin (2^b) → Site d → Site d,
    ∀ x v, read (Q x) (send x) v = Q (walk x v)

-- If two positions answer every motion query identically, their difference
-- is a period. Repeating that period s times contradicts scaled motion.
theorem separated (ok : Compatible s Q) {x z : Site d}
    (h : ∀ v, Q (walk x v) = Q (walk z v)) : x = z := by
  let delta : Site d := fun i => z i - x i
  have periodic : ∀ y, Q y = Q (walk y delta) := by
    intro y
    have eq := h (fun i => y i - x i)
    have a : walk x (fun i => y i - x i) = y := by
      funext i; simp only [walk]; omega
    have c : walk z (fun i => y i - x i) = walk y delta := by
      funext i; simp only [walk,delta]; omega
    rwa [a,c] at eq
  have many : ∀ n : Nat, Q (walk x (scale n delta)) = Q x := by
    intro n
    induction n with
    | zero =>
      have a : walk x (scale 0 delta) = x := by
        funext i; simp [walk,scale]
      rw [a]
    | succ n ih =>
      have a : walk x (scale (n+1) delta) = walk (walk x (scale n delta)) delta := by
        funext i
        simp only [walk,scale,Int.natCast_add,Int.natCast_one,Int.add_mul,Int.one_mul]
        omega
      rw [a,← periodic,ih]
  have eq := many s
  rw [ok] at eq
  funext i
  have v := congrFun eq i
  simp only [walk,delta] at v
  omega

theorem predictionIffRecovery (ok : Compatible s Q) (b : Nat) :
    Predicts Q b ↔ Recovers Q b := by
  constructor
  · rintro ⟨send,read,h⟩
    classical
    let matchKey := fun y w => ∃ x, Q x = y ∧ send x = w
    refine ⟨send,fun y w => if h : matchKey y w then Classical.choose h else y,?_⟩
    intro x
    have hm : matchKey (Q x) (send x) := ⟨x,rfl,rfl⟩
    simp only [dif_pos hm]
    apply separated ok
    intro v
    rw [← h,← h x,(Classical.choose_spec hm).1,(Classical.choose_spec hm).2]
  · rintro ⟨send,read,h⟩
    refine ⟨send,fun y w v => Q (walk (read y w) v),?_⟩
    intro x v
    simp only [h]

theorem exactPredictiveCost (ok : Compatible 2 Q) (k : Nat) :
    Predicts (level Q k) (k*d) ∧
    ∀ b, Predicts (level Q k) b → k*d ≤ b := by
  have scaled := recurse ok k
  simp only [predictionIffRecovery scaled]
  exact exactCost scaled

-- Even for just one fixed unit translation the coarse position alone
-- cannot be a deterministic Markov state, regardless of partition shape.
theorem oddStepFails (ok : Compatible 2 Q) (u : Site d) (i : Fin d) (unit : u i = 1) :
    ¬ ∃ f : Site d → Site d, ∀ x, Q (walk x u) = f (Q x) := by
  rintro ⟨f,h⟩
  let x : Site d := fun _ => 0
  let v : Site d := fun j => Q (walk x u) j - Q x j
  have a : Q (walk x (scale 2 v)) = Q (walk x u) := by
    rw [ok]
    funext j; simp only [walk,v]; omega
  have b : Q (walk (walk x (scale 2 v)) u) = Q (walk (walk x u) u) := by
    rw [h,h (walk x u),a]
  have swap : walk (walk x (scale 2 v)) u = walk (walk x u) (scale 2 v) := by
    funext j; simp only [walk]; omega
  have twice : walk (walk x u) u = walk x (scale 2 u) := by
    funext j; simp only [walk,scale]; omega
  rw [swap,twice,ok,ok] at b
  have hi := congrFun b i
  simp only [walk,v] at hi
  omega

-- The same rule is feasible in any rank, including on either side of three.
def Model (d : Nat) :=
  ∃ Q : Site d → Site d, Compatible 2 Q ∧ ∀ k,
    Recovers (level Q k) (k*d) ∧ Predicts (level Q k) (k*d)

theorem everyRank (d : Nat) : Model d := by
  obtain ⟨q,h,levels⟩ := allDimensions d
  exact ⟨q,h,fun k => ⟨(levels k).1,(exactPredictiveCost h k).1⟩⟩

theorem countermodels : Model 2 ∧ Model 4 ∧ ¬ (∀ n, Model n → n = 3) := by
  refine ⟨everyRank 2,everyRank 4,?_⟩
  intro forced
  have := forced 4 (everyRank 4)
  omega

#print axioms separated
#print axioms predictionIffRecovery
#print axioms exactPredictiveCost
#print axioms oddStepFails
#print axioms everyRank
#print axioms countermodels
end Motion
