import Synthesis

namespace Wormhole.Synthesis

/-- Re-optimise after forbidding a given feature of the schedule.
This is an offline certificate of necessity. It is not called by run. -/
def without (d : Job) (mark : Schedule → Bool) :=
  pick (fun z => code d z (body d z)) ((feasible d).filter fun z => !(mark z))

/-- Any bound checked on the ablated solver applies to every actual curve
and every permitted schedule with that ablation. This includes infeasibility. -/
theorem floor_iff (d : Job) (mark : Schedule → Bool) (floor : Nat) :
    (∀ z, without d mark = some z → floor ≤ code d z (body d z)) ↔
    ∀ z f, allowed d z f → mark z = false → floor ≤ code d z f := by
  constructor
  · intro test z f ok off
    obtain ⟨hz, le⟩ := reduce_body ok
    have hm : z ∈ (feasible d).filter (fun t => !(mark t)) :=
      List.mem_filter.mpr ⟨feasible_iff.mpr hz, by simp [off]⟩
    cases h : without d mark with
    | none =>
      have empty := pick_none.mp h
      simp [empty] at hm
    | some q => exact Nat.le_trans (test q h) (Nat.le_trans ((pick_best h).2 z hm) le)
  · intro all z h
    obtain ⟨hm, hn⟩ := List.mem_filter.mp (pick_best h).1
    exact all _ _ (feasible_iff.mp hm) (by simpa using hn)

/-- A strictly positive gap is necessary and sufficient for compulsory use
among all equally cheap deployments. The condition ranges over arbitrary
alternative curves, including curves not equal to any observation. -/
theorem compulsory_iff {d : Job} {z : Schedule} (h : choose d = some z)
    (mark : Schedule → Bool) :
    (∀ q, without d mark = some q → code d z (body d z) < code d q (body d q)) ↔
    (∀ t f, allowed d t f → code d t f = code d z (body d z) → mark t = true) := by
  have opt := (joint_optimal h).2
  let v := code d z (body d z)
  have test := floor_iff d mark (v+1)
  constructor
  · intro gap t f ht eq
    cases hm : mark t with
    | true => rfl
    | false =>
      have high := test.mp gap t f ht hm
      unfold v at high
      omega
  · intro all
    apply test.mpr
    intro t f ht off
    have le := opt t f ht
    unfold v
    by_cases eq : code d t f = code d z (body d z)
    · have contradictionMark := all t f ht eq
      simp [off] at contradictionMark
    · omega

end Wormhole.Synthesis
