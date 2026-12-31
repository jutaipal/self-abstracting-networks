/-
Two fixed representations and a bounded decision problem.
Costs include finding and checking an answer to the declared tolerance.
Use a sentinel above the entire budget range for an unavailable answer.
No distributional assumptions, fitted probabilities or infinite limits.
-/
namespace SAN.TwoFrames

variable {T S : Type} [DecidableEq S]

/-- A pure router may only use the observation s. True selects graph. -/
def solves (tasks : List T) (obs : T → S) (a b : T → Nat) (cap : Nat)
    (router : S → Bool) : Prop :=
  ∀ x ∈ tasks, (if router (obs x) then b x else a x) ≤ cap

/-- A certificate compiled from a finite calibration table of exact costs.
    At deployment this uses only s. Acquiring that table has a cost. -/
def route (tasks : List T) (obs : T → S) (a : T → Nat) (cap : Nat) (s : S) : Bool :=
  tasks.any fun x => decide (obs x = s) && decide (cap < a x)

/-- The diagonal x = y tests coverage. Off-diagonal pairs test whether
    that coverage can be realised with the available observations. -/
theorem routing_iff (tasks : List T) (obs : T → S) (a b : T → Nat) (cap : Nat) :
    (∃ r, solves tasks obs a b cap r) ↔
    ∀ x ∈ tasks, ∀ y ∈ tasks, obs x = obs y → min (a x) (b y) ≤ cap := by
  constructor
  · rintro ⟨r, hr⟩ x hx y hy same
    have ha := hr x hx
    have hb := hr y hy
    rw [same] at ha
    cases h : r (obs y) <;> simp [h] at ha hb <;> omega
  · intro pairs
    refine ⟨route tasks obs a cap, ?_⟩
    intro y hy
    split
    · rename_i h
      simp only [route, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
      obtain ⟨x, hx, same, fail⟩ := h
      have := pairs x hx y hy same
      omega
    · rename_i h
      by_cases ok : a y ≤ cap
      · exact ok
      · exfalso
        apply h
        simp only [route, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]
        exact ⟨y, hy, rfl, by omega⟩

/-- A query is adequate precisely when its answers distinguish every
    previously indistinguishable pair that forces opposite choices. -/
theorem query_iff {Q : Type} [DecidableEq Q] (tasks : List T) (obs : T → S)
    (query : T → Q) (a b : T → Nat) (cap : Nat) :
    (∃ r, solves tasks (fun x => (obs x, query x)) a b cap r) ↔
    ∀ x ∈ tasks, ∀ y ∈ tasks, obs x = obs y →
      cap < a x → cap < b y → query x ≠ query y := by
  rw [routing_iff]
  constructor
  · intro pairs x hx y hy same ha hb eq
    have := pairs x hx y hy (Prod.ext same eq)
    omega
  · intro sep x hx y hy eq
    have h := sep x hx y hy (congrArg Prod.fst eq)
    have hh : query x = query y := congrArg Prod.snd eq
    by_cases ha : cap < a x
    · have hn : ¬cap < b y := fun hb => h ha hb hh
      omega
    · omega

/-- Without a cheap diagnostic, alternate one unit of work on each
    resumable solver. A sound verifier recognises the first success.
    Round t ends after 2*t units. This models work, not memory. -/
theorem alternating_upper (a b cap : Nat) (cover : min a b ≤ cap) :
    let work := 2 * min a b
    let u := (work + 1) / 2
    let v := work / 2
    work ≤ 2 * cap ∧ u + v = work ∧ (a ≤ u ∨ b ≤ v) := by
  dsimp
  omega

/-- Two tasks have indistinguishable transcripts until success.
    One can only finish via A after cap steps, the other only via B.
    On the common no-success transcript any guaranteed schedule needs
    to allocate at least cap steps to each by its deadline. -/
theorem opaque_lower (cap work u v : Nat) (budget : u + v ≤ work)
    (both : (cap ≤ u ∨ work + 1 ≤ v) ∧ (work + 1 ≤ u ∨ cap ≤ v)) :
    2*cap ≤ work := by
  omega

/-- No observation can fix a genuine shared failure of two fixed solvers. -/
theorem shared_failure (tasks : List T) (obs : T → S) (a b : T → Nat)
    (cap : Nat) (x : T) (hx : x ∈ tasks) (ha : cap < a x) (hb : cap < b x) :
    ¬ ∃ r, solves tasks obs a b cap r := by
  intro h
  have := (routing_iff tasks obs a b cap).mp h x hx x hx rfl
  omega

end SAN.TwoFrames

#print axioms SAN.TwoFrames.routing_iff
#print axioms SAN.TwoFrames.query_iff
#print axioms SAN.TwoFrames.alternating_upper
#print axioms SAN.TwoFrames.opaque_lower
#print axioms SAN.TwoFrames.shared_failure

