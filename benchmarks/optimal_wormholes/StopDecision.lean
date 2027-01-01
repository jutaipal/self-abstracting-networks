import StopReplay
import NestedPayload

namespace Wormhole.Nested.Stop

def histories (p : Price) (n : Nat) (jobs : List Problem) :=
  jobs.map (fun d => record d p n 0 (init d))

def learn (p : Price) (n : Nat) (jobs : List Problem) :=
  (train n (histories p n jobs)).2

def liveCost (p : Price) (jobs : List Problem) (a : Policy) :=
  (jobs.map fun d => total d p (play d p a 0 (init d))).sum

/-- The learned policy is optimal for the empirical distribution over
observed jobs among all binary-history strategies of this horizon. -/
theorem live_optimum (p : Price) (n : Nat) (jobs : List Problem) (a : Policy) :
    liveCost p jobs (learn p n jobs) ≤ liveCost p jobs (clip n a) := by
  let xs := histories p n jobs
  have eq : clip n (learn p n jobs) = learn p n jobs := trained_clip n xs
  have same := realised p n jobs (learn p n jobs)
  rw [eq] at same
  unfold liveCost
  rw [← same,← realised]
  exact Nat.le_trans (Nat.le_of_eq (bellman n xs).1) ((bellman n xs).2 a)

/-- The decision is about the entire continuation, including dead ends and
the cost of deciding again. It does not inspect future test outcomes. -/
theorem buy_next (p : Price) (n : Nat) (jobs : List Problem) :
    learn p (n+1) jobs ≠ .stop ↔
      ∃ a, liveCost p jobs (clip (n+1) a) < liveCost p jobs .stop := by
  unfold learn histories liveCost
  rw [continue_iff]
  simp only [realised]
  simp only [halt,List.map_map,Function.comp_def,record,play]

/-- For a new job, this guarantee needs no assumption about how well
its future resembles the training sample. -/
theorem online {d : Problem} (p : Price) (a : Policy)
    (enough : d.data.length + d.data.length ≤ d.budget) :
    let r := play d p a 0 (init d)
    let s := r.best
    let w := payload d.width (fit d s) s
    r.paid + deploy d s ≤ d.budget ∧ stored d s (fit d s) ≤ d.capacity ∧
    ∃ vs, readProgram w.1 w.2 = some vs ∧ vs.length = d.data.length ∧
      ∀ v row, (v,row) ∈ vs.zip d.data → ∀ j, j < d.width →
        output v row j ≤ Wormhole.Synthesis.atCol row j + d.e ∧
        Wormhole.Synthesis.atCol row j ≤ output v row j + d.e := by
  let r := play d p a 0 (init d)
  have h : Safe d p r := play_safe (initial p enough) a 0
  obtain ⟨hr,_,len,hf,cap⟩ := h.valid
  refine ⟨h.fits,cap,_,payload_read hr _ _,?_,?_⟩
  · simpa only [painted,List.length_map] using len
  · intro v row hm j hj
    rw [painted,List.zip_map_left] at hm
    obtain ⟨⟨q,x⟩,hq,he⟩ := List.mem_map.mp hm
    change (paint d.width (fit d r.best) q,x) = (v,row) at he
    cases he
    rw [output_eq _ _ _ hj]
    exact (error_bound hf hq hj).symm

theorem too_short {d : Problem} (h : d.budget < d.data.length + d.data.length)
    (s : State) (paid : Nat) (read : d.data.length ≤ paid) :
    d.budget < paid + deploy d s := by
  unfold deploy
  omega

end Wormhole.Nested.Stop
