import EntryController
import NestedPayload

namespace Wormhole.Nested.Entry
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single

/-- Any funded output has a concrete payload with the specified error. -/
theorem decoding {d : Problem} (p : Price) (mode : Mode)
    (budget : d.data.length + d.data.length ≤ d.budget) :
    let m := runJob d p mode
    let s := m.r.best
    let w := payload d.width (fit d s) s
    d.data.length + m.setup + m.blocks + tick d*m.slots + deploy d s ≤ d.budget ∧
    stored d s (fit d s) ≤ d.capacity ∧
    ∃ vs, readProgram w.1 w.2 = some vs ∧ vs.length = d.data.length ∧
      ∀ v row, (v,row) ∈ vs.zip d.data → ∀ j, j < d.width →
        output v row j ≤ atCol row j + d.e ∧ atCol row j ≤ output v row j + d.e := by
  let r := (runJob d p mode).r
  have h := safe p mode budget
  obtain ⟨hr,_,len,hf,cap⟩ := h.valid.ok
  refine ⟨no_free_probe h,cap,_,payload_read hr _ _,?_,?_⟩
  · simpa only [painted,List.length_map] using len
  · intro v row hm j hj
    rw [painted,List.zip_map_left] at hm
    obtain ⟨⟨q,x⟩,hq,he⟩ := List.mem_map.mp hm
    change (paint d.width (fit d r.best) q,x) = (v,row) at he
    cases he
    rw [output_eq _ _ _ hj]
    exact (error_bound hf hq hj).symm

-- Only the benchmark uses indices. The controller receives a Problem.
def job (id e budget : Nat) : Problem :=
  let rows := (List.range 4).map fun i =>
    let x := 10*(i+1)
    match (id/(3^i))%3 with
    | 0 => [x,x+1,x+2]
    | 1 => [x,x+2,x+1]
    | _ => [x,x-1,x]
  {data := rows, width := 3, e:=e, budget:=budget, rent:=0, capacity:=99}


def half : Price := ⟨2,1⟩

def focus (i e : Nat) :=
  let d := job i e 2048
  admitted d half && decide (estimate d half + half.work*feeFor d < literalValue d half)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
theorem grid_certificate :
    (List.range 81).all (fun i => [0,1].all (fun e =>
      focus i e == !(i == 80 && e == 0))) = true := by
  decide +kernel

theorem focus_exact {i e : Nat} (hi : i < 81) (he : e ∈ [0,1]) :
    let d := job i e 2048
    total d half (runJob d half .guarded).r < baseline d half ↔ ¬(i = 80 ∧ e = 0) := by
  have item := List.all_eq_true.mp (List.all_eq_true.mp grid_certificate i
      (List.mem_range.mpr hi)) e he
  have eq := beq_iff_eq.mp item
  dsimp only
  rw [wins_iff]
  have iff : focus i e = true ↔ ¬(i = 80 ∧ e = 0) := by rw [eq]; simp; omega
  simpa only [focus,Bool.and_eq_true,decide_eq_true_eq] using iff

theorem exact_loss :
    total (job 80 0 2048) half (runJob (job 80 0 2048) half .guarded).r = 227 := by
  decide +kernel

end Wormhole.Nested.Entry
