import DeepGate

namespace Wormhole.Nested.Deep
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry

/-- Any funded output has a concrete payload with the specified error. -/
theorem decoding {d : Problem} (p : Price)
    (budget : d.data.length + d.data.length ≤ d.budget) :
    let m := runDeep d p
    let s := m.r.best
    let w := payload d.width (fit d s) s
    d.data.length + m.setup + m.blocks + tick d*m.slots + deploy d s ≤ d.budget ∧
    stored d s (fit d s) ≤ d.capacity ∧
    ∃ vs, readProgram w.1 w.2 = some vs ∧ vs.length = d.data.length ∧
      ∀ v row, (v,row) ∈ vs.zip d.data → ∀ j, j < d.width →
        output v row j ≤ atCol row j + d.e ∧ atCol row j ≤ output v row j + d.e := by
  let r := (runDeep d p).r
  have h := Deep.safe p budget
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

/-- If a certified lower bound already rules out paying for two
blocks, every more expensive checkpoint is ruled out as well. This
bound can be tested offline without exposing it to the live controller. -/
theorem later_ceiling {d : Problem} {p : Price} {m : Meter} {floor second : Nat}
    (minimum : ∀ s f, Represents d s f → floor ≤ value d p s f)
    (bound : val d p m.r.best ≤ floor + p.work*second)
    {r : Run} (valid : Valid d p r) (cost : m.r.paid + second ≤ r.paid) :
    total d p m.r ≤ total d p r := by
  have low : floor ≤ val d p r.best := minimum _ _ valid.ok
  have extra := Nat.mul_le_mul_left p.work cost
  rw [Nat.mul_add] at extra
  unfold total
  omega

/-- Rejection can cost a strict win only if the margin is at most
the structural decision cost. Every numerical test protects the margin. -/
theorem keep {d : Problem} {p : Price} (budget : d.data.length + d.data.length ≤ d.budget)
    (margin : total d p (Entry.choose d p).r + p.work < baseline d p) :
    total d p (runDeep d p).r < baseline d p := by
  by_cases go : enter d p (Entry.choose d p) = true
  · have h := (paid_improvement p budget).mp go
    omega
  rw [runDeep]
  rw [if_neg go,debit_total,extra]
  split
  · split
    next h => exact (checked h).2.2
    · simp [margin]
  · rw [Nat.mul_zero]; omega

-- Fixtures are confined to the proof and replay drivers.
def additional (id e : Nat) : Problem :=
  let rows := (List.range 3).map fun i =>
    let x := 60+7*i
    match (id/(4^i))%4 with
    | 0 => [x,x,x]
    | 1 => [x,x+4,x+1]
    | 2 => [x,x+1,x+5]
    | _ => [x,x-2,x+3]
  {data:=rows, width:=3, e:=e, budget:=2048, rent:=0, capacity:=99}

def misses := [(21,0),(42,0),(21,1),(42,1),(42,2)]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem five :
    misses.all (fun z =>
      let d := additional z.1 z.2
      enter d half (Entry.choose d half)) = true := by
  decide +kernel

theorem recovered {i e : Nat} (h : (i,e) ∈ misses) :
    let d := additional i e
    total d half (runDeep d half).r < total d half (Entry.choose d half).r := by
  have found := List.all_eq_true.mp five (i,e) h
  dsimp only at found ⊢
  apply (paid_improvement (d := additional i e) half (Nat.le_of_ble_eq_true rfl)).mp
  exact found

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem grid_margins :
    (List.range 81).all (fun i => [0,1].all (fun e =>
      let d := job i e 2048
      (i == 80 && e == 0) ||
        decide (estimate d half + half.work*feeFor d + half.work < literalValue d half))) = true := by
  decide +kernel

theorem retained {i e : Nat} (hi : i < 81) (he : e ∈ [0,1]) (win : ¬ (i = 80 ∧ e = 0)) :
    let d := job i e 2048
    total d half (runDeep d half).r < baseline d half := by
  have h := List.all_eq_true.mp (List.all_eq_true.mp grid_margins i (List.mem_range.mpr hi)) e he
  simp only [Bool.or_eq_true,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at h
  have margin := h.resolve_left win
  let d := job i e 2048
  have go : takePass d half = true := rfl
  have cash : fitsPass d := Nat.le_of_ble_eq_true rfl
  apply keep (by exact Nat.le_of_ble_eq_true rfl)
  change total d half (Entry.choose d half).r + half.work < baseline d half
  rw [Entry.choose,if_pos (decide_eq_true cash),if_neg (by decide : half.work ≠ 0),if_pos go]
  unfold baseline total
  simp only [seed,exact_price,initial_price,Nat.mul_add]
  change estimate d half + (half.work*d.data.length + half.work*feeFor d) +
    half.work < literalValue d half + half.work*d.data.length
  change estimate d half + half.work*feeFor d + half.work < literalValue d half at margin
  omega

end Wormhole.Nested.Deep
