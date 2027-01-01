import ReuseGate

namespace Wormhole.Nested.Reuse
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single Wormhole.Nested.Entry
open Wormhole.Nested.Deep

/-- Any funded output has a concrete payload with the specified error. -/
theorem decoding {d : Problem} (p : Price)
    (budget : d.data.length + d.data.length ≤ d.budget) :
    let m := solve d p
    let s := m.r.best
    let w := payload d.width (fit d s) s
    d.data.length + m.setup + m.blocks + tick d*m.slots + deploy d s ≤ d.budget ∧
    stored d s (fit d s) ≤ d.capacity ∧
    ∃ vs, readProgram w.1 w.2 = some vs ∧ vs.length = d.data.length ∧
      ∀ v row, (v,row) ∈ vs.zip d.data → ∀ j, j < d.width →
        output v row j ≤ atCol row j + d.e ∧ atCol row j ≤ output v row j + d.e := by
  let r := (solve d p).r
  have h := Reuse.safe p budget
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

theorem five_recovered {i e : Nat} (h : (i,e) ∈ misses) :
    let d := additional i e
    total d half (solve d half).r < total d half (Entry.choose d half).r := by
  have found := List.all_eq_true.mp five (i,e) h
  dsimp only at found ⊢
  have budget : (additional i e).data.length + (additional i e).data.length ≤
      (additional i e).budget := Nat.le_of_ble_eq_true rfl
  exact (dominates half budget).2.mp (preserves_buy half budget found)

theorem keep_all {i e : Nat} (hi : i < 81) (he : e ∈ [0,1]) (win : ¬ (i = 80 ∧ e = 0)) :
    let d := job i e 2048
    total d half (solve d half).r < baseline d half := by
  have budget : (job i e 2048).data.length + (job i e 2048).data.length ≤
      (job i e 2048).budget := Nat.le_of_ble_eq_true rfl
  exact Nat.lt_of_le_of_lt (dominates half budget).1 ((focus_choice hi he).mpr win)

theorem total_nonincrease (p : Price) (xs : List Problem)
    (ok : ∀ d ∈ xs, d.data.length+d.data.length ≤ d.budget) :
    (xs.map (fun d => total d p (solve d p).r)).sum ≤
    (xs.map (fun d => total d p (Entry.choose d p).r)).sum := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons d xs ih =>
    simp only [List.map_cons,List.sum_cons]
    exact Nat.add_le_add (dominates p (ok d (by simp))).1 (ih fun t h => ok t (by simp [h]))

/-- Two calibration points are sufficient for a positive affine
instrument. Recovering a value between them by cross multiplication
avoids assuming a known gain or a zero intercept. -/
theorem affine_anchors (bias gain step x : Nat) :
    (bias+gain*x-bias)*step = (bias+gain*step-bias)*x := by
  simp only [Nat.add_sub_cancel_left,Nat.mul_assoc,Nat.mul_comm x step]

theorem affine_unique (bias gain step x y : Nat) (g : 0 < gain) (s : 0 < step)
    (hmatch : (bias+gain*x-bias)*step = (bias+gain*step-bias)*y) : x = y := by
  rw [affine_anchors] at hmatch
  simp only [Nat.add_sub_cancel_left] at hmatch
  exact Nat.eq_of_mul_eq_mul_left (Nat.mul_pos g s) hmatch

/-- Same response at one known standard and the unknown sample,
yet the sample has two possible true values. -/
theorem one_anchor_insufficient :
    ∃ b g b' g' x y : Nat, g > 0 ∧ g' > 0 ∧ b+g*1 = b'+g'*1 ∧
      b+g*x = b'+g'*y ∧ x ≠ y := by
  exact ⟨2,1,1,2,5,3,by decide⟩

/-- With the same sample work, a nonzero fixed coordination cost
makes fewer launches strictly better. This does not compare models
with different work requirements or error tolerances. -/
theorem fewer_launches {b n c : Nat} (work : Nat) (h : b < n) (pos : 0 < c) :
    work + b*c < work + n*c :=
  Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_right h pos) _

end Wormhole.Nested.Reuse
