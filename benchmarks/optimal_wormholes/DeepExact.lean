import DeepRoute

namespace Wormhole.Nested.Deep
open Wormhole.Nested.Stop Wormhole.Nested.Single

/-- In a flat traversal each cached block emits exactly one row. -/
theorem unit_pool {n s} (h : Reach false n s) : ∀ b ∈ s.pool, b.labels.length = 1 := by
  induction h with
  | root => simp [start]
  | @step s t _ edge ih =>
    simp only [next] at edge
    split at edge
    · contradiction
    simp only [Bool.false_eq_true,if_false,List.append_nil,List.mem_append,List.mem_flatMap,
      List.mem_singleton] at edge
    rcases edge with (rfl|boths)|⟨b,_,use⟩
    · exact ih
    · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at boths
      rcases boths with rfl|rfl <;> simpa [install,fresh] using ih
    · unfold useOld at use
      split at use
      · rw [List.mem_singleton] at use
        subst t
        exact ih
      · contradiction

/-- The remaining nested shapes with no place to merge. This finite
check sees only the syntax, never any numerical rows or labels. -/
theorem small_shapes :
    (List.range 4).all (fun n => (allStates true n).all (fun s =>
      (next true s).all fun t => t.room + 1 == s.room)) = true := by
  decide +kernel

theorem consumes {nest n s t} (ok : clear nest n = true)
    (h : Reach nest n s) (e : t ∈ next nest s) : t.room+1 = s.room := by
  cases nest with
  | true =>
    have hn : n < 4 := by simpa [clear] using ok
    have hs := List.all_eq_true.mp small_shapes n (List.mem_range.mpr hn)
    exact beq_iff_eq.mp (List.all_eq_true.mp
      (List.all_eq_true.mp hs s (allStates_iff.mpr h)) t e)
  | false =>
    unfold next at e
    split at e
    · contradiction
    simp only [Bool.false_eq_true,if_false,List.append_nil,List.mem_append,List.mem_flatMap,
      List.mem_singleton] at e
    rcases e with (rfl|boths)|⟨b,mem,use⟩
    · simp only [push]; omega
    · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at boths
      rcases boths with rfl|rfl <;> simp only [install] <;> omega
    · unfold useOld at use
      split at use
      · rw [List.mem_singleton] at use
        subst t
        simp only [push,unit_pool h b mem]
        omega
      · contradiction

def later (d : Problem) (k : Nat) (xs : List State) :=
  ∀ s ∈ xs, Reach d.nest d.data.length s ∧ k ≤ s.room

theorem no_time {d : Problem} {p : Price} {xs : List State} {k : Nat}
    (ok : clear d.nest d.data.length = true) (late : later d k xs) (b : State) (cash : Nat) :
    (execute d p k ⟨cash,b,xs⟩).1.best = b := by
  induction k generalizing xs with
  | zero => rfl
  | succ k ih =>
    cases xs with
    | nil => rfl
    | cons s xs =>
      obtain ⟨hr,space⟩ := late s (List.mem_cons_self ..)
      have nz : s.room ≠ 0 := by omega
      have stay : improve d p cash b s = b := by simp [improve,passes,nz]
      rw [execute]
      simp only [inspect,stay]
      apply ih
      intro u hu
      rcases List.mem_append.mp hu with h|h
      · unfold openChildren at h
        split at h
        · have edge := List.mem_reverse.mp h
          have := consumes ok hr edge
          exact ⟨.step hr edge,by omega⟩
        · contradiction
      · obtain ⟨r,l⟩ := late u (List.mem_cons_of_mem _ h)
        exact ⟨r,by omega⟩

/-- A pruned prefix cannot leave time for a different completion.
Consequently this computation characterises the whole first block. -/
theorem exact_block {d : Problem} {p : Price} {s t k b cash}
    (ok : clear d.nest d.data.length = true) (a : Front d.nest k s t)
    (startOk : Reach d.nest d.data.length s) (depth : k = s.room+1)
    {xs : List State} (late : later d s.room xs) :
    (execute d p k ⟨cash,b,s::xs⟩).1.best = improve d p cash b t := by
  induction a generalizing xs with
  | last => rfl
  | @step s u rest t k h sub ih =>
    have edge : u ∈ next d.nest s := List.mem_reverse.mp (by rw [h]; simp)
    have c := consumes ok startOk edge
    have nz : s.room ≠ 0 := by omega
    have stay : improve d p cash b s = b := by simp [improve,passes,nz]
    by_cases pass : passes d cash t = true ∧ val d p t < val d p b
    · have hr : Reach d.nest d.data.length t := by
        have walk : ∀ {x y}, Path d.nest x y → Reach d.nest d.data.length x →
            Reach d.nest d.data.length y := by
          intro x y path
          induction path with
          | here => exact id
          | more e _ step => exact fun r => step (.step r e)
        exact walk (Front.step h sub).path startOk
      obtain ⟨good,paid⟩ := (passes_spec hr).mp pass.1
      rw [hit (.step h sub) good paid pass.2]
      simp [improve,pass.1,pass.2]
    · rw [execute]
      simp only [inspect,stay]
      unfold openChildren
      split
      · rw [h,List.cons_append]
        apply ih (.step startOk edge) (by omega)
        intro z hz
        rcases List.mem_append.mp hz with l|r
        · have ez : z ∈ next d.nest s := List.mem_reverse.mp
            (by rw [h]; exact List.mem_cons_of_mem _ l)
          have := consumes ok startOk ez
          exact ⟨.step startOk ez,by omega⟩
        · obtain ⟨w,m⟩ := late z r
          exact ⟨w,by omega⟩
      · have eq : k = s.room := by omega
        have late' : later d k xs := eq.symm ▸ late
        rw [List.nil_append,no_time ok late']
        simp [improve,pass]

end Wormhole.Nested.Deep
