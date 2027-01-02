import Observer

namespace Carrier
open Arch Probe

/-- Matched readings with w = 3, two units per tick and one tick of
    error per raw reading. Workload size counts additions or commands. -/
def two (b : Bool) := if b then moreG 3 else move 2 0
def three (i : Fin 3) :=
  if i.val = 0 then moreG 2 else if i.val = 1 then move 2 0 else move 0 2

theorem pair_success : Attribution.CanTell (fits 3 1 two) group := by
  rw [batch 3 1 (by decide)]
  intro a b
  unfold split
  cases a <;> cases b <;> decide

theorem triple_success : Attribution.CanTell (fits 3 1 three) group := by
  rw [batch 3 1 (by decide)]
  intro a b
  unfold split
  intro ne
  cases a <;> cases b <;> first | exact False.elim (ne rfl) | exact ⟨0,by decide⟩ | exact ⟨1,by decide⟩ | exact ⟨2,by decide⟩

theorem full_partition {L : Type} (label : Arch → L) :
    Attribution.CanTell (fits 3 1 three) label ↔ label ext = label core := by
  rw [batch 3 1 (by decide)]
  constructor
  · intro h
    apply Classical.byContradiction
    intro diff
    obtain ⟨i,sep⟩ := h ext core diff
    simp only [split,lo,hi,view 3 ext,group] at sep
    omega
  · intro same a b ne
    have neq : group a ≠ group b := by
      have f (x : Arch) : label x = label (group x) := by
        cases x <;> first | exact same | rfl
      exact fun e => ne ((f a).trans ((congrArg label e).trans (f b).symm))
    exact (batch 3 1 (by decide) three group).mp triple_success a b neq

/-- Any number of unit probes fails. The remote service and the graph
    admit a common reading at every allowed setting. -/
theorem unit_limit {I : Type} (ps : I → Probe) (small : ∀ i, size (ps i) ≤ 1) :
    ¬ Attribution.CanTell (fits 3 1 ps) group := by
  intro f
  obtain ⟨i,sep⟩ := (batch 3 1 (by decide) ps group).mp f ext gg (by decide)
  have bound := small i
  generalize ps i = p at bound sep
  cases p <;> simp [split,hi,lo,size,debit,pCount,gCount,link] at bound sep <;> omega

/-- Below size three only a graph storage probe can separate remote
    service from the graph. -/
theorem mustGraph (p : Probe) (small : size p ≤ 2) (ok : split 3 1 ext gg p) :
    p = moreG 2 := by
  cases p <;> simp [split,hi,lo,size,debit,pCount,gCount,link] at small ok ⊢ <;> omega

/-- After graph growth by two, the two orientations must still be
    separated from each other and from PP. One small probe cannot do it. -/
theorem remaining (p : Probe) (small : size p ≤ 2)
    (h : Attribution.CanTell (fits 3 1 (fun b : Bool => if b then moreG 2 else p)) group) :
    False := by
  have f := (batch 3 1 (by decide) _ group).mp h
  have u := f pp pg (by decide)
  have v := f pp gp (by decide)
  have t := f pg gp (by decide)
  cases p <;> simp [split,hi,lo,size,debit,pCount,gCount,link,Bool.exists_bool]
    at small u v t <;> omega

theorem pair_limit (ps : Bool → Probe) (small : ∀ b, size (ps b) ≤ 2) :
    ¬ Attribution.CanTell (fits 3 1 ps) group := by
  intro h
  have f := (batch 3 1 (by decide) _ group).mp h
  obtain ⟨b,hb⟩ := f ext gg (by decide)
  have g := mustGraph _ (small b) hb
  apply remaining (ps (!b)) (small _)
  rw [batch 3 1 (by decide)]
  intro a c ne
  obtain ⟨d,hd⟩ := f a c ne
  by_cases eq : d = b
  · rw [eq,g] at hd
    exact ⟨true,hd⟩
  · have db : d = !b := by cases b <;> cases d <;> simp_all
    rw [db] at hd
    exact ⟨false,hd⟩

#print axioms pair_success
#print axioms triple_success
#print axioms full_partition
#print axioms unit_limit
#print axioms mustGraph
#print axioms remaining
#print axioms pair_limit
end Carrier
