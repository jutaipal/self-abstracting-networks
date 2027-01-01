import SingleFloor

/-! A block is prepaid. Every candidate must deploy at the post-block
price even if it is discovered in the first slot. No double charging of
a future slot inside the block. -/
namespace Wormhole.Nested.Single
open Wormhole.Nested.Stop

structure Valid (d : Problem) (p : Price) (r : Run) : Prop where
  ok : Represents d r.best (fit d r.best)
  cash : r.paid + deploy d r.best ≤ d.budget
  reach : ∀ s ∈ r.todo, Reach d.nest d.data.length s
  cover : ∀ t f, Represents d t f → r.paid + deploy d t ≤ d.budget →
    value d p t f < val d p r.best → ∃ s ∈ r.todo, Path d.nest s t

theorem raw_valid {d : Problem} (p : Price) (ok : d.data.length+d.data.length ≤ d.budget) :
    Valid d p (init d) := by
  have h := initial p ok
  exact ⟨h.valid,h.fits,h.frontier,fun _ _ ht _ _ =>
    ⟨_,List.mem_singleton.mpr rfl,root_path ht.1⟩⟩

def prepay (r : Run) (cost : Nat) : Run := {r with paid := r.paid + cost}

theorem paid_valid {d p r} (v : Valid d p r) {cost}
    (budget : r.paid + cost + deploy d r.best ≤ d.budget) :
    Valid d p (prepay r cost) := by
  refine ⟨v.ok,budget,v.reach,?_⟩
  intro t f h b lt
  simp only [prepay] at b
  exact v.cover t f h (by omega) lt

def openChildren (d : Problem) (p : Price) (paid : Nat) (win s : State) :=
  if s.room != 0 && decide (paid + deploy d s ≤ d.budget) &&
      accepts d s (fit d s) && decide (stored d s (fit d s) ≤ d.capacity) &&
      decide (val d p s < val d p win)
  then (next d.nest s).reverse else []

def inspect (d : Problem) (p : Price) (k : Nat) (b s : State) (xs : List State) : Run :=
  let win := improve d p k b s
  ⟨k,win,openChildren d p k win s ++ xs⟩

theorem inspect_ok {d p k b s xs} (v : Valid d p ⟨k,b,s::xs⟩) :
    Valid d p (inspect d p k b s xs) ∧ val d p (inspect d p k b s xs).best ≤ val d p b := by
  have hr := v.reach s (List.mem_cons_self ..)
  obtain ⟨good,budget,le,settled⟩ := improvement p v.ok v.cash hr
  change val d p (improve d p k b s) ≤ val d p b at le
  refine ⟨⟨good,budget,?_,?_⟩,le⟩
  · intro u hu
    rcases List.mem_append.mp hu with child|tail
    · unfold openChildren at child
      split at child
      · exact .step hr (List.mem_reverse.mp child)
      · contradiction
    · exact v.reach _ (List.mem_cons_of_mem _ tail)
  · intro t f ok afford lt
    simp only [inspect] at afford lt
    obtain ⟨u,hu,path⟩ := v.cover t f ok afford (Nat.lt_of_lt_of_le lt le)
    rcases List.mem_cons.mp hu with h|tail
    · subst u
      obtain ⟨reach,zero,len,faith,cap⟩ := ok
      obtain ⟨hs,hc,hd,_⟩ := lower path faith
      have cheap := Nat.le_trans hc cap
      have price := Nat.lt_of_le_of_lt (bound p path faith) lt
      cases path with
      | here =>
        have win := settled ((passes_spec reach).mpr ⟨⟨reach,zero,len,hs,cheap⟩,afford⟩)
        exact False.elim ((Nat.not_lt_of_ge win) price)
      | @more s u t edge rest =>
        have room : s.room ≠ 0 := by intro hz; simp [next,hz] at edge
        refine ⟨u,List.mem_append.mpr (.inl ?_),rest⟩
        unfold openChildren
        split
        · exact List.mem_reverse.mpr edge
        next no =>
          simp only [Bool.and_eq_true,bne_iff_ne,decide_eq_true_eq,accepts_iff] at no
          exact False.elim (no ⟨⟨⟨⟨room,by omega⟩,hs⟩,cheap⟩,price⟩)
    · exact ⟨u,List.mem_append.mpr (.inr tail),path⟩

/-- Returns updated search state and the number of unused prepaid slots. -/
def execute (d : Problem) (p : Price) : Nat → Run → Run × Nat
  | 0,r => (r,0)
  | n+1,r =>
    match r.todo with
    | [] => (r,n+1)
    | s::xs => execute d p n (inspect d p r.paid r.best s xs)

theorem executed {d p r} (v : Valid d p r) (k : Nat) :
    let z := execute d p k r
    Valid d p z.1 ∧ z.1.paid = r.paid ∧ val d p z.1.best ≤ val d p r.best ∧
      z.2 ≤ k ∧ (0 < z.2 → z.1.todo = []) := by
  induction k generalizing r with
  | zero => exact ⟨v,rfl,Nat.le_refl _,Nat.le_refl _,by simp [execute]⟩
  | succ n ih =>
    rcases r with ⟨paid,b,_|⟨s,xs⟩⟩
    · exact ⟨v,rfl,Nat.le_refl _,Nat.le_refl _,fun _ => rfl⟩
    · obtain ⟨w,le⟩ := inspect_ok v
      obtain ⟨safe,same,lt,count,z⟩ := ih w
      exact ⟨safe,same,Nat.le_trans lt le,Nat.le_succ_of_le count,z⟩

theorem complete {d p r} (v : Valid d p r) (done : r.todo = [])
    {t f} (ok : Represents d t f) (cash : r.paid + deploy d t ≤ d.budget) :
    val d p r.best ≤ value d p t f := by
  apply Nat.le_of_not_gt
  intro lt
  obtain ⟨s,hs,_⟩ := v.cover t f ok cash lt
  rw [done] at hs
  contradiction

end Wormhole.Nested.Single
