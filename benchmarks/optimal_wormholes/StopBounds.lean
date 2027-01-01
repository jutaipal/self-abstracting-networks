import NestedCounts

/-! Data-dependent bounds for the existing postfix grammar. -/
namespace Wormhole.Nested.Stop

inductive Path (nest : Bool) : State → State → Prop where
  | here (s) : Path nest s s
  | more {s u t} : u ∈ next nest s → Path nest u t → Path nest s t

theorem path_snoc {nest s u t} (a : Path nest s u) (b : t ∈ next nest u) :
    Path nest s t := by
  induction a with
  | here => exact .more b (.here _)
  | more e _ ih => exact .more e (ih b)

theorem root_path {nest n s} (h : Reach nest n s) : Path nest (start n) s := by
  induction h with
  | root => exact .here _
  | step _ e ih => exact path_snoc ih e

def wire (d : Problem) (f : Curves) (s : State) :=
  stored d s f + groupBits d.width f (s.stack.map Block.wire)

structure Growth (d : Problem) (f : Curves) (s t : State) : Prop where
  extendsTape : ∃ u, tape t = tape s ++ u
  saves : s.saved.length ≤ t.saved.length
  builds : s.pool.length ≤ t.pool.length
  dict : stored d s f ≤ stored d t f
  code : wire d f s ≤ wire d f t

theorem push_growth (d f s b k) : Growth d f s (push s b k) := by
  refine ⟨⟨b.labels,?_⟩,Nat.le_refl _,Nat.le_refl _,Nat.le_refl _,?_⟩
  · simp [tape,push]
  · simp [wire,push,groupBits,stored]

theorem edge_growth {d : Problem} (f : Curves) {s t : State}
    (h : t ∈ next d.nest s) : Growth d f s t := by
  unfold next at h
  split at h
  · simp at h
  simp only [List.mem_append,List.mem_singleton,List.mem_flatMap] at h
  rcases h with ((rfl|hf)|⟨b,_,hb⟩)|hc
  · apply push_growth
  · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hf
    rcases hf with rfl|rfl <;>
      refine ⟨⟨(fresh s).labels,?_⟩,?_,?_,?_,?_⟩ <;>
      simp [tape,wire,stored,install,groupBits,bits] <;> omega
  · unfold useOld at hb
    split at hb
    · rw [List.mem_singleton] at hb
      subst t
      apply push_growth
    · simp at hb
  · split at hc
    · unfold combine at hc
      split at hc
      next b a rest he =>
        split at hc
        · simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hc
          rcases hc with rfl|rfl <;> refine ⟨⟨[],?_⟩,?_,?_,?_,?_⟩ <;>
            simp [tape,he,merge,wire,stored,install,groupBits,bits] <;> omega
        · simp at hc
      · simp at hc
    · simp at hc

theorem path_growth {d : Problem} (f : Curves) {s t : State}
    (h : Path d.nest s t) : Growth d f s t := by
  induction h with
  | here => exact ⟨⟨[],by simp⟩,Nat.le_refl _,Nat.le_refl _,Nat.le_refl _,Nat.le_refl _⟩
  | more e _ ih =>
    have g := edge_growth (d := d) f e
    obtain ⟨u,hu⟩ := g.extendsTape
    obtain ⟨v,hv⟩ := ih.extendsTape
    exact ⟨⟨u++v,by rw [hv,hu,List.append_assoc]⟩,Nat.le_trans g.saves ih.saves,
      Nat.le_trans g.builds ih.builds,Nat.le_trans g.dict ih.dict,Nat.le_trans g.code ih.code⟩

theorem zip_mono {α β : Type} (xs more : List α) (ys : List β) (p : α × β) :
    p ∈ xs.zip ys → p ∈ (xs ++ more).zip ys := by
  induction xs generalizing ys with
  | nil => simp
  | cons x xs ih =>
    cases ys with
    | nil => simp
    | cons y ys =>
      simp only [List.zip_cons_cons,List.cons_append,List.mem_cons]
      exact Or.imp_right (ih ys)

theorem prefix_faithful {d : Problem} {s t : State} {f : Curves}
    (h : Path d.nest s t) (ok : Faithful d t f) : Faithful d s f := by
  obtain ⟨u,hu⟩ := (path_growth (d:=d) f h).extendsTape
  intro i r hr
  apply ok i r
  apply assigned_iff.mpr
  unfold pairs
  rw [hu]
  exact zip_mono _ _ _ _ (assigned_iff.mp hr)

theorem lower {d : Problem} {s t : State} {f : Curves}
    (h : Path d.nest s t) (ok : Faithful d t f) :
    Faithful d s (fit d s) ∧ stored d s (fit d s) ≤ stored d t f ∧
    deploy d s ≤ deploy d t ∧ score d s ≤ charge d t f := by
  have g := path_growth (d:=d) f h
  obtain ⟨good,le⟩ := fit_min (prefix_faithful h ok)
  have dic : stored d s (fit d s) ≤ stored d s f :=
    Nat.add_le_add_left (group_le le _) _
  have hw : wire d (fit d s) s ≤ wire d f t :=
    Nat.le_trans (Nat.add_le_add dic (group_le le _)) g.code
  refine ⟨good,Nat.le_trans dic g.dict,Nat.add_le_add
    (Nat.add_le_add_left (Nat.mul_le_mul_left _ g.builds) _)
    (Nat.mul_le_mul_left _ g.saves),?_⟩
  obtain ⟨u,hu⟩ := g.extendsTape
  have raw : (tape s).count none ≤ (tape t).count none := by
    rw [hu,List.count_append]
    omega
  have cost := Nat.mul_le_mul_left (8*(d.width-1)) raw
  have rent := Nat.mul_le_mul_left d.rent g.saves
  unfold score charge size
  unfold wire at hw
  omega

end Wormhole.Nested.Stop
