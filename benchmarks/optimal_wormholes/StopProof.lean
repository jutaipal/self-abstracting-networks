import StopSearch

namespace Wormhole.Nested.Stop

/-- If a new threat extends the just-visited prefix, its next move survives.
For the terminal case, synthesis and the incumbent update rule it out. -/
theorem survives {d : Problem} {p : Price} {s t b : State} {f : Curves} {k : Nat}
    (path : Path d.nest s t) (ok : Represents d t f)
    (cash : k + tick d + deploy d t ≤ d.budget)
    (better : value d p t f + p.work*tick d < val d p b)
    (settled : passes d k s = true → val d p b ≤ val d p s) :
    ∃ u ∈ expandIf d p k b s, Path d.nest u t := by
  obtain ⟨reach,zero,len,faith,cap⟩ := ok
  obtain ⟨hs,hc,hd,_⟩ := lower path faith
  have affordable := Nat.le_trans hc cap
  have price := bound p path faith
  cases path with
  | here =>
    have win := settled ((passes_spec reach).mpr
      ⟨⟨reach,zero,len,hs,affordable⟩,by omega⟩)
    omega
  | @more s u t edge rest =>
    have room : s.room ≠ 0 := by
      intro hz
      simp [next,hz] at edge
    refine ⟨u,?_,rest⟩
    unfold expandIf
    split
    · exact List.mem_reverse.mpr edge
    next no =>
      simp only [Bool.and_eq_true,bne_iff_ne,decide_eq_true_eq,accepts_iff] at no
      exact False.elim (no ⟨⟨⟨⟨room,by omega⟩,hs⟩,affordable⟩,by omega⟩)

theorem visit_safe {d : Problem} {p : Price} {s b : State} {k : Nat} {xs : List State}
    (safe : Safe d p ⟨k,b,s::xs⟩) (cash : k + tick d + deploy d b ≤ d.budget) :
    Safe d p (visit d p k b s xs) := by
  have hr := safe.frontier s (List.mem_cons_self ..)
  obtain ⟨good,budget,le,settled⟩ := improvement p safe.valid cash hr
  change val d p (improve d p (k+tick d) b s) ≤ val d p b at le
  refine ⟨good,budget,?_,?_⟩
  · intro u hu
    rcases List.mem_append.mp hu with child|tail
    · unfold expandIf at child
      split at child
      · exact .step hr (List.mem_reverse.mp child)
      · contradiction
    · exact safe.frontier _ (List.mem_cons_of_mem _ tail)
  · rintro t f ⟨ok,afford,lt⟩
    simp only [visit] at afford lt
    obtain ⟨v,hv,path⟩ := safe.covers t f ⟨ok,by simp only; omega, Nat.lt_of_lt_of_le lt le⟩
    rcases List.mem_cons.mp hv with rfl|tail
    · obtain ⟨u,hu,hpath⟩ := survives path ok afford lt settled
      exact ⟨u,List.mem_append.mpr (.inl hu),hpath⟩
    · exact ⟨v,List.mem_append.mpr (.inr tail),path⟩

theorem step_safe {d p r} (h : Safe d p r) : Safe d p (step d p r) := by
  rcases r with ⟨k,b,_|⟨s,xs⟩⟩
  · exact h
  · simp only [step,decide_eq_true_eq]
    split
    · exact visit_safe h (by assumption)
    · exact h

theorem anytime {d p r} (h : Safe d p r) (n : Nat) : Safe d p (run d p n r) := by
  induction n generalizing r with
  | zero => exact h
  | succ n ih => exact ih (step_safe h)

/-- The executable can exit early on no work or no fuel. -/
def search (d : Problem) (p : Price) : Nat → Run → Run
  | 0,r => r
  | n+1,r =>
    if r.todo.isEmpty || !decide (fund d r) then r
    else search d p n (step d p r)

theorem search_safe {d p r} (h : Safe d p r) (n : Nat) : Safe d p (search d p n r) := by
  induction n generalizing r with
  | zero => exact h
  | succ n ih =>
    rw [search]
    split
    · exact h
    · exact ih (step_safe h)

theorem finished {d p r} (h : Safe d p r) (n : Nat) (enough : d.budget ≤ r.paid + n) :
    (search d p n r).todo = [] ∨ ¬ fund d (search d p n r) := by
  induction n generalizing r with
  | zero =>
    right
    change ¬ fund d r
    unfold fund tick
    omega
  | succ n ih =>
    rw [search]
    split
    next hs =>
      simpa [Bool.or_eq_true] using hs
    next hs =>
      apply ih (step_safe h)
      have add : (step d p r).paid = r.paid + tick d := by
        simp at hs
        unfold step
        split
        · exact False.elim (hs.1 (by assumption))
        · rw [if_pos (decide_eq_true hs.2)]
          rfl
      rw [add]
      unfold tick
      omega

/-- No affordable, newly discovered model can repay even its next probe.
This is a statement about future decisions, with the past already paid. -/
theorem certificate {d p r} (h : Safe d p r) (done : r.todo = [])
    {t f} (ok : Represents d t f) {extra : Nat} (one : tick d ≤ extra)
    (budget : r.paid + extra + deploy d t ≤ d.budget) :
    total d p r ≤ value d p t f + p.work*(r.paid+extra) := by
  have cost := Nat.mul_le_mul_left p.work one
  unfold total
  rw [Nat.mul_add]
  apply Nat.le_of_not_gt
  intro lt
  obtain ⟨s,hs,_⟩ := h.covers t f ⟨ok,by omega,by omega⟩
  rw [done] at hs
  contradiction

theorem exact_mdl {d r} (h : Safe d ⟨1,0⟩ r) (done : r.todo = [])
    (large : r.paid + tick d + pairWork d (2*d.data.length,2*d.data.length) ≤ d.budget)
    {t f} (ok : Represents d t f) : score d r.best ≤ charge d t f := by
  obtain ⟨le,hs⟩ := count_bound ok.1
  have b : t.pool.length ≤ 2*d.data.length := by omega
  have k := Nat.le_trans le b
  have dep : deploy d t ≤ pairWork d (2*d.data.length,2*d.data.length) :=
    Nat.add_le_add (Nat.add_le_add_left (Nat.mul_le_mul_left _ b) _)
      (Nat.mul_le_mul_left _ k)
  have hi := certificate h done ok (Nat.le_refl _) (by omega)
  simpa [total,val,value,score] using hi

/-- An exact ex post test, also a prospective test given a guaranteed
reachable challenger at a known extra cost. -/
theorem worth_iff (d : Problem) (p : Price) (r : Run) (t : State) (f : Curves)
    (extra : Nat) :
    value d p t f + p.work*(r.paid+extra) < total d p r ↔
      p.bits * charge d t f + p.work * (deploy d t + extra) <
      p.bits * score d r.best + p.work * deploy d r.best := by
  simp only [value,total,val,score,Nat.mul_add]
  omega

end Wormhole.Nested.Stop
