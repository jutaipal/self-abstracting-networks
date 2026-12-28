/- An independent checker only needs the final witness, code lengths, caps,
candidate list and readings. It need not trust or rerun the search policy. -/
import CertifiedSearch

namespace CompressionSearch

variable {α : Type} {D : Cap α} {r f : α → Nat}

private theorem step_replay (s : State α) (m : α → Nat) (tol : Nat) (x : α)
    (fit : Fits D (step D m r tol s x).seen f) :
    Fits D s.seen f ∧ step D m f tol s x = step D m r tol s x := by
  simp only [step] at *
  split at *
  · rename_i pruned
    exact ⟨fit, by simp [pruned]⟩
  · have h : Fits D (⟨x,r x,r x⟩ :: s.seen) f := by
      split at fit <;> exact fit
    have b := h.2 ⟨x,r x,r x⟩ (by simp)
    have he : f x = r x := Nat.le_antisymm b.2 b.1
    exact ⟨⟨h.1, fun u hu => h.2 u (List.mem_cons_of_mem _ hu)⟩, by rw [he]⟩

/-- Every compatible table reproduces exactly the same adaptive choices. -/
theorem scan_replay (s : State α) (m : α → Nat) (tol : Nat) (xs : List α)
    (fit : Fits D (scan D m r tol s xs).seen f) :
    Fits D s.seen f ∧ scan D m f tol s xs = scan D m r tol s xs := by
  induction xs generalizing s with
  | nil => exact ⟨fit,rfl⟩
  | cons x xs ih =>
    simp only [scan] at *
    obtain ⟨before, replay⟩ := ih _ fit
    obtain ⟨start, same⟩ := step_replay s m tol x before
    exact ⟨start, by rw [same, replay]⟩

/-- The executable search always produces a trace that passes the sharp
certificate at its advertised tolerance. Exact readings must be authentic. -/
theorem search_certified (hr : Respects D r)
    (m : α → Nat) (tol : Nat) (a : α) (xs : List α) :
    let t := scan D m r tol (initial m r a) xs
    ∃ g ≤ tol, gap D t.seen m t.bits (a :: xs) = some g := by
  have h0 : (initial m r a).Valid D m r := by
    refine ⟨rfl,hr,?_⟩
    intro u hu
    simp only [initial, List.mem_singleton] at hu
    subst u
    simp
  have h := (scan_sound h0 tol xs).1.2
  have ok := (consistent_iff D _).mpr ⟨r,h⟩
  let t := scan D m r tol (initial m r a) xs
  refine ⟨hidden D t.seen m t.bits (a :: xs), ?_, by simp only [t,gap,ok,ite_true]⟩
  apply (certified_iff ok m _ tol _).mpr
  intro f fit
  obtain ⟨first,again⟩ := scan_replay (initial m r a) m tol xs fit
  have bounds := first.2 ⟨a,r a,r a⟩ (by simp [initial])
  have eq : f a = r a := Nat.le_antisymm bounds.2 bounds.1
  have init_eq : initial m f a = initial m r a := by simp only [initial,eq]
  have all := (search_correct fit.1 m tol a xs).2.2
  rw [init_eq,again] at all
  exact all

end CompressionSearch
