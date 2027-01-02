import Minimum

/- A posteriori test on the actual (asymmetric) interval inputs.
   A split label is a separate copy for the arrival role.
   Unused copies have no effect on feasibility. -/
namespace Roles
variable {V : Type}

def Explains (E : Menu V) (lo hi : Table V) (split : Bool) : Prop :=
  ∃ F H : V → Int, (split = false → F = H) ∧
    ∀ i j, E i j → lo i j ≤ F j - H i ∧ F j - H i ≤ hi i j

def arcs (E : Menu V) (lo hi : Table V) (split : Bool) : Network (Bool × V) :=
  fun a b k => ∃ i j, E i j ∧
    ((a = (false,i) ∧ b = (split,j) ∧ k = hi i j) ∨
     (b = (false,i) ∧ a = (split,j) ∧ k = -lo i j))

theorem catalogue_reversible (E : Menu V) (lo hi : Table V) (s : Bool) :
    Reversible (arcs E lo hi s) := by
  rintro _ _ _ ⟨i,j,e,(⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩)⟩
  · exact ⟨_,i,j,e,Or.inr ⟨rfl,rfl,rfl⟩⟩
  · exact ⟨_,i,j,e,Or.inl ⟨rfl,rfl,rfl⟩⟩

theorem catalogue_iff (E : Menu V) (lo hi : Table V) (s : Bool)
    (vs : List V) (cover : ∀ x, x ∈ vs) :
    Explains E lo hi s ↔ ¬ Negative (arcs E lo hi s) := by
  let vertices := vs.map (fun x => (false,x)) ++ vs.map (fun x => (true,x))
  have all : ∀ x, x ∈ vertices := by
    rintro ⟨b,v⟩
    cases b <;> simp [vertices,cover v]
  rw [← difference_criterion _ vertices all (catalogue_reversible E lo hi s)]
  constructor
  · rintro ⟨F,H,tie,ok⟩
    let p : Bool × V → Int := fun x => if x.1 then F x.2 else H x.2
    have arr (j : V) : p (s,j) = F j := by
      cases s with
      | false => exact congrFun (tie rfl).symm j
      | true => rfl
    refine ⟨p,?_⟩
    rintro _ _ _ ⟨i,j,e,h⟩
    have bounds := ok i j e
    rcases h with ⟨rfl,rfl,rfl⟩ | ⟨rfl,rfl,rfl⟩
    · rw [arr]
      change F j ≤ H i + hi i j
      omega
    · rw [arr]
      change H i ≤ F j + -lo i j
      omega
  · rintro ⟨p,ok⟩
    refine ⟨fun j => p (s,j),fun i => p (false,i),?_,?_⟩
    · rintro rfl
      rfl
    · intro i j e
      have h := ok _ _ _ ⟨i,j,e,Or.inl ⟨rfl,rfl,rfl⟩⟩
      have l := ok _ _ _ ⟨i,j,e,Or.inr ⟨rfl,rfl,rfl⟩⟩
      dsimp only
      omega

theorem shared_implies_separate (E : Menu V) (lo hi : Table V)
    (h : Explains E lo hi false) : Explains E lo hi true := by
  obtain ⟨F,H,_,ok⟩ := h
  exact ⟨F,H,by simp,ok⟩

theorem separate_only (E : Menu V) (lo hi : Table V)
    (vs : List V) (cover : ∀ x, x ∈ vs) :
    (Explains E lo hi true ∧ ¬ Explains E lo hi false) ↔
    (¬ Negative (arcs E lo hi true) ∧ Negative (arcs E lo hi false)) := by
  classical
  rw [catalogue_iff E lo hi true vs cover,catalogue_iff E lo hi false vs cover]
  exact ⟨fun h => ⟨h.1, Classical.byContradiction h.2⟩, fun h => ⟨h.1, fun q => q h.2⟩⟩

#print axioms catalogue_reversible
#print axioms catalogue_iff
#print axioms shared_implies_separate
#print axioms separate_only
end Roles
