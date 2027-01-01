/-
A common satisfaction test relates tasks and programs. The induced polarity
is the standard Galois connection of formal concept analysis. No linear
order, distance, or choice of one preferred program is used.
-/
namespace TaskGraphPolarity
variable {T G : Type} (fits : T → G → Prop)

def models (S : T → Prop) (g : G) := ∀ t, S t → fits t g
def common (P : G → Prop) (t : T) := ∀ g, P g → fits t g
def close (S : T → Prop) := common fits (models fits S)

theorem polarity (S : T → Prop) (P : G → Prop) :
    (∀ g, P g → models fits S g) ↔ (∀ t, S t → common fits P t) :=
  ⟨fun h t ht g hg => h g hg t ht, fun h g hg t ht => h t ht g hg⟩

theorem antitone (S U : T → Prop) (h : ∀ t, S t → U t) :
    ∀ g, models fits U g → models fits S g :=
  fun _ hg t ht => hg t (h t ht)

theorem extensive (S : T → Prop) : ∀ t, S t → close fits S t :=
  fun t ht _ hg => hg t ht

theorem same_models (S : T → Prop) (g : G) :
    models fits (close fits S) g ↔ models fits S g :=
  ⟨antitone fits S _ (extensive fits S) g, fun hg _ ht => ht g hg⟩

theorem stable (S : T → Prop) (t : T) :
    close fits (close fits S) t ↔ close fits S t :=
  ⟨fun h g hg => h g ((same_models fits S g).mpr hg),
    extensive fits (close fits S) t⟩

/-- One countermodel is a certificate that an extrapolation is unjustified. -/
theorem countermodel (S : T → Prop) (t : T) (g : G)
    (hg : models fits S g) (hn : ¬ fits t g) : ¬ close fits S t :=
  fun h => hn (h g hg)

/-- With no surviving program, every new requirement is vacuously common. -/
theorem empty_warning (S : T → Prop) (none : ∀ g, ¬ models fits S g) (t : T) :
    close fits S t :=
  fun g hg => False.elim (none g hg)

/-- Missing models can only make the set of apparent consequences larger. -/
theorem subsample (P U : G → Prop) (h : ∀ g, P g → U g) :
    ∀ t, common fits U t → common fits P t :=
  fun _ ht g hg => ht g (h g hg)

/-- Equality gives a polarity on any set of names. Any covering library
    for that relation must contain every name. -/
theorem every_name_needed (library : T → Prop)
    (cover : ∀ t : T, ∃ g, library g ∧ t = g) : ∀ t, library t := by
  intro t
  obtain ⟨g, hg, he⟩ := cover t
  exact he.symm ▸ hg

/-- A split into complementary assumptions leaves a common conclusion
    available by case analysis when the assumption is decidable. -/
theorem cases_common (A P : Prop) [Decidable A]
    (left : A → P) (right : ¬ A → P) : P := by
  by_cases h : A
  · exact left h
  · exact right h

#print axioms polarity
#print axioms antitone
#print axioms extensive
#print axioms same_models
#print axioms stable
#print axioms countermodel
#print axioms empty_warning
#print axioms subsample
#print axioms every_name_needed
#print axioms cases_common
end TaskGraphPolarity
