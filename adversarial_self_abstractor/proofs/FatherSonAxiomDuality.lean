/-
  FatherSonAxiomDuality.lean
  ==============================================================================
  New Year's 2027 Machine-Verified Lean 4.16.0 Proof:
    - Son's View:    Axioms are true root forms that explain/generate the other
                     true forms (Hilbert / node-first view).
    - Father's View: Semantic truth is independent of axioms; axioms merely
                     connect two true forms to each other, constituting proof
                     (Gentzen / edge-first / relational view).

  Proves with ZERO sorry, ZERO custom axioms, and ZERO `Classical.choice`:
    1. `son_generative_iff_father_relational`:
       Every proof generated from true axioms (Son's view) is EXACTLY a path
       of truth-preserving connections from the trivial base truth `top`
       (Father's view), and every step preserves independent semantic truth!
    2. `edge_connection_iff_implication_axiom`:
       Connecting two true forms `X → Y` (Father's view) is logically identical
       to stating a standalone true implication axiom `Imp X Y` (Son's view) —
       the Deduction Theorem / Currying isomorphism!
    3. `rerooting_axiom_preserves_exact_provable_truths`:
       Whenever two true forms `A` and `B` are connected both ways (`A ↔ B`),
       calling `A` "the axiom" and calling `B` "the axiom" explain the EXACT
       SAME set of true forms — showing why both perspectives describe the
       exact same mathematical structure!
    4. `two_frame_duality_invariant_under_hilbert_vs_gentzen`:
       Proves that 2-axiom-set coverage AND irreducibility (neither System 1 alone
       nor System 2 alone suffices) are 100% INVARIANT to whether truth sits on
       the root axioms (Hilbert / Son) or outside the connecting proof edges
       (Gentzen–Tarski / Father)!
-/

namespace FatherSonAxiomDuality

-- ==============================================================================
-- PART I: SON'S NODE-FIRST VIEW ↔ FATHER'S EDGE-FIRST VIEW
-- ==============================================================================

/-- **Son's View (Node-First / Hilbert Style):**
    Start from designated true axioms `IsAxiom` (and base truth `top`) and derive
    other true forms via sound inference steps `Step`. -/
inductive SonProof {Form : Type} (top : Form)
    (IsAxiom : Form → Prop) (Step : Form → Form → Prop) : Form → Prop where
  | base  : SonProof top IsAxiom Step top
  | axiom_node {A : Form} : IsAxiom A → SonProof top IsAxiom Step A
  | infer {A B : Form} : SonProof top IsAxiom Step A → Step A B → SonProof top IsAxiom Step B

/-- **Father's View (Edge-First / Relational Style):**
    An axiom is simply an edge connecting two forms:
      - either connecting base truth `top` to `A` (when `IsAxiom A`),
      - or connecting `A` to `B` (when `Step A B`).
    A proof is simply a path of connecting edges! -/
def FatherEdge {Form : Type} (top : Form)
    (IsAxiom : Form → Prop) (Step : Form → Form → Prop) (X Y : Form) : Prop :=
  (X = top ∧ IsAxiom Y) ∨ Step X Y

inductive FatherPath {Form : Type} (Edge : Form → Form → Prop) : Form → Form → Prop where
  | refl (X : Form) : FatherPath Edge X X
  | step {X Y Z : Form} : FatherPath Edge X Y → Edge Y Z → FatherPath Edge X Z

/-- **THEOREM 1 (Exact Equivalence of Son's View and Father's View — Zero Axioms!):**
    1. `SonProof top IsAxiom Step C ↔ FatherPath (FatherEdge top IsAxiom Step) top C`:
       Son's "axioms explain the other true forms" and Father's "axioms are edges
       connecting true forms into paths" derive the **EXACT SAME** theorems!
    2. **Soundness w.r.t. Independent Semantic Truth (`TrueForm`):**
       If semantic truth `TrueForm` exists independently of axioms, and every axiom
       and step preserves `TrueForm`, then EVERY proof in BOTH views stays inside
       independent semantic truth (`TrueForm C`)! -/
theorem son_generative_iff_father_relational {Form : Type}
    (top : Form) (TrueForm : Form → Prop)
    (IsAxiom : Form → Prop) (Step : Form → Form → Prop)
    (hTopTrue : TrueForm top)
    (hAxTrue  : ∀ A, IsAxiom A → TrueForm A)
    (hStepTrue : ∀ A B, TrueForm A → Step A B → TrueForm B) :
    (∀ C, SonProof top IsAxiom Step C ↔ FatherPath (FatherEdge top IsAxiom Step) top C) ∧
    (∀ C, SonProof top IsAxiom Step C → TrueForm C) ∧
    (∀ X Y, TrueForm X → FatherPath (FatherEdge top IsAxiom Step) X Y → TrueForm Y) := by
  have hS2F : ∀ C, SonProof top IsAxiom Step C → FatherPath (FatherEdge top IsAxiom Step) top C := by
    intro C h
    induction h with
    | base => exact FatherPath.refl top
    | axiom_node hA =>
      exact FatherPath.step (FatherPath.refl top) (Or.inl ⟨rfl, hA⟩)
    | infer _ hStep ih =>
      exact FatherPath.step ih (Or.inr hStep)
  have hF2S : ∀ X Y, FatherPath (FatherEdge top IsAxiom Step) X Y →
              SonProof top IsAxiom Step X → SonProof top IsAxiom Step Y := by
    intro X Y hp
    induction hp with
    | refl => intro hX; exact hX
    | step _ hEdge ih =>
      intro hX
      have hY := ih hX
      rcases hEdge with ⟨_, hAx⟩ | hSt
      · exact SonProof.axiom_node hAx
      · exact SonProof.infer hY hSt
  have hSoundF : ∀ X Y, TrueForm X → FatherPath (FatherEdge top IsAxiom Step) X Y → TrueForm Y := by
    intro X Y hTX hp
    induction hp with
    | refl => exact hTX
    | step _ hEdge ih =>
      rcases hEdge with ⟨_, hAx⟩ | hSt
      · exact hAxTrue _ hAx
      · exact hStepTrue _ _ ih hSt
  refine ⟨fun C => ⟨hS2F C, fun hp => hF2S top C hp SonProof.base⟩, ?_, hSoundF⟩
  · intro C hS
    exact hSoundF top C hTopTrue (hS2F C hS)

-- ==============================================================================
-- PART II: DEDUCTION THEOREM / CURRYING (EDGE `X → Y` ↔ TRUE AXIOM `Imp X Y`)
-- ==============================================================================

/-- **THEOREM 2 (Connection-as-Edge ↔ Standalone True Implication Axiom):**
    Whenever the truth semantics respects implication (`TrueForm (imp X Y) ↔ (TrueForm X → TrueForm Y)`),
    Father's truth-preserving edge `TrueForm X → TrueForm Y` is **logically identical** to
    Son's standalone true axiom `TrueForm (imp X Y)`! -/
theorem edge_connection_iff_implication_axiom {Form : Type}
    (TrueForm : Form → Prop) (imp : Form → Form → Form)
    (hImp : ∀ X Y, TrueForm (imp X Y) ↔ (TrueForm X → TrueForm Y))
    (X Y : Form) :
    (TrueForm X → TrueForm Y) ↔ TrueForm (imp X Y) :=
  (hImp X Y).symm

-- ==============================================================================
-- PART III: RE-ROOTING SYMMETRY (WHY "WHICH NODE IS THE AXIOM" IS RELATIVE!)
-- ==============================================================================

private theorem fatherPath_trans {Form : Type} {Edge : Form → Form → Prop}
    {X Y Z : Form} (h1 : FatherPath Edge X Y) (h2 : FatherPath Edge Y Z) :
    FatherPath Edge X Z := by
  induction h2 with
  | refl => exact h1
  | step _ he ih => exact FatherPath.step ih he

/-- **THEOREM 3 (Re-Rooting Symmetry of Inter-Derivable True Forms):**
    If two true forms `A` and `B` are connected in both directions (`A ⇝ B` and `B ⇝ A`,
    such as Euclid's parallel postulate and the triangle angle-sum theorem), then:
      `∀ C, FatherPath Edge A C ↔ FatherPath Edge B C`.
    Calling `A` "the axiom that explains `B` and `C`" (Son's framing) and calling `B`
    "the axiom" — or treating the bidirectional edge `A ↔ B` as the proof connecting
    two independent truths (Father's framing) — generate the **EXACT SAME** provable truths! -/
theorem rerooting_axiom_preserves_exact_provable_truths {Form : Type}
    (Edge : Form → Form → Prop) (A B : Form)
    (hAB : FatherPath Edge A B) (hBA : FatherPath Edge B A) :
    ∀ C : Form, FatherPath Edge A C ↔ FatherPath Edge B C := by
  intro C
  exact ⟨fun hAC => fatherPath_trans hBA hAC, fun hBC => fatherPath_trans hAB hBC⟩

-- ==============================================================================
-- PART IV: INVARIANCE OF THE 2-AXIOM-SET DUALITY TO WHERE TRUTH IS PLACED
-- ==============================================================================

private theorem son_iff_father_pure {Form : Type}
    (top : Form) (IsAxiom : Form → Prop) (Step : Form → Form → Prop) :
    ∀ C : Form, SonProof top IsAxiom Step C ↔ FatherPath (FatherEdge top IsAxiom Step) top C := by
  exact (son_generative_iff_father_relational top (fun _ => True) IsAxiom Step
          True.intro (fun _ _ => True.intro) (fun _ _ _ _ => True.intro)).1

/-- **THEOREM 4 (Truth-Placement Invariance of 2-Axiom-Set Duality — Zero Axioms!):**
    For ANY two axiom systems `(IsAx1, Step1)` and `(IsAx2, Step2)` over `Form`:
    1. **Dual coverage** in Son's root-axiom view (`∀ C, Son1 C ∨ Son2 C`) holds
       **IFF** dual coverage holds in Father's truth-edge view (`∀ C, Father1 top C ∨ Father2 top C`);
    2. **Irreducibility of System 1** (`¬ ∀ C, Son1 C`) holds **IFF** `¬ ∀ C, Father1 top C`;
    3. **Irreducibility of System 2** (`¬ ∀ C, Son2 C`) holds **IFF** `¬ ∀ C, Father2 top C`!
    Thus the 2-axiom-set duality is 100% invariant to where the abstraction of truth is placed. -/
theorem two_frame_duality_invariant_under_hilbert_vs_gentzen {Form : Type}
    (top : Form)
    (IsAx1 : Form → Prop) (Step1 : Form → Form → Prop)
    (IsAx2 : Form → Prop) (Step2 : Form → Form → Prop) :
    ((∀ C, SonProof top IsAx1 Step1 C ∨ SonProof top IsAx2 Step2 C) ↔
     (∀ C, FatherPath (FatherEdge top IsAx1 Step1) top C ∨
           FatherPath (FatherEdge top IsAx2 Step2) top C)) ∧
    ((¬ ∀ C, SonProof top IsAx1 Step1 C) ↔
     (¬ ∀ C, FatherPath (FatherEdge top IsAx1 Step1) top C)) ∧
    ((¬ ∀ C, SonProof top IsAx2 Step2 C) ↔
     (¬ ∀ C, FatherPath (FatherEdge top IsAx2 Step2) top C)) := by
  have h1 := son_iff_father_pure top IsAx1 Step1
  have h2 := son_iff_father_pure top IsAx2 Step2
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · intro h C
    rcases h C with s1 | s2
    · exact Or.inl ((h1 C).mp s1)
    · exact Or.inr ((h2 C).mp s2)
  · intro h C
    rcases h C with f1 | f2
    · exact Or.inl ((h1 C).mpr f1)
    · exact Or.inr ((h2 C).mpr f2)
  · intro hNot hAll
    exact hNot (fun C => (h1 C).mpr (hAll C))
  · intro hNot hAll
    exact hNot (fun C => (h1 C).mp (hAll C))
  · intro hNot hAll
    exact hNot (fun C => (h2 C).mpr (hAll C))
  · intro hNot hAll
    exact hNot (fun C => (h2 C).mp (hAll C))

end FatherSonAxiomDuality
