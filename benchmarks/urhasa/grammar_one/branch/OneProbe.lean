import Std

/- Identification with a single controlled input and a possibly nonunique
   sensor response. No probabilistic independence or exact parsing assumed. -/
namespace OneProbe
variable {World Question Answer Label : Type}

def separates (obs : World → Question → Answer → Prop)
    (label : World → Label) (q : Question) : Prop :=
  ∀ a b y, obs a q y → obs b q y → label a = label b

-- Only feasible answers have to be decoded.
theorem one_query_iff (obs : World → Question → Answer → Prop)
    (label : World → Label) (q : Question) :
    (∃ decode : Answer → Option Label,
      ∀ w y, obs w q y → decode y = some (label w)) ↔ separates obs label q := by
  classical
  constructor
  · rintro ⟨f,h⟩ a b y ha hb
    exact Option.some.inj ((h a y ha).symm.trans (h b y hb))
  · intro sep
    refine ⟨fun y => if h : ∃ w, obs w q y then
      some (label (Classical.choose h)) else none, ?_⟩
    intro w y hw
    have h : ∃ v, obs v q y := ⟨w,hw⟩
    simp only [dif_pos h]
    exact congrArg some (sep _ w y (Classical.choose_spec h) hw)

def reading (free : Answer) (blocked : Answer → Prop)
    (permitted : Bool) (y : Answer) : Prop :=
  if permitted then y = free else blocked y

theorem two_global (free : Answer) (blocked : Answer → Prop) :
    separates (fun b (_ : Unit) => reading free blocked b) id () ↔ ¬ blocked free := by
  constructor
  · intro sep h
    have absurd : true = false := sep true false free (by simp [reading]) (by simpa [reading])
    contradiction
  · intro h a b y ha hb
    cases a <;> cases b <;> simp_all [reading]

-- A request can touch one independently variable site. Compare an all-open
-- world with a second world that differs at an untested site.
def allOpen (w : Bool → Bool) : Bool := w true && w false

theorem two_sites (q : Bool) :
    ¬ separates (fun (w : Bool → Bool) i y => w i = y) allOpen q := by
  intro sep
  have e := sep (fun _ => true) (fun i => i == q) true rfl (by simp)
  cases q <;> simp [allOpen] at e

theorem recover_pair (w : Bool → Bool) :
    (fun i => if i then w true else w false) = w := by
  funext i
  cases i <;> rfl

-- An anonymous computation shared between the regimes defeats any
-- single unknown-task probe, even if chosen after seeing the full history.
theorem hidden_overlap (obs : World → Question → Answer → Prop)
    (label : World → Label) (a b : World) (different : label a ≠ label b)
    (common : ∀ q, ∃ y, obs a q y ∧ obs b q y) : ¬ ∃ q, separates obs label q := by
  rintro ⟨q,sep⟩
  obtain ⟨y,ha,hb⟩ := common q
  exact different (sep a b y ha hb)

-- An edge shared by all admissible parses is used by the true parse,
-- provided that the latter is among them.
theorem necessary {Tree Rule : Type} (allowed : Tree → Prop)
    (uses : Tree → Rule → Prop) (truth : Tree) (h : allowed truth)
    (r : Rule) (forced : ∀ t, allowed t → uses t r) : uses truth r :=
  forced truth h

end OneProbe
