import Std

namespace Discovery

/-- Stable finite minimisation with an explicit outside alternative. -/
def best {α : Type} (f : α → Nat) (x : α) : List α → α
  | [] => x
  | y :: ys => best f (if f y < f x then y else x) ys

variable {α : Type}

theorem best_seed (f : α → Nat) (xs : List α) (x : α) :
    f (best f x xs) ≤ f x := by
  induction xs generalizing x with
  | nil => exact Nat.le_refl _
  | cons y ys ih =>
    rw [best]
    apply Nat.le_trans (ih _)
    split <;> omega

theorem best_le (f : α → Nat) (xs : List α) (x y : α) (h : y ∈ xs) :
    f (best f x xs) ≤ f y := by
  induction xs generalizing x with
  | nil => simp at h
  | cons z zs ih =>
    rw [best]
    rcases List.mem_cons.mp h with rfl | hy
    · apply Nat.le_trans (best_seed _ _ _)
      split <;> omega
    · exact ih _ hy

theorem best_in (f : α → Nat) (xs : List α) (x : α) :
    best f x xs = x ∨ best f x xs ∈ xs := by
  induction xs generalizing x with
  | nil => exact Or.inl rfl
  | cons y ys ih =>
    rw [best]
    rcases ih (if f y < f x then y else x) with h | h
    · rw [h]
      split <;> simp
    · exact Or.inr (List.mem_cons_of_mem _ h)

/-- A frozen program and its parent discovery vocabulary, both bitmasks. -/
structure Form where
  source : Nat
  keep : Nat
  bits : Nat
  sse : Nat
  run : Nat
  deriving Inhabited, Repr

def allowed (B e paid : Nat) (t : Form) : Prop :=
  (t.keep &&& t.source) = t.keep ∧ t.sse ≤ e ∧ paid + t.run ≤ B

instance (B e paid : Nat) (t : Form) : Decidable (allowed B e paid t) := by
  unfold allowed
  infer_instance

def penalty : Nat := 1099511627776
def key (paid : Nat) (t : Form) := t.bits * 4096 + paid + t.run
def bill (B e paid : Nat) : Option Form → Nat
  | none => penalty + paid
  | some t => if allowed B e paid t then key paid t else penalty + paid

def retain (B e paid : Nat) (pool : List Form) :=
  best (bill B e paid) none (pool.map some)

theorem retain_min (B e paid : Nat) (pool : List Form) (t : Form) (ht : t ∈ pool) :
    bill B e paid (retain B e paid pool) ≤ bill B e paid (some t) :=
  best_le _ _ _ _ (List.mem_map.mpr ⟨t, ht, rfl⟩)

/-- If even one admissible quote beats abstaining, the emitted model
    belongs to the paid archive, respects both masks and both limits, and
    minimises the charged code among all admissible quotes. -/
theorem retain_correct (B e paid : Nat) (pool : List Form)
    (h : ∃ t ∈ pool, allowed B e paid t ∧ key paid t < penalty + paid) :
    ∃ q ∈ pool, retain B e paid pool = some q ∧ allowed B e paid q ∧
      ∀ t ∈ pool, allowed B e paid t → key paid q ≤ key paid t := by
  obtain ⟨t, ht, ha, hk⟩ := h
  have low := retain_min B e paid pool t ht
  rw [bill, if_pos ha] at low
  have mem : retain B e paid pool = none ∨ retain B e paid pool ∈ pool.map some :=
    best_in _ _ _
  rcases mem with hn | hm
  · rw [hn, bill] at low
    omega
  obtain ⟨q, hq, he⟩ := List.mem_map.mp hm
  rw [← he, bill] at low
  have ok : allowed B e paid q := by
    by_cases hqok : allowed B e paid q
    · exact hqok
    · rw [if_neg hqok] at low
      omega
  refine ⟨q, hq, he.symm, ok, ?_⟩
  intro u hu au
  have le := retain_min B e paid pool u hu
  rw [← he, bill, if_pos ok, bill, if_pos au] at le
  exact le

/-- Two optional purchases after the common raw fit. The second decision
    is conditioned only on the observed improvement flag. -/
structure Rule where
  first : Nat
  miss : Nat
  gain : Nat
  deriving Repr

abbrev Costs := Nat → Bool → Nat → Nat
def risk (c : Costs) (r : Rule) :=
  c r.first false r.miss + c r.first true r.gain

def finish (xs : List Nat) (c : Costs) (a : Nat) : Rule :=
  ⟨a, best (c a false) 0 xs, best (c a true) 0 xs⟩

def deriveRule (xs : List Nat) (c : Costs) : Rule :=
  finish xs c (best (fun a => risk c (finish xs c a)) 0 xs)

def legal (xs : List Nat) (a : Nat) := a = 0 ∨ a ∈ xs

theorem legal_min (f : Nat → Nat) (xs : List Nat) (a : Nat) (ha : legal xs a) :
    f (best f 0 xs) ≤ f a := by
  rcases ha with rfl | h
  · exact best_seed _ _ _
  · exact best_le _ _ _ _ h

theorem rule_legal (xs : List Nat) (c : Costs) :
    let r := deriveRule xs c
    legal xs r.first ∧ legal xs r.miss ∧ legal xs r.gain := by
  exact ⟨best_in _ _ _, best_in _ _ _, best_in _ _ _⟩

theorem rule_optimal (xs : List Nat) (c : Costs) (r : Rule)
    (ha : legal xs r.first) (hm : legal xs r.miss) (hg : legal xs r.gain) :
    risk c (deriveRule xs c) ≤ risk c r := by
  apply Nat.le_trans (legal_min (fun a => risk c (finish xs c a)) xs r.first ha)
  exact Nat.add_le_add (legal_min _ _ _ hm) (legal_min _ _ _ hg)

structure Batch where
  cost : Nat
  forms : List Form
  deriving Inhabited

structure Job where
  budget : Nat
  limit : Nat
  offers : Array Batch
  deriving Inhabited

structure State where
  paid : Nat
  pool : List Form
  deriving Inhabited

def buy (B : Nat) (s : State) (b : Batch) : State :=
  if s.paid + b.cost ≤ B then ⟨s.paid + b.cost, s.pool ++ b.forms⟩ else s

theorem buy_safe (B : Nat) (s : State) (b : Batch) (h : s.paid ≤ B) :
    (buy B s b).paid ≤ B := by
  unfold buy
  split
  · exact ‹s.paid + b.cost ≤ B›
  · exact h

def start (j : Job) := buy j.budget ⟨0, []⟩ j.offers[0]!
def first (j : Job) (a : Nat) :=
  if a = 0 then start j else buy j.budget (start j) j.offers[a]!

def answer (j : Job) (s : State) := retain j.budget j.limit s.paid s.pool
def total (j : Job) (s : State) := bill j.budget j.limit s.paid (answer j s)
def improved (j : Job) (a : Nat) : Bool := decide (total j (first j a) < total j (start j))

def run (j : Job) (a b : Nat) :=
  let s := first j a
  if a = 0 ∨ b = 0 ∨ b = a ∨ s.paid = (start j).paid then s
  else buy j.budget s j.offers[b]!

theorem run_safe (j : Job) (a b : Nat) : (run j a b).paid ≤ j.budget := by
  have h0 : (start j).paid ≤ j.budget := buy_safe _ _ _ (Nat.zero_le _)
  have h1 : (first j a).paid ≤ j.budget := by
    unfold first
    split
    · exact h0
    · exact buy_safe _ _ _ h0
  unfold run
  dsimp only
  split
  · exact h1
  · exact buy_safe _ _ _ h1

def costs (jobs : List Job) : Costs := fun a flag b =>
  (jobs.map fun j => if improved j a = flag then total j (run j a b) else 0).sum

def deploy (j : Job) (r : Rule) :=
  run j r.first (if improved j r.first then r.gain else r.miss)

theorem risk_eq (jobs : List Job) (r : Rule) :
    risk (costs jobs) r = (jobs.map fun j => total j (deploy j r)).sum := by
  induction jobs with
  | nil => rfl
  | cons j js ih =>
    simp only [risk, costs, List.map_cons, List.sum_cons] at ih ⊢
    unfold deploy at *
    cases h : improved j r.first <;> simp only [h, Bool.false_eq_true, Bool.true_eq_false,
      if_true, if_false] <;> omega

theorem exact_training (jobs : List Job) (xs : List Nat) (r : Rule)
    (ha : legal xs r.first) (hm : legal xs r.miss) (hg : legal xs r.gain) :
    (jobs.map fun j => total j (deploy j (deriveRule xs (costs jobs)))).sum ≤
    (jobs.map fun j => total j (deploy j r)).sum := by
  rw [← risk_eq, ← risk_eq]
  exact rule_optimal xs (costs jobs) r ha hm hg

end Discovery
