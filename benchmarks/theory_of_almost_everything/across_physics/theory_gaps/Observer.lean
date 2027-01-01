import Std

/-!
Observer-relative prediction in a deterministic world.
No probability distribution, physical dynamics or computational budget is assumed.
H can include a complete available record and the intervention to be made next.
-/
namespace Observer

variable {X H Y : Type}

/-- Includes readouts, next states, and proposed labels for the hidden cause. -/
def Recoverable (record : X → H) (target : X → Y) : Prop :=
  ∃ f : H → Y, ∀ x, f (record x) = target x

theorem recoverable_iff [Inhabited Y] (record : X → H) (target : X → Y) :
    Recoverable record target ↔
    ∀ x z, record x = record z → target x = target z := by
  constructor
  · rintro ⟨f, hf⟩ x z h
    rw [← hf x, ← hf z, h]
  · intro h
    classical
    let f : H → Y := fun a =>
      if p : ∃ x, record x = a then target (Classical.choose p) else default
    refine ⟨f, fun x => ?_⟩
    have p : ∃ z, record z = record x := ⟨x, rfl⟩
    simp only [f, dif_pos p]
    exact h _ x (Classical.choose_spec p)

/-- If two possible states disagree beyond twice the allowed absolute error,
no point predictor on the record meets the bound even on this pair. -/
theorem separated (record : X → H) (target : X → Nat) (e : Nat) (x z : X)
    (h : record x = record z) (gap : target x + 2*e < target z) (f : H → Nat) :
    target x + e < f (record x) ∨ f (record z) + e < target z := by
  rw [h]
  omega

/- A reversible two-register counterexample to necessary apparent randomness.
Both components are updated from the other. Both enter the visible bit. -/
abbrev Registers := Bool × Bool
def step (s : Registers) : Registers := (s.2, !s.1)
def parity (s : Registers) := s.1 ^^ s.2
theorem inverse_step (s : Registers) : ((!((step s).2)), (step s).1) = s := by
  simp [step]

theorem closed_projection :
    (∃ x z, x ≠ z ∧ parity x = parity z) ∧
    (∀ s, parity (step s) = !parity s) := by
  refine ⟨⟨(false,false), (true,true), by decide, rfl⟩, ?_⟩
  rintro ⟨x,y⟩
  cases x <;> cases y <;> decide

theorem present_ambiguous : ¬ Recoverable Prod.fst (fun s => (step s).1) := by
  intro h
  have e := (recoverable_iff _ _).mp h (false,false) (false,true) rfl
  contradiction

theorem one_lag_suffices (s : Registers) : (step (step s)).1 = !s.1 := rfl

/- A known finite list of possible deterministic streams. Alternatives that
agree forever can remain indistinguishable even after prediction becomes exact. -/
abbrev Stream := Nat → Bool
def Agrees (s u : Stream) (n : Nat) : Prop := ∀ i, i < n → s i = u i

theorem finite_eventual (pool : List Stream) (s : Stream) :
    ∃ N, ∀ n, N ≤ n → ∀ u ∈ pool, Agrees s u n → s = u := by
  induction pool with
  | nil => exact ⟨0, by simp⟩
  | cons v pool ih =>
    obtain ⟨N, hN⟩ := ih
    by_cases h : ∀ i, s i = v i
    · refine ⟨N, ?_⟩
      intro n hn u hu a
      rcases List.mem_cons.mp hu with rfl | hu
      · exact funext h
      · exact hN n hn u hu a
    · have witness : ∃ k, s k ≠ v k := by
        apply Classical.byContradiction
        intro none
        exact h fun k => Classical.byContradiction fun hk => none ⟨k,hk⟩
      obtain ⟨k,hk⟩ := witness
      refine ⟨max N (k+1), ?_⟩
      intro n hn u hu a
      rcases List.mem_cons.mp hu with rfl | hu
      · exact False.elim (hk (a k (by omega)))
      · exact hN n (by omega) u hu a

/-- Necessary and sufficient for next-bit ambiguity arbitrarily late.
The observer has perfect recall. The alternative may depend on the horizon. -/
theorem persistent_iff (allowed : Stream → Prop) (s : Stream) :
    (∀ N, ∃ n ≥ N, ∃ u, allowed u ∧ Agrees s u n ∧ s n ≠ u n) ↔
    (∀ N, ∃ u, allowed u ∧ Agrees s u N ∧ s ≠ u) := by
  constructor
  · intro h N
    obtain ⟨n, hn, u, hu, a, d⟩ := h N
    exact ⟨u, hu, fun i hi => a i (by omega), fun e => d (congrFun e n)⟩
  · intro h N
    obtain ⟨u, hu, a, d⟩ := h N
    apply Classical.byContradiction
    intro no
    apply d
    funext n
    induction n using Nat.strongRecOn with
    | ind n ih =>
      by_cases hn : n < N
      · exact a n hn
      · exact Classical.byContradiction fun ne =>
          no ⟨n, Nat.le_of_not_lt hn, u, hu, ih, ne⟩

/- Two deterministic streams, labelled Q and G purely to ask what the
observer can infer about their roles. One step consumes both heads. -/
abbrev Pair := Stream × Stream
def advance (s : Pair) : Pair := (fun n => s.1 (n+1), fun n => s.2 (n+1))
def observe (s : Pair) : Stream := fun n => s.1 n ^^ s.2 n
def quiet : Stream := fun _ => false
def inQ (u : Stream) : Pair := (u, quiet)
def inG (u : Stream) : Pair := (quiet, u)
theorem shift (s : Pair) (n : Nat) : observe (advance s) n = observe s (n+1) := rfl

theorem either_origin (u : Stream) : observe (inQ u) = u ∧ observe (inG u) = u := by
  constructor <;> funext n <;> simp [observe, inQ, inG, quiet]

/-- Even access to the entire passive stream need not identify the G input. -/
theorem origin_unidentifiable : ¬ Recoverable observe (fun s => s.2) := by
  intro h
  let u : Stream := fun _ => true
  obtain ⟨hq,hg⟩ := either_origin u
  have e := (recoverable_iff _ _).mp h (inQ u) (inG u) (hq.trans hg.symm)
  have := congrFun e 0
  contradiction

def clampG (s : Pair) : Pair := (s.1, quiet)
theorem intervention_recovers :
    Recoverable (fun s => (observe s, observe (clampG s))) (fun s => s.2) := by
  refine ⟨fun p n => p.1 n ^^ p.2 n, ?_⟩
  intro s
  funext n
  change ((s.1 n ^^ s.2 n) ^^ (s.1 n ^^ false)) = s.2 n
  cases s.1 n <;> cases s.2 n <;> decide

def flipG (s : Pair) (k : Nat) : Pair :=
  (s.1, fun i => if i = k then !s.2 i else s.2 i)

/-- Even holding Q fixed, every possible history admits both successors.
The involution also pairs opposite outcomes in any finite flip-closed pool. -/
theorem prefix_twins (s : Pair) (n : Nat) :
    flipG (flipG s n) n = s ∧ (flipG s n).1 = s.1 ∧
    Agrees (observe s) (observe (flipG s n)) n ∧
    observe s n ≠ observe (flipG s n) n := by
  refine ⟨?_, rfl, ?_, ?_⟩
  · refine Prod.ext rfl ?_
    funext i
    by_cases e : i = n <;> simp [flipG, e]
  · intro i hi
    simp [observe, flipG, Nat.ne_of_lt hi]
  · simp only [observe, flipG, if_pos rfl]
    cases s.1 n <;> cases s.2 n <;> decide

abbrev Predictor := (n : Nat) → (Fin n → Bool) → Bool
def history (s : Stream) (n : Nat) : Fin n → Bool := fun i => s i.val

/-- A specified stream has a predictor that ignores history. -/
theorem known_rule (u : Stream) : ∃ p : Predictor, ∀ n, p n (history u n) = u n :=
  ⟨fun n _ => u n, fun _ => rfl⟩

/-- Diagonal stream, defined recursively from a particular predictor. -/
def against (p : Predictor) (n : Nat) : Bool :=
  !(p n (fun i => against p i.val))
termination_by n
decreasing_by exact i.isLt

theorem no_universal_predictor (p : Predictor) :
    ∃ s : Pair, ∀ n, p n (history (observe s) n) ≠ observe s n := by
  refine ⟨inG (against p), ?_⟩
  rw [(either_origin _).2]
  intro n
  have h : against p n = !(p n (history (against p) n)) := by
    conv => lhs; rw [against]
    rfl
  intro e
  rw [← e] at h
  exact (Bool.not_eq_self _).mp h.symm

/- Quantitative finite information requirement. Ambiguity at the first n
decisions after every attainable history needs at least 2^n possibilities.
No distribution is required. Repeated entries only weaken the bound. -/
def Branches (pool : List Stream) (n : Nat) : Prop :=
  ∀ s ∈ pool, ∀ k, k < n → ∃ u ∈ pool, Agrees s u k ∧ s k ≠ u k

def tail (s : Stream) : Stream := fun i => s (i+1)
def group (pool : List Stream) (b : Bool) : List Stream :=
  (pool.filter (fun s => s 0 == b)).map tail

theorem group_mem (pool : List Stream) (b : Bool) (v : Stream) :
    v ∈ group pool b ↔ ∃ s ∈ pool, s 0 = b ∧ tail s = v := by
  simp [group, and_assoc]

theorem group_size (pool : List Stream) :
    (group pool false).length + (group pool true).length = pool.length := by
  induction pool with
  | nil => rfl
  | cons s rest ih =>
    simp only [group, List.length_map] at *
    cases h : s 0 <;> simp [h] at ih ⊢ <;> omega

theorem group_branches {pool : List Stream} {n : Nat}
    (h : Branches pool (n+1)) (b : Bool) : Branches (group pool b) n := by
  intro v hv k hk
  obtain ⟨s,hs,head,rfl⟩ := (group_mem _ _ _).mp hv
  obtain ⟨u,hu,a,d⟩ := h s hs (k+1) (by omega)
  have same : u 0 = b := (a 0 (by omega)).symm.trans head
  exact ⟨tail u, (group_mem _ _ _).mpr ⟨u,hu,same,rfl⟩, fun i hi =>
    a (i+1) (by omega), d⟩

theorem branching_cost (n : Nat) (pool : List Stream) (nonempty : ∃ s, s ∈ pool)
    (h : Branches pool n) : 2^n ≤ pool.length := by
  induction n generalizing pool with
  | zero =>
    obtain ⟨s,hs⟩ := nonempty
    cases pool with
    | nil => contradiction
    | cons => simp
  | succ n ih =>
    obtain ⟨s,hs⟩ := nonempty
    obtain ⟨u,hu,_,ne⟩ := h s hs 0 (by omega)
    have both (b : Bool) : ∃ v, v ∈ group pool b := by
      by_cases hb : s 0 = b
      · exact ⟨tail s, (group_mem _ _ _).mpr ⟨s,hs,hb,rfl⟩⟩
      · have he : u 0 = b := by
          cases h1 : s 0 <;> cases h2 : u 0 <;> cases b <;> simp_all
        exact ⟨tail u, (group_mem _ _ _).mpr ⟨u,hu,he,rfl⟩⟩
    have hf := ih _ (both false) (group_branches h false)
    have ht := ih _ (both true) (group_branches h true)
    have total := group_size pool
    rw [Nat.pow_succ]
    omega

#print axioms recoverable_iff
#print axioms separated
#print axioms inverse_step
#print axioms closed_projection
#print axioms present_ambiguous
#print axioms one_lag_suffices
#print axioms finite_eventual
#print axioms persistent_iff
#print axioms shift
#print axioms either_origin
#print axioms origin_unidentifiable
#print axioms intervention_recovers
#print axioms prefix_twins
#print axioms known_rule
#print axioms no_universal_predictor
#print axioms group_mem
#print axioms group_size
#print axioms group_branches
#print axioms branching_cost

end Observer
