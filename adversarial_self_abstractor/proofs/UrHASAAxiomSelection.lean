import Std

/-!
# Selecting a language and axiom set from a finite audit

The decoder and question weights are fixed outside the candidates.
A candidate can change the proof language and share lemmas across questions.
The objective is certified mass, then shortest total code. Time is charged
separately, including a declared cost per bit and common search work.
No candidate gets to certify the truth of its own axioms.
-/
namespace UrHASAAxiomSelection

/-! ## Part I. Joint description lengths -/

variable {α β : Type}

def sumBy (f : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => f x + sumBy f xs

theorem sum_bound (f g : α → Nat) (xs : List α) (h : ∀ x ∈ xs, f x ≤ g x) :
    sumBy f xs ≤ sumBy g xs := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rw [sumBy, sumBy]
    exact Nat.add_le_add (h x (by simp)) (ih fun y hy => h y (by simp [hy]))

theorem sum_scale (f : α → Nat) (xs : List α) (k : Nat) :
    sumBy (fun x => f x * k) xs = sumBy f xs * k := by
  induction xs with
  | nil => simp [sumBy]
  | cons x xs ih => rw [sumBy, sumBy, ih, Nat.add_mul]

/-- With finite lists of distinct codewords, a Kraft bound for the
language headers and a conditional Kraft bound for each payload imply
one Kraft bound for all pairs. N and M are resolutions in bits. -/
theorem joint_kraft (langs : List α) (payload : α → List β)
    (header : α → Nat) (body : α → β → Nat) (N M : Nat)
    (fitsH : ∀ l ∈ langs, header l ≤ N)
    (fitsB : ∀ l ∈ langs, ∀ a ∈ payload l, body l a ≤ M)
    (headers : sumBy (fun l => 2^(N-header l)) langs ≤ 2^N)
    (bodies : ∀ l ∈ langs, sumBy (fun a => 2^(M-body l a)) (payload l) ≤ 2^M) :
    sumBy (fun l => sumBy (fun a => 2^((N+M)-(header l + body l a))) (payload l))
      langs ≤ 2^(N+M) := by
  have point (l : α) (hl : l ∈ langs) :
      sumBy (fun a => 2^((N+M)-(header l + body l a))) (payload l) ≤
        2^(N-header l) * 2^M := by
    let w := fun a => 2^(M-body l a)
    apply Nat.le_trans (m := sumBy (fun a => w a * 2^(N-header l)) (payload l))
    · apply sum_bound
      intro a ha
      have := fitsH l hl
      have := fitsB l hl a
      change 2^((N+M)-(header l + body l a)) ≤ 2^(M-body l a) * 2^(N-header l)
      rw [← Nat.pow_add]
      exact Nat.pow_le_pow_right (by decide) (by omega)
    · rw [sum_scale w, Nat.mul_comm (2^(N-header l))]
      exact Nat.mul_le_mul_right _ (bodies l hl)
  apply Nat.le_trans (sum_bound _ _ langs point)
  rw [sum_scale (fun l => 2^(N-header l)), Nat.pow_add]
  exact Nat.mul_le_mul_right _ headers

/-- Replacing a description language is worthwhile at equal coverage
and feasible cost exactly when the conditional savings beat the header. -/
theorem amortize (oldH oldP newH newP : Nat) :
    newH + newP < oldH + oldP ↔
    (newH : Int) - oldH < (oldP : Int) - newP := by omega

/-! ## Part II. A constructive budget optimizer -/

structure Bill where
  language : Nat
  axioms : Nat
  auxiliary : Nat
  work : Nat
  covered : Nat
  checked : Bool
  deriving Repr, DecidableEq

def Bill.bits (r : Bill) := r.language + r.axioms + r.auxiliary

structure Budget where
  limit : Nat
  common : Nat
  perBit : Nat
  deriving Repr

def charge (b : Budget) (r : Bill) := b.common + r.work + b.perBit * r.bits
def fits (b : Budget) (r : Bill) := r.checked && decide (charge b r ≤ b.limit)

def Prefer (x y : Bill) : Prop :=
  y.covered ≤ x.covered ∧ (x.covered = y.covered → x.bits ≤ y.bits)

instance (x y : Bill) : Decidable (Prefer x y) := by unfold Prefer; infer_instance

theorem Prefer.refl (r : Bill) : Prefer r r := ⟨Nat.le_refl _, fun _ => Nat.le_refl _⟩

theorem Prefer.trans {a b c : Bill} (h : Prefer a b) (k : Prefer b c) : Prefer a c := by
  unfold Prefer at *
  omega

theorem Prefer.reverse {a b : Bill} (h : ¬ Prefer a b) : Prefer b a := by
  unfold Prefer at *
  omega

/-- Generate every subset in the candidate pool's canonical order. -/
def subsets : List α → List (List α)
  | [] => [[]]
  | a :: xs => let r := subsets xs; r ++ r.map (a :: ·)

theorem subsets_spec (xs ys : List α) : ys ∈ subsets xs ↔ ys.Sublist xs := by
  constructor
  · induction xs generalizing ys with
    | nil =>
      intro h
      simp [subsets] at h
      subst ys
      exact .slnil
    | cons x xs ih =>
      intro h
      rw [subsets, List.mem_append] at h
      rcases h with h | h
      · exact .cons x (ih _ h)
      · obtain ⟨zs, hz, rfl⟩ := List.mem_map.mp h
        exact .cons₂ x (ih _ hz)
  · intro h
    induction h with
    | slnil => simp [subsets]
    | cons x h ih => rw [subsets, List.mem_append]; exact .inl ih
    | cons₂ x h ih =>
      rw [subsets, List.mem_append]
      exact .inr (List.mem_map.mpr ⟨_, ih, rfl⟩)

def proposals (langs : List α) (pool : List β) : List (α × List β) :=
  langs.flatMap fun l => (subsets pool).map fun a => (l,a)

theorem proposals_spec (langs : List α) (pool : List β) (l : α) (a : List β) :
    (l,a) ∈ proposals langs pool ↔ l ∈ langs ∧ a.Sublist pool := by
  simp [proposals, List.mem_flatMap, subsets_spec]

/-- Select from a list that has already passed the budget and validity gates.
The first entry wins an exact tie. -/
def select (bill : α → Bill) : List α → Option α
  | [] => none
  | x :: xs =>
    match select bill xs with
    | none => some x
    | some y => if Prefer (bill x) (bill y) then some x else some y

def Optimal (bill : α → Bill) (xs : List α) (x : α) :=
  x ∈ xs ∧ ∀ y ∈ xs, Prefer (bill x) (bill y)

theorem select_spec (bill : α → Bill) (xs : List α) :
    match select bill xs with
    | none => xs = []
    | some x => Optimal bill xs x := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [select]
    cases h : select bill xs with
    | none =>
      rw [h] at ih
      change xs = [] at ih
      subst xs
      simp [Optimal, Prefer.refl]
    | some y =>
      rw [h] at ih
      change Optimal bill xs y at ih
      by_cases hxy : Prefer (bill x) (bill y)
      · simp only [if_pos hxy]
        refine ⟨by simp, ?_⟩
        intro z hz
        rcases List.mem_cons.mp hz with rfl | hz
        · exact Prefer.refl _
        · exact hxy.trans (ih.2 z hz)
      · simp only [if_neg hxy]
        refine ⟨List.mem_cons_of_mem _ ih.1, ?_⟩
        intro z hz
        rcases List.mem_cons.mp hz with rfl | hz
        · exact Prefer.reverse hxy
        · exact ih.2 z hz

def choose (langs : List α) (pool : List β) (bill : α × List β → Bill) (b : Budget) :=
  select bill ((proposals langs pool).filter (fun t => fits b (bill t)))

/-- Sound and complete optimization relative to the declared finite search
space. The mass denominator must be fixed across candidates. -/
theorem choose_spec (langs : List α) (pool : List β) (bill : α × List β → Bill)
    (b : Budget) :
    let eligible := fun t : α × List β =>
      t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true
    match choose langs pool bill b with
    | none => ∀ t, ¬ eligible t
    | some t => eligible t ∧ ∀ u, eligible u → Prefer (bill t) (bill u) := by
  let xs := (proposals langs pool).filter (fun t => fits b (bill t))
  have mem (t : α × List β) :
      t ∈ xs ↔ t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true := by
    rcases t with ⟨l,a⟩
    simp only [xs, List.mem_filter, proposals_spec, and_assoc]
  have h := select_spec bill xs
  change (match select bill xs with
    | none => ∀ t, ¬ (t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true)
    | some t => (t.1 ∈ langs ∧ t.2.Sublist pool ∧ fits b (bill t) = true) ∧
        ∀ u, (u.1 ∈ langs ∧ u.2.Sublist pool ∧ fits b (bill u) = true) →
          Prefer (bill t) (bill u))
  cases e : select bill xs with
  | none =>
    rw [e] at h
    change xs = [] at h
    intro t ok
    have ht := (mem t).2 ok
    simp [h] at ht
  | some t =>
    rw [e] at h
    change Optimal bill xs t at h
    exact ⟨(mem t).1 h.1, fun u hu => h.2 u ((mem u).2 hu)⟩


/-! ## Part III. What can the data identify?

Fix the feasible plans, learned on the observed data. On an unaudited
part of mass U, their additional coverage may lie anywhere in [0,U].
All calculations are in the same integer mass units. An arbitrary
correlation constraint could shrink this uncertainty set.
-/

def RegretAtMost (v : α → Nat) (xs : List α) (x : α) (U R : Nat) : Prop :=
  ∀ bonus : α → Nat, (∀ a ∈ xs, bonus a ≤ U) →
    ∀ y ∈ xs, v y + bonus y ≤ v x + bonus x + R

/-- Sharp certificate for every possible completion. The reverse direction
is witnessed by a completion giving all unseen wins to one rival. -/
theorem regret_iff (v : α → Nat) (xs : List α) (x : α) (U R : Nat) :
    RegretAtMost v xs x U R ↔
      ∀ y ∈ xs, y ≠ x → v y + U ≤ v x + R := by
  constructor
  · intro robust y hy hne
    classical
    let extra := fun a => if a = y then U else 0
    have bound (a : α) (_ : a ∈ xs) : extra a ≤ U := by
      unfold extra
      split <;> omega
    have h := robust extra bound y hy
    simpa [extra, Ne.symm hne] using h
  · intro margin extra bound y hy
    by_cases eq : y = x
    · subst y; omega
    have := margin y hy eq
    have := bound y hy
    omega

/-- Setting R = 0 tests identification of a weak maximizer, not uniqueness. -/
theorem identified_iff (v : α → Nat) (xs : List α) (x : α) (U : Nat) :
    RegretAtMost v xs x U 0 ↔
      ∀ y ∈ xs, y ≠ x → v y + U ≤ v x := by
  simpa using regret_iff v xs x U 0

theorem observed_regret (bill : α → Bill) (xs : List α) (x : α)
    (opt : Optimal bill xs x) (U : Nat) :
    RegretAtMost (fun t => (bill t).covered) xs x U U := by
  rw [regret_iff]
  exact fun y hy _ => Nat.add_le_add_right (opt.2 y hy).1 U

/-- If any deterministic choice can guarantee a regret R, the observed
maximizer guarantees it too. No random sampling assumption is made. -/
theorem minimax (bill : α → Bill) (xs : List α) (x : α)
    (opt : Optimal bill xs x) (U R : Nat) (z : α) (hz : z ∈ xs)
    (possible : RegretAtMost (fun t => (bill t).covered) xs z U R) :
    RegretAtMost (fun t => (bill t).covered) xs x U R := by
  by_cases e : x = z
  · exact e.symm ▸ possible
  rw [regret_iff] at possible ⊢
  intro y hy _
  have hzBest := (opt.2 z hz).1
  have hyBest := (opt.2 y hy).1
  have h := possible x opt.1 e
  omega

/-- Equal observed scores, two feasible choices, one unseen unit.
Whichever method is selected, a consistent completion favors its rival. -/
theorem indistinguishable (pick : Bool) :
    ¬ RegretAtMost (fun _ => 7) [true,false] pick 1 0 := by
  rw [regret_iff]
  cases pick <;> decide

/-- No hard-coded best language is implied by the data. For example,
adding a named assumption at an explicit price may displace work. -/
theorem bit_price_threshold (b : Budget) (r : Bill) (h : r.checked = true) :
    fits b r = true ↔
      b.common + r.work + b.perBit * (r.language + r.axioms + r.auxiliary) ≤ b.limit := by
  simp [fits, h, charge, Bill.bits]


/-! ## Part IV. A four-predicate finite model

An axiom is here a directed implication between two predicates on a
four-row domain. Compute every admissible proper implication from the
tables. The environment fixes the decoder and truth of the questions.
The selected language uses a literal list or an explicitly specified
transposition. A transposition is allowed only when it preserves the
whole implication table. All expanded axioms are independently checked.
-/

namespace Tables
abbrev Edge := Nat × Nat
abbrev Language := Option Edge
abbrev Model := Language × List Edge
abbrev Data := List Nat

def ids := List.range 4
def pairs : List Edge := ids.flatMap (fun i => ids.map (fun j => (i,j)))
def row (data : Data) (i r : Nat) := (data.getD i 0).testBit r

def holds (data : Data) (e : Edge) :=
  ids.all (fun r => !(row data e.1 r) || row data e.2 r)

theorem holds_spec (data : Data) (i j : Nat) :
    holds data (i,j) = true ↔ ∀ r ∈ ids, row data i r = true → row data j r = true := by
  rw [holds, List.all_eq_true]
  constructor
  · intro h r hr hit
    have ok := h r hr
    simpa [hit] using ok
  · intro h r hr
    cases hit : row data i r with
    | false => simp [hit]
    | true => simp [h r hr hit]

theorem transitive {data : Data} {i j k : Nat}
    (a : holds data (i,j) = true) (b : holds data (j,k) = true) :
    holds data (i,k) = true :=
  (holds_spec _ _ _).2 (fun r hr hi =>
    (holds_spec _ _ _).1 b r hr ((holds_spec _ _ _).1 a r hr hi))

def pool (data : Data) : List Edge :=
  pairs.filter (fun e => e.1 != e.2 && holds data e)

def languages : List Language :=
  none :: (pairs.filter (fun e => e.1 < e.2)).map some

def swap (t : Edge) (i : Nat) :=
  if i = t.1 then t.2 else if i = t.2 then t.1 else i

def mirror (t e : Edge) : Edge := (swap t e.1, swap t e.2)

def preserves (data : Data) : Language → Bool
  | none => true
  | some t => pairs.all (fun e => holds data (mirror t e) == holds data e)

def expand (u : Model) : List Edge :=
  match u.1 with
  | none => u.2
  | some t => (u.2 ++ u.2.map (mirror t)).eraseDups

def step (es : List Edge) : List Edge :=
  pairs.filter fun e => es.contains e ||
    ids.any (fun j => es.contains (e.1,j) && es.contains (j,e.2))

def derived (u : Model) := step (step (expand u))
def solved (data : Data) (u : Model) :=
  (pool data).filter (fun e => (derived u).contains e)

def ValidEdges (data : Data) (es : List Edge) := ∀ e ∈ es, holds data e = true

theorem step_sound (data : Data) (es : List Edge) (h : ValidEdges data es) :
    ValidEdges data (step es) := by
  intro e he
  have proof := (List.mem_filter.mp he).2
  simp only [Bool.or_eq_true, List.contains_iff_mem, List.any_eq_true, Bool.and_eq_true] at proof
  rcases proof with hit | ⟨j, _, a, b⟩
  · exact h e hit
  · exact transitive (h (e.1,j) a) (h (j,e.2) b)

/-- Relative to the shared decoder, 0 means literal, 1 followed by two
two-bit predicate addresses specifies the transposition. A continuation bit per axiom, a final stop bit
and four bits per edge then specify all seed axioms. No transmitted proof
hints are needed because the receiver reconstructs both rounds. -/
def price (data : Data) (u : Model) : Bill :=
  { language := if u.1.isSome then 5 else 1
    axioms := 1 + 5 * u.2.length
    auxiliary := 0
    work := 4 * (expand u).length
    covered := (solved data u).length
    checked := preserves data u.1 && (expand u).all (holds data) }

theorem derived_sound (data : Data) (u : Model) (h : (price data u).checked = true) :
    ValidEdges data (derived u) := by
  have ok : (expand u).all (holds data) = true := (Bool.and_eq_true_iff.mp h).2
  exact step_sound _ _ (step_sound _ _ (List.all_eq_true.mp ok))

/-- A simple abstract tariff. Reserve 64 table-cell checks to extract the
pool, one finite proposal audit per language and subset, and 128 join
slots to reconstruct the two closure passes. Replay the expanded edges
on four rows and charge one additional unit per bit read. -/
def fixedWork (data : Data) := 64 + (proposals languages (pool data)).length + 128

def budget (data : Data) (limit : Nat) : Budget := ⟨limit, fixedWork data, 1⟩
def learn (data : Data) (limit : Nat) :=
  choose languages (pool data) (price data) (budget data limit)

/-- The actual data-driven output is semantically sound, feasible, and
optimal against every language and every subset of the observed pool. -/
theorem learn_spec (data : Data) (limit : Nat) (u : Model) (got : learn data limit = some u) :
    ValidEdges data (derived u) ∧ charge (budget data limit) (price data u) ≤ limit ∧
    ∀ v : Model, v.1 ∈ languages → v.2.Sublist (pool data) →
      fits (budget data limit) (price data v) = true →
        Prefer (price data u) (price data v) := by
  have h := choose_spec languages (pool data) (price data) (budget data limit)
  unfold learn at got
  dsimp only at h
  rw [got] at h
  have ok := h.1.2.2
  rw [fits, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact ⟨derived_sound data u ok.1, ok.2, fun v hl ha hv => h.2 v ⟨hl, ha, hv⟩⟩

/-- urHASA f8, f12, f10, f14 in the repository's bit order. -/
def diamond : Data := [8,12,10,14]
def chain : Data := [8,12,14,15]
example : pool diamond = [(0,1),(0,2),(0,3),(1,3),(2,3)] := by decide
example : pool chain = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)] := by decide
example : preserves diamond (some (1,2)) = true := by decide
example : preserves chain (some (1,2)) = false := by decide
example : (price diamond (none, [(1,2)])).checked = false := by decide
example : (price diamond (some (1,2), [(0,1),(1,3)])).bits = 16 := by decide

end Tables


namespace Tables

/-! Concrete code in the fixed metalanguage. All generated addresses
are in the range 0..3. The decoder returns unused bits so that the
same proof establishes streaming and self-delimitation. -/
abbrev Bits := List Bool

def put (e : Edge) : Bits :=
  [e.1.testBit 1, e.1.testBit 0, e.2.testBit 1, e.2.testBit 0]

def get (a b c d : Bool) : Edge := (2*a.toNat + b.toNat, 2*c.toNat + d.toNat)

def putRules : List Edge → Bits
  | [] => [false]
  | e :: es => true :: (put e ++ putRules es)

def encode (u : Model) : Bits :=
  match u.1 with
  | none => false :: putRules u.2
  | some t => true :: (put t ++ putRules u.2)

def getRules : Bits → Option (List Edge × Bits)
  | false :: rest => some ([], rest)
  | true :: a :: b :: c :: d :: rest =>
    (getRules rest).map (fun r => (get a b c d :: r.1, r.2))
  | _ => none

def decode : Bits → Option (Model × Bits)
  | false :: rest => (getRules rest).map fun r => ((none,r.1), r.2)
  | true :: a :: b :: c :: d :: rest =>
    (getRules rest).map fun r => ((some (get a b c d),r.1), r.2)
  | _ => none

theorem put_size (xs : List Edge) : (putRules xs).length = 1 + 5*xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [putRules, List.length_cons, List.length_append, ih]
    have : (put x).length = 4 := rfl
    omega

theorem exact_bits (data : Data) (u : Model) :
    (encode u).length = (price data u).bits := by
  rcases u with ⟨_|t,es⟩ <;>
    simp [encode, price, Bill.bits, put, put_size] <;> omega

theorem address_ok (e : Edge) (he : e ∈ pairs) :
    get (e.1.testBit 1) (e.1.testBit 0) (e.2.testBit 1) (e.2.testBit 0) = e := by
  have all : pairs.all (fun t => get (t.1.testBit 1) (t.1.testBit 0)
    (t.2.testBit 1) (t.2.testBit 0) == t) = true := by decide
  exact eq_of_beq ((List.all_eq_true.mp all) e he)

theorem rule_roundtrip (xs : List Edge) (tail : Bits) (ok : ∀ e ∈ xs, e ∈ pairs) :
    getRules (putRules xs ++ tail) = some (xs,tail) := by
  induction xs with
  | nil => rfl
  | cons e es ih =>
    have rest := ih (fun a ha => ok a (by simp [ha]))
    simp [putRules, put, getRules, rest]
    simpa using address_ok e (ok e (by simp))

theorem roundtrip (data : Data) (u : Model) (tail : Bits)
    (generated : u ∈ proposals languages (pool data)) :
    decode (encode u ++ tail) = some (u,tail) := by
  rcases u with ⟨lang,es⟩
  obtain ⟨lh, sub⟩ := (proposals_spec _ _ _ _).1 generated
  have rest := rule_roundtrip es tail (fun e he =>
    (List.mem_filter.mp (sub.subset he)).1)
  cases lang with
  | none => simp [encode, decode, rest]
  | some e =>
    have mem : e ∈ pairs := by
      simp [languages] at lh
      exact lh.1
    simp [encode, put, decode, rest]
    simpa using address_ok e mem

/-- A direct table evaluator is a strong competing option. Given the
four tables it checks all 16 possible pairs in 64 row checks. A single
outer selection bit chooses this protocol or the entire learner. -/
def direct (data : Data) : Bill :=
  ⟨1, 0, 0, 64, (pool data).length, true⟩

theorem direct_sound (data : Data) : ValidEdges data (pool data) := by
  intro e h
  exact (Bool.and_eq_true_iff.mp (List.mem_filter.mp h).2).2

theorem direct_dominates (data : Data) (u : Model) :
    Prefer (direct data) (price data u) ∧
    65 < charge (budget data 0) (price data u) := by
  have bound : (solved data u).length ≤ (pool data).length :=
    List.length_filter_le _ _
  constructor
  · refine ⟨bound, ?_⟩
    intro _
    simp [Bill.bits, direct, price]
    <;> split <;> omega
  · simp [charge, budget, fixedWork]
    omega

end Tables

end UrHASAAxiomSelection
