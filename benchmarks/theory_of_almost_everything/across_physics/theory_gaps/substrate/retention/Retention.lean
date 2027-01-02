import Information
namespace Retention

/- A key is a causal input. Intersect tolerances for all successors of
   that key before assigning a message. The coordinates use integers. -/
theorem extremes (ys : List Int) (a b e p : Int)
    (ha : a ∈ ys) (hb : b ∈ ys) (bounds : ∀ y ∈ ys, a ≤ y ∧ y ≤ b) :
    (∀ y ∈ ys, y-e ≤ p ∧ p ≤ y+e) ↔ b-e ≤ p ∧ p ≤ a+e := by
  constructor
  · intro h
    exact ⟨(h b hb).1,(h a ha).2⟩
  · intro h y hy
    have := bounds y hy
    omega

variable {K D C : Type}
def Fits (xs : List K) (lo hi : K → D → Int) (code : K → C) (dec : C → D → Int) :=
  ∀ x ∈ xs, ∀ d, lo x d ≤ dec (code x) d ∧ dec (code x) d ≤ hi x d

def Compatible (xs : List K) (lo hi : K → D → Int) (code : K → C) :=
  ∀ x ∈ xs, ∀ y ∈ xs, code x = code y → ∀ d, lo x d ≤ hi y d

-- In particular the diagonal catches intrinsic ambiguity at a single key.
theorem boxCriterion [DecidableEq C] (xs : List K) (lo hi : K → D → Int)
    (code : K → C) :
    (∃ dec, Fits xs lo hi code dec) ↔ Compatible xs lo hi code := by
  constructor
  · rintro ⟨dec,h⟩ x hx y hy eq d
    have left := (h x hx d).1
    rw [eq] at left
    exact Int.le_trans left (h y hy d).2
  · intro h
    let vals (c : C) (d : D) :=
      (xs.filter (fun x => decide (code x = c))).map (fun x => lo x d)
    refine ⟨fun c d => ((vals c d).max?).getD 0, ?_⟩
    intro x hx d
    have member : lo x d ∈ vals (code x) d :=
      List.mem_map.mpr ⟨x,List.mem_filter.mpr ⟨hx,by simp⟩,rfl⟩
    change lo x d ≤ ((vals (code x) d).max?).getD 0 ∧
      ((vals (code x) d).max?).getD 0 ≤ hi x d
    cases hm : (vals (code x) d).max? with
    | none =>
      rw [List.max?_eq_none_iff.mp hm] at member
      simp at member
    | some m =>
      letI : Std.Antisymm (fun a b : Int => a ≤ b) := ⟨fun _ _ => Int.le_antisymm⟩
      have top := (List.max?_eq_some_iff Int.le_refl
        (fun a b => by rw [Int.max_def]; split <;> simp) (fun _ _ _ => Int.max_le)).mp hm
      obtain ⟨y,hy,eq⟩ := List.mem_map.mp top.1
      obtain ⟨mem,he⟩ := List.mem_filter.mp hy
      exact ⟨top.2 _ member,eq ▸ h y mem x hx (of_decide_eq_true he) d⟩

-- Independent decoders on a single chain, e.g. a fine code and repeated
-- deterministic merges. No second channel of raw observations.
theorem ladder {L : Type} (xs : List K) (lo hi : L → K → D → Int)
    (fine : K → Nat) (merge : L → Nat → Nat) :
    (∃ read : L → Nat → D → Int,
       ∀ l, Fits xs (lo l) (hi l) (merge l ∘ fine) (read l)) ↔
    ∀ l, Compatible xs (lo l) (hi l) (merge l ∘ fine) := by
  constructor
  · rintro ⟨read,h⟩ l
    exact (boxCriterion _ _ _ _).mp ⟨read l,h l⟩
  · intro h
    exact Classical.skolem.mp (fun l => (boxCriterion _ _ _ _).mpr (h l))

theorem packing {n bits : Nat} (xs : List K) (lo hi : K → D → Int)
    (w : Fin n → K) (mem : ∀ i, w i ∈ xs)
    (sep : ∀ i j, i ≠ j → ∃ d, hi (w i) d < lo (w j) d ∨ hi (w j) d < lo (w i) d)
    (code : K → Fin (2^bits)) (dec : Fin (2^bits) → D → Int)
    (ok : Fits xs lo hi code dec) : n ≤ 2^bits := by
  apply CarrierInfo.inject_bound (code ∘ w)
  intro i j eq
  change code (w i) = code (w j) at eq
  apply Classical.byContradiction
  intro ne
  obtain ⟨d,split⟩ := sep i j ne
  have a := ok (w i) (mem i) d
  have b := ok (w j) (mem j) d
  rw [eq] at a
  omega

-- Exact scalar optimum via earliest right endpoint, also inside any
-- fixed parent cell or on the intersections of already frozen child cells.
abbrev Interval := Int × Int
def Covers (xs : List Interval) (ps : List Int) :=
  ∀ a ∈ xs, ∃ p ∈ ps, a.1 ≤ p ∧ p ≤ a.2

inductive Greedy : List Interval → List Int → Prop where
  | nil : Greedy [] []
  | take {xs ps} (a : Interval) (mem : a ∈ xs)
      (minim : ∀ b ∈ xs, a.2 ≤ b.2)
      (ok : ∀ b ∈ xs, b.1 ≤ b.2)
      (tail : Greedy (xs.filter (fun b => decide (a.2 < b.1))) ps) :
      Greedy xs (a.2 :: ps)

theorem scalarMinimum {xs ps} (trace : Greedy xs ps) :
    Covers xs ps ∧ ∀ qs, Covers xs qs → ps.length ≤ qs.length := by
  induction trace with
  | nil => exact ⟨by simp [Covers],fun _ _ => Nat.zero_le _⟩
  | @take xs ps a mem minim ok tail ih =>
    constructor
    · intro b hb
      by_cases h : a.2 < b.1
      · obtain ⟨p,hp,t⟩ := ih.1 b (List.mem_filter.mpr ⟨hb,decide_eq_true h⟩)
        exact ⟨p,List.mem_cons.mpr (.inr hp),t⟩
      · exact ⟨a.2,by simp,by omega,minim b hb⟩
    · intro qs cover
      obtain ⟨p,hp,_,ple⟩ := cover a mem
      obtain ⟨s,t,rfl⟩ := List.mem_iff_append.mp hp
      have bound := ih.2 (s++t) (by
        intro b hb
        obtain ⟨hin,hgt⟩ := List.mem_filter.mp hb
        have gt : a.2 < b.1 := of_decide_eq_true hgt
        obtain ⟨q,hq,h1,h2⟩ := cover b hin
        refine ⟨q,?_,h1,h2⟩
        simp only [List.mem_append,List.mem_cons] at hq ⊢
        rcases hq with h | h | h
        · exact .inl h
        · omega
        · exact .inr h)
      simp only [List.length_append,List.length_cons] at bound ⊢
      omega

-- Two possible laws agree on the entire training support {false}.
theorem unknownFuture (e : Int) (guess : Bool → Int) :
    ∃ f g : Bool → Int, f false = g false ∧
      ¬ ((f true-e ≤ guess true ∧ guess true ≤ f true+e) ∧
         (g true-e ≤ guess true ∧ guess true ≤ g true+e)) := by
  exact ⟨fun _ => 0,fun x => if x then 2*e+1 else 0,rfl,by simp; omega⟩

-- A training error reserve transfers only if independently justified
-- neighbours with the same message cover each future coordinate.
theorem transfer (train future : K → D → Int) (xs zs : List K)
    (r e : Int) (code : K → C) (read : C → D → Int)
    (ok : ∀ x ∈ xs, ∀ d, train x d - (e-r) ≤ read (code x) d ∧
                          read (code x) d ≤ train x d + (e-r))
    (near : ∀ z ∈ zs, ∀ d, ∃ x ∈ xs, code x = code z ∧
                            train x d - r ≤ future z d ∧ future z d ≤ train x d + r) :
    ∀ z ∈ zs, ∀ d, future z d - e ≤ read (code z) d ∧ read (code z) d ≤ future z d + e := by
  intro z hz d
  obtain ⟨x,hx,hc,h1,h2⟩ := near z hz d
  have bound := ok x hx d
  rw [hc] at bound
  omega

#print axioms transfer
#print axioms extremes
#print axioms boxCriterion
#print axioms ladder
#print axioms packing
#print axioms scalarMinimum
#print axioms unknownFuture
end Retention
