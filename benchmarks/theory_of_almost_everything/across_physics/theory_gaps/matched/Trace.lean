import Information

namespace Shared

/- Each command already includes *all* target-visible inputs, such as its
    release tick, address, payload and any accessible shared state. -/
variable {S C Y : Type}
def records (step : S → C → S × Y) (s : S) : List C → List Y
  | [] => []
  | c :: cs => (step s c).2 :: records step (step s c).1 cs

theorem same_target (step : S → C → S × Y) {s t : S} {xs ys : List C}
    (state : s = t) (tape : xs = ys) :
    records step s xs = records step t ys := by
  rw [state,tape]

/-- Local transition rules may even be implemented in different state
    spaces. An output-preserving simulation suffices. -/
theorem related {T : Type} (step : S → C → S × Y) (other : T → C → T × Y)
    (R : S → T → Prop)
    (link : ∀ s t c, R s t → (step s c).2 = (other t c).2 ∧
      R (step s c).1 (other t c).1)
    (xs : List C) (s : S) (t : T) (h : R s t) :
    records step s xs = records other t xs := by
  induction xs generalizing s t with
  | nil => rfl
  | cons c xs ih =>
    obtain ⟨a,b⟩ := link s t c h
    simp only [records,a,ih _ _ b]

theorem blind {α β : Type} (readout : α → β) (prepared fresh : α)
    (h : readout prepared = readout fresh) :
    ¬ ∃ classify : β → Bool, classify (readout prepared) = false ∧
                                classify (readout fresh) = true := by
  rintro ⟨f,hp,hf⟩
  rw [h,hf] at hp
  contradiction

/-- The same output tape alone requires no map-dependent message. -/
theorem fixed_tape {Map : Type} (target : List C) :
    ∃ encode : Map → Unit, ∃ decode : Unit → List C,
      ∀ m, decode (encode m) = target :=
  ⟨fun _ => (),fun _ => target, fun _ => rfl⟩

/-- After learning, the receiver must answer *any* later query.
    Distinct maps are separated by a query, even though a particular
    chosen sequence of physical targets is fixed across preparations. -/
theorem post_load {Q : Type} {n s t : Nat}
    (want : Fin n → Q → Int) (e : Int)
    (apart : ∀ i j, i ≠ j → ∃ q, want i q + 2*e < want j q ∨ want j q + 2*e < want i q)
    (cache : Fin n → Fin (2^s)) (wire : Fin n → Fin (2^t))
    (read : Fin (2^s) → Fin (2^t) → Q → Int)
    (ok : ∀ i q, want i q - e ≤ read (cache i) (wire i) q ∧
      read (cache i) (wire i) q ≤ want i q + e) :
    n ≤ 2^(s+t) := by
  apply CarrierInfo.inject_bound (fun i => CarrierInfo.pack (cache i) (wire i))
  intro i j eq
  obtain ⟨a,b⟩ := CarrierInfo.unique_pack _ _ _ _ eq
  apply Classical.byContradiction
  intro ne
  obtain ⟨q,k⟩ := apart i j ne
  have l := ok i q
  have r := ok j q
  rw [a,b] at l
  omega

/-- Sending the map index in advance attains the fixed-message bound. -/
theorem attainable {n t : Nat} (h : n ≤ 2^t) :
    ∃ enc : Fin n → Fin (2^t), ∃ dec : Fin (2^t) → Nat,
      ∀ i, dec (enc i) = i.val :=
  ⟨fun i => ⟨i.val,Nat.lt_of_lt_of_le i.isLt h⟩,Fin.val,fun _ => rfl⟩

/-- Execution boundaries matter. Prepaying a charge moves it before
    the meter opens. This equation assumes a single use. -/
theorem move_charge (load setup execute : Nat) :
    load + (setup + execute) = (load + setup) + execute := by omega

#print axioms same_target
#print axioms related
#print axioms blind
#print axioms fixed_tape
#print axioms post_load
#print axioms attainable
#print axioms move_charge
end Shared
