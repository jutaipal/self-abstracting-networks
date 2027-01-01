import adversarial_self_abstractor.proofs.CompositionDuality

/- Exact price of recovering the original expression from a composed value.
   The shared catalogue and its ordering are given to both sides. -/
namespace SAN.CompositionDuality
set_option autoImplicit false

private theorem count_codes (xs ys : List Nat)
    (uniq : xs.Nodup) (sub : ∀ i ∈ xs, i ∈ ys) :
    xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    have hx := sub x (List.mem_cons_self ..)
    obtain ⟨absent, rest⟩ := List.nodup_cons.mp uniq
    have small : xs.length ≤ (ys.erase x).length := by
      apply ih _ rest
      intro i hi
      have ne : i ≠ x := fun e => absent (e ▸ hi)
      exact (List.mem_erase_of_ne ne).mpr (sub i (List.mem_cons_of_mem x hi))
    rw [List.length_erase_of_mem hx] at small
    cases ys with
    | nil => contradiction
    | cons a ys => exact Nat.succ_le_succ small

variable {P X : Type}

/-- Only the tag is billed here. No tag overloading via position or history. -/
def Traceable (C : P → X) (bits : Nat) : Prop :=
  ∃ (tag : P → Nat) (readTag : X → Nat → Option P),
    ∀ p, tag p < 2^bits ∧ readTag (C p) (tag p) = some p

theorem trace_lower {C : P → X} {bits : Nat} (ok : Traceable C bits)
    (x : X) (ps : List P) (uniq : ps.Nodup) (same : ∀ p ∈ ps, C p = x) :
    ps.length ≤ 2^bits := by
  obtain ⟨tag, readTag, h⟩ := ok
  have distinct : (ps.map tag).Nodup := by
    apply List.pairwise_map.mpr
    apply List.Pairwise.imp_of_mem _ uniq
    intro p q hp hq ne eq
    have k := (h p).2
    rw [same p hp, ← same q hq, eq, (h q).2] at k
    exact ne (Option.some.inj k.symm)
  have sub : ∀ i ∈ ps.map tag, i ∈ List.range (2^bits) := by
    intro i hi
    obtain ⟨p, _, rfl⟩ := List.mem_map.mp hi
    exact List.mem_range.mpr (h p).1
  simpa using count_codes _ _ distinct sub

variable [DecidableEq P]

def rankIn (p : P) : List P → Nat
  | [] => 0
  | a :: rest => if p = a then 0 else 1 + rankIn p rest

theorem rank_correct (p : P) (ps : List P) (hp : p ∈ ps) :
    rankIn p ps < ps.length ∧ ps[rankIn p ps]? = some p := by
  induction ps with
  | nil => contradiction
  | cons a rest ih =>
    by_cases h : p = a
    · simp [h, rankIn]
    · obtain ⟨lt, get⟩ := ih ((List.mem_cons.mp hp).resolve_left h)
      simp only [rankIn, if_neg h, Nat.add_comm 1, List.length_cons]
      exact ⟨Nat.succ_lt_succ lt, by simpa using get⟩

/-- A fixed-width side channel suffices iff every fibre fits. The upper
    bound uses the position in the fibre, reusing tags across objects. -/
theorem trace_iff (C : P → X) (catalogue : X → List P) (bits : Nat)
    (exactly : ∀ x p, p ∈ catalogue x ↔ C p = x)
    (uniq : ∀ x, (catalogue x).Nodup) :
    Traceable C bits ↔ ∀ x, (catalogue x).length ≤ 2^bits := by
  constructor
  · intro ok x
    exact trace_lower ok x _ (uniq x) (fun p hp => (exactly x p).mp hp)
  · intro cap
    refine ⟨fun p => rankIn p (catalogue (C p)), fun x i => (catalogue x)[i]?, ?_⟩
    intro p
    have h := rank_correct p _ ((exactly (C p) p).mpr rfl)
    exact ⟨Nat.lt_of_lt_of_le h.1 (cap _), h.2⟩

theorem six_needs_three (b : Nat) : 6 ≤ 2^b ↔ 3 ≤ b := by
  constructor
  · intro h
    by_cases k : 3 ≤ b
    · exact k
    · have n := Nat.pow_le_pow_right (n := 2) (by decide) (show b ≤ 2 by omega)
      omega
  · intro k
    exact Nat.le_trans (show 6 ≤ 2^3 by decide) (Nat.pow_le_pow_right (by decide) k)

end SAN.CompositionDuality
