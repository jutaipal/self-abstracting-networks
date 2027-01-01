import Experiments

namespace UrHASA

variable {X Y W : Type} {A L : Language X} {B : Language Y}
  {D : X → Y → Prop} {p q : Coding X Y}

/-- Retain original operations and give names to any selection of finite terms. -/
def Extension (A L : Language X) : Prop :=
  (∀ n f, A n f → L n f) ∧ (∀ n f, L n f → TermOp A n f)

theorem Extension.terms (h : Extension A L) {n : Nat} {f : Op X n} :
    TermOp L n f ↔ TermOp A n f := by
  constructor
  · intro hf
    induction hf with
    | var i => exact .var i
    | app f a g _ ih => exact substitute (h.2 _ _ a) g ih
  · intro hf
    induction hf with
    | var i => exact .var i
    | app f a g _ ih => exact .app f (h.1 _ _ a) g ih

theorem Extension.bridges (h : Extension A L) : Bridge L B p ↔ Bridge A B p := by
  rw [bridge_iff, bridge_iff]
  exact ⟨fun k n f => h.terms.symm.trans (k n f),
         fun k n f => h.terms.trans (k n f)⟩

theorem Extension.meanings (h : Extension A L) : Same L p q ↔ Same A p q :=
  ⟨fun k n f hf => k n f (h.1 n f hf),
   fun k n f hf => same_nested k (h.2 n f hf)⟩

theorem Extension.evidence (h : Extension A L) {xs : List X} :
    Separates L D xs ↔ Separates A D xs := by
  have normal (g : Coding X X) : Bridge L L g ↔ Bridge A A g := by
    rw [bridge_iff, bridge_iff]
    exact ⟨fun k n f => h.terms.symm.trans ((k n f).trans h.terms),
           fun k n f => h.terms.trans ((k n f).trans h.terms.symm)⟩
  have aut (g : Coding X X) : Auto L g ↔ Auto A g := by
    let i : Coding X X := ⟨id, id, fun _ => rfl, fun _ => rfl⟩
    rw [← same_pre L i, ← same_pre A i]
    exact h.meanings
  constructor
  · intro k g hg hd fix
    exact (aut g).mp (k g ((normal g).mpr hg) hd fix)
  · intro k g hg hd fix
    exact (aut g).mpr (k g ((normal g).mp hg) hd fix)

/-- W indexes allowed pairs of executable writers, including any implementation
restrictions. Each must have a fixed cost and fixed semantics on primitives. -/
structure Catalogue (X Y W : Type) where
  charge : W → Nat
  emit : W → (n : Nat) → Op X n → Op Y n
  read : W → (n : Nat) → Op Y n → Op X n

variable {K : Catalogue X Y W} {w : W}

def Fits (A : Language X) (B : Language Y) (K : Catalogue X Y W)
    (w : W) (p : Coding X Y) : Prop :=
  (∀ n f, A n f → K.emit w n f = push p f) ∧
  (∀ n f, B n f → K.read w n f = push p.rev f)

theorem fits_same (h : Fits A B K w p) (k : Fits A B K w q) : Same A p q :=
  fun n f a => (h.1 n f a).symm.trans (k.1 n f a)

theorem fits_transfer (hp : Bridge A B p) (h : Fits A B K w p) (k : Same A p q) :
    Fits A B K w q :=
  ⟨fun n f a => (h.1 n f a).trans (k n f a),
   fun n f a => (h.2 n f a).trans (same_reverse hp k n f a)⟩

/-- The terminal node must output one affordable writer for its entire
answer class. Empty answer classes can halt without a writer. -/
inductive Paid (A : Language X) (B : Language Y) (K : Catalogue X Y W)
    (cost : X → Nat) : State X Y → Nat → Prop
  | empty {V b} (h : ∀ p, ¬V p) : Paid A B K cost V b
  | stop {V b} (w : W) (hw : K.charge w ≤ b)
      (h : ∀ p, V p → Fits A B K w p) : Paid A B K cost V b
  | ask {V b left} (x : X) (pay : cost x + left ≤ b)
      (next : ∀ y, Paid A B K cost (observe V x y) left) : Paid A B K cost V b

variable {cost : X → Nat} {b : Nat} {V : State X Y} {xs : List X}

theorem paid_path (tree : Paid A B K cost V b) (hp : V p) :
    ∃ xs w, price cost xs + K.charge w ≤ b ∧ Fits A B K w p ∧
      ∀ q, V q → Agree p q xs → Same A p q := by
  induction tree with
  | empty h => exact False.elim (h p hp)
  | stop w pay h =>
    exact ⟨[], w, by simpa [price] using pay, h p hp,
      fun q hq _ => fits_same (h p hp) (h q hq)⟩
  | @ask V b left x pay _ ih =>
    obtain ⟨xs, w, paid, fits, cert⟩ := ih (p.to x) ⟨hp, rfl⟩
    refine ⟨x :: xs, w, ?_, fits, ?_⟩
    · have e := Nat.le_trans (Nat.add_le_add_left paid (cost x)) pay
      simpa [price, Nat.add_assoc] using e
    · intro q hq agree
      exact cert q ⟨hq, (agree x (by simp)).symm⟩
        (fun u hu => agree u (List.mem_cons_of_mem x hu))

theorem paid_batch (valid : ∀ p, V p → Bridge A B p)
    (h : Enough A V xs) (pay : price cost xs ≤ b)
    (afford : ∀ p, V p → ∃ w, Fits A B K w p ∧ price cost xs + K.charge w ≤ b) :
    Paid A B K cost V b := by
  induction xs generalizing V b with
  | nil =>
    by_cases live : ∃ p, V p
    · obtain ⟨p, hp⟩ := live
      obtain ⟨w, fit, hw⟩ := afford p hp
      apply Paid.stop w (by simpa [price] using hw)
      intro q hq
      exact fits_transfer (valid p hp) fit (h p q hp hq (by simp [Agree]))
    · exact Paid.empty (fun p hp => live ⟨p, hp⟩)
  | cons x rest ih =>
    have e : price cost (x :: rest) = cost x + price cost rest := by simp [price]
    rw [e] at pay
    apply Paid.ask (left := b - cost x) x (by omega)
    intro y
    refine ih (fun p hp => valid p hp.1) ?_ (by omega) ?_
    · intro p q hp hq agree
      apply h _ _ hp.1 hq.1
      intro u hu
      rcases List.mem_cons.mp hu with rfl | hu
      · exact hp.2.trans hq.2.symm
      · exact agree _ hu
    · intro p hp
      obtain ⟨w, fit, hw⟩ := afford p hp.1
      rw [e] at hw
      exact ⟨w, fit, by omega⟩

private theorem least_witness {T : Type} (P : T → Prop) (c : T → Nat)
    (t : T) (ht : P t) : ∃ s, P s ∧ ∀ u, P u → c s ≤ c u := by
  suffices ∀ n, ∀ v, c v = n → P v → ∃ s, P s ∧ ∀ u, P u → c s ≤ c u from
    this (c t) t rfl ht
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro v hv h
    by_cases small : ∃ u, P u ∧ c u < n
    · obtain ⟨u, hu, lt⟩ := small
      exact ih _ lt u rfl hu
    · refine ⟨v,h,?_⟩
      intro u hu
      rw [hv]
      exact Nat.le_of_not_lt (fun lt => small ⟨u,hu,lt⟩)

/-- In units in which observation and final writer charges add, the minimum
worst-case bill separates into a cheapest sufficient batch and the worst
minimum writer price. Only the batch is fixed before observing the answers. -/
theorem paid_iff (hp : Compatible A B D p) :
    Paid A B K cost (Compatible A B D) b ↔
      ∃ xs, Separates A D xs ∧
        ∀ q, Compatible A B D q →
          ∃ w, Fits A B K w q ∧ price cost xs + K.charge w ≤ b := by
  constructor
  · intro tree
    obtain ⟨xs, _, _, _, cert⟩ := paid_path tree hp
    obtain ⟨best, ok, least⟩ := least_witness (Separates A D) (price cost) xs
      (path_separates hp cert)
    refine ⟨best, ok, ?_⟩
    intro q hq
    obtain ⟨ys, w, hw, fit, cert'⟩ := paid_path tree hq
    have low := least ys (path_separates hq cert')
    exact ⟨w, fit, by omega⟩
  · rintro ⟨xs, ok, affordable⟩
    obtain ⟨w, _, pay⟩ := affordable p hp
    exact paid_batch (fun _ h => h.1) (separates_enough ok) (by omega) affordable

end UrHASA
