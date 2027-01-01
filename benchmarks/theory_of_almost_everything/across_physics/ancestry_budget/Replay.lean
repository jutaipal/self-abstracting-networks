import Std

namespace Replay
variable {S G : Type}

def run (f : S → S) (s : S) : Nat → S
  | 0 => s
  | t+1 => f (run f s t)

def back (g : S → S) : Nat → S → S
  | 0 => id
  | t+1 => fun s => back g t (g s)

theorem rewind (f g : S → S) (h : ∀ s, g (f s) = s) (s : S) (t : Nat) :
    back g t (run f s t) = s := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [run, back, h, ih]

theorem can_identify (observe : S → G) (recover : G → S)
    (h : ∀ s, recover (observe s) = s) {x y : S}
    (same : observe x = observe y) : x = y := by
  exact (h x).symm.trans ((congrArg recover same).trans (h y))

def swap (s : Bool × Bool) := (s.2,s.1)

theorem reversible : ∀ s, swap (swap s) = s := fun _ => rfl

-- This observation cannot recover the initial state even after one invertible step.
theorem genome_alone :
    ¬ ∃ recover : Bool → Bool × Bool, ∀ s, recover (swap s).1 = s := by
  rintro ⟨recover,h⟩
  have bad : (false,false) = (true,false) :=
    can_identify (fun s => (swap s).1) recover h rfl
  cases bad

theorem deterministic_can_forget :
    ¬ ∃ g : Bool → Bool, ∀ s : Bool, g ((fun _ : Bool => false) s) = s := by
  rintro ⟨g,h⟩
  have bad : false = true := (h false).symm.trans (h true)
  cases bad

-- A finite set of distinct targets cannot outnumber a covering list.
theorem cover_length (targets book : List G)
    (distinct : targets.Nodup) (cover : ∀ y ∈ targets, y ∈ book) :
    targets.length ≤ book.length := by
  induction targets generalizing book with
  | nil => exact Nat.zero_le _
  | cons a xs ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp distinct
    have inbook := cover a (List.mem_cons_self ..)
    obtain ⟨pre,post,rfl⟩ := List.append_of_mem inbook
    have rest : ∀ y ∈ xs, y ∈ pre ++ post := by
      intro y hy
      apply List.mem_append.mpr
      rcases List.mem_append.mp (cover y (List.mem_cons_of_mem _ hy)) with h | h
      · exact Or.inl h
      · rcases List.mem_cons.mp h with eq | member
        · exact False.elim (absent (eq ▸ hy))
        · exact Or.inr member
    have le := ih (pre ++ post) tail rest
    rw [List.length_append] at le
    rw [List.length_cons, List.length_append, List.length_cons, ← Nat.add_assoc]
    exact Nat.succ_le_succ le

theorem flatten_bound (xs : List S) (ball : S → List G) (v : Nat)
    (bound : ∀ s, (ball s).length ≤ v) :
    (xs.flatMap ball).length ≤ xs.length * v := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact Nat.add_le_add ih (bound x)

-- Seeds and times may repeat the same observations. Counting them separately is safe.
theorem replay_bound (f : S → S) (observe : S → G)
    (seeds : List S) (times : List Nat) (targets : List G) (ball : G → List G)
    (v : Nat) (bound : ∀ y, (ball y).length ≤ v) (distinct : targets.Nodup)
    (cover : ∀ y ∈ targets, ∃ s ∈ seeds, ∃ t ∈ times, y ∈ ball (observe (run f s t))) :
    targets.length ≤ seeds.length * (times.length * v) := by
  let family := fun s => times.flatMap (fun t => ball (observe (run f s t)))
  have mem : ∀ y ∈ targets, y ∈ seeds.flatMap family := by
    intro y hy
    obtain ⟨s,hs,t,ht,hit⟩ := cover y hy
    exact List.mem_flatMap.mpr ⟨s,hs,List.mem_flatMap.mpr ⟨t,ht,hit⟩⟩
  apply Nat.le_trans (cover_length targets _ distinct mem)
  apply flatten_bound
  intro s
  exact flatten_bound times _ v (fun _ => bound _)

end Replay

#print axioms Replay.rewind
#print axioms Replay.can_identify
#print axioms Replay.reversible
#print axioms Replay.genome_alone
#print axioms Replay.deterministic_can_forget
#print axioms Replay.cover_length
#print axioms Replay.flatten_bound
#print axioms Replay.replay_bound
