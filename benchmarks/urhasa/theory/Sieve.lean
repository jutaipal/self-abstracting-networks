import Std
namespace Sieve
variable {X : Type} (bits work err : X → Nat) (B e : Nat)
def feasible (x : X) := work x ≤ B ∧ err x ≤ e
def best (allowed : X → Prop) (x : X) :=
  allowed x ∧ feasible work err B e x ∧
  ∀ y, allowed y → feasible work err B e y → bits x ≤ bits y

-- Given a full optimum, equality of optimal values iff every feasible
-- original admits a feasible no-longer retained witness.
theorem criterion (keep : X → Prop) (x : X)
    (h : best bits work err B e (fun _ => True) x) :
    (∃ y, best bits work err B e keep y ∧ bits y = bits x) ↔
    ∀ z, feasible work err B e z →
      ∃ y, keep y ∧ feasible work err B e y ∧ bits y ≤ bits z := by
  constructor
  · rintro ⟨y, hy, eq⟩ z hz
    exact ⟨y, hy.1, hy.2.1, eq ▸ h.2.2 z trivial hz⟩
  · intro cover
    obtain ⟨y, ky, fy, le⟩ := cover x h.2.1
    exact ⟨y, ⟨ky, fy, fun z _ fz => Nat.le_trans le (h.2.2 z trivial fz)⟩,
      Nat.le_antisymm le (h.2.2 y trivial fy)⟩

-- Prefix token streams. Signatures include arity, full table and port identity.
def charge (c : X → Nat) : List X → Nat
  | [] => 0
  | a :: t => c a + charge c t

theorem cheaper (c : X → Nat) (r : X → X) (h : ∀ a, c (r a) ≤ c a)
    (t : List X) : charge c (t.map r) ≤ charge c t := by
  induction t with
  | nil => exact Nat.le_refl _
  | cons a t ih => exact Nat.add_le_add (h a) ih

theorem replace {S : Type} (sig : X → S) (loss : List S → Nat)
    (r : X → X) (keep : X → Prop) (hk : ∀ a, keep (r a))
    (hs : ∀ a, sig (r a) = sig a)
    (hb : ∀ a, bits (r a) ≤ bits a) (hw : ∀ a, work (r a) ≤ work a)
    (t : List X) (hf : feasible (charge work) (fun u => loss (u.map sig)) B e t) :
    (∀ a ∈ t.map r, keep a) ∧
    feasible (charge work) (fun u => loss (u.map sig)) B e (t.map r) ∧
    charge bits (t.map r) ≤ charge bits t := by
  refine ⟨?_, ⟨Nat.le_trans (cheaper work r hw t) hf.1, ?_⟩, cheaper bits r hb t⟩
  · intro a ha
    obtain ⟨b, _, rfl⟩ := List.mem_map.mp ha
    exact hk b
  · have eq : sig ∘ r = sig := funext hs
    simpa only [List.map_map, eq] using hf.2
end Sieve

namespace Sieve
def run {A : Type} (f : A → A) : Nat → A → A
  | 0, x => x
  | n+1, x => run f n (f x)

theorem repeat_safe {A : Type} (f g : A → A) (same : ∀ x, g x = f x)
    (header n b b' w w' B : Nat) (bits : b' ≤ b) (work : w' ≤ w)
    (fits : n * (w + 1) ≤ B) :
    run g n = run f n ∧ header + b' ≤ header + b ∧ n * (w' + 1) ≤ B := by
  exact ⟨congrArg (fun h => run h n) (funext same), Nat.add_le_add_left bits header,
    Nat.le_trans (Nat.mul_le_mul_left n (Nat.add_le_add_right work 1)) fits⟩
end Sieve
