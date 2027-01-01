import EntryDecision

/-! Predict the first completed candidate of the existing reverse depth-first
block. The certificate depends only on the grammar and available slots. -/
namespace Wormhole.Nested.Deep
open Wormhole.Synthesis Wormhole.Nested.Stop Wormhole.Nested.Single

/-- The leftmost branch in the actual probe order, counting the root. -/
inductive Front (nest : Bool) : Nat → State → State → Prop where
  | last {t} : t.room = 0 → Front nest 1 t t
  | step {s u rest t k} : (next nest s).reverse = u::rest →
      Front nest k u t → Front nest (k+1) s t

theorem Front.path {nest k s t} (a : Front nest k s t) : Path nest s t := by
  induction a with
  | last => exact .here _
  | step h _ ih => exact .more (List.mem_reverse.mp (by rw [h]; simp)) ih

/-- Feasibility, capacity, budget and price at a strict improving terminal
imply all earlier branch-and-bound tests on its preferred path. -/
theorem hit {d : Problem} {p : Price} {k s t b cash}
    (a : Front d.nest k s t) (ok : Represents d t (fit d t))
    (pay : cash + deploy d t ≤ d.budget) (cheap : val d p t < val d p b)
    (xs : List State) :
    (execute d p k ⟨cash,b,s::xs⟩).1.best = t := by
  induction a generalizing xs with
  | @last t _ =>
    have pass := (passes_spec ok.1).mpr ⟨ok,pay⟩
    simp [execute,inspect,improve,pass,cheap]
  | @step s u rest t k h sub ih =>
    have nz : s.room ≠ 0 := by
      intro hz
      simp [next,hz] at h
    have path := (Front.step h sub).path
    obtain ⟨faith,st,dep,_⟩ := lower path ok.2.2.2.1
    have cap := Nat.le_trans st ok.2.2.2.2
    have price := Nat.lt_of_le_of_lt (bound p path ok.2.2.2.1) cheap
    have cashS := Nat.le_trans (Nat.add_le_add_left dep cash) pay
    have stay : improve d p cash b s = b := by simp [improve,passes,nz]
    have expand : openChildren d p cash b s = u::rest := by
      simp [openChildren,nz,cashS,accepts_iff.mpr faith,cap,price,h]
    rw [execute]
    simp only [inspect,stay,expand,List.cons_append]
    exact ih ok pay cheap _

def slot : Block := ⟨.ref 0,[some 0]⟩

def shared (used remaining : Nat) : State :=
  ⟨remaining,List.replicate used slot,[slot],[.leaf 0]⟩

/-- Merging two unit blocks can first displace the preferred old slot
when two rows have been used and another two are still available. -/
def clear (nest : Bool) (n : Nat) := !nest || decide (n < 2+2)

theorem obstruction (m : Nat) :
    (next true (shared 2 (m+2))).reverse.head? ≠ some (shared 3 (m+1)) := by
  simp [next,combine,shared,slot,merge,both,install,List.replicate_succ]

theorem no_merge {nest : Bool} {i r : Nat} (ok : clear nest (i+r) = true) :
    (if nest then combine (shared i r) else []) = [] := by
  cases nest with
  | false => rfl
  | true =>
    simp [clear] at ok
    cases i with
    | zero => rfl
    | succ i =>
      cases i with
      | zero => rfl
      | succ i =>
        have h : ¬ 2 ≤ r := by omega
        simp [shared,List.replicate_succ,combine,slot,merge,h]

theorem repeat_front {nest : Bool} (i r : Nat) (ok : clear nest (i+r) = true) :
    Front nest (r+1) (shared i r) (shared (i+r) 0) := by
  induction r generalizing i with
  | zero => exact .last rfl
  | succ r ih =>
    have edge : ∃ rest, (next nest (shared i (r+1))).reverse =
        shared (i+1) r :: rest := by
      simp only [next,no_merge ok]
      simp [shared,useOld,slot,push,List.replicate_succ]
    obtain ⟨_,h⟩ := edge
    have eq : i+(r+1) = i+1+r := by omega
    rw [eq] at ok ⊢
    exact .step h (ih _ ok)

theorem first_front {n : Nat} {nest : Bool} (pos : 0 < n) (ok : clear nest n = true) :
    Front nest (n+1) (start n) (shared n 0) := by
  cases n with
  | zero => contradiction
  | succ n =>
    have step : ∃ rest, (next nest (start (n+1))).reverse = shared 1 n :: rest := by
      cases nest <;> simp [start,next,combine,shared,both,install,slot,fresh]
    obtain ⟨_,h⟩ := step
    have hr := repeat_front (nest:=nest) 1 n (by rw [Nat.add_comm]; exact ok)
    rw [Nat.add_comm 1 n] at hr
    exact .step h hr

end Wormhole.Nested.Deep
