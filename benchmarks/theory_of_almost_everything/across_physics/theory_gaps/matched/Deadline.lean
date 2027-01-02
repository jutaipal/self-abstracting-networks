import Std
namespace Deadline

/-- A probe with threshold k attempts k units of *other* work.
    Its completion bit is the only extra readout. -/
def accepts (r x k : Int) (v : Bool) : Prop :=
  if v then k ≤ x+r else x-r < k

def joint (r x y : Int) :=
  ∃ f : Int → Bool, ∀ k, accepts r x k (f k) ∧ accepts r y k (f k)

theorem joint_iff (r x y : Int) (hr : 0 ≤ r) :
    joint r x y ↔ -2*r ≤ x-y ∧ x-y ≤ 2*r := by
  constructor
  · rintro ⟨f,h⟩
    have le (u v : Int) (ok : ∀ k, accepts r u k (f k) ∧ accepts r v k (f k)) :
        u-v ≤ 2*r := by
      have a := ok (u-r)
      cases eq : f (u-r) <;> simp [eq,accepts] at a <;> omega
    have h1 := le x y h
    have h2 := le y x (fun k => (h k).symm)
    omega
  · intro h
    refine ⟨fun k => decide (k ≤ max x y - r),?_⟩
    intro k
    by_cases c : k ≤ max x y - r <;> simp [accepts,c] <;> omega

/-- Same baseline within a protocol. Opposite explanations may choose
    different baselines, since the observer does not know the baseline. -/
abbrev Report := Bool → Int → Bool
def possible (l u h r : Int) (f : Report) :=
  ∃ b, l ≤ b ∧ b ≤ u ∧
    (∀ k, accepts r b k (f false k)) ∧
    (∀ k, accepts r (b-h) k (f true k))

theorem overlap (l u h r : Int) (range : l ≤ u) (cost : 0 ≤ h) (err : 0 ≤ r) :
    (∃ f, possible l u 0 r f ∧ possible l u h r f) ↔
      h ≤ 4*r ∧ h ≤ u-l+2*r := by
  constructor
  · rintro ⟨f,⟨a,la,au,p,q⟩,⟨b,lb,bu,x,y⟩⟩
    have near := (joint_iff r a b err).mp ⟨f false,fun k => ⟨p k,x k⟩⟩
    have near' := (joint_iff r (a-0) (b-h) err).mp ⟨f true,fun k => ⟨q k,y k⟩⟩
    omega
  · intro e
    let b := min u (l+2*r)
    obtain ⟨p,hp⟩ := (joint_iff r l b err).mpr (by dsimp [b]; omega)
    obtain ⟨q,hq⟩ := (joint_iff r (l-0) (b-h) err).mpr (by dsimp [b]; omega)
    refine ⟨fun a => if a then q else p, ⟨l,Int.le_refl _,range,?_,?_⟩, ⟨b,?_,?_,?_,?_⟩⟩
    · exact fun k => (hp k).1
    · exact fun k => (hq k).1
    · dsimp [b]; omega
    · dsimp [b]; omega
    · exact fun k => (hp k).2
    · exact fun k => (hq k).2

def distinguish (l u h r : Int) :=
  ∃ classifier : Report → Bool,
    (∀ f, possible l u 0 r f → classifier f = false) ∧
    (∀ f, possible l u h r f → classifier f = true)

theorem detect_iff (l u h r : Int) (range : l ≤ u) (cost : 0 ≤ h) (err : 0 ≤ r) :
    distinguish l u h r ↔ 4*r < h ∨ u-l+2*r < h := by
  classical
  have c := overlap l u h r range cost err
  constructor
  · rintro ⟨d,a,b⟩
    have no : ¬ (h ≤ 4*r ∧ h ≤ u-l+2*r) := by
      intro t
      obtain ⟨f,p,q⟩ := c.mpr t
      have clash := (a f p).symm.trans (b f q)
      contradiction
    omega
  · intro hsep
    refine ⟨fun f => if possible l u 0 r f then false else true,?_,?_⟩
    · intro f hf
      exact if_pos hf
    · intro f hf
      apply if_neg
      intro ok
      have := c.mp ⟨f,ok,hf⟩
      omega

/-- A single fresh probe must always pass under the null and always
    fail under the extra cost. A ready probe never separates by itself. -/
theorem single (l u h r : Int) :
    (∃ k : Int, k ≤ l-r ∧ u-h+r < k) ↔ u-l+2*r < h := by
  constructor
  · rintro ⟨k,z⟩; omega
  · intro hgap; exact ⟨l-r,by omega⟩

/-- A finite menu suffices. Thresholds outside the range have fixed
    answers. They cannot repair a collision inside. -/
theorem outside (l u h r b k : Int) (lb : l ≤ b) (bu : b ≤ u)
    (cost : 0 ≤ h) (z : k ≤ l-h-r ∨ u+r < k) (arm v : Bool)
    (a : accepts r (if arm then b-h else b) k v) :
    v = decide (k ≤ l-h-r) := by
  cases arm <;> cases v <;> simp [accepts] at a ⊢ <;> omega

#print axioms joint_iff
#print axioms overlap
#print axioms detect_iff
#print axioms single
#print axioms outside
end Deadline
