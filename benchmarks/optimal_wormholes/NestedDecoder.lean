import Nested

namespace Wormhole.Nested

def agrees (env : Env) (b : Block) := expand env b.wire = some b.labels

def Sound (s : State) : Prop :=
  ∃ env, readDefs s.saved = some env ∧ env.length = s.saved.length ∧
    (∀ b ∈ s.stack, agrees env b) ∧ (∀ b ∈ s.pool, agrees env b)

theorem stable {env : Env} {e : Expr} {v : Tape}
    (h : expand env e = some v) (w : Tape) :
    expand (env ++ [w]) e = some v := by
  induction e generalizing v with
  | raw => exact h
  | leaf => exact h
  | ref j =>
    change env[j]? = some v at h
    change (env ++ [w])[j]? = some v
    rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp h).choose,h]
  | cat a b ia ib =>
    cases ha : expand env a with
    | none => simp [expand,ha] at h
    | some va =>
      cases hb : expand env b with
      | none => simp [expand,ha,hb] at h
      | some vb =>
        simpa [expand,ha,hb,ia ha,ib hb] using h

theorem added {s : State} {env : Env} {b : Block}
    (he : readDefs s.saved = some env) (hl : env.length = s.saved.length)
    (hs : ∀ a ∈ s.stack, agrees env a) (hp : ∀ a ∈ s.pool, agrees env a)
    (hb : agrees env b) (keep : Bool) : Sound (install s b keep) := by
  cases keep with
  | false =>
    exact ⟨env,he,hl,by simpa [install] using And.intro hb hs,
        by simpa [install] using And.intro hb hp⟩
  | true =>
    have freshOK : agrees (env ++ [b.labels]) {b with wire := .ref s.saved.length} := by
      simp [agrees,expand,← hl,List.getElem?_append_right]
    refine ⟨env ++ [b.labels],?_,?_,?_,?_⟩
    · unfold agrees at hb
      simp [install,readDefs,he,hb]
    · simp [install,hl]
    · simp only [install,↓reduceIte,List.forall_mem_cons]
      exact ⟨freshOK,fun c hc => stable (hs c hc) _⟩
    · simp only [install,↓reduceIte,List.forall_mem_cons]
      exact ⟨freshOK,fun c hc => stable (hp c hc) _⟩

theorem sound {nest : Bool} {n : Nat} {s : State} (h : Reach nest n s) : Sound s := by
  induction h with
  | root => exact ⟨[],rfl,rfl,by simp [start],by simp [start]⟩
  | @step s t _ edge ih =>
    obtain ⟨env,he,hl,hs,hp⟩ := ih
    simp only [next] at edge
    split at edge
    · simp at edge
    · simp only [List.mem_append, List.mem_singleton, List.mem_flatMap] at edge
      rcases edge with ((hr|hf)|⟨b,hb,huse⟩)|hc
      · subst t
        exact ⟨env,he,hl,by simp [push,agrees,expand]; exact hs,hp⟩
      · have ok : ∀ k, Sound (install {s with room := s.room-1} (fresh s) k) :=
          added he hl hs hp rfl
        simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hf
        rcases hf with rfl|rfl <;> exact ok _
      · unfold useOld at huse
        split at huse
        · simp only [List.mem_singleton] at huse
          subst t
          exact ⟨env,he,hl,by simpa [push] using And.intro (hp b hb) hs,hp⟩
        · simp at huse
      · split at hc
        · unfold combine at hc
          split at hc
          next b a rest hh =>
            split at hc
            · rw [hh] at hs
              simp only [List.forall_mem_cons] at hs
              have hm : agrees env (merge a b) := by
                unfold agrees at *
                simp [merge,expand,hs.1,hs.2.1]
              have ok : ∀ k, Sound (install {s with stack := rest} (merge a b) k) :=
                added he hl hs.2.2 hp hm
              simp only [both,List.mem_cons,List.not_mem_nil,or_false] at hc
              rcases hc with rfl|rfl <;> exact ok _
            · simp at hc
          · simp at hc
        · simp at hc

/-- The decoder receives only the retained definitions and the final roots.
Temporary pool entries and the occurrence cache are absent. -/
def decode (saved roots : List Expr) : Option Tape := do
  let env ← readDefs saved
  let ts ← roots.mapM (expand env)
  return ts.flatten

theorem decoded {nest : Bool} {n : Nat} {s : State} (h : Reach nest n s) :
    decode s.saved (s.stack.reverse.map Block.wire) = some (tape s) := by
  obtain ⟨env,he,_,hs,_⟩ := sound h
  have aux : ∀ bs : List Block, (∀ b ∈ bs, agrees env b) →
      (bs.map Block.wire).mapM (expand env) = some (bs.map Block.labels) := by
    intro bs
    induction bs with
    | nil => intro _; simp
    | cons a bs ih =>
      intro hbs
      simp only [List.forall_mem_cons,agrees] at hbs
      simp [List.mapM_cons,hbs.1,ih hbs.2]
  have ok := aux s.stack.reverse (fun b hb => hs b (List.mem_reverse.mp hb))
  unfold decode
  rw [he]
  change ((s.stack.reverse.map Block.wire).mapM (expand env)).bind (fun ts => some ts.flatten) = _
  rw [ok,tape,List.flatMap_def]
  rfl

end Wormhole.Nested
