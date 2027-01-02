import Std
namespace Interface

/-- Bits are number of identities, parallelism and physical route. -/
inductive Cell where
  | zzz | zzo | zoz | zoo | ozz | ozo | ooz | ooo
  deriving DecidableEq
open Cell

abbrev Cube := Cell → Int
def D (y : Cube) :=
  y ooo - y ooz - y ozo + y ozz - y zoo + y zoz + y zzo - y zzz

/-- Independent intercept, all main effects and all pairs. -/
def model (k a p r ap ar pr h : Int) : Cube
  | zzz => k
  | zzo => k+r
  | zoz => k+p
  | zoo => k+p+r+pr
  | ozz => k+a
  | ozo => k+a+r+ar
  | ooz => k+a+p+ap
  | ooo => k+a+p+r+ap+ar+pr+h

theorem eliminates (k a p r ap ar pr h : Int) :
    D (model k a p r ap ar pr h) = h := by
  simp only [D,model]
  omega

theorem complete (y : Cube) (h : Int) :
    D y = h ↔ ∃ k a p r ap ar pr, y = model k a p r ap ar pr h := by
  constructor
  · intro e
    refine ⟨y zzz, y ozz-y zzz, y zoz-y zzz, y zzo-y zzz,
      y ooz-y ozz-y zoz+y zzz, y ozo-y ozz-y zzo+y zzz,
      y zoo-y zoz-y zzo+y zzz, ?_⟩
    funext i
    unfold D at e
    cases i <;> simp only [model] <;> omega
  · rintro ⟨k,a,p,r,ap,ar,pr,rfl⟩
    exact eliminates _ _ _ _ _ _ _ _

/-- With a missing cell even an exact record extends to *any* h.
    This also rules out stopping early on an adaptive branch. -/
theorem missing (seen : Cell → Prop) (i : Cell) (absent : ¬ seen i)
    (y : Cube) (h : Int) :
    ∃ z : Cube, (∀ j, seen j → z j = y j) ∧ D z = h := by
  let s : Cell → Int := fun j => match j with
    | ooo | ozz | zoz | zzo => h - D y
    | _ => D y - h
  refine ⟨fun j => if j = i then y j + s i else y j, ?_, ?_⟩
  · intro j ok
    have ne : j ≠ i := by
      intro hji
      exact absent (hji ▸ ok)
    exact if_neg ne
  · cases i <;> simp [D,s] <;> omega

def Band (r x : Int) := -r ≤ x ∧ x ≤ r
theorem splitBand (r s t : Int) (hr : 0 ≤ r) (hs : 0 ≤ s) :
    Band (r+s) t ↔ ∃ x, Band r x ∧ Band s (t-x) := by
  unfold Band
  constructor
  · intro h
    exact ⟨max (-r) (t-s),by omega⟩
  · rintro ⟨x,e,f⟩
    omega

def CanRead (y : Cube) (h r : Int) :=
  ∃ w : Cube, (∀ i, Band r (w i)) ∧ D (fun i => y i - w i) = h

/-- Construct all eight errors. The closed envelope is sharp, including ties. -/
theorem interval (y : Cube) (h r : Int) (hr : 0 ≤ r) :
    CanRead y h r ↔ Band (8*r) (D y - h) := by
  constructor
  · rintro ⟨w,e,t⟩
    simp only [D] at t ⊢
    unfold Band at e ⊢
    have := e zzz
    have e1 := e zzo
    have e2 := e zoz
    have e3 := e zoo
    have e4 := e ozz
    have e5 := e ozo
    have e6 := e ooz
    have e7 := e ooo
    omega
  · intro ok
    have halve (k v : Int) (hk : 0 ≤ k) (t : Band (2*k) v) :
        ∃ x, Band k x ∧ Band k (v-x) :=
      (splitBand k k v hk hk).mp (by rwa [show k+k = 2*k by omega])
    obtain ⟨l,hl,hh⟩ := halve (4*r) (D y-h) (by omega)
      (by rw [show 2*(4*r) = 8*r by omega]; exact ok)
    obtain ⟨a,ha,hb⟩ := halve (2*r) l (by omega)
      (by rw [show 2*(2*r) = 4*r by omega]; exact hl)
    obtain ⟨c,hc,hd⟩ := halve (2*r) (D y-h-l) (by omega)
      (by rw [show 2*(2*r) = 4*r by omega]; exact hh)
    obtain ⟨p,hp,hq⟩ := halve r a hr ha
    obtain ⟨u,hu,hv⟩ := halve r (l-a) hr hb
    obtain ⟨m,hm,hn⟩ := halve r c hr hc
    obtain ⟨f,hf,hg⟩ := halve r (D y-h-l-c) hr hd
    let w : Cube
      | ooo => p
      | ooz => -(a-p)
      | ozo => -u
      | ozz => l-a-u
      | zoo => -m
      | zoz => c-m
      | zzo => f
      | zzz => -(D y-h-l-c-f)
    refine ⟨w,?_,?_⟩
    · intro i
      unfold Band at hp hq hu hv hm hn hf hg ⊢
      cases i <;> simp only [w] <;> omega
    · simp only [D,w]
      omega

/-- Extra apparatus interaction is bounded in the contrast, in either world. -/
def Admits (y : Cube) (h r d : Int) :=
  ∃ a, Band d a ∧ CanRead y (h+a) r

theorem withDrift (y : Cube) (h r d : Int) (hr : 0 ≤ r) (hd : 0 ≤ d) :
    Admits y h r d ↔ Band (d+8*r) (D y-h) := by
  rw [splitBand d (8*r) _ hd (by omega)]
  unfold Admits
  simp only [interval _ _ _ hr,show ∀ a : Int, D y - (h+a) = D y-h-a from fun _ => by omega]

theorem sharp (h r d : Int) (hr : 0 ≤ r) (hd : 0 ≤ d) :
    (∃ y, Admits y 0 r d ∧ Admits y h r d) ↔ Band (2*(d+8*r)) h := by
  simp only [withDrift _ _ _ _ hr hd,Band]
  constructor
  · rintro ⟨y,e,f⟩
    omega
  · intro ok
    refine ⟨model 0 0 0 0 0 0 0 (max (-(d+8*r)) (h-(d+8*r))), ?_⟩
    rw [eliminates]
    omega

theorem alias (k a p r ap ar pr h b : Int) :
    model k a p r ap ar pr (h+b) = model k a p r ap ar pr (0+(b+h)) := by
  rw [Int.zero_add,Int.add_comm h b]

/-- A route reversal cancels only the part guaranteed to reverse. -/
theorem crossed (h b x y r : Int) (u : Band r (x-(h+b)))
    (v : Band r (y-(h-b))) : Band (2*r) (x+y-2*h) ∧ Band (2*r) (x-y-2*b) := by
  unfold Band at *
  omega

#print axioms eliminates
#print axioms complete
#print axioms missing
#print axioms splitBand
#print axioms interval
#print axioms withDrift
#print axioms sharp
#print axioms alias
#print axioms crossed
end Interface
