import Motion

namespace Balance

-- 2^p observed sites. The proposed lattice has d axes, with d in [1,p].
-- Header for d costs d bits. Each block sends a default and a stop bit.
-- Each exception sends a continuation bit and its d-bit address.
def blocks (p d : Nat) := 2^(p-d)
def payload (p e d : Nat) := 2*blocks p d + (d+1)*e
def price (p e d : Nat) := d + payload p e d
def Unique (p : Nat) (L : Nat → Nat) (d : Nat) :=
  1 ≤ d ∧ d ≤ p ∧ ∀ j, 1 ≤ j → j ≤ p → j ≠ d → L d < L j

theorem halve {p d : Nat} (h : d < p) :
    blocks p d = 2 * blocks p (d+1) := by
  unfold blocks
  rw [show p-d = (p-(d+1))+1 by omega, Nat.pow_succ,Nat.mul_comm]

theorem fewer {p i j : Nat} (h : i ≤ j) :
    blocks p j ≤ blocks p i :=
  Nat.pow_le_pow_right (by decide) (by omega : p-j ≤ p-i)

-- Cross multiplication is unnecessary. The change is e+1 minus
-- the number of old blocks. The equality form preserves negative changes.
theorem step {p d : Nat} (e : Nat) (h : d < p) :
    price p e (d+1) + blocks p d = price p e d + (e+1) := by
  unfold price payload
  rw [halve h, Nat.succ_mul (d+1) e]
  omega

theorem increasing (L : Nat → Nat) {i j : Nat} (h : i < j)
    (s : ∀ k, i ≤ k → k < j → L k < L (k+1)) : L i < L j := by
  induction j with
  | zero => omega
  | succ j ih =>
    have last := s j (by omega) (by omega)
    by_cases a : i = j
    · exact a.symm ▸ last
    · exact Nat.lt_trans (ih (by omega) (fun k l r => s k l (by omega))) last

theorem decreasing (L : Nat → Nat) {i j : Nat} (h : i < j)
    (s : ∀ k, i ≤ k → k < j → L (k+1) < L k) : L j < L i := by
  induction j with
  | zero => omega
  | succ j ih =>
    have last := s j (by omega) (by omega)
    by_cases a : i = j
    · exact a.symm ▸ last
    · exact Nat.lt_trans last (ih (by omega) (fun k l r => s k l (by omega)))

-- Necessary AND sufficient for strict global optimality at any interior rank.
theorem interior (p e d : Nat) (lower : 1 < d) (upper : d < p) :
    Unique p (price p e) d ↔
      blocks p d < e+1 ∧ e+1 < 2*blocks p d := by
  have left := step (d:=d-1) e (by omega : d-1 < p)
  have twice := halve (d:=d-1) (by omega : d-1 < p)
  rw [Nat.sub_add_cancel (by omega : 1 ≤ d)] at left twice
  constructor
  · rintro ⟨_,_,win⟩
    have a := win (d-1) (by omega) (by omega) (by omega)
    have b := win (d+1) (by omega) (by omega) (by omega)
    have right := step e upper
    omega
  · rintro ⟨a,b⟩
    refine ⟨by omega,by omega,?_⟩
    intro j hj jp ne
    by_cases side : j < d
    · apply decreasing _ side
      intro k _ kd
      have hk := fewer (p:=p) (by omega : k ≤ d-1)
      have eq := step e (by omega : k < p)
      omega
    · apply increasing _ (by omega : d < j)
      intro k dk kj
      have hk := fewer (p:=p) dk
      have eq := step e (by omega : k < p)
      omega

-- Exact equality in the two primitive counts can select ANY interior d.
theorem equalUse (p d : Nat) (hd : 1 < d) (hp : d < p) :
    Unique p (price p (blocks p d)) d := by
  apply (interior p _ d hd hp).mpr
  have h : 2^1 ≤ blocks p d := Nat.pow_le_pow_right (by decide) (by omega : 1 ≤ p-d)
  omega

-- d* is arbitrary. The spatial compatibility and information constraints
-- remain unchanged. The only quantity varied is the number of local events.
theorem arbitraryWinner (p d : Nat) (hd : 1 < d) (hp : d < p) :
    Motion.Model d ∧ Unique p (price p (blocks p d)) d :=
  ⟨Motion.everyRank d, equalUse p d hd hp⟩

theorem eightIff (p e : Nat) (hp : 3 < p) :
    Unique p (price p e) 3 ↔ 2^(p-3) < e+1 ∧ e+1 < 2^(p-2) := by
  have h := halve (by omega : 2 < p)
  change blocks p 2 = 2 * blocks p 3 at h
  rw [interior p e 3 (by decide) hp,← h]
  rfl

theorem notForced :
    ∃ d, Motion.Model d ∧ Unique 8 (price 8 16) d ∧
         blocks 8 d = 16 ∧ 2^d ≠ 8 ∧ price 8 16 d < 256 := by
  refine ⟨4,Motion.everyRank 4,?_,by decide,by decide,by decide⟩
  exact equalUse 8 4 (by decide) (by decide)

-- Same observed record, different valid prefix lengths for d=1,...,8.
def fixed (d : Nat) := 3 + payload 8 32 d
def reverseUnary (d : Nat) := (9-d) + payload 8 32 d

theorem codingSensitivity :
    Unique 8 (price 8 32) 3 ∧ fixed 3 = fixed 4 ∧
    reverseUnary 4 < reverseUnary 3 := by
  exact ⟨equalUse 8 3 (by decide) (by decide),by decide,by decide⟩

-- If "balance" instead means equal bits in block framing and exceptions,
-- excluding the model header, it precludes a strict interior optimum here.
theorem equalBits (p e d : Nat) (hd : 1 < d) (hp : d < p)
    (same : 2*blocks p d = (d+1)*e) : ¬ Unique p (price p e) d := by
  intro win
  have a := ((interior p e d hd hp).mp win).1
  have b := Nat.mul_le_mul_right e (show 3 ≤ d+1 by omega)
  have h : 0 < blocks p d := Nat.pow_pos (by decide)
  omega

#print axioms equalBits
#print axioms halve
#print axioms fewer
#print axioms step
#print axioms increasing
#print axioms decreasing
#print axioms interior
#print axioms equalUse
#print axioms arbitraryWinner
#print axioms eightIff
#print axioms notForced
#print axioms codingSensitivity
end Balance
