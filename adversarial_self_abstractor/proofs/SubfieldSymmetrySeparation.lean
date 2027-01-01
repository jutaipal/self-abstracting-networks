import KolmogorovSubfieldIncompressibilityTheory

/-!
# Two subfields and a symmetry constraint

Both participants know the pairing, sector labels, sample size n and decoding
conventions. One side may exploit the labels. The comparison class requires
invariance of the *total* code length under swapping the two readings in any
subset of the pairs. This is a substantive prediction about symmetry. Merely
writing one set of axioms imposes no such condition.

The code space includes every injective binary record code, even codes that
are not prefix-free. The exhibited short code is prefix-free for known n.
Counting uses the finite pigeonhole theorem in the imported file. No other
result from that file is needed. No translation cost is postulated.
-/

namespace SubfieldSymmetry

open KolmogorovSubfieldIncompressibility

/-- Each bit position is a paired measurement in sectors A and B. -/
abbrev World (n : Nat) := BitVec n × BitVec n

/-- An ordinary binary word, including leading zeros. -/
structure Word where
  bits : Nat
  value : Nat
  fits : value < 2 ^ bits

/-- Any lossless assignment of finite binary descriptions to whole records. -/
structure Code (n : Nat) where
  enc : World n → Word
  inj : ∀ x y, enc x = enc y → x = y

variable {n : Nat}

def cost (c : Code n) (w : World n) := (c.enc w).bits

-- Number words in length order, beginning with rank zero for the empty word.
private def rank (w : Word) := 2 ^ w.bits - 1 + w.value

private theorem rank_lt (w : Word) {b : Nat} (h : w.bits < b) :
    rank w < 2 ^ b - 1 := by
  have hp := Nat.pow_le_pow_right (n := 2) (by decide) h
  rw [Nat.pow_succ] at hp
  have := w.fits
  unfold rank
  omega

private theorem rank_inj (x y : Word) (h : rank x = rank y) : x = y := by
  have hb : x.bits = y.bits := by
    rcases Nat.lt_trichotomy x.bits y.bits with hlt | he | hgt
    · have hh := rank_lt x hlt
      rw [h] at hh
      exact False.elim (Nat.not_lt_of_le (Nat.le_add_right _ _) hh)
    · exact he
    · have hh := rank_lt y hgt
      rw [← h] at hh
      exact False.elim (Nat.not_lt_of_le (Nat.le_add_right _ _) hh)
  cases x with
  | mk bx vx fx =>
    cases y with
    | mk by' vy fy =>
      change bx = by' at hb
      subst by'
      have hv : vx = vy := Nat.add_left_cancel h
      subst vy
      rfl

/-- A constructive finite search converts the negated universal bound into
    an existential, without assuming a computable universal shortest program. -/
private theorem finite_witness {m : Nat} (p : Fin m → Prop) [DecidablePred p]
    (h : ¬ ∀ i, p i) : ∃ i, ¬ p i := by
  induction m with
  | zero => exact False.elim (h (fun i => Fin.elim0 i))
  | succ m ih =>
    by_cases h0 : p 0
    · have ht : ¬ ∀ i : Fin m, p i.succ := by
        intro hall
        apply h
        intro i
        exact Fin.cases h0 hall i
      obtain ⟨i, hi⟩ := ih (fun j => p j.succ) ht
      exact ⟨i.succ, hi⟩
    · exact ⟨0, h0⟩

/-- Any family of 2^b distinct records contains a record needing b bits.
    This counts all shorter words, including variable length codes. -/
theorem family_floor (c : Code n) {b : Nat} (f : Fin (2 ^ b) → World n)
    (hf : ∀ i j, f i = f j → i = j) :
    ∃ i, b ≤ cost c (f i) := by
  let g := fun i => rank (c.enc (f i))
  have hi : ∀ i j, g i = g j → i = j := fun i j h =>
    hf i j (c.inj _ _ (rank_inj _ _ h))
  have hp := Nat.two_pow_pos b
  have h := kolmogorov_counting_single_axiom_cannot_beat_bit_floor
    (2 ^ b - 1) (2 ^ b) (by omega) g hi
  obtain ⟨i, hi'⟩ := finite_witness (fun i => g i < 2 ^ b - 1) h
  exact ⟨i, Nat.le_of_not_lt (fun hs => hi' (rank_lt _ hs))⟩

/-- The witness is fixed before the competing description language is chosen. -/
def witness (n : Nat) : World n := (0#n, BitVec.allOnes n)

/-- A mask exchanges the two sides at exactly the selected positions. -/
def swapPairs (mask : BitVec n) (w : World n) : World n :=
  ((w.1 &&& ~~~mask) ||| (w.2 &&& mask),
   (w.2 &&& ~~~mask) ||| (w.1 &&& mask))

-- In Lean 4.16 the library proof of BitVec.allOnes_and depends on
-- Classical.choice. This direct bit induction keeps the counting proof finite.
private theorem low_ones (k i : Nat) (h : i < k) :
    (2^k - 1).testBit i = true := by
  induction k generalizing i with
  | zero => exact False.elim (Nat.not_lt_zero _ h)
  | succ k ih =>
    have hp := Nat.two_pow_pos k
    rw [Nat.pow_succ]
    cases i with
    | zero =>
      rw [Nat.testBit_zero]
      exact decide_eq_true (by omega)
    | succ i =>
      rw [Nat.testBit_succ, show (2^k * 2 - 1) / 2 = 2^k - 1 by omega]
      exact ih i (Nat.lt_of_succ_lt_succ h)

private theorem ones_and {m : BitVec n} : BitVec.allOnes n &&& m = m := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_and, BitVec.toNat_allOnes]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and]
  by_cases h : i < n
  · rw [low_ones n i h, Bool.true_and]
  · have ht := Nat.lt_of_lt_of_le m.isLt
      (Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_of_not_lt h))
    rw [Nat.testBit_lt_two_pow ht, Bool.and_false]

theorem witness_orbit (mask : BitVec n) :
    swapPairs mask (witness n) = (mask, ~~~mask) := by
  simp only [swapPairs, witness, BitVec.zero_and, ones_and,
    BitVec.zero_or, BitVec.or_zero]

/-- Delta allows some orientation dependence. No independence or parametric
    assumptions are imposed on the observations or the encoder. -/
def SwapBound (c : Code n) (delta : Nat) : Prop :=
  ∀ (w : World n) (m : BitVec n), cost c (swapPairs m w) ≤ cost c w + delta

theorem symmetry_floor (c : Code n) {delta : Nat} (hs : SwapBound c delta) :
    n ≤ cost c (witness n) + delta := by
  let f := fun i : Fin (2 ^ n) => swapPairs (BitVec.ofFin i) (witness n)
  have hf : ∀ i j, f i = f j → i = j := by
    intro i j h
    unfold f at h
    rw [witness_orbit, witness_orbit] at h
    exact congrArg (fun w : World n => w.1.toFin) h
  obtain ⟨i, hi⟩ := family_floor c f hf
  exact Nat.le_trans hi (hs _ (BitVec.ofFin i))

-- The fallback code starts with a 1 followed by the two raw sectors.
private def pack (w : World n) := w.1.toNat + 2 ^ n * w.2.toNat

private theorem pack_lt (w : World n) : pack w < 2 ^ (n+n) := by
  have h := Nat.mul_le_mul_left (2 ^ n) w.2.isLt
  rw [Nat.mul_succ, ← Nat.pow_add] at h
  have := w.1.isLt
  unfold pack
  omega

private theorem pack_inj (u v : World n) (h : pack u = pack v) : u = v := by
  have lo := congrArg (fun x => x % (2 ^ n)) h
  have hi := congrArg (fun x => x / (2 ^ n)) h
  simp only [pack, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt u.1.isLt,
    Nat.mod_eq_of_lt v.1.isLt] at lo
  simp only [pack, Nat.add_mul_div_left _ _ (Nat.two_pow_pos n),
    Nat.div_eq_of_lt u.1.isLt, Nat.div_eq_of_lt v.1.isLt, Nat.zero_add] at hi
  exact Prod.ext (BitVec.eq_of_toNat_eq lo) (BitVec.eq_of_toNat_eq hi)

private def raw (w : World n) : Word :=
  ⟨n+n+1, 2^(n+n) + pack w, by
    rw [Nat.pow_succ]
    have := pack_lt w
    omega⟩

private theorem raw_inj (u v : World n) (h : raw u = raw v) : u = v :=
  pack_inj u v (Nat.add_left_cancel (congrArg Word.value h))

/-- Symmetric competitors exist. A fixed-width literal code is one. -/
theorem symmetric_code_exists (n : Nat) : ∃ c : Code n, SwapBound c 0 :=
  ⟨⟨raw, raw_inj⟩, fun _ _ => Nat.le_refl _⟩

-- Without a symmetry requirement the lower bound has a different quantifier.
-- The hard record may depend on the encoder. Fix the decoder before the data.
private def unpack (n : Nat) (i : Fin (2^(n+n))) : World n :=
  (BitVec.ofFin ⟨i.val % (2^n), Nat.mod_lt _ (Nat.two_pow_pos n)⟩,
   BitVec.ofFin ⟨i.val / (2^n), (by
     apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos n)).mpr
     rw [← Nat.pow_add]
     exact i.isLt)⟩)

private theorem pack_unpack (n : Nat) (i : Fin (2^(n+n))) :
    pack (unpack n i) = i.val := Nat.mod_add_div _ _

/-- For each fixed decoder and each injective observation process (for
    example, repeating the two n-bit tables many times), some pair costs at
    least 2n bits jointly. Sending the two original tables takes 2n bits,
    conditional on n and the observation rule. -/
theorem no_uniform_joint_saving {r : Nat} (c : Code r) (observe : World n → World r)
    (hi : ∀ u v, observe u = observe v → u = v) :
    ∃ w, n + n ≤ cost c (observe w) := by
  have hinj : ∀ i j, observe (unpack n i) = observe (unpack n j) → i = j := by
    intro i j h
    have hh := congrArg pack (hi _ _ h)
    rw [pack_unpack, pack_unpack] at hh
    exact Fin.ext hh
  obtain ⟨i, h⟩ := family_floor c (fun i => observe (unpack n i)) hinj
  exact ⟨unpack n i, h⟩

-- A concrete total code. Tag 0 and two bits encode separate constant laws.
-- Tag 1 and 2n bits handle everything else. Both tags and all payloads count.
private def short (p : Bool × Bool) : Word :=
  ⟨3, 2 * p.1.toNat + p.2.toNat, by
    rcases p with ⟨a,b⟩
    cases a <;> cases b <;> decide⟩

private theorem short_inj (p q : Bool × Bool) (h : short p = short q) : p = q := by
  have he := congrArg Word.value h
  rcases p with ⟨a,b⟩
  rcases q with ⟨c,d⟩
  cases a <;> cases b <;> cases c <;> cases d <;>
    first | rfl | exact absurd he (by decide)

private theorem tags_differ (p : Bool × Bool) (w : World n) : short p ≠ raw w := by
  intro h
  have hs : 3 = n+n+1 := congrArg Word.bits h
  have hv : 2 * p.1.toNat + p.2.toNat = 2^(n+n) + pack w := congrArg Word.value h
  have hl : 2 * p.1.toNat + p.2.toNat < 4 := by
    rcases p with ⟨a,b⟩
    cases a <;> cases b <;> decide
  rw [show n+n = 2 by omega] at hv
  omega

def fill (n : Nat) (a : Bool) : BitVec n := if a then BitVec.allOnes n else 0#n

private def flag (s : BitVec n) : Bool := decide (s = BitVec.allOnes n)

private theorem fill_flag (a : Bool) : fill n (flag (fill n a)) = fill n a := by
  cases a
  · by_cases h : 0#n = BitVec.allOnes n
    · simp [fill, flag, h]
    · simp [fill, flag, h]
  · simp [fill, flag]

def twoLaws (n : Nat) (p : Bool × Bool) : World n := (fill n p.1, fill n p.2)

/-- One equation for both sectors, using the sector label as input. -/
def jointLaw (p : Bool × Bool) (sector : Bool) : Bool :=
  p.1 ^^ (sector && (p.1 ^^ p.2))

def oneLaw (n : Nat) (p : Bool × Bool) : World n :=
  (fill n (jointLaw p false), fill n (jointLaw p true))

theorem joint_equals_separate (n : Nat) (p : Bool × Bool) :
    oneLaw n p = twoLaws n p := by
  rcases p with ⟨a,b⟩
  cases a <;> cases b <;> rfl

private def params (w : World n) := (flag w.1, flag w.2)

private def encode (gen : Bool × Bool → World n) (w : World n) :=
  if gen (params w) = w then short (params w) else raw w

private theorem encode_inj (gen : Bool × Bool → World n) (u v : World n)
    (h : encode gen u = encode gen v) : u = v := by
  unfold encode at h
  split at h <;> split at h
  · rename_i hu hv
    exact hu.symm.trans ((congrArg gen (short_inj _ _ h)).trans hv)
  · exact False.elim (tags_differ _ _ h)
  · exact False.elim (tags_differ _ _ h.symm)
  · exact raw_inj _ _ h

def separate (n : Nat) : Code n := ⟨encode (twoLaws n), encode_inj _⟩
def joint (n : Nat) : Code n := ⟨encode (oneLaw n), encode_inj _⟩

/-- One conditional equation matches the separate code byte for byte, even
    on records falling back to literals. -/
theorem same_codeword (w : World n) : (joint n).enc w = (separate n).enc w := by
  change encode (oneLaw n) w = encode (twoLaws n) w
  unfold encode
  rw [joint_equals_separate]

theorem separate_cost (n : Nat) : cost (separate n) (witness n) = 3 := by
  have h : twoLaws n (params (witness n)) = witness n :=
    Prod.ext (fill_flag false) (fill_flag true)
  change (encode (twoLaws n) (witness n)).bits = 3
  rw [encode, if_pos h]
  rfl

/-- Exchanging the sector names globally is a strictly weaker requirement.
    The short code already respects this symmetry. -/
theorem global_swap (w : World n) :
    cost (separate n) w.swap = cost (separate n) w := by
  have h : twoLaws n (params w.swap) = w.swap ↔ twoLaws n (params w) = w := by
    constructor <;> intro he <;> exact congrArg Prod.swap he
  change (encode (twoLaws n) w.swap).bits = (encode (twoLaws n) w).bits
  unfold encode
  by_cases he : twoLaws n (params w) = w
  · rw [if_pos (h.mpr he), if_pos he]
    rfl
  · rw [if_neg (fun hs => he (h.mp hs)), if_neg he]
    rfl

/-- A single world beats every encoder in the specified symmetry class.
    The labels and record length are known to both sides. -/
theorem strict_separation (n delta : Nat) (h : 3 + delta < n) :
    ∃ w : World n, cost (separate n) w = 3 ∧
      (∀ c : Code n, SwapBound c delta → cost (separate n) w < cost c w) ∧
      (joint n).enc w = (separate n).enc w := by
  refine ⟨witness n, separate_cost n, ?_, same_codeword _⟩
  intro c hs
  have := symmetry_floor c hs
  rw [separate_cost]
  omega

end SubfieldSymmetry
