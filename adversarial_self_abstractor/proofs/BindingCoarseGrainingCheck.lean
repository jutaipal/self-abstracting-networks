import BindingCoarseGraining
import Std.Data.HashSet
open BindingCoarseGraining
open SubfieldSymmetry
#print axioms count_bound
#print axioms mass_from_count
#print axioms mass_positive
#print axioms width_fits
#print axioms width_minimal
#print axioms exact_curve
#print axioms exact_evaluation
#print axioms proper_probability
#print axioms same_ratio
#print axioms order_ratio
#print axioms literal_size
#print axioms curve_word_exact
#print axioms separation
#print axioms residual_floor
#print axioms million_width
#print axioms million_separation
#print axioms million_residual
#print axioms toggle_bit
#print axioms toggle_mass
#print axioms unbound_direction
#print axioms bound_direction
#print axioms recover_all_bits
#print axioms signs_injective
#print axioms zero_iff
#print axioms refine_observations
#print axioms chain_bound
#print axioms activity_plateau
#print axioms diagonal_curve
#print axioms diagonal_indistinguishable
#print axioms diagonal_floor
#print axioms plateau_with_hidden_information
#print axioms zero_gain_large_residual

-- An independent integer calculation checks totals and the polarity of
-- the two responses. Zero activity is a negative control for strictness.
private def directSum (n x : Nat) : Nat := Id.run do
  let mut s := 0
  let mut rest := x
  for _ in [:n] do
    s := s + 1 + rest % 2
    rest := rest / 2
  return s

private def ensure (b : Bool) (msg : String) : IO Unit := do
  if !b then throw (IO.userError msg)

private def checkSize (n : Nat) : IO Unit := do
  let mut codes : Std.HashSet Nat := {}
  let mut ratios : Std.HashSet (Nat × Nat) := {}
  let mut responses : Std.HashSet (Nat × Nat) := {}
  let mut diagonals : Std.HashSet Nat := {}
  let mut flips := 0
  let mut records := 0
  for a in [:2^n] do
    let A := directSum n a
    for b in [:2^n] do
      let B := directSum n b
      let t : Table n := (BitVec.ofNat n a,BitVec.ofNat n b)
      let w := curveWord t
      let z : Curve := ⟨A,B⟩
      ensure (decide (curve t = z)) "wrong partition sum"
      ensure (decide (readCurve n w = z)) "wrong round trip"
      ensure (w.bits == 2 * width n && w.value < 2^w.bits) "wrong bit length"
      codes := codes.insert w.value
      let d := Nat.gcd A B
      ratios := ratios.insert (A / d, B / d)
      let mut rx := 0
      let mut ry := 0
      for i in List.finRange n do
        let u := curve (probeA t i)
        let v := curve (probeB t i)
        let mask := 2^i.val
        let af := (a / mask) % 2
        let bf := (b / mask) % 2
        ensure (u.B == B && u.A + 2*af == A + 1) "unbound weight change"
        ensure (v.A == A && v.B + 2*bf == B + 1) "bound weight change"
        ensure (!(decide (Below 0 1 z u)) && !(decide (Below 0 1 u z)) &&
                !(decide (Below 0 1 z v)) && !(decide (Below 0 1 v z))) "zero activity"
        for (p,q) in [(1,7), (1,1), (11,3)] do
          let sx := decide (Below p q z u)
          let sy := decide (Below p q v z)
          ensure (sx != decide (Below p q u z) && sx.toNat == af) "unbound sign"
          ensure (sy != decide (Below p q z v) && sy.toNat == bf) "bound sign"
          flips := flips + 2
        let r := signs 1 1 t
        rx := rx + mask * (r.1 i).toNat
        ry := ry + mask * (r.2 i).toNat
      ensure (rx == a && ry == b) "recovery"
      responses := responses.insert (rx,ry)
      if a == b then
        ensure (A == B && rx == ry) "diagonal control"
        diagonals := diagonals.insert rx
      records := records + 1
  ensure (codes.size == (n+1)^2 && responses.size == 2^(n+n) &&
          diagonals.size == 2^n && records == responses.size) "cardinality"
  IO.println s!"{n} {records} {codes.size} {ratios.size} {responses.size} {diagonals.size} {flips}"

#eval do
  IO.println "n tables count_codes curves response_patterns diagonal_patterns positive_flip_checks"
  for n in [1:7] do checkSize n
