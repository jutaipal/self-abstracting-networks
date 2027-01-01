import SubfieldSymmetrySeparation
import Std.Data.HashSet
open KolmogorovSubfieldIncompressibility
#print axioms kolmogorov_counting_single_axiom_cannot_beat_bit_floor
#print axioms consistent_single_axiom_incurs_subfield_translation_tax
#print axioms unification_iff_algorithmic_mutual_info_exceeds_bridge
#print axioms approaching_max_compression_reveals_subfield_advantage
#print axioms constructive_subfield_incompressibility_witness
open SubfieldSymmetry
#print axioms family_floor
#print axioms witness_orbit
#print axioms symmetry_floor
#print axioms symmetric_code_exists
#print axioms no_uniform_joint_saving
#print axioms joint_equals_separate
#print axioms same_codeword
#print axioms separate_cost
#print axioms global_swap
#print axioms strict_separation

-- Deterministic finite checks. The proofs above cover arbitrary n.
example : ∃ w : World 32, cost (separate 32) w = 3 ∧
    (∀ c : Code 32, SwapBound c 0 → cost (separate 32) w < cost c w) ∧
    (joint 32).enc w = (separate 32).enc w :=
  strict_separation 32 0 (by decide)

-- Enumerate all records at each size. Check prefix-freedom by parsing the
-- leading tag, then check the absence of collisions and the global control.
private def checkRecords (n : Nat) : IO Unit := do
  let mut seen : Std.HashSet (Nat × Nat) := {}
  let mut compact := 0
  let mut orbit : Std.HashSet Nat := {}
  for i in [:2^n] do
    let m := BitVec.ofNat n i
    let y := swapPairs m (witness n)
    if y.1 != m || y.2 != ~~~m then throw (IO.userError "Wrong orbit")
    orbit := orbit.insert y.1.toNat
    for j in [:2^n] do
      let w : World n := (m, BitVec.ofNat n j)
      let a := (separate n).enc w
      let b := (joint n).enc w
      if a.bits != b.bits || a.value != b.value then throw (IO.userError "Joint code mismatch")
      if a.bits != cost (separate n) w.swap then throw (IO.userError "Global swap mismatch")
      if seen.contains (a.bits, a.value) then throw (IO.userError "Collision")
      seen := seen.insert (a.bits, a.value)
      if a.bits == 3 && a.value < 4 then
        compact := compact + 1
      else if a.bits != n+n+1 || a.value < 2^(n+n) then
        throw (IO.userError "Invalid tag or length")
  if orbit.size != 2^n || compact != 4 || seen.size != 2^(n+n) then
    throw (IO.userError "Count mismatch")
  IO.println s!"{n} {seen.size} {compact} {orbit.size} {cost (separate n) (witness n)}"

#eval do
  IO.println "pairs records compact_modes distinct_swaps witness_bits"
  for n in [1:9] do checkRecords n
